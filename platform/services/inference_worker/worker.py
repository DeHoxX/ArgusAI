"""Analysis Worker: object detection, ByteKalman tracking, SigLIP relabeling & domain specialization."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from argus_common.observability import FRAMES_PROCESSED, INFERENCE_LATENCY
from argus_common.schemas import (
    FeedConfig,
    SiteConfig,
)
from argus_common.storage import ObjectStore

from services.inference_worker.crop_relabeler import _blur_faces_in_crop, relabel_entity_tracks
from services.inference_worker.detectors import (
    HybridCpuDetector,
    is_ir_grayscale,
)
from services.inference_worker.domain_agents import (
    aggregate_pair_edges,
    select_and_run_domain_agents,
)
from services.inference_worker.domain_classifier import (
    SiglipVisionSession,
    classify_clip_domain,
    load_domain_registry,
    sample_evenly_spaced,
)
from services.inference_worker.fingerprints import build_run_and_entity_fingerprints
from services.inference_worker.relationships import build_entity_relationship_graph
from services.inference_worker.tracker import ByteKalmanTracker, save_privacy_crop
from services.inference_worker.vlm_client import (
    DEFAULT_VLM_MODEL_LABEL,
    LocalVlmError,
    run_constrained_vlm_stage,
)
from services.ingest.pipeline import (
    AsyncClipEncoderPool,
    ClipRingBuffer,
    SampledFrame,
    draw_frame_annotations,
)


class InferencePipelineWorker:
    """Runs CPU ONNX detection, ByteKalman tracking, SigLIP relabeling/domain classification, and agent graph enrichment."""

    def __init__(
        self,
        object_store: ObjectStore,
        tmp_dir: Path,
        models_cache_dir: Path | None = None,
        clip_encoder: AsyncClipEncoderPool | None = None,
        allow_heuristic_fallback: bool = False,
        disable_onnx: bool = False,
        ir_enhance: bool = True,
        tracker_high_conf: float = 0.32,
        tracker_low_conf: float = 0.18,
    ) -> None:
        self.object_store = object_store
        self.tmp_dir = tmp_dir
        repo_models_cache = Path(__file__).resolve().parents[3] / "models_cache"
        cache_dir = None if disable_onnx else (models_cache_dir or repo_models_cache)
        self.detector = HybridCpuDetector(
            models_cache_dir=cache_dir,
            allow_heuristic_fallback=allow_heuristic_fallback,
            conf_thresh=tracker_low_conf,
            ir_enhance=ir_enhance,
        )
        self.byte_tracker = ByteKalmanTracker(
            high_thresh=tracker_high_conf,
            low_thresh=tracker_low_conf,
        )
        self.clip_encoder = clip_encoder or AsyncClipEncoderPool()
        self.last_annotated_uri_by_feed: dict[str, str] = {}

    def run_video_analysis(
        self,
        run_id: str,
        site: SiteConfig,
        feed: FeedConfig,
        sampled_frames: list[SampledFrame],
        ring_buffer: ClipRingBuffer | None = None,
        progress_cb: Callable[[int, str], None] | None = None,
        domain_override: dict[str, str] | None = None,
        existing_classifier_output: dict[str, Any] | None = None,
        vlm_enabled: bool = True,
        vlm_url: str = "http://127.0.0.1:8081",
        vlm_entity_cap: int = 12,
        vlm_keyframe_cap: int = 8,
        vlm_time_budget_s: float = 180.0,
    ) -> dict[str, Any]:
        """Analysis-only default pipeline: detector -> ByteKalmanTracker -> domain classifier & agents -> graph."""
        if not sampled_frames:
            return {
                "run_id": run_id,
                "nodes": [],
                "edges": [],
                "tracks": [],
                "timeline_items": [],
                "summary_text": "No video frames decoded.",
                "annotated_clip_uri": "",
                "raw_clip_uri": "",
                "is_grayscale_ir": False,
                "per_frame_detections": [],
                "detector_model": self.detector.active_model_id,
                "duration_sec": 0.0,
                "fps": float(feed.target_fps),
                "domain_id": "general",
                "domain_name": "General (Fallback)",
                "sub_type": "general_scene",
                "sub_type_name": "general scene",
                "domain_confidence": 0.0,
                "domain_classification": {},
                "domain_override": domain_override,
                "agent_report": {"ran": [], "skipped": [], "not_applicable": [], "ran_count": 0, "skipped_count": 0, "not_applicable_count": 0},
                "vlm_report": {
                    "enabled": vlm_enabled,
                    "status": "off" if not vlm_enabled else "skipped",
                    "status_label": "VLM: off" if not vlm_enabled else f"VLM: ready ({DEFAULT_VLM_MODEL_LABEL})",
                    "model_name": DEFAULT_VLM_MODEL_LABEL,
                    "keyframes": [],
                    "entities": {},
                    "total_latency_ms": 0.0,
                },
            }

        self.byte_tracker.reset_feed(feed.feed_id)
        clip_id = f"clip-{run_id}"
        base_clip_uri = ""
        det_model_id = self.detector.active_model_id
        t0_ts = sampled_frames[0].timestamp
        fps_src = max(float(sampled_frames[0].fps), 1.0)
        total_duration_sec = max(
            0.1, (sampled_frames[-1].frame_index - sampled_frames[0].frame_index) / fps_src
        )
        grayscale_flag = is_ir_grayscale(sampled_frames[0].image_bgr)
        per_frame_detections: list[dict[str, Any]] = []

        total_frames = len(sampled_frames)
        for frame_pos, sf in enumerate(sampled_frames, start=1):
            t_start = time.perf_counter()
            t_sec = max(0.0, (sf.frame_index - sampled_frames[0].frame_index) / fps_src)
            FRAMES_PROCESSED.labels(feed_id=feed.feed_id, tier="1").inc()
            raw_dets = self.detector.detect(sf.image_bgr, ir_hint=grayscale_flag)
            self.byte_tracker.update(
                feed.feed_id,
                raw_dets,
                frame_index=sf.frame_index,
                t_sec=t_sec,
                image_bgr=sf.image_bgr,
            )
            INFERENCE_LATENCY.labels(model_id=det_model_id).observe(time.perf_counter() - t_start)
            per_frame_detections.append(
                {
                    "frame_index": sf.frame_index,
                    "t_sec": round(t_sec, 2),
                    "detections": [
                        {"label": d.label, "confidence": d.confidence, "bbox_norm": d.bbox_norm}
                        for d in raw_dets
                    ],
                }
            )
            if progress_cb is not None and (frame_pos == total_frames or frame_pos % 4 == 0):
                pct = 35 + int(42 * frame_pos / max(total_frames, 1))
                progress_cb(pct, f"Detecting & tracking ({frame_pos}/{total_frames} frames)...")

        tracks = self.byte_tracker.finalize_and_merge_tracks(feed.feed_id)
        rec_by_id = {
            getattr(rec, "_assigned_id", ""): rec
            for rec in self.byte_tracker.get_finalized_records(feed.feed_id)
        }
        models_dir = getattr(getattr(self.detector, "onnx_yolox", None), "model_path", None)
        models_cache = Path(models_dir).parent if models_dir else (Path(__file__).resolve().parents[3] / "models_cache")
        frames_bgr = [sf.image_bgr for sf in sampled_frames]
        raw_cls_counts: dict[str, int] = {}
        for pfd in per_frame_detections:
            for d in pfd.get("detections", []):
                lbl = str(d.get("label", ""))
                if lbl:
                    raw_cls_counts[lbl] = raw_cls_counts.get(lbl, 0) + 1

        if progress_cb is not None:
            progress_cb(79, "Verifying ambiguous crops & classifying domain via SigLIP INT8...")
        crop_embs: dict[str, Any] = {}
        scene_emb_box: list[Any] = []
        with SiglipVisionSession(models_cache) as siglip_sess:
            rec_by_id, relabel_report = relabel_entity_tracks(
                tracks,
                rec_by_id,
                detector_model=det_model_id,
                models_cache_dir=models_cache,
                vision_session=siglip_sess,
                out_crop_embeddings=crop_embs,
            )
            if existing_classifier_output and existing_classifier_output.get("domain_id"):
                classifier_dict = dict(existing_classifier_output)
            else:
                clf_res = classify_clip_domain(
                    frames_bgr=frames_bgr,
                    tracks=tracks,
                    raw_class_counts=raw_cls_counts,
                    is_ir_hint=grayscale_flag,
                    models_cache_dir=models_cache,
                    siglip_vision_session=siglip_sess,
                    out_scene_embedding=scene_emb_box,
                )
                classifier_dict = clf_res.to_dict()

            # Reuse already-open SigLIP session cleanly for non-relabeled tracks (e.g. person/car) + rerun scene emb
            if siglip_sess.session is not None:
                person_boxes = [t.best_bbox_norm for t in tracks if t.label == "person" and t.best_bbox_norm]
                rem_tids: list[str] = []
                rem_crops: list[Any] = []
                for trk in tracks:
                    if trk.track_id in crop_embs:
                        continue
                    rec = rec_by_id.get(trk.track_id)
                    if rec is not None and rec.best_image_bgr is not None and trk.best_bbox_norm:
                        crop = _blur_faces_in_crop(rec.best_image_bgr, trk.best_bbox_norm, person_boxes)
                        if crop is not None:
                            rem_tids.append(trk.track_id)
                            rem_crops.append(crop)
                if rem_crops:
                    rem_vis = siglip_sess.encode_bgr_images(rem_crops)
                    for idx_r, tid in enumerate(rem_tids):
                        if idx_r < rem_vis.shape[0]:
                            crop_embs[tid] = rem_vis[idx_r]
                if not scene_emb_box and frames_bgr:
                    vis_s = siglip_sess.encode_bgr_images(sample_evenly_spaced(frames_bgr, max_items=4))
                    if vis_s.shape[0] > 0:
                        scene_emb_box.append(vis_s.mean(axis=0))

        for trk in tracks:
            rec = rec_by_id.get(trk.track_id)
            if rec is not None and rec.best_image_bgr is not None and rec.best_bbox_norm:
                trk.thumbnail_uri = save_privacy_crop(
                    rec.best_image_bgr,
                    rec.best_bbox_norm,
                    label=trk.label,
                    track_id=trk.track_id,
                    run_id=run_id,
                    object_store=self.object_store,
                )

        annotated_key = f"clips/{site.site_id}/{feed.feed_id}/{clip_id}_annotated.mp4"
        annotated_clip_uri = self.object_store.build_uri(annotated_key)
        self.last_annotated_uri_by_feed[feed.feed_id] = annotated_clip_uri

        graph_data = build_entity_relationship_graph(
            run_id=run_id,
            feed_id=feed.feed_id,
            site_id=site.site_id,
            video_start_ts=t0_ts,
            video_duration_sec=total_duration_sec,
            tracks=tracks,
            clip_uri=annotated_clip_uri,
            detector_model=det_model_id,
            zones=feed.zones,
        )

        # Apply Level 1 & Level 2 domain selection (preserve prior classifier output on override audit)
        if progress_cb is not None:
            progress_cb(88, "Running specialist domain agents...")

        domains_by_id = {str(d["id"]): d for d in load_domain_registry()}
        if domain_override and domain_override.get("domain_id") in domains_by_id:
            active_dom_id = str(domain_override["domain_id"])
            dom_entry = domains_by_id[active_dom_id]
            active_dom_name = str(dom_entry["name"])
            sub_req = str(domain_override.get("sub_type") or "")
            sub_match = next((s for s in dom_entry.get("sub_types", []) if s["id"] == sub_req), dom_entry["sub_types"][0])
            active_sub_id = str(sub_match["id"])
            active_sub_name = str(sub_match["name"])
            active_conf = 1.0
        else:
            active_dom_id = str(classifier_dict.get("domain_id", "general"))
            active_dom_name = str(classifier_dict.get("domain_name", "General (Fallback)"))
            active_sub_id = str(classifier_dict.get("sub_type", "general_scene"))
            active_sub_name = str(classifier_dict.get("sub_type_name", "general scene"))
            active_conf = float(classifier_dict.get("confidence", 0.0))

        # Level 3: Run domain-matched + general agents whose capabilities are met
        node_id_by_track = {
            n.track_id: n.node_id
            for n in graph_data["nodes"]
            if n.node_kind == "Entity" and n.track_id
        }
        agent_bundle = select_and_run_domain_agents(
            run_id=run_id,
            domain_id=active_dom_id,
            sub_type=active_sub_id,
            tracks=tracks,
            node_id_by_track=node_id_by_track,
            nodes=graph_data["nodes"],
            frames_bgr=frames_bgr,
            scene_cues=dict(classifier_dict.get("scene_cues", {})),
            clip_uri=annotated_clip_uri,
            video_start_ts=t0_ts,
            track_records_by_id=rec_by_id,
            models_cache_dir=models_cache,
        )
        # Hybrid semantic VLM step (on by default when reachable; failure/unreachable never fails analysis run)
        try:
            vlm_report = run_constrained_vlm_stage(
                vlm_enabled=vlm_enabled,
                vlm_url=vlm_url,
                sampled_frames=sampled_frames,
                tracks=tracks,
                rec_by_id=rec_by_id,
                nodes=graph_data["nodes"],
                fps_src=fps_src,
                max_keyframes=vlm_keyframe_cap,
                max_crops=vlm_entity_cap,
                time_budget_s=vlm_time_budget_s,
                run_id=run_id,
                feed_id=feed.feed_id,
                site_id=site.site_id,
                clip_uri=annotated_clip_uri,
                video_start_ts=t0_ts,
                progress_cb=progress_cb if vlm_enabled else None,
            )
        except (LocalVlmError, OSError, ValueError, RuntimeError) as exc:
            vlm_report = {
                "enabled": vlm_enabled,
                "status": "failed",
                "status_label": "VLM unreachable, semantic layer skipped",
                "model_name": DEFAULT_VLM_MODEL_LABEL,
                "error": f"VLM failed for this run: {exc}",
                "keyframes": [],
                "entities": {},
                "proposed_relations": [],
                "rejected_relations": [],
                "proposed_edges": [],
                "budget_exhausted": False,
                "time_budget_s": vlm_time_budget_s,
                "total_latency_ms": 0.0,
            }
        proposed_vlm_edges = list(vlm_report.pop("proposed_edges", []) or [])

        all_edges = aggregate_pair_edges(
            list(graph_data["edges"]) + list(agent_bundle.edges) + proposed_vlm_edges
        )
        all_timeline = list(graph_data["timeline_items"]) + list(agent_bundle.timeline_items)
        all_timeline.sort(key=lambda item: (float(item.get("t_start_sec", 0.0)), str(item.get("rel_type", ""))))

        classifier_with_dom = dict(classifier_dict)
        classifier_with_dom["domain_id"] = active_dom_id
        classifier_with_dom["domain_name"] = active_dom_name
        classifier_with_dom["sub_type"] = active_sub_id
        classifier_with_dom["sub_type_name"] = active_sub_name
        run_fp, ent_fps = build_run_and_entity_fingerprints(
            run_id=run_id,
            feed_id=feed.feed_id,
            source_name=feed.name,
            duration_sec=total_duration_sec,
            is_grayscale_ir=grayscale_flag,
            tracks=tracks,
            nodes=graph_data["nodes"],
            edges=all_edges,
            rec_by_id=rec_by_id,
            classifier_dict=classifier_with_dom,
            frames_bgr=frames_bgr,
            siglip_vision_session=None,
            crop_embeddings=crop_embs,
            scene_embedding=scene_emb_box[0] if scene_emb_box else None,
            models_cache_dir=models_cache,
            vlm_entities=dict(vlm_report.get("entities", {}) or {}),
        )

        # Release retained per-track full-frame image references now that crops, fingerprints and pose checks finished
        frames_bgr.clear()
        for rec in rec_by_id.values():
            rec.best_image_bgr = None

        # Render annotations in-place over sampled frames after crops/agents complete to avoid extra 500MB copy
        boxes_by_frame: dict[int, list[dict[str, Any]]] = {}
        for trk in tracks:
            for pt in trk.trajectory:
                boxes_by_frame.setdefault(int(pt["frame_index"]), []).append(
                    {
                        "label": trk.label,
                        "track_id": trk.track_id,
                        "bbox_norm": pt["bbox_norm"],
                        "confidence": pt["confidence"],
                    }
                )
        zone_polys = [z.polygon_norm for z in feed.zones]
        annotated_frames: list[tuple[int, Any, Any]] = []
        for sf in sampled_frames:
            t_sec = max(0.0, (sf.frame_index - sampled_frames[0].frame_index) / fps_src)
            frame_ents = boxes_by_frame.get(sf.frame_index, [])
            ann_img = draw_frame_annotations(
                sf.image_bgr,
                frame_ents,
                zones=zone_polys,
                caption=f"{feed.name} | {t_sec:.1f}s | {det_model_id}",
                in_place=True,
            )
            annotated_frames.append((sf.frame_index, sf.timestamp, ann_img))
        span_sec = max(0.5, (annotated_frames[-1][1] - annotated_frames[0][1]).total_seconds()) if len(annotated_frames) >= 2 else 1.0
        ann_fps = max(1.0, len(annotated_frames) / span_sec)
        annotated_clip_uri, _ann_fut = self.clip_encoder.submit_frames(
            annotated_frames, ann_fps, self.object_store, annotated_key, f"{clip_id}_annotated", self.tmp_dir, copy_frames=False
        )
        if ring_buffer is not None and len(getattr(ring_buffer, "_frames", ())) > 0:
            base_clip_uri, _kf_uris, _ring_offset_ms, _encode_fut = self.clip_encoder.submit_flush(
                ring_buffer, self.object_store, site.site_id, feed.feed_id, clip_id, self.tmp_dir
            )

        return {
            "run_id": run_id,
            "nodes": graph_data["nodes"],
            "edges": all_edges,
            "tracks": tracks,
            "timeline_items": all_timeline,
            "summary_text": graph_data["summary_text"],
            "annotated_clip_uri": annotated_clip_uri,
            "raw_clip_uri": base_clip_uri,
            "is_grayscale_ir": grayscale_flag,
            "per_frame_detections": per_frame_detections,
            "detector_model": det_model_id,
            "duration_sec": round(total_duration_sec, 2),
            "fps": round(len(sampled_frames) / max(0.1, total_duration_sec), 2),
            "domain_id": active_dom_id,
            "domain_name": active_dom_name,
            "sub_type": active_sub_id,
            "sub_type_name": active_sub_name,
            "domain_confidence": active_conf,
            "domain_classification": classifier_dict,
            "domain_override": domain_override,
            "relabel_report": relabel_report,
            "agent_report": agent_bundle.to_agent_report(),
            "vlm_report": vlm_report,
            "run_fingerprint": run_fp,
            "entity_fingerprints": ent_fps,
        }
