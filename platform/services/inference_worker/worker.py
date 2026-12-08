"""Tier 1 & Tier 2 Inference Worker executing scheduled agents and emitting EventV1."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from argus_common.bus import EventBus
from argus_common.observability import FRAMES_PROCESSED, INFERENCE_LATENCY, get_logger
from argus_common.schemas import (
    EntityDetection,
    EventProvenance,
    EventV1,
    EvidenceRef,
    FeedConfig,
    GraphEdge,
    SiteConfig,
    ZonePolygon,
)
from argus_common.storage import ObjectStore

from services.inference_worker.crop_relabeler import relabel_entity_tracks
from services.inference_worker.detectors import (
    HybridCpuDetector,
    IoUTracker,
    TrackedEntity,
    compute_appearance_embedding,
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
)
from services.inference_worker.prompt_builder import render_prompt_template
from services.inference_worker.relationships import build_entity_relationship_graph
from services.inference_worker.tracker import ByteKalmanTracker, save_privacy_crop
from services.inference_worker.vlm_client import VLMProvider, blur_person_heads_jpeg
from services.ingest.pipeline import (
    AsyncClipEncoderPool,
    ClipRingBuffer,
    SampledFrame,
    draw_frame_annotations,
)
from services.orchestrator.scheduler import ScheduledAgentPlan

logger = get_logger("argus.inference_worker")


def _point_in_polygon(px: float, py: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _bbox_center(box: list[float]) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _center_dist(b1: list[float], b2: list[float]) -> float:
    c1x, c1y = _bbox_center(b1)
    c2x, c2y = _bbox_center(b2)
    return math.hypot(c1x - c2x, c1y - c2y)


VEHICLE_LABELS = {"forklift", "vehicle", "car", "truck", "bus", "motorcycle"}


class InferencePipelineWorker:
    """Runs Tier 1 detection+tracking, trigger gate, Tier 2 verification, and EventBus emission."""

    def __init__(
        self,
        bus: EventBus,
        object_store: ObjectStore,
        vlm: VLMProvider,
        prompts_dir: Path,
        tmp_dir: Path,
        models_cache_dir: Path | None = None,
        clip_encoder: AsyncClipEncoderPool | None = None,
        allow_heuristic_fallback: bool = False,
        disable_onnx: bool = False,
        ir_enhance: bool = True,
        tracker_high_conf: float = 0.32,
        tracker_low_conf: float = 0.18,
    ) -> None:
        self.bus = bus
        self.object_store = object_store
        self.vlm = vlm
        self.prompts_dir = prompts_dir
        self.tmp_dir = tmp_dir
        cache_dir = None if disable_onnx else (models_cache_dir or (prompts_dir.parents[1] / "models_cache"))
        self.detector = HybridCpuDetector(
            models_cache_dir=cache_dir,
            allow_heuristic_fallback=allow_heuristic_fallback,
            conf_thresh=tracker_low_conf,
            ir_enhance=ir_enhance,
        )
        self.tracker = IoUTracker()
        self.byte_tracker = ByteKalmanTracker(
            high_thresh=tracker_high_conf,
            low_thresh=tracker_low_conf,
        )
        self.clip_encoder = clip_encoder or AsyncClipEncoderPool()
        self._last_trigger_ts: dict[tuple[str, str], datetime] = {}
        self.last_annotated_uri_by_feed: dict[str, str] = {}

    def run_video_analysis(
        self,
        run_id: str,
        site: SiteConfig,
        feed: FeedConfig,
        sampled_frames: list[SampledFrame],
        ring_buffer: ClipRingBuffer,
        progress_cb: Callable[[int, str], None] | None = None,
        domain_override: dict[str, str] | None = None,
        existing_classifier_output: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Analysis-only default pipeline: detector -> ByteKalmanTracker -> domain classifier & agents -> graph (+ optional VLM)."""
        if not sampled_frames:
            return {
                "run_id": run_id,
                "nodes": [],
                "edges": [],
                "tracks": [],
                "timeline_items": [],
                "scene_captions": [],
                "summary_text": "No video frames decoded.",
                "vlm_summary": "",
                "vlm_model_id": "none",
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
            }

        self.byte_tracker.reset_feed(feed.feed_id)
        clip_id = f"clip-{run_id}"
        base_clip_uri, _kf_uris, _ring_offset_ms, _encode_fut = self.clip_encoder.submit_flush(
            ring_buffer, self.object_store, site.site_id, feed.feed_id, clip_id, self.tmp_dir
        )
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
            raw_dets = self.detector.detect(sf.image_bgr)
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
            if progress_cb is not None and (frame_pos == total_frames or frame_pos % 8 == 0):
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
        with SiglipVisionSession(models_cache) as siglip_sess:
            rec_by_id, relabel_report = relabel_entity_tracks(
                tracks,
                rec_by_id,
                detector_model=det_model_id,
                models_cache_dir=models_cache,
                vision_session=siglip_sess,
            )
            if existing_classifier_output and existing_classifier_output.get("domain_id"):
                classifier_dict = dict(existing_classifier_output)
            else:
                clf_res = classify_clip_domain(
                    frames_bgr=frames_bgr,
                    tracks=tracks,
                    raw_class_counts=raw_cls_counts,
                    is_ir_hint=grayscale_flag,
                    vlm_captions=[],
                    vlm_active=False,
                    models_cache_dir=models_cache,
                    siglip_vision_session=siglip_sess,
                )
                classifier_dict = clf_res.to_dict()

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

        # Build frame -> finalized box map so video overlay matches unified track IDs (Person-1, Car-1)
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

        annotated_key = f"clips/{site.site_id}/{feed.feed_id}/{clip_id}_annotated.mp4"
        annotated_frames: list[tuple[int, datetime, Any]] = []
        zone_polys = [z.polygon_norm for z in feed.zones]
        for sf in sampled_frames:
            t_sec = max(0.0, (sf.frame_index - sampled_frames[0].frame_index) / fps_src)
            frame_ents = boxes_by_frame.get(sf.frame_index, [])
            ann_img = draw_frame_annotations(
                sf.image_bgr,
                frame_ents,
                zones=zone_polys,
                caption=f"{feed.name} | {t_sec:.1f}s | {det_model_id}",
            )
            annotated_frames.append((sf.frame_index, sf.timestamp, ann_img))

        span_sec = max(0.5, (annotated_frames[-1][1] - annotated_frames[0][1]).total_seconds()) if len(annotated_frames) >= 2 else 1.0
        ann_fps = max(1.0, len(annotated_frames) / span_sec)
        annotated_clip_uri, _ann_fut = self.clip_encoder.submit_frames(
            annotated_frames, ann_fps, self.object_store, annotated_key, f"{clip_id}_annotated", self.tmp_dir
        )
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

        # Optional real VLM sequential lazy batching (never mock, never on every frame)
        scene_captions: list[dict[str, Any]] = []
        vlm_summary = ""
        active_vlm_model = "none"
        vlm_st = self.vlm.status() if hasattr(self.vlm, "status") else {"mode": "none"}
        if vlm_st.get("mode") == "real":
            active_vlm_model = str(vlm_st.get("model_id", "vlm"))
            if progress_cb is not None:
                progress_cb(86, f"Running sequential VLM ({active_vlm_model}) on keyframes & entity crops...")
            try:
                # Job 1: Scene captions across <= 3 evenly spaced keyframes (with faces blurred!)
                kf_indices = sorted({0, len(sampled_frames) // 2, max(0, len(sampled_frames) - 1)})
                dets_by_frame = {d["frame_index"]: d["detections"] for d in per_frame_detections}
                for kf_idx in kf_indices[:3]:
                    sf = sampled_frames[kf_idx]
                    t_sec = max(0.0, (sf.frame_index - sampled_frames[0].frame_index) / fps_src)
                    person_bbs = [
                        det["bbox_norm"]
                        for det in dets_by_frame.get(sf.frame_index, [])
                        if det.get("label") == "person"
                    ]
                    kf_jpg = blur_person_heads_jpeg(sf.image_bgr, person_bbs)
                    if kf_jpg:
                        cap = self.vlm.describe_scene_keyframe(kf_jpg, t_sec, feed.name)
                        if cap and cap.get("caption"):
                            scene_captions.append(cap)

                # Job 2 & 3: Entity crop descriptions + action labels + semantic edges
                node_by_track = {n.track_id: n for n in graph_data["nodes"] if n.track_id}
                entity_nodes = [n for n in graph_data["nodes"] if n.node_kind == "Entity"]
                for trk in tracks[:5]:
                    crop_jpg = b""
                    if trk.thumbnail_uri:
                        try:
                            crop_jpg = self.object_store.get_bytes(trk.thumbnail_uri)
                        except FileNotFoundError:
                            crop_jpg = b""
                    if not crop_jpg:
                        rec = rec_by_id.get(trk.track_id)
                        if rec is not None and rec.best_image_bgr is not None:
                            pboxes = [trk.best_bbox_norm] if trk.label == "person" else []
                            crop_jpg = blur_person_heads_jpeg(rec.best_image_bgr, pboxes, max_dim=480)
                    if not crop_jpg:
                        continue
                    v_res = self.vlm.describe_entity_crop(
                        crop_jpg,
                        label=trk.label,
                        track_id=trk.track_id,
                        time_range_sec=f"{trk.first_seen_sec:.1f}s-{trk.last_seen_sec:.1f}s",
                    )
                    if not v_res:
                        continue
                    node = node_by_track.get(trk.track_id)
                    if node is not None:
                        if v_res.get("description"):
                            node.properties["vlm_description"] = (
                                f"VLM-described ({active_vlm_model}): {v_res['description']}"
                            )
                        if v_res.get("action_label"):
                            node.properties["vlm_action"] = str(v_res["action_label"])
                        node.properties["vlm_model"] = active_vlm_model
                        node.properties["vlm_timestamp_sec"] = round(trk.first_seen_sec, 2)
                        for srel in v_res.get("relationships", [])[:2]:
                            hint = str(srel.get("target_hint", "")).lower()
                            rel_t = str(srel.get("rel_type", "")).upper()
                            conf_v = float(srel.get("confidence", 0.65))
                            if not hint or not rel_t:
                                continue
                            dst = next(
                                (
                                    cand
                                    for cand in entity_nodes
                                    if cand.node_id != node.node_id
                                    and (
                                        hint in cand.label.lower()
                                        or hint in str(cand.entity_type or "").lower()
                                    )
                                ),
                                None,
                            )
                            if dst is None:
                                continue
                            edge_id = f"edge:{run_id}:vlm:{node.track_id}:{rel_t}:{dst.track_id}"
                            sem_basis = f"VLM-described ({active_vlm_model}): {node.label} {rel_t.lower().replace('_', ' ')} {dst.label}"
                            t_a = t0_ts + timedelta(seconds=trk.first_seen_sec)
                            t_b = t0_ts + timedelta(seconds=trk.last_seen_sec)
                            graph_data["edges"].append(
                                GraphEdge(
                                    edge_id=edge_id,
                                    run_id=run_id,
                                    src_id=node.node_id,
                                    dst_id=dst.node_id,
                                    rel_type=rel_t,
                                    relation=rel_t,
                                    t_start=t_a,
                                    t_end=t_b,
                                    duration_sec=round(trk.duration_sec, 2),
                                    observation_count=1,
                                    time_ranges=[[round(trk.first_seen_sec, 2), round(trk.last_seen_sec, 2)]],
                                    confidence=round(min(0.95, max(0.3, conf_v)), 3),
                                    observed_or_inferred="inferred",
                                    basis_type="semantic",
                                    basis=sem_basis,
                                    source_system=f"vlm:{active_vlm_model}",
                                    clip_uri=annotated_clip_uri or "s3://argus-evidence/none.mp4",
                                    frame_offset_ms=int(trk.first_seen_sec * 1000),
                                )
                            )
                            graph_data["timeline_items"].append(
                                {
                                    "t_start_sec": round(trk.first_seen_sec, 2),
                                    "t_end_sec": round(trk.last_seen_sec, 2),
                                    "rel_type": rel_t,
                                    "src_label": node.label,
                                    "dst_label": dst.label,
                                    "edge_id": edge_id,
                                    "text": sem_basis,
                                }
                            )
                if scene_captions:
                    vlm_summary = (
                        f"VLM-described ({active_vlm_model}): "
                        + " | ".join(f"[{c['timestamp_sec']:.1f}s] {c['caption']}" for c in scene_captions)
                    )
            finally:
                self.vlm.unload_model()

        # Apply Level 1 & Level 2 domain selection (preserve prior classifier output on override audit)
        if progress_cb is not None:
            progress_cb(88, "Running specialist domain agents...")
        if vlm_st.get("mode") == "real" and scene_captions and not (existing_classifier_output and existing_classifier_output.get("domain_id")):
            vlm_cap_texts = [str(c.get("caption", "")) for c in scene_captions]
            clf_res = classify_clip_domain(
                frames_bgr=frames_bgr,
                tracks=tracks,
                raw_class_counts=raw_cls_counts,
                is_ir_hint=grayscale_flag,
                vlm_captions=vlm_cap_texts,
                vlm_active=(active_vlm_model != "none"),
                models_cache_dir=models_cache,
            )
            classifier_dict = clf_res.to_dict()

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
            vlm_active=(active_vlm_model != "none"),
            vlm_summary=vlm_summary,
            clip_uri=annotated_clip_uri,
            video_start_ts=t0_ts,
            track_records_by_id=rec_by_id,
            models_cache_dir=models_cache,
        )
        all_edges = aggregate_pair_edges(list(graph_data["edges"]) + list(agent_bundle.edges))
        all_timeline = list(graph_data["timeline_items"]) + list(agent_bundle.timeline_items)
        all_timeline.sort(key=lambda item: (float(item.get("t_start_sec", 0.0)), str(item.get("rel_type", ""))))

        return {
            "run_id": run_id,
            "nodes": graph_data["nodes"],
            "edges": all_edges,
            "tracks": tracks,
            "timeline_items": all_timeline,
            "scene_captions": scene_captions,
            "summary_text": graph_data["summary_text"],
            "vlm_summary": vlm_summary,
            "vlm_model_id": active_vlm_model,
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
        }

    def _is_mock_vlm(self) -> bool:
        st = self.vlm.status() if hasattr(self.vlm, "status") else {}
        return st.get("mode", "mock") == "mock" or str(getattr(self.vlm, "model_id", "")).startswith("mock")

    def _cooldown_ready(self, feed_id: str, agent_id: str, now: datetime, cooldown_sec: float) -> bool:
        last = self._last_trigger_ts.get((feed_id, agent_id))
        if last is None or (now - last).total_seconds() >= cooldown_sec:
            self._last_trigger_ts[(feed_id, agent_id)] = now
            return True
        return False

    def process_sampled_frames(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        sampled_frames: list[SampledFrame],
        ring_buffer: ClipRingBuffer,
        plan: list[ScheduledAgentPlan],
    ) -> list[EventV1]:
        """Run scheduled Tier 1 + Tier 2 agents across sampled frames and publish EventV1s."""
        if not sampled_frames:
            return []

        plan_by_id = {p.agent_id: p for p in plan}
        emitted: list[EventV1] = []

        # Enqueue H.264 clip transcode asynchronously so inference & alerting never block on ffmpeg
        clip_id = f"clip-{feed.feed_id}-{sampled_frames[0].frame_index}"
        base_clip_uri, kf_uris, _ring_offset_ms, _encode_fut = self.clip_encoder.submit_flush(
            ring_buffer, self.object_store, site.site_id, feed.feed_id, clip_id, self.tmp_dir
        )
        annotated_key = f"clips/{site.site_id}/{feed.feed_id}/{clip_id}_annotated.mp4"
        annotated_clip_uri = self.object_store.build_uri(annotated_key)
        annotated_frames: list[tuple[int, datetime, Any]] = []
        zone_polys = [z.polygon_norm for z in feed.zones]
        det_model_id = self.detector.active_model_id

        for sf in sampled_frames:
            t0 = time.perf_counter()
            FRAMES_PROCESSED.labels(feed_id=feed.feed_id, tier="1").inc()
            raw_dets = self.detector.detect(sf.image_bgr)
            tracked = self.tracker.update(sf.feed_id, raw_dets)
            INFERENCE_LATENCY.labels(model_id=det_model_id).observe(
                time.perf_counter() - t0
            )

            entities = [
                EntityDetection(
                    entity_key=f"{feed.feed_id}:{e.label}:{e.track_id}",
                    track_id=e.track_id,
                    label=e.label,
                    bbox_norm=e.bbox_norm,
                    confidence=e.confidence,
                    attributes=(
                        {
                            **e.attributes,
                            "reid_embedding": compute_appearance_embedding(sf.image_bgr, e.bbox_norm),
                        }
                        if site.reid_opt_in
                        else e.attributes
                    ),
                )
                for e in tracked
            ]

            offset_ms = max(0, int(sf.frame_index * 1000.0 / max(sf.fps, 1.0)))
            ann_img = draw_frame_annotations(
                sf.image_bgr,
                [e.model_dump() for e in entities],
                zones=zone_polys,
                caption=f"{feed.feed_id} | f={sf.frame_index} | {offset_ms/1000:.1f}s | {det_model_id}",
            )
            annotated_frames.append((sf.frame_index, sf.timestamp, ann_img))

            ev_ref = EvidenceRef(
                clip_id=clip_id,
                clip_uri=base_clip_uri,
                keyframe_uris=kf_uris,
                frame_indices=[sf.frame_index],
                frame_offset_ms=offset_ms,
            )

            # 1. Core tracking events (always stamp actual active_model_id into provenance)
            persons = [e for e in tracked if e.label == "person"]
            vehicles = [e for e in tracked if e.label in VEHICLE_LABELS]
            fires = [e for e in tracked if e.label == "fire"]
            objs = [e for e in tracked if e.label == "object"]

            if persons and "person-tracker-core" in plan_by_id:
                emitted.append(
                    self._emit(
                        site, feed, "person-tracker-core", "person_detected", "info",
                        sf.timestamp, max(p.confidence for p in persons),
                        [e for e in entities if e.label == "person"], [], ev_ref,
                        det_model_id, "tracker.iou",
                        metadata={"annotated_clip_uri": annotated_clip_uri},
                    )
                )

            if vehicles and "vehicle-tracker-core" in plan_by_id:
                emitted.append(
                    self._emit(
                        site, feed, "vehicle-tracker-core", "vehicle_detected", "info",
                        sf.timestamp, max(v.confidence for v in vehicles),
                        [e for e in entities if e.label in VEHICLE_LABELS], [], ev_ref,
                        det_model_id, "tracker.iou",
                        metadata={"annotated_clip_uri": annotated_clip_uri},
                    )
                )

            # 2. Fire & smoke
            if (
                fires
                and "fire-smoke-detector" in plan_by_id
                and self._cooldown_ready(feed.feed_id, "fire-smoke-detector", sf.timestamp, 10)
            ):
                ev = self._emit(
                    site, feed, "fire-smoke-detector", "fire_detected", "critical",
                    sf.timestamp, max(f.confidence for f in fires),
                    [e for e in entities if e.label == "fire"], [], ev_ref,
                    det_model_id, "detector.fire_hsv",
                    metadata={"annotated_clip_uri": annotated_clip_uri},
                )
                emitted.append(ev)
                self._maybe_run_tier2(site, feed, ev, sf, plan_by_id, emitted, ev_ref)

            # 3. Zone intrusion
            if persons and feed.zones and "intrusion-zone-breach" in plan_by_id:
                breached_zones, intruding = self._check_zones(persons, feed.zones)
                if breached_zones and self._cooldown_ready(feed.feed_id, "intrusion-zone-breach", sf.timestamp, 5):
                    intr_entities = [e for e in entities if e.track_id in {p.track_id for p in intruding}]
                    ev = self._emit(
                        site, feed, "intrusion-zone-breach", "zone_intrusion", "high",
                        sf.timestamp, max(p.confidence for p in intruding),
                        intr_entities, breached_zones, ev_ref,
                        "rule-zone-polygon", "spatial.zone_containment",
                        metadata={"annotated_clip_uri": annotated_clip_uri},
                    )
                    emitted.append(ev)
                    self._maybe_run_tier2(site, feed, ev, sf, plan_by_id, emitted, ev_ref)

            # 4. Forklift/Vehicle-person near-miss
            if persons and vehicles and "forklift-person-near-miss" in plan_by_id:
                pair = self._check_near_miss(persons, vehicles)
                if pair is not None and self._cooldown_ready(feed.feed_id, "forklift-person-near-miss", sf.timestamp, 5):
                    p_ent, v_ent, dist = pair
                    pair_entities = [e for e in entities if e.track_id in {p_ent.track_id, v_ent.track_id}]
                    conf = round(min(0.95, max(0.70, 1.0 - dist * 2.0)), 3)
                    ev = self._emit(
                        site, feed, "forklift-person-near-miss", "near_miss", "high",
                        sf.timestamp, conf, pair_entities, [], ev_ref,
                        "rule-ttc-proximity", f"spatial.ttc_proximity(dist={dist:.3f})",
                        metadata={"annotated_clip_uri": annotated_clip_uri},
                    )
                    emitted.append(ev)
                    self._maybe_run_tier2(site, feed, ev, sf, plan_by_id, emitted, ev_ref)

            # 5. PPE helmet/vest check (only when detector explicitly emits ppe_vest attribute)
            if persons and "ppe-helmet-vest-detector" in plan_by_id:
                no_vest = [p for p in persons if "ppe_vest" in p.attributes and not p.attributes["ppe_vest"]]
                if no_vest and self._cooldown_ready(feed.feed_id, "ppe-helmet-vest-detector", sf.timestamp, 10):
                    ev = self._emit(
                        site, feed, "ppe-helmet-vest-detector", "ppe_violation", "medium",
                        sf.timestamp, 0.82,
                        [e for e in entities if e.track_id in {p.track_id for p in no_vest}],
                        [], ev_ref, det_model_id, "detector.ppe_vest",
                        metadata={"annotated_clip_uri": annotated_clip_uri},
                    )
                    emitted.append(ev)

            # 6. Person fall posture
            if persons and "person-fall-posture" in plan_by_id:
                fallen = [p for p in persons if p.attributes.get("posture_prone", False)]
                if fallen and self._cooldown_ready(feed.feed_id, "person-fall-posture", sf.timestamp, 10):
                    ev = self._emit(
                        site, feed, "person-fall-posture", "person_fall", "critical",
                        sf.timestamp, 0.85,
                        [e for e in entities if e.track_id in {p.track_id for p in fallen}],
                        [], ev_ref, det_model_id, "pose.aspect_collapse",
                        metadata={"annotated_clip_uri": annotated_clip_uri},
                    )
                    emitted.append(ev)

            # 7. Abandoned object
            if objs and "abandoned-object-detector" in plan_by_id:
                unattended = [
                    o for o in objs
                    if o.age_frames >= 3 and all(_center_dist(o.bbox_norm, p.bbox_norm) > 0.18 for p in persons)
                ]
                if unattended and self._cooldown_ready(feed.feed_id, "abandoned-object-detector", sf.timestamp, 15):
                    ev = self._emit(
                        site, feed, "abandoned-object-detector", "abandoned_object", "medium",
                        sf.timestamp, 0.78,
                        [e for e in entities if e.track_id in {o.track_id for o in unattended}],
                        [], ev_ref, det_model_id, "temporal.owner_separation",
                        metadata={"annotated_clip_uri": annotated_clip_uri},
                    )
                    emitted.append(ev)

            # 8. Tier 2 OCR stub on vehicles if enabled
            if (
                vehicles
                and "ocr-plate-badge-reader" in plan_by_id
                and self._cooldown_ready(feed.feed_id, "ocr-plate-badge-reader", sf.timestamp, 15)
            ):
                ev = self._emit(
                    site, feed, "ocr-plate-badge-reader", "trailer_id_read", "info",
                    sf.timestamp, 0.84,
                    [e for e in entities if e.label in VEHICLE_LABELS], [], ev_ref,
                    "paddleocr", "ocr.stub_crop_read",
                    topic="argus.events.enriched",
                    metadata={"ocr_text": "FL-07", "annotated_clip_uri": annotated_clip_uri},
                )
                emitted.append(ev)

        # Encode annotated video asynchronously (matching target_fps so playback timing matches offset_ms)
        if annotated_frames:
            if len(annotated_frames) >= 2:
                span_sec = max(0.5, (annotated_frames[-1][1] - annotated_frames[0][1]).total_seconds())
                ann_fps = max(1.0, len(annotated_frames) / span_sec)
            else:
                ann_fps = max(1.0, feed.target_fps)
            ann_uri, _ann_fut = self.clip_encoder.submit_frames(
                annotated_frames, ann_fps, self.object_store, annotated_key, f"{clip_id}_annotated", self.tmp_dir
            )
            self.last_annotated_uri_by_feed[feed.feed_id] = ann_uri

        return emitted

    def _check_zones(
        self, persons: list[TrackedEntity], zones: list[ZonePolygon]
    ) -> tuple[list[str], list[TrackedEntity]]:
        hit_zones: list[str] = []
        hit_persons: list[TrackedEntity] = []
        for z in zones:
            for p in persons:
                cx, cy = _bbox_center(p.bbox_norm)
                if _point_in_polygon(cx, cy, z.polygon_norm):
                    if z.zone_id not in hit_zones:
                        hit_zones.append(z.zone_id)
                    if p not in hit_persons:
                        hit_persons.append(p)
        return hit_zones, hit_persons

    def _check_near_miss(
        self, persons: list[TrackedEntity], vehicles: list[TrackedEntity], max_dist: float = 0.22
    ) -> tuple[TrackedEntity, TrackedEntity, float] | None:
        for p in persons:
            for v in vehicles:
                d = _center_dist(p.bbox_norm, v.bbox_norm)
                if d <= max_dist:
                    return p, v, d
        return None

    def _maybe_run_tier2(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        trigger_ev: EventV1,
        sf: SampledFrame,
        plan_by_id: dict[str, ScheduledAgentPlan],
        emitted: list[EventV1],
        ev_ref: EvidenceRef,
    ) -> None:
        if "vlm-scene-incident-verifier" not in plan_by_id:
            return
        if not self._cooldown_ready(feed.feed_id, "vlm-scene-incident-verifier", sf.timestamp, 15):
            return

        import cv2

        ok, jpg = cv2.imencode(".jpg", sf.image_bgr)
        frames = [jpg.tobytes()] if ok else []
        prompt_path = self.prompts_dir / "incident-verifier-vlm" / "v1.0.0.md"
        prompt_text = render_prompt_template(
            prompt_path,
            {
                "industry_display_name": site.inferred_industry_id,
                "feed_type": feed.feed_type,
                "local_time": sf.timestamp.isoformat(),
                "capability_skill_name": "incident-analysis",
                "trigger_event_summary": f"{trigger_ev.event_type} conf={trigger_ev.confidence}",
            },
        )
        res = self.vlm.verify_incident(prompt_text, frames, trigger_ev.event_type, trigger_ev.confidence)
        is_mock = self._is_mock_vlm()
        confirmed = bool(res.get("confirmed")) and not is_mock
        ev_type = "incident_verified" if confirmed else "incident_unverified"
        if is_mock:
            tier2_sev = "medium" if trigger_ev.severity in {"high", "critical"} else trigger_ev.severity
        else:
            tier2_sev = trigger_ev.severity if confirmed else "info"
        ev = self._emit(
            site,
            feed,
            "vlm-scene-incident-verifier",
            ev_type,
            tier2_sev,
            sf.timestamp,
            float(res.get("confidence", 0.7)),
            trigger_ev.entities,
            trigger_ev.zone_ids,
            ev_ref,
            self.vlm.model_id,
            "vlm.incident_verification",
            prompt_id="incident-verifier-vlm",
            prompt_version="1.0.0",
            topic="argus.events.enriched",
            metadata={
                "observed_summary": res.get("observed_summary", ""),
                "trigger_event_id": trigger_ev.event_id,
                "confirmed": confirmed,
                "verification_status": "unverified (mock VLM)" if is_mock else ("verified" if confirmed else "dismissed"),
                "vlm_mode": "mock" if is_mock else "real",
            },
        )
        emitted.append(ev)

    def _emit(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        agent_id: str,
        event_type: str,
        severity: str,
        ts: datetime,
        confidence: float,
        entities: list[EntityDetection],
        zone_ids: list[str],
        evidence: EvidenceRef,
        model_id: str,
        rule_id: str,
        prompt_id: str = "none",
        prompt_version: str = "0",
        topic: str = "argus.events.raw",
        metadata: dict[str, Any] | None = None,
    ) -> EventV1:
        meta = dict(metadata or {})
        eff_sev = severity
        if self._is_mock_vlm():
            if eff_sev == "critical":
                eff_sev = "high"
            meta.setdefault("verification_status", "unverified (mock VLM)")
            meta["vlm_mode"] = "mock"
        else:
            meta.setdefault("verification_status", "verified")
            meta.setdefault("vlm_mode", "real")

        ev = EventV1(
            site_id=site.site_id,
            feed_id=feed.feed_id,
            agent_id=agent_id,
            capability_skill_id="incident-analysis" if agent_id in {"fire-smoke-detector", "vlm-scene-incident-verifier", "forklift-person-near-miss", "person-fall-posture"} else None,
            event_type=event_type,
            claim_kind="detection",
            severity=eff_sev,  # type: ignore[arg-type]
            timestamp_start=ts,
            timestamp_end=ts,
            confidence=confidence,
            entities=entities,
            zone_ids=zone_ids,
            evidence=evidence,
            provenance=EventProvenance(
                model_id=model_id,
                model_version="1.0.0",
                prompt_id=prompt_id,
                prompt_version=prompt_version,
                rule_id=rule_id,
            ),
            metadata=meta,
        )
        self.bus.publish(topic, feed.feed_id, ev.model_dump(mode="json"))
        return ev
