"""Evaluate full Argus pipeline sanity, track fragmentation, and +/-20% threshold sensitivity across tune and held_out clips.

All reported numbers are INDICATIVE only (small real-clip convenience set, no ground-truth MOT boxes).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for rel in ("platform/libs", "platform"):
    p = str(REPO_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from argus_common.schemas import FeedConfig, SiteConfig
from services.inference_worker.crop_relabeler import relabel_entity_tracks
from services.inference_worker.detectors import (
    COCO_CORE_ACTORS_AND_VEHICLES,
    COCO_SCENE_OBJECTS,
    HybridCpuDetector,
    RawDetection,
)
from services.inference_worker.domain_agents import (
    aggregate_pair_edges,
    select_and_run_domain_agents,
)
from services.inference_worker.domain_classifier import SiglipVisionSession, classify_clip_domain
from services.inference_worker.relationships import build_entity_relationship_graph
from services.inference_worker.tracker import ByteKalmanTracker
from services.ingest.pipeline import read_video_samples

VIDEO_EXTS = {".mp4", ".avi", ".webm", ".mkv", ".mov"}
SPLIT_YAML = REPO_ROOT / "evals" / "real_clips_split.yaml"
REAL_CLIPS_DIR = REPO_ROOT / "evals" / "real_clips"


def load_clip_splits(split_yaml: Path = SPLIT_YAML, clips_dir: Path = REAL_CLIPS_DIR) -> list[dict[str, Any]]:
    """Load tune/held_out clip list; any unlisted video defaults to held_out."""
    doc = yaml.safe_load(split_yaml.read_text(encoding="utf-8")) or {}
    tune_names = set(doc.get("clips", {}).get("tune", []))
    held_names = set(doc.get("clips", {}).get("held_out", []))
    entries: list[dict[str, Any]] = []
    if not clips_dir.exists():
        return entries

    # Deterministic order: tune first (manifest order), then held_out (manifest order), then unlisted alphabetically
    by_name = {p.name: p for p in clips_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS}
    seen: set[str] = set()
    for split_key, names in (("tune", doc.get("clips", {}).get("tune", [])), ("held_out", doc.get("clips", {}).get("held_out", []))):
        for name in names:
            if name in by_name and name not in seen:
                entries.append({"filename": name, "split": split_key, "path": by_name[name]})
                seen.add(name)
    for name in sorted(by_name):
        if name not in seen and name not in tune_names and name not in held_names:
            entries.append({"filename": name, "split": "held_out", "path": by_name[name]})
    return entries


def _probe_video_meta(path: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, 0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return round(fps, 2), frames
    finally:
        cap.release()


def _sample_clip_budgeted(clip_path: Path, target_fps: float = 10.0, feed_id: str = "eval-feed") -> tuple[float, int, float, list[Any]]:
    native_fps, native_frames = _probe_video_meta(clip_path)
    effective_fps = max(float(target_fps), 1.0)
    if native_fps > 0 and native_frames > 0:
        est_dur = native_frames / native_fps
        if est_dur > 0 and (est_dur * effective_fps) > 180:
            effective_fps = max(1.0, round(180.0 / est_dur, 2))
    samples = read_video_samples(
        video_path=clip_path,
        site_id="eval-site",
        feed_id=feed_id,
        target_fps=effective_fps,
        use_motion_gate=False,
    )
    return native_fps, native_frames, effective_fps, samples


def evaluate_clip_sanity(
    clip_path: Path,
    split: str,
    *,
    models_cache_dir: Path,
    target_fps: float = 10.0,
) -> dict[str, Any]:
    """Run full pipeline (sample -> detect -> track -> relationships -> domain -> domain agents) on one clip."""
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory():
        detector = HybridCpuDetector(models_cache_dir=models_cache_dir, allow_heuristic_fallback=False)
        tracker = ByteKalmanTracker()

        feed = FeedConfig(
            feed_id="eval-feed",
            site_id="eval-site",
            name=clip_path.stem,
            source_type="file",
            source_uri=str(clip_path),
            target_fps=target_fps,
        )
        site = SiteConfig(site_id="eval-site", name="Eval")

        native_fps, native_frames, _effective_fps, sampled = _sample_clip_budgeted(clip_path, target_fps=target_fps, feed_id=feed.feed_id)
        fps_src = max(sampled[0].fps, 1.0) if sampled else max(native_fps, 1.0)
        raw_class_counts: Counter[str] = Counter()
        for sf in sampled:
            t_sec = max(0.0, (sf.frame_index - sampled[0].frame_index) / fps_src)
            dets = detector.detect(sf.image_bgr)
            for d in dets:
                raw_class_counts[d.label] += 1
            tracker.update(feed.feed_id, dets, frame_index=sf.frame_index, t_sec=t_sec, image_bgr=sf.image_bgr)

        raw_tracks_created = tracker.raw_tracks_created(feed.feed_id)
        tracks = tracker.finalize_and_merge_tracks(feed.feed_id)
        rec_by_id = {getattr(rec, "_assigned_id", ""): rec for rec in tracker.get_finalized_records(feed.feed_id)}
        total_dur = max((sampled[-1].frame_index - sampled[0].frame_index) / fps_src, 1.0) if len(sampled) >= 2 else 1.0

        frames_bgr = [sf.image_bgr for sf in sampled]
        with SiglipVisionSession(models_cache_dir) as siglip_sess:
            rec_by_id, relabel_report = relabel_entity_tracks(
                tracks,
                rec_by_id,
                detector_model=detector.active_model_id,
                models_cache_dir=models_cache_dir,
                vision_session=siglip_sess,
            )
            dom = classify_clip_domain(
                frames_bgr=frames_bgr,
                tracks=tracks,
                raw_class_counts=dict(raw_class_counts),
                is_ir_hint=any(t.last_attributes.get("ir_grayscale") for t in tracks) if tracks else None,
                models_cache_dir=models_cache_dir,
                siglip_vision_session=siglip_sess,
            )

        graph_data = build_entity_relationship_graph(
            run_id="run-eval",
            feed_id=feed.feed_id,
            site_id=site.site_id,
            video_start_ts=datetime.now(),
            video_duration_sec=total_dur,
            tracks=tracks,
            clip_uri="memory://eval.mp4",
            detector_model=detector.active_model_id,
            zones=[],
        )
        node_id_by_track = {n.track_id: n.node_id for n in graph_data["nodes"] if n.track_id}
        bundle = select_and_run_domain_agents(
            run_id="run-eval",
            domain_id=dom.domain_id,
            sub_type=dom.sub_type,
            tracks=tracks,
            node_id_by_track=node_id_by_track,
            nodes=graph_data["nodes"],
            frames_bgr=[sf.image_bgr for sf in sampled],
            scene_cues=dom.scene_cues,
            vlm_active=False,
            clip_uri="memory://eval.mp4",
            video_start_ts=datetime.now(),
            track_records_by_id=rec_by_id,
            models_cache_dir=models_cache_dir,
        )
        all_edges = aggregate_pair_edges(graph_data["edges"] + bundle.edges)

        nodes_by_class: dict[str, int] = dict(sorted(Counter(t.label for t in tracks).items()))
        final_entities = len(tracks)
        frag_ratio = round(raw_tracks_created / final_entities, 2) if final_entities > 0 else 0.0
        elapsed = round(time.perf_counter() - t0, 2)

        return {
            "clip": clip_path.name,
            "split": split,
            "native_fps": native_fps,
            "native_frames": native_frames,
            "sampled_frames": len(sampled),
            "nodes_by_class": nodes_by_class,
            "edges": len(all_edges),
            "tracks_created": raw_tracks_created,
            "final_entities": final_entities,
            "fragmentation_ratio": frag_ratio,
            "domain_id": dom.domain_id,
            "sub_type": dom.sub_type,
            "relabels": relabel_report.get("relabeled", 0),
            "unidentified": relabel_report.get("unidentified", 0),
            "runtime_sec": elapsed,
            "indicative": True,
        }


def _replay_threshold_config(
    raw_frames: list[tuple[int, float, Any, list[RawDetection]]],
    *,
    base_conf: float = 0.18,
    scene_floor: float = 0.35,
    foliage_floor: float = 0.78,
    high_thresh: float = 0.32,
    low_thresh: float = 0.18,
    person_glare_floor: float = 0.55,
) -> tuple[int, int]:
    """Filter cached low-threshold YOLOX detections and run ByteKalmanTracker."""
    tracker = ByteKalmanTracker(
        high_thresh=high_thresh,
        low_thresh=low_thresh,
        person_glare_conf_floor=person_glare_floor,
    )
    for fidx, t_sec, img, dets in raw_frames:
        kept: list[RawDetection] = []
        for d in dets:
            if d.label in COCO_CORE_ACTORS_AND_VEHICLES:
                thr = base_conf
            elif d.label in COCO_SCENE_OBJECTS:
                thr = max(base_conf, scene_floor)
            else:
                thr = max(base_conf, foliage_floor)
            if d.confidence >= thr:
                kept.append(d)
        tracker.update("sens", kept, frame_index=fidx, t_sec=t_sec, image_bgr=img)
    raw_cnt = tracker.raw_tracks_created("sens")
    fin = tracker.finalize_and_merge_tracks("sens")
    return raw_cnt, len(fin)


def run_sensitivity_sweep(
    entries: list[dict[str, Any]],
    *,
    models_cache_dir: Path,
    target_fps: float = 10.0,
) -> dict[str, Any]:
    """Sweep main detector and tracker thresholds +/-20% across tune & held_out without tuning on held_out."""
    sweeps = [
        ("detector_base_conf", 0.18, "base_conf"),
        ("scene_object_floor", 0.35, "scene_floor"),
        ("foliage_longtail_floor", 0.78, "foliage_floor"),
        ("tracker_high_thresh", 0.32, "high_thresh"),
        ("tracker_low_thresh", 0.18, "low_thresh"),
        ("person_glare_conf_floor", 0.55, "person_glare_floor"),
    ]
    # Run YOLOX once at 0.144 (0.8 * 0.18) with scene/foliage floors lowered to 0.144 so any >= threshold replays cleanly
    det_low = HybridCpuDetector(
        models_cache_dir=models_cache_dir,
        allow_heuristic_fallback=False,
        conf_thresh=0.144,
        scene_object_floor=0.144,
        foliage_floor=0.144,
    )

    clip_caches: list[tuple[str, str, list[tuple[int, float, Any, list[RawDetection]]]]] = []
    for item in entries:
        native_fps, _, _, sampled = _sample_clip_budgeted(item["path"], target_fps=target_fps, feed_id=item["filename"])
        fps_src = max(sampled[0].fps, 1.0) if sampled else max(native_fps, 1.0)
        frames_dets: list[tuple[int, float, Any, list[RawDetection]]] = []
        for sf in sampled:
            t_sec = max(0.0, (sf.frame_index - sampled[0].frame_index) / fps_src)
            dets = det_low.detect(sf.image_bgr)
            frames_dets.append((sf.frame_index, t_sec, sf.image_bgr, dets))
        clip_caches.append((item["filename"], item["split"], frames_dets))

    baselines: dict[str, tuple[int, int]] = {}
    for fname, _split, cache in clip_caches:
        baselines[fname] = _replay_threshold_config(cache)

    report_rows: list[dict[str, Any]] = []
    for label_name, default_val, kwarg in sweeps:
        for mult_tag, factor in (("-20%", 0.8), ("+20%", 1.2)):
            test_val = round(min(0.98, default_val * factor), 4)
            split_deltas: dict[str, list[float]] = {"tune": [], "held_out": []}
            track_deltas: dict[str, list[float]] = {"tune": [], "held_out": []}
            max_ent_shift = 0.0
            max_shift_clip = ""
            for fname, split, cache in clip_caches:
                b_raw, b_fin = baselines[fname]
                raw_c, fin_c = _replay_threshold_config(cache, **{kwarg: test_val})
                e_pct = abs(fin_c - b_fin) / max(1, b_fin) * 100.0
                t_pct = abs(raw_c - b_raw) / max(1, b_raw) * 100.0
                split_deltas[split].append(e_pct)
                track_deltas[split].append(t_pct)
                if e_pct > max_ent_shift:
                    max_ent_shift = e_pct
                    max_shift_clip = fname
            tune_mean = round(sum(split_deltas["tune"]) / max(1, len(split_deltas["tune"])), 1)
            held_mean = round(sum(split_deltas["held_out"]) / max(1, len(split_deltas["held_out"])), 1)
            overall_mean = round((tune_mean + held_mean) / 2.0, 1)
            unstable = max_ent_shift >= 35.0 or overall_mean >= 15.0
            report_rows.append(
                {
                    "threshold": label_name,
                    "default": default_val,
                    "perturbation": mult_tag,
                    "tested_value": test_val,
                    "tune_mean_entity_delta_pct": tune_mean,
                    "held_out_mean_entity_delta_pct": held_mean,
                    "max_entity_delta_pct": round(max_ent_shift, 1),
                    "max_shift_clip": max_shift_clip,
                    "unstable": unstable,
                    "indicative": True,
                }
            )
    return {"baselines": {k: {"raw_tracks": v[0], "final_entities": v[1]} for k, v in baselines.items()}, "rows": report_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full pipeline sanity & threshold sensitivity on tune/held_out clips.")
    parser.add_argument("--sensitivity", action="store_true", help="Run +/-20% threshold sensitivity sweep")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "evals" / "pipeline_sanity_report.json")
    args = parser.parse_args()

    entries = load_clip_splits()
    models_cache = REPO_ROOT / "models_cache"
    rows = [evaluate_clip_sanity(item["path"], item["split"], models_cache_dir=models_cache) for item in entries]

    payload: dict[str, Any] = {
        "note": "INDICATIVE ONLY — convenience sample of 14 clips (7 tune / 7 held_out); no ground-truth accuracy claim.",
        "clips": rows,
    }
    if args.sensitivity:
        payload["sensitivity"] = run_sensitivity_sweep(entries, models_cache_dir=models_cache)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Pretty console table
    print("INDICATIVE PIPELINE SANITY TABLE (not ground-truth accuracy):")
    print(f"{'Clip':<42} | {'Split':<8} | {'FPS':>5} | {'Frames':>6} | {'Tracks':>6} | {'Ent':>4} | {'Frag':>5} | {'Edges':>5} | {'Domain':<22} | {'Sec':>5}")
    print("-" * 130)
    for r in rows:
        name = (r["clip"][:39] + "...") if len(r["clip"]) > 42 else r["clip"]
        print(
            f"{name:<42} | {r['split']:<8} | {r['native_fps']:>5.1f} | {r['sampled_frames']:>6} | "
            f"{r['tracks_created']:>6} | {r['final_entities']:>4} | {r['fragmentation_ratio']:>5.2f} | "
            f"{r['edges']:>5} | {r['domain_id']:<22} | {r['runtime_sec']:>5.1f}"
        )
    if args.sensitivity:
        print("\nTHRESHOLD SENSITIVITY (+/-20%, INDICATIVE):")
        for s in payload["sensitivity"]["rows"]:
            flag = "UNSTABLE" if s["unstable"] else "stable"
            print(
                f"{s['threshold']:<25} {s['perturbation']:>4} ({s['tested_value']:<6}) | "
                f"tune={s['tune_mean_entity_delta_pct']:>5.1f}% | held_out={s['held_out_mean_entity_delta_pct']:>5.1f}% | "
                f"max={s['max_entity_delta_pct']:>5.1f}% ({s['max_shift_clip']}) -> {flag}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
