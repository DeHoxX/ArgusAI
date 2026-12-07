"""Evaluate Level 1/Level 2 domain classifier across dev & held-out clips cleanly."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import psutil
import yaml

from services.inference_worker.detectors import HybridCpuDetector
from services.inference_worker.domain_classifier import classify_clip_domain
from services.inference_worker.tracker import ByteKalmanTracker

REPO_ROOT = Path(__file__).resolve().parents[1]


def evaluate_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or (REPO_ROOT / "evals" / "domain_eval_manifest.yaml")
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])

    detector = HybridCpuDetector(REPO_ROOT / "models_cache", allow_heuristic_fallback=False)
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    rows: list[dict[str, Any]] = []
    confusion: Counter[tuple[str, str]] = Counter()

    for clip in clips:
        vpath = REPO_ROOT / "evals" / "real_clips" / clip["filename"]
        cap = cv2.VideoCapture(str(vpath))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0) or 15.0
        n_sample = min(16, max(1, total))
        targets = {int(i * (total - 1) / max(1, n_sample - 1)) for i in range(n_sample)}

        frames: list[Any] = []
        tracker = ByteKalmanTracker()
        feed_id = clip["filename"]
        raw_counts: dict[str, int] = {}
        dt_step = max(0.05, (total / src_fps) / max(1, n_sample))
        step_idx = 0
        fidx = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if fidx in targets:
                ok_ret, frame = cap.retrieve()
                if ok_ret and frame is not None:
                    frames.append(frame)
                    dets = detector.detect(frame)
                    for d in dets:
                        raw_counts[d.label] = raw_counts.get(d.label, 0) + 1
                    tracker.update(feed_id, dets, frame_index=step_idx, t_sec=step_idx * dt_step, image_bgr=frame)
                    step_idx += 1
            fidx += 1
            if fidx >= total:
                break
        cap.release()
        tracks = tracker.finalize_and_merge_tracks(feed_id, min_confirmed_frames=2)

        res = classify_clip_domain(
            frames_bgr=frames,
            tracks=tracks,
            raw_class_counts=raw_counts,
        )
        rss_now = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_now)

        pred = res.domain_id
        expected = str(clip["expected_domain"])
        acceptable = list(clip.get("acceptable_domains") or [expected])
        strict_ok = pred == expected
        acceptable_ok = pred in acceptable
        confusion[(expected, pred)] += 1
        print(
            f"[{clip['split']}] {clip['filename']}: pred={pred}>{res.sub_type} "
            f"conf={res.confidence} exp={expected} ok={acceptable_ok}",
            file=sys.stderr,
            flush=True,
        )
        rows.append(
            {
                "filename": clip["filename"],
                "split": clip["split"],
                "expected": expected,
                "expected_sub": clip["expected_sub_type"],
                "acceptable": acceptable,
                "pred_domain": pred,
                "pred_sub": res.sub_type,
                "confidence": res.confidence,
                "fallback_used": res.fallback_used,
                "top2": [(t["domain_id"], t["confidence"]) for t in res.top_domains[:2]],
                "strict_match": strict_ok,
                "acceptable_match": acceptable_ok,
                "reasons": res.reasons,
            }
        )

    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        s_ok = sum(1 for r in subset if r["strict_match"])
        a_ok = sum(1 for r in subset if r["acceptable_match"])
        return {
            "count": n,
            "strict_correct": s_ok,
            "strict_acc": round(s_ok / n, 3) if n else 0.0,
            "acceptable_correct": a_ok,
            "acceptable_acc": round(a_ok / n, 3) if n else 0.0,
        }

    dev_rows = [r for r in rows if r["split"] == "dev"]
    held_rows = [r for r in rows if r["split"] == "held_out"]

    return {
        "note": "Indicative evaluation only due to small sample size (14 clips across 9 domains).",
        "peak_rss_mb": round(peak_rss_mb, 1),
        "dev_summary": _stats(dev_rows),
        "held_out_summary": _stats(held_rows),
        "overall_summary": _stats(rows),
        "confusion_matrix": [
            {"expected": k[0], "predicted": k[1], "count": v}
            for k, v in sorted(confusion.items())
        ],
        "rows": rows,
    }


if __name__ == "__main__":
    out = evaluate_manifest()
    print(json.dumps(out, indent=2))
