"""Generate HTML visual inspection sheet with face-blurred crop thumbnails and relabel provenance across all clips.

NOT an accuracy measure — counts of relabels are indicative only for human eyeballing.
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
for rel in ("", "platform/libs", "platform"):
    p = str(REPO_ROOT / rel) if rel else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

from services.inference_worker.crop_relabeler import _blur_faces_in_crop, relabel_entity_tracks
from services.inference_worker.detectors import HybridCpuDetector
from services.inference_worker.domain_classifier import SiglipVisionSession
from services.inference_worker.tracker import ByteKalmanTracker

from scripts.eval_pipeline_sanity import _sample_clip_budgeted, load_clip_splits


def _crop_data_uri(image_bgr: Any, bbox_norm: list[float], person_boxes: list[list[float]]) -> str:
    crop = _blur_faces_in_crop(image_bgr, bbox_norm, person_boxes)
    if crop is None:
        return ""
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def main() -> int:
    entries = load_clip_splits()
    models_cache = REPO_ROOT / "models_cache"
    detector = HybridCpuDetector(models_cache_dir=models_cache, allow_heuristic_fallback=False)

    all_rows: list[dict[str, Any]] = []
    clip_summaries: list[dict[str, Any]] = []

    with SiglipVisionSession(models_cache) as siglip_sess:
        for item in entries:
            clip_path: Path = item["path"]
            split: str = item["split"]
            native_fps, _, _, sampled = _sample_clip_budgeted(clip_path, target_fps=10.0, feed_id=clip_path.name)
            fps_src = max(sampled[0].fps, 1.0) if sampled else max(native_fps, 1.0)
            tracker = ByteKalmanTracker()
            for sf in sampled:
                t_sec = max(0.0, (sf.frame_index - sampled[0].frame_index) / fps_src)
                dets = detector.detect(sf.image_bgr)
                tracker.update(clip_path.name, dets, frame_index=sf.frame_index, t_sec=t_sec, image_bgr=sf.image_bgr)

            raw_tracks = tracker.raw_tracks_created(clip_path.name)
            tracks = tracker.finalize_and_merge_tracks(clip_path.name)
            rec_by_id = {getattr(r, "_assigned_id", ""): r for r in tracker.get_finalized_records(clip_path.name)}
            rec_by_id, rel_rep = relabel_entity_tracks(
                tracks,
                rec_by_id,
                detector_model=detector.active_model_id,
                models_cache_dir=models_cache,
                vision_session=siglip_sess,
            )

            person_boxes = [t.best_bbox_norm for t in tracks if t.label == "person" and t.best_bbox_norm]
            final_n = len(tracks)
            frag = round(raw_tracks / final_n, 2) if final_n else 0.0
            clip_summaries.append(
                {
                    "clip": clip_path.name,
                    "split": split,
                    "tracks_created": raw_tracks,
                    "final_entities": final_n,
                    "fragmentation_ratio": frag,
                    "evaluated": rel_rep.get("evaluated", 0),
                    "relabeled": rel_rep.get("relabeled", 0),
                    "unidentified": rel_rep.get("unidentified", 0),
                }
            )
            for trk in tracks:
                rec = rec_by_id.get(trk.track_id)
                thumb = ""
                if rec is not None and rec.best_image_bgr is not None and trk.best_bbox_norm:
                    thumb = _crop_data_uri(rec.best_image_bgr, trk.best_bbox_norm, person_boxes)
                all_rows.append(
                    {
                        "clip": clip_path.name,
                        "split": split,
                        "track_id": trk.track_id,
                        "detector_class": trk.detector_class or trk.label,
                        "det_conf": trk.max_confidence,
                        "refined_label": trk.label,
                        "relabel_score": trk.relabel_score,
                        "provenance": trk.label_provenance,
                        "thumb": thumb,
                    }
                )

    total_rel = sum(c["relabeled"] for c in clip_summaries)
    total_unid = sum(c["unidentified"] for c in clip_summaries)

    sum_html = "".join(
        f"<tr><td>{html.escape(c['clip'])}</td><td>{c['split']}</td><td>{c['tracks_created']}</td>"
        f"<td>{c['final_entities']}</td><td>{c['fragmentation_ratio']}</td><td>{c['evaluated']}</td>"
        f"<td>{c['relabeled']}</td><td>{c['unidentified']}</td></tr>"
        for c in clip_summaries
    )
    row_parts: list[str] = []
    for r in all_rows:
        score_str = "-" if r["relabel_score"] is None else f"{r['relabel_score']:.3f}"
        img_tag = f"<img src='{r['thumb']}' width='88' />" if r["thumb"] else "-"
        row_parts.append(
            "<tr>"
            f"<td>{html.escape(r['clip'])}<br><small>{r['split']}</small></td>"
            f"<td>{img_tag}</td>"
            f"<td><strong>{html.escape(r['track_id'])}</strong></td>"
            f"<td>{html.escape(r['detector_class'])} ({r['det_conf']:.2f})</td>"
            f"<td><strong>{html.escape(r['refined_label'])}</strong></td>"
            f"<td>{score_str}</td>"
            f"<td><code>{html.escape(r['provenance'])}</code></td>"
            "</tr>"
        )
    rows_html = "".join(row_parts)
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<title>Argus Crop Relabel Inspection Sheet (Indicative Only)</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0f1115; color: #e8e3d9; margin: 24px; }}
  .warn {{ background: #261d10; border: 1px solid #d4a64a; padding: 12px; border-radius: 8px; margin-bottom: 18px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0 28px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #2c303a; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #181b22; }}
  code {{ color: #d4a64a; font-size: 11.5px; }}
</style></head><body>
<h1>Argus SigLIP Crop Relabel Visual Review Sheet</h1>
<div class="warn"><strong>Disclaimer (Indicative Only):</strong> Across {len(clip_summaries)} clips ({len(all_rows)} tracks),
<code>{total_rel}</code> tracks were relabeled and <code>{total_unid}</code> marked unidentified. This count is for human visual review only and is <strong>NOT an accuracy measure</strong>. All human heads/faces in thumbnails are blurred.</div>
<h2>Per-Clip Fragmentation &amp; Relabel Summary (Post-Merge)</h2>
<table><tr><th>Clip</th><th>Split</th><th>Raw Tracks</th><th>Final Entities</th><th>Frag Ratio</th><th>Crops Scored</th><th>Relabeled</th><th>Unidentified</th></tr>{sum_html}</table>
<h2>Track Crop Provenance</h2>
<table><tr><th>Clip</th><th>Crop (Face Blurred)</th><th>Entity ID</th><th>Detector Class</th><th>Refined Label</th><th>SigLIP Score</th><th>Provenance</th></tr>{rows_html}</table>
</body></html>"""

    out_html = REPO_ROOT / "evals" / "real_clips" / "relabel_review_sheet.html"
    out_json = REPO_ROOT / "evals" / "real_clips" / "relabel_review_summary.json"
    out_html.write_text(doc, encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "note": "INDICATIVE ONLY — count of relabels is NOT an accuracy measure.",
                "total_relabeled": total_rel,
                "total_unidentified": total_unid,
                "clips": clip_summaries,
                "items": [{k: v for k, v in r.items() if k != "thumb"} for r in all_rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"html": str(out_html), "peak_rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1), "total_relabeled": total_rel, "total_unidentified": total_unid, "clips": clip_summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
