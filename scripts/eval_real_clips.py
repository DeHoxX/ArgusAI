"""Real-clip intake, interactive CSV+HTML review sheet generator, and user-marked scorecard updater."""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig
from services.gateway.app import build_runtime, run_feed_pipeline

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
CSV_FIELDS = [
    "clip_file",
    "feed_id",
    "event_id",
    "agent_id",
    "event_type",
    "severity",
    "confidence",
    "timestamp",
    "verdict",
    "missed_events",
    "notes",
]


def _render_review_html(rows: list[dict[str, Any]], clips: list[Path]) -> str:
    row_html = []
    for idx, r in enumerate(rows):
        row_html.append(
            f"<tr data-idx='{idx}'>"
            f"<td>{html.escape(str(r['clip_file']))}</td>"
            f"<td><code>{html.escape(str(r['agent_id']))}</code></td>"
            f"<td>{html.escape(str(r['event_type']))}</td>"
            f"<td>{html.escape(str(r['severity']))}</td>"
            f"<td>{r['confidence']}</td>"
            f"<td>{html.escape(str(r['timestamp']))}</td>"
            "<td><select class='verdict'>"
            "<option value=''>-- mark --</option>"
            "<option value='correct'>correct</option>"
            "<option value='false_alarm'>false_alarm</option>"
            "</select></td>"
            "<td><input class='missed' placeholder='e.g. fire_detected' /></td>"
            "<td><input class='notes' placeholder='optional notes' /></td>"
            "</tr>"
        )
    rows_json = json.dumps(rows)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Argus Real-Clip Alert Review Sheet</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #334155; padding: 8px; text-align: left; font-size: 13px; }}
    th {{ background: #1e293b; }}
    button {{ background: #0284c7; color: white; border: 0; padding: 8px 14px; border-radius: 6px; cursor: pointer; }}
    input, select {{ background: #1e293b; color: #e2e8f0; border: 1px solid #475569; padding: 4px; }}
  </style>
</head>
<body>
  <h1>Argus Real-Clip Review Sheet ({len(clips)} clip(s), {len(rows)} event(s))</h1>
  <p>Mark each alert as <code>correct</code> or <code>false_alarm</code>, enter any missed event types, then click
  <strong>Download Marked CSV</strong> and replace <code>evals/real_clips/review_sheet.csv</code> before running
  <code>uv run python scripts/eval_real_clips.py --score</code>.</p>
  <button onclick="exportCsv()">Download Marked CSV</button>
  <table>
    <thead><tr><th>Clip</th><th>Agent</th><th>Event Type</th><th>Severity</th><th>Conf</th><th>Timestamp</th><th>Verdict</th><th>Missed Events</th><th>Notes</th></tr></thead>
    <tbody>{''.join(row_html)}</tbody>
  </table>
  <script>
    const BASE_ROWS = {rows_json};
    function esc(v) {{
      const s = String(v ?? "");
      return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replaceAll('"', '""') + '"' : s;
    }}
    function exportCsv() {{
      const cols = {json.dumps(CSV_FIELDS)};
      const lines = [cols.join(",")];
      document.querySelectorAll("tbody tr").forEach((tr, i) => {{
        const row = {{ ...BASE_ROWS[i] }};
        row.verdict = tr.querySelector(".verdict").value;
        row.missed_events = tr.querySelector(".missed").value;
        row.notes = tr.querySelector(".notes").value;
        lines.push(cols.map((c) => esc(row[c])).join(","));
      }});
      const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "review_sheet.csv";
      a.click();
    }}
  </script>
</body>
</html>"""


def evaluate_real_clips(
    clips_dir: Path | None = None,
    work_dir: Path | None = None,
    settings: ArgusSettings | None = None,
) -> dict[str, Any]:
    """Run pipeline over all videos in evals/real_clips/ and emit CSV + HTML review sheets."""
    target_dir = clips_dir or (REPO_ROOT / "evals" / "real_clips")
    target_dir.mkdir(parents=True, exist_ok=True)
    clips = sorted(
        p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not clips:
        return {
            "status": "empty",
            "clips_dir": str(target_dir),
            "clips_found": 0,
            "message": "No real clips found in evals/real_clips/. Drop .mp4/.avi/.mkv/.mov files there and re-run.",
        }

    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="argus_real_", ignore_cleanup_errors=True)
        runtime_dir = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        runtime_dir = work_dir

    try:
        cfg = settings or ArgusSettings(ARGUS_DEVICE="cpu")
        rt = build_runtime(repo_root=REPO_ROOT, data_dir=runtime_dir / "data", settings=cfg)
        site = SiteConfig(site_id="real-eval-site", name="Real Clips Review Site")
        rt.store.upsert_site(site)

        output_root = target_dir / "output"
        output_root.mkdir(parents=True, exist_ok=True)

        review_rows: list[dict[str, Any]] = []
        per_agent_counts: dict[str, int] = {}
        clip_summaries: list[dict[str, Any]] = []
        for idx, clip_path in enumerate(clips, start=1):
            feed = FeedConfig(
                feed_id=f"real-clip-{idx:03d}",
                site_id=site.site_id,
                name=clip_path.stem.replace("_", " "),
                source_type="file",
                source_uri=str(clip_path.resolve()),
                target_fps=2.0,
            )
            rt.store.upsert_feed(feed)
            pipe_res = run_feed_pipeline(rt, site, feed)
            events = rt.store.list_events(feed_id=feed.feed_id, limit=2000)
            feed_alerts = [
                a.model_dump(mode="json")
                for a in sorted(rt.store.list_alerts(feed_id=feed.feed_id, limit=500), key=lambda x: x.frame_offset_ms)
            ]
            sub = rt.graph_store.query_subgraph(feed_id=feed.feed_id, min_confidence=0.0, limit=500)

            clip_out_dir = output_root / clip_path.stem
            frames_dir = clip_out_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)

            ann_uri = str(pipe_res.get("annotated_clip_uri") or "")
            ann_mp4_path = clip_out_dir / "annotated.mp4"
            saved_keyframes: list[str] = []
            if ann_uri:
                rt.clip_encoder.wait_for_uri(ann_uri, timeout=20.0)
                try:
                    ann_bytes = rt.object_store.get_bytes(ann_uri)
                    ann_mp4_path.write_bytes(ann_bytes)
                    import cv2

                    cap = cv2.VideoCapture(str(ann_mp4_path))
                    total_ann = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    pick_indices = sorted({0, total_ann // 2, max(0, total_ann - 1)}) if total_ann > 0 else []
                    for pos in pick_indices:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                        ok_fr, fr_img = cap.read()
                        if ok_fr:
                            kf_out = frames_dir / f"frame_{pos:03d}.jpg"
                            cv2.imwrite(str(kf_out), fr_img)
                            saved_keyframes.append(str(kf_out))
                    cap.release()
                except FileNotFoundError:
                    pass

            label_counts: dict[str, int] = {}
            tracks_by_label: dict[str, set[str]] = {}
            models_used: set[str] = set()
            for ev in events:
                per_agent_counts[ev.agent_id] = per_agent_counts.get(ev.agent_id, 0) + 1
                models_used.add(ev.provenance.model_id)
                for ent in ev.entities:
                    label_counts[ent.label] = label_counts.get(ent.label, 0) + 1
                    tracks_by_label.setdefault(ent.label, set()).add(ent.track_id)
                review_rows.append(
                    {
                        "clip_file": clip_path.name,
                        "feed_id": feed.feed_id,
                        "event_id": ev.event_id,
                        "agent_id": ev.agent_id,
                        "event_type": ev.event_type,
                        "severity": ev.severity,
                        "confidence": round(ev.confidence, 3),
                        "timestamp": ev.timestamp_start.isoformat(),
                        "verdict": "",
                        "missed_events": "",
                        "notes": "",
                    }
                )

            (clip_out_dir / "alerts.json").write_text(json.dumps(feed_alerts, indent=2), encoding="utf-8")
            (clip_out_dir / "graph.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")

            unique_tracks = {lbl: len(tids) for lbl, tids in sorted(tracks_by_label.items())}
            report_lines = [
                f"# Real Clip Analysis Report: `{clip_path.name}`",
                "",
                f"- **Feed ID**: `{feed.feed_id}`",
                f"- **Active Detector**: `{pipe_res.get('active_detector_model', 'unknown')}`",
                f"- **VLM Status**: `{pipe_res.get('vlm_mode', 'mock')}` (when `mock`, alerts are marked `unverified (mock VLM)`)",
                f"- **Models Stamped in Events**: `{', '.join(sorted(models_used)) or 'none'}`",
                f"- **Frames Sampled After Motion Gate**: `{pipe_res.get('samples_processed', 0)}`",
                f"- **Total Detection Events**: `{len(events)}`",
                f"- **Entity Mentions by Label**: `{json.dumps(label_counts)}`",
                f"- **Unique Track IDs by Label**: `{json.dumps(unique_tracks)}`",
                f"- **Alerts Emitted**: `{len(feed_alerts)}`",
                f"- **Graph Size**: `{len(sub.get('nodes', []))}` nodes, `{len(sub.get('edges', []))}` edges",
                f"- **Annotated MP4**: `{ann_mp4_path.name if ann_mp4_path.exists() else 'none'}`",
                "",
                "## Alerts List",
                "",
            ]
            if not feed_alerts:
                report_lines.append("No alerts triggered on this clip.")
            else:
                for al in feed_alerts:
                    report_lines.append(
                        f"- **[{al['severity'].upper()}]** `{al['event_type']}` | `{al['verification_status']}` | "
                        f"t=`{al['frame_offset_ms']/1000:.2f}s` | count=`{al['event_count']}` | conf=`{al['peak_confidence']}` — {al['summary']}"
                    )
            (clip_out_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

            clip_summaries.append(
                {
                    "clip_file": clip_path.name,
                    "feed_id": feed.feed_id,
                    "active_detector_model": pipe_res.get("active_detector_model"),
                    "models_in_events": sorted(models_used),
                    "samples_processed": pipe_res.get("samples_processed"),
                    "events_count": len(events),
                    "entity_mentions": label_counts,
                    "unique_tracks": unique_tracks,
                    "alerts_count": len(feed_alerts),
                    "alerts": [
                        {
                            "event_type": a["event_type"],
                            "severity": a["severity"],
                            "verification_status": a["verification_status"],
                            "frame_offset_ms": a["frame_offset_ms"],
                            "count": a["event_count"],
                        }
                        for a in feed_alerts
                    ],
                    "graph_nodes": len(sub.get("nodes", [])),
                    "graph_edges": len(sub.get("edges", [])),
                    "output_dir": str(clip_out_dir),
                    "annotated_mp4_exists": ann_mp4_path.exists(),
                    "keyframes": saved_keyframes,
                }
            )

        csv_path = target_dir / "review_sheet.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(review_rows)

        html_path = target_dir / "review_sheet.html"
        html_path.write_text(_render_review_html(review_rows, clips), encoding="utf-8")

        return {
            "status": "reviewed_ready",
            "clips_dir": str(target_dir),
            "clips_found": len(clips),
            "events_emitted": len(review_rows),
            "events_per_agent": per_agent_counts,
            "clip_outputs": clip_summaries,
            "review_csv": str(csv_path),
            "review_html": str(html_path),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def score_review_sheet(
    csv_path: Path | None = None,
    scorecard_path: Path | None = None,
) -> dict[str, Any]:
    """Compute per-agent precision and recall from user verdicts and update local agent_scorecard.json."""
    target_csv = csv_path or (REPO_ROOT / "evals" / "real_clips" / "review_sheet.csv")
    if not target_csv.exists():
        raise FileNotFoundError(f"Review CSV not found: {target_csv}")

    stats: dict[str, dict[str, int]] = {}
    with target_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            aid = (row.get("agent_id") or "unknown").strip()
            verdict = (row.get("verdict") or "").strip().lower()
            missed_raw = (row.get("missed_events") or "").strip()
            entry = stats.setdefault(aid, {"tp": 0, "fp": 0, "fn": 0})
            if verdict == "correct":
                entry["tp"] += 1
            elif verdict == "false_alarm":
                entry["fp"] += 1
            if missed_raw:
                missed_items = [m.strip() for m in missed_raw.split(",") if m.strip()]
                entry["fn"] += len(missed_items)

    agents_out: dict[str, dict[str, Any]] = {}
    for aid, counts in sorted(stats.items()):
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        prec = round(tp / max(tp + fp, 1), 4) if (tp + fp) > 0 else None
        rec = round(tp / max(tp + fn, 1), 4) if (tp + fn) > 0 else None
        agents_out[aid] = {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": prec,
            "recall": rec,
        }

    scorecard = {
        "source_csv": str(target_csv),
        "agents": agents_out,
    }
    target_sc = scorecard_path or (REPO_ROOT / "evals" / "agent_scorecard.json")
    target_sc.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Argus real-clip intake evaluation and review scoring")
    parser.add_argument("--clips-dir", type=Path, default=None)
    parser.add_argument("--score", action="store_true", help="Compute precision/recall from review_sheet.csv")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--scorecard", type=Path, default=None)
    args = parser.parse_args()

    if args.score:
        res = score_review_sheet(csv_path=args.csv, scorecard_path=args.scorecard)
    else:
        res = evaluate_real_clips(clips_dir=args.clips_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
