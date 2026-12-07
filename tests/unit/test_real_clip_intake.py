"""Unit tests for Stage A3 real-clip intake, CSV/HTML review sheet, and scorecard scoring."""

from __future__ import annotations

import csv
from pathlib import Path

from argus_common.config import ArgusSettings

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4
from scripts.eval_real_clips import evaluate_real_clips, score_review_sheet


def test_real_clips_empty_folder_does_not_fabricate_results(tmp_path: Path) -> None:
    res = evaluate_real_clips(clips_dir=tmp_path / "empty_real_clips", work_dir=tmp_path / "w")
    assert res["status"] == "empty"
    assert res["clips_found"] == 0


def test_real_clips_review_sheet_and_scorecard_computation(tmp_path: Path) -> None:
    clips_dir = tmp_path / "real_clips"
    clips_dir.mkdir(parents=True)
    generate_synthetic_warehouse_mp4(clips_dir / "sample_dock.mp4", num_frames=24)

    res = evaluate_real_clips(
        clips_dir=clips_dir,
        work_dir=tmp_path / "work",
        settings=ArgusSettings(
            ARGUS_DEVICE="cpu",
            ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
            ARGUS_DISABLE_ONNX_FOR_TESTS=True,
            ARGUS_LEGACY_AGENT_MODE=True,
        ),
    )
    assert res["status"] == "reviewed_ready"
    assert res["clips_found"] == 1
    assert res["events_emitted"] >= 1
    csv_path = Path(res["review_csv"])
    html_path = Path(res["review_html"])
    assert csv_path.exists()
    assert html_path.exists()
    assert "Download Marked CSV" in html_path.read_text(encoding="utf-8")

    # Simulate user marking rows: first row correct, second row false_alarm + 1 missed event
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    assert len(rows) >= 2
    rows[0]["verdict"] = "correct"
    rows[1]["verdict"] = "false_alarm"
    rows[1]["missed_events"] = "fire_detected"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    sc_path = tmp_path / "agent_scorecard.json"
    sc = score_review_sheet(csv_path=csv_path, scorecard_path=sc_path)
    assert sc_path.exists()
    total_tp = sum(v["true_positives"] for v in sc["agents"].values())
    total_fp = sum(v["false_positives"] for v in sc["agents"].values())
    total_fn = sum(v["false_negatives"] for v in sc["agents"].values())
    assert total_tp == 1
    assert total_fp == 1
    assert total_fn == 1
