"""Unit test for the synthetic evaluation harness and 100% graph provenance check."""

from __future__ import annotations

from pathlib import Path

from scripts.run_eval import run_evaluation


def test_eval_harness_f1_far_and_provenance(tmp_path: Path) -> None:
    report = run_evaluation(work_dir=tmp_path)
    assert report["passed"] is True
    assert report["clips_evaluated"] == 6
    assert report["f1"] >= 0.85
    assert report["false_alarm_rate"] <= 0.05
    assert report["graph_edges_checked"] > 0
    assert report["graph_provenance_coverage"] == 1.0
