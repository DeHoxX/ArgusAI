"""Smoke unit test exercising the multi-feed soak benchmark harness."""

from __future__ import annotations

from pathlib import Path

from evals.benchmarks.soak_42_feeds import run_soak_benchmark


def test_soak_harness_smoke_6_feeds(tmp_path: Path) -> None:
    metrics = run_soak_benchmark(num_feeds=6, cycles=2, frames_per_clip=12, work_dir=tmp_path)
    assert metrics["feed_count"] == 6
    assert metrics["bus_pending_event_writer"] == 0
    assert metrics["bus_pending_alert_engine"] == 0
    assert metrics["bus_pending_graph_builder"] == 0
    assert metrics["graph_edges"] > 0
    assert metrics["alerts_total"] > 0
    assert metrics["degrade_levels_observed"] == [0, 3, 2]
