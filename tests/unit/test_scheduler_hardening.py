"""Tests for hardened scheduler: RAM budget, LRU eviction, P0 pinning, cross-feed batching, hysteresis."""

from __future__ import annotations

from services.orchestrator.scheduler import ComputeScheduler, InferenceJob


def test_scheduler_ram_budget_lru_eviction_and_p0_pinning() -> None:
    sched = ComputeScheduler(device="cpu", ram_budget_mb=500, max_batch_size=4)
    # Pin P0 fire detector (200 MB)
    assert sched.ensure_model_resident("yolo11n-fire-smoke", ram_mb=200, priority=0) == []
    # Load unpinned P1 detector (200 MB) -> 400 MB used
    assert sched.ensure_model_resident("yolox-s-coco", ram_mb=200, priority=15) == []
    # Load unpinned P3 OCR (150 MB) -> 400+150=550 > 500 -> evicts unpinned yolox-s-coco, NEVER pinned P0!
    evicted = sched.ensure_model_resident("paddleocr", ram_mb=150, priority=50)
    assert evicted == ["yolox-s-coco"]
    assert "yolo11n-fire-smoke" in sched.state.active_models
    assert sched.state.ram_used_mb == 350


def test_scheduler_cross_feed_batching_and_hysteresis() -> None:
    sched = ComputeScheduler(device="cpu", ram_budget_mb=2048, max_batch_size=3)
    jobs = [
        InferenceJob(feed_id=f"f{i}", model_id="yolox-s-coco", tier=1, priority=15, payload=i)
        for i in range(5)
    ] + [
        InferenceJob(feed_id="f0", model_id="qwen2.5-vl-7b", tier=2, priority=10, payload="clip")
    ]
    batches = sched.build_cross_feed_batches(jobs)
    # Priority 10 VLM batch comes first, followed by 5 yolox jobs split into batches of 3 + 2
    assert len(batches) == 3
    assert batches[0][0].model_id == "qwen2.5-vl-7b"
    assert [len(b) for b in batches] == [1, 3, 2]

    # Hysteresis: jumps straight to L4 on spike, recovers 1 level at a time
    assert sched.update_load(queue_lag_ms=1600, cpu_util_pct=98.0) == 4
    assert sched.update_load(queue_lag_ms=10, cpu_util_pct=20.0) == 3
    assert sched.update_load(queue_lag_ms=10, cpu_util_pct=20.0) == 2
