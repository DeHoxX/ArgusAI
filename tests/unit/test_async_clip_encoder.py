"""Unit tests for Stage A4 AsyncClipEncoderPool: non-blocking submit, backpressure, error isolation."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from argus_common.storage import LocalObjectStore
from services.ingest import pipeline as ingest_mod
from services.ingest.pipeline import AsyncClipEncoderPool, ClipRingBuffer


def test_async_clip_encoder_non_blocking_and_plays_after_drain(tmp_path: Path, monkeypatch) -> None:
    obj = LocalObjectStore(tmp_path / "obj")
    rb = ClipRingBuffer(max_frames=8, fps=10.0)
    frame = np.full((64, 64, 3), 90, dtype=np.uint8)
    for i in range(4):
        rb.push(i, datetime.now(UTC), frame)

    gate = threading.Event()

    def slow_encode(frames, fps, object_store, clip_key, clip_id, tmp_dir) -> str:
        del frames, fps, clip_id, tmp_dir
        gate.wait(timeout=2.0)
        return object_store.put_bytes(clip_key, b"fake_h264_mp4_bytes", "video/mp4")

    monkeypatch.setattr(ingest_mod, "_encode_frames_to_h264", slow_encode)

    pool = AsyncClipEncoderPool(max_workers=2, max_queue=4)
    t0 = time.perf_counter()
    clip_uri, kf_uris, _offset_ms, fut = pool.submit_flush(rb, obj, "s1", "f1", "clip-1", tmp_path / "tmp")
    submit_ms = (time.perf_counter() - t0) * 1000.0

    # Detection path must NOT block waiting on slow ffmpeg
    assert submit_ms < 250.0
    assert clip_uri.endswith("clips/s1/f1/clip-1.mp4")
    assert len(kf_uris) == 1
    assert obj.exists(kf_uris[0])
    assert fut is not None and not fut.done()

    gate.set()
    pool.wait_for_uri(clip_uri, timeout=2.0)
    assert obj.exists(clip_uri)
    assert pool.completed_count == 1
    pool.shutdown(wait=True)


def test_async_clip_encoder_bounded_backpressure_and_error_isolation(tmp_path: Path, monkeypatch) -> None:
    obj = LocalObjectStore(tmp_path / "obj")
    rb = ClipRingBuffer(max_frames=4, fps=10.0)
    rb.push(0, datetime.now(UTC), np.zeros((32, 32, 3), dtype=np.uint8))

    blocker = threading.Event()

    def failing_or_blocking(frames, fps, object_store, clip_key, clip_id, tmp_dir) -> str:
        del frames, fps, object_store, clip_key, tmp_dir
        if clip_id == "clip-fail":
            raise OSError("ffmpeg binary crashed")
        blocker.wait(timeout=2.0)
        return "s3://argus-evidence/ok.mp4"

    monkeypatch.setattr(ingest_mod, "_encode_frames_to_h264", failing_or_blocking)

    pool = AsyncClipEncoderPool(max_workers=1, max_queue=2)
    # 1st & 2nd occupy queue/worker; 3rd exceeds max_queue=2 -> dropped cleanly under backpressure
    pool.submit_flush(rb, obj, "s1", "f1", "clip-1", tmp_path / "tmp")
    pool.submit_flush(rb, obj, "s1", "f1", "clip-2", tmp_path / "tmp")
    _u3, _k3, _o3, fut3 = pool.submit_flush(rb, obj, "s1", "f1", "clip-3", tmp_path / "tmp")
    assert fut3 is None
    assert pool.dropped_count == 1

    blocker.set()
    pool.drain(timeout=2.0)

    # Failure in ffmpeg must NOT raise on caller thread
    _uf, _kf, _of, futf = pool.submit_flush(rb, obj, "s1", "f1", "clip-fail", tmp_path / "tmp")
    assert futf is not None
    pool.drain(timeout=2.0)
    assert pool.failed_count == 1
    pool.shutdown(wait=True)
