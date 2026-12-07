"""Unit tests for Item 3: strict ONNX-only mode, active_model_id provenance, mock VLM unverified alerts, and annotated MP4."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from argus_common.bus import InMemoryEventBus
from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig
from argus_common.storage import LocalObjectStore, StateStore
from fastapi.testclient import TestClient
from services.alert_engine.engine import AlertEngine
from services.gateway.app import build_runtime, create_app
from services.inference_worker.detectors import HybridCpuDetector
from services.inference_worker.vlm_client import MockVLMProvider
from services.inference_worker.worker import InferencePipelineWorker
from services.ingest.pipeline import ClipRingBuffer, SampledFrame
from services.orchestrator.scheduler import AgentResolver, ComputeScheduler
from services.registry_sync.sync import sync_catalog

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"


def test_hybrid_detector_onnx_only_and_explicit_fallback(tmp_path: Path) -> None:
    # 1. Without ONNX and without explicit opt-in -> returns [] (no phantom HSV blobs)
    det_none = HybridCpuDetector(models_cache_dir=tmp_path / "missing", allow_heuristic_fallback=False)
    assert det_none.active_model_id == "none"

    synthetic_frame = np.full((240, 320, 3), 24, dtype=np.uint8)
    # Bright red and amber rectangles that used to trigger false fire/forklift HSV alarms
    cv2.rectangle(synthetic_frame, (40, 40), (140, 140), (0, 0, 255), -1)
    cv2.rectangle(synthetic_frame, (180, 60), (280, 180), (0, 180, 255), -1)
    assert det_none.detect(synthetic_frame) == []

    # 2. Without ONNX and WITH explicit fallback -> cpu-hog-motion runs
    det_fb = HybridCpuDetector(models_cache_dir=tmp_path / "missing", allow_heuristic_fallback=True)
    assert det_fb.active_model_id == "cpu-hog-motion"
    assert len(det_fb.detect(synthetic_frame)) >= 1

    # 3. With ONNX loaded -> uses ONNX ONLY (zero HSV fallback merged on top)
    models_dir = REPO_ROOT / "models_cache"
    if not (models_dir / "yolox_s.onnx").exists():
        pytest.skip("yolox_s.onnx not cached locally")
    det_onnx = HybridCpuDetector(models_cache_dir=models_dir, allow_heuristic_fallback=True)
    assert det_onnx.active_model_id == "yolox-s-coco"
    onnx_only = det_onnx.detect(synthetic_frame)
    # Must NEVER inject synthetic 'fire' or HSV 'forklift' on top of ONNX
    assert all(d.attributes.get("detector") == "yolox-s-coco" for d in onnx_only)
    assert not any(d.label == "fire" for d in onnx_only)


def test_worker_stamps_active_model_and_mock_vlm_never_confirms_or_critical(tmp_path: Path) -> None:
    mp4 = tmp_path / "synthetic_fire_dock.mp4"
    generate_synthetic_warehouse_mp4(mp4, num_frames=18)

    store = StateStore(tmp_path / "argus.db")
    sync_catalog(CATALOG_DIR, store)
    obj = LocalObjectStore(tmp_path)
    bus = InMemoryEventBus()
    site = SiteConfig(site_id="s-prov", name="Dock", inferred_industry_id="warehousing-logistics")
    feed = FeedConfig(feed_id="f-prov", site_id="s-prov", name="Dock 1", source_uri=str(mp4))

    # Build a synthetic frame containing a bright red fire cue and run with disable_onnx + fallback
    from datetime import UTC, datetime

    img = np.full((240, 320, 3), 24, dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (140, 140), (0, 0, 255), -1)
    ring = ClipRingBuffer(max_frames=30, fps=5.0)
    ring.push(0, datetime.now(UTC), img)
    sf = SampledFrame(
        feed_id="f-prov",
        site_id="s-prov",
        frame_index=0,
        timestamp=datetime.now(UTC),
        fps=5.0,
        image_bgr=img,
        motion_score=0.2,
        is_heartbeat=True,
    )
    plan = ComputeScheduler("cpu").build_execution_plan(
        feed, AgentResolver().resolve_for_feed(site, feed, store.list_agents())
    )
    worker = InferencePipelineWorker(
        bus,
        obj,
        MockVLMProvider(),
        CATALOG_DIR / "prompts",
        tmp_path / "tmp",
        allow_heuristic_fallback=True,
        disable_onnx=True,
    )
    events = worker.process_sampled_frames(site, feed, [sf], ring, plan)
    fire_events = [e for e in events if e.event_type == "fire_detected"]
    assert len(fire_events) == 1
    assert fire_events[0].provenance.model_id == "cpu-hog-motion"
    assert fire_events[0].severity != "critical"
    assert fire_events[0].metadata["verification_status"] == "unverified (mock VLM)"
    assert not any(e.event_type == "incident_verified" for e in events)

    alerts = AlertEngine(bus, store).drain_once()
    assert len(alerts) >= 1
    assert all(a.severity != "critical" for a in alerts)
    assert all(a.verification_status == "unverified (mock VLM)" for a in alerts)
    assert all("unverified (mock vlm)" in a.summary.lower() for a in alerts)

    # Annotated MP4 is encoded and readable from ObjectStore
    ann_uri = worker.last_annotated_uri_by_feed.get("f-prov", "")
    assert ann_uri
    worker.clip_encoder.wait_for_uri(ann_uri, timeout=10.0)
    assert len(obj.get_bytes(ann_uri)) > 100


def test_upload_analyze_job_and_louvain_communities_endpoints(tmp_path: Path) -> None:
    mp4 = tmp_path / "upload_test.mp4"
    generate_synthetic_warehouse_mp4(mp4, num_frames=16)
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "data",
        settings=ArgusSettings(
            ARGUS_DEVICE="cpu",
            ARGUS_VLM_PROVIDER="mock",
            ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
            ARGUS_DISABLE_ONNX_FOR_TESTS=True,
        ),
    )
    client = TestClient(create_app(rt))
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "admin1", "password": "TestPass!2026"}
    ).json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    with mp4.open("rb") as f:
        up = client.post("/api/v1/videos/upload", headers=hdr, files={"file": ("clip.mp4", f, "video/mp4")})
    assert up.status_code == 200
    src_uri = up.json()["source_uri"]

    job = client.post(
        "/api/v1/jobs/analyze",
        headers=hdr,
        json={"feed_id": "job-cam-1", "name": "Uploaded Cam", "source_uri": src_uri, "target_fps": 5.0},
    ).json()
    assert job["job_id"].startswith("job-")

    import time

    for _ in range(40):
        st = client.get(f"/api/v1/jobs/{job['job_id']}", headers=hdr).json()
        if st["status"] in {"done", "failed"}:
            break
        time.sleep(0.1)
    assert st["status"] == "done"

    res = client.get("/api/v1/feeds/job-cam-1/results", headers=hdr).json()
    assert res["annotated_clip_url"].startswith("/api/v1/evidence/clips?uri=")
    assert res["vlm_status"]["mode"] == "mock"
    assert all(a["verification_status"] == "unverified (mock VLM)" for a in res["alerts"])

    sub = client.get(f"/api/v1/graph/subgraph?run_id={job['run_id']}&min_confidence=0.0", headers=hdr).json()
    assert "communities" in sub
    if sub["nodes"]:
        assert "community_id" in sub["nodes"][0]
        assert "degree" in sub["nodes"][0]
