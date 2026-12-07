"""Tests for Item 9 NL Query over events and graph with cited evidence & prediction separation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from argus_common.config import ArgusSettings
from argus_common.schemas import EntityDetection, EventProvenance, EventV1, EvidenceRef
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_nl_query_cites_events_graph_and_separates_predictions(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "nl_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_VLM_PROVIDER="mock"),
    )
    now = datetime.now(UTC)
    clip_uri = rt.object_store.put_bytes("clips/s1/f1/c_nl.mp4", b"fake-h264-clip", "video/mp4")

    det_ev = EventV1(
        site_id="s1",
        feed_id="dock-1",
        agent_id="forklift-person-near-miss",
        event_type="near_miss",
        claim_kind="detection",
        severity="high",
        timestamp_start=now,
        timestamp_end=now,
        confidence=0.91,
        entities=[
            EntityDetection(
                entity_key="dock-1:person:trk-1", track_id="trk-1", label="person",
                bbox_norm=[0.2, 0.2, 0.3, 0.5], confidence=0.9,
            )
        ],
        zone_ids=["loading-dock"],
        evidence=EvidenceRef(clip_id="c_nl", clip_uri=clip_uri),
        provenance=EventProvenance(model_id="rule-ttc-proximity", model_version="1.0.0"),
    )
    pred_ev = EventV1(
        site_id="s1",
        feed_id="dock-1",
        agent_id="forklift-person-near-miss",
        event_type="near_miss_forecast",
        claim_kind="prediction",
        severity="medium",
        timestamp_start=now,
        timestamp_end=now,
        confidence=0.72,
        zone_ids=["loading-dock"],
        evidence=EvidenceRef(clip_id="c_nl", clip_uri=clip_uri),
        provenance=EventProvenance(model_id="rule-ttc-proximity", model_version="1.0.0"),
    )
    rt.store.insert_event(det_ev)
    rt.store.insert_event(pred_ev)
    rt.graph_builder.process_event(det_ev)

    client = TestClient(create_app(rt))
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "u1", "password": "TestPass!2026"}
    ).json()["access_token"]
    resp = client.post(
        "/api/v1/query/nl",
        json={"question": "near_miss at loading-dock"},
        headers={"Authorization": f"Bearer {tok}"},
    ).json()

    assert len(resp["detections"]) == 1
    assert len(resp["predictions"]) == 1
    assert resp["detections"][0]["label_badge"] == "DETECTION"
    assert resp["predictions"][0]["label_badge"] == "PREDICTION"
    assert "[PREDICTION" in resp["answer"]
    assert len(resp["graph_edges"]) >= 1
    assert resp["detections"][0]["clip_url"].startswith("/api/v1/evidence/clips?uri=")
