"""Unit and API tests for event writer, alert engine, graph builder, gateway, and query service."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from argus_common.bus import InMemoryEventBus
from argus_common.config import ArgusSettings
from argus_common.schemas import EntityDetection, EventProvenance, EventV1, EvidenceRef
from argus_common.storage import InMemoryGraphStore, StateStore
from fastapi.testclient import TestClient
from services.alert_engine.engine import AlertEngine
from services.gateway.app import build_runtime, create_app
from services.graph_builder.builder import GraphBuilder

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_event(
    event_id: str,
    ts: datetime,
    event_type: str = "near_miss",
    severity: str = "high",
    claim_kind: str = "detection",
) -> EventV1:
    return EventV1(
        event_id=event_id,
        site_id="site-1",
        feed_id="feed-1",
        agent_id="forklift-person-near-miss",
        event_type=event_type,
        claim_kind=claim_kind,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        timestamp_start=ts,
        timestamp_end=ts,
        confidence=0.88,
        entities=[
            EntityDetection(
                entity_key="feed-1:person:trk-p-1",
                track_id="trk-p-1",
                label="person",
                bbox_norm=[0.40, 0.40, 0.50, 0.65],
                confidence=0.90,
            ),
            EntityDetection(
                entity_key="feed-1:forklift:trk-f-1",
                track_id="trk-f-1",
                label="forklift",
                bbox_norm=[0.45, 0.42, 0.62, 0.70],
                confidence=0.92,
            ),
        ],
        zone_ids=["dock-2"],
        evidence=EvidenceRef(
            clip_id="clip-1",
            clip_uri="s3://argus-evidence/site-1/feed-1/clip-1.mp4",
            frame_offset_ms=400,
        ),
        provenance=EventProvenance(
            model_id="rule-ttc-proximity",
            model_version="1.0.0",
            rule_id="spatial.ttc_proximity",
        ),
    )


def test_alert_engine_dedup_and_prediction_cap(tmp_path: Path) -> None:
    bus = InMemoryEventBus()
    store = StateStore(tmp_path / "argus.db")
    engine = AlertEngine(bus, store, cooldown_sec=30.0)
    t0 = datetime.now(UTC)

    # Two rapid events within cooldown -> 1 deduplicated alert with event_count=2
    bus.publish("argus.events.raw", "feed-1", _sample_event("e1", t0).model_dump(mode="json"))
    bus.publish("argus.events.raw", "feed-1", _sample_event("e2", t0 + timedelta(seconds=3)).model_dump(mode="json"))
    # Prediction event capped at medium with [PREDICTION] prefix
    bus.publish(
        "argus.events.raw",
        "feed-1",
        _sample_event("e3", t0 + timedelta(seconds=5), event_type="collision_forecast", severity="critical", claim_kind="prediction").model_dump(mode="json"),
    )

    alerts = engine.drain_once()
    assert len(alerts) == 3
    stored = store.list_alerts()
    assert len(stored) == 2
    near_alert = next(a for a in stored if a.event_type == "near_miss")
    pred_alert = next(a for a in stored if a.event_type == "collision_forecast")
    assert near_alert.event_count == 2
    assert pred_alert.severity == "medium"
    assert pred_alert.summary.startswith("[PREDICTION]")


def test_graph_builder_deterministic_basis_and_window_merge() -> None:
    bus = InMemoryEventBus()
    graph = InMemoryGraphStore()
    gb = GraphBuilder(bus, graph)
    t0 = datetime.now(UTC)

    bus.publish("argus.events.raw", "feed-1", _sample_event("e1", t0).model_dump(mode="json"))
    bus.publish("argus.events.raw", "feed-1", _sample_event("e2", t0 + timedelta(seconds=2)).model_dump(mode="json"))
    assert gb.drain_once() == 2

    sub = graph.query_subgraph(site_id="site-1", min_confidence=0.5)
    assert len(sub["nodes"]) >= 4
    assert len(sub["edges"]) >= 4
    for edge in sub["edges"]:
        assert edge["basis"]
        assert edge["basis_type"] in {"spatial", "temporal", "interaction", "agent_output"}
        assert edge["clip_uri"].startswith("s3://")


def test_gateway_api_end_to_end(tmp_path: Path) -> None:
    mp4 = tmp_path / "dock_cam.mp4"
    generate_synthetic_warehouse_mp4(mp4)

    settings = ArgusSettings(
        ARGUS_DEVICE="cpu",
        ARGUS_VLM_PROVIDER="mock",
        ARGUS_LEGACY_AGENT_MODE=True,
        ARGUS_AUTH_ENABLED=True,
        ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
        ARGUS_DISABLE_ONNX_FOR_TESTS=True,
    )
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "data", settings=settings)
    app = create_app(rt)
    client = TestClient(app)
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "tester", "password": "TestPass!2026"}
    ).json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").json()["approved_agents"] == 60

    resp = client.post(
        "/api/v1/feeds",
        headers=hdr,
        json={
            "feed_id": "feed-dock-01",
            "site_id": "site-wh-01",
            "site_name": "Demo Warehouse",
            "name": "Loading Dock Camera 1",
            "source_type": "file",
            "source_uri": str(mp4),
            "target_fps": 5.0,
            "zones": [
                {
                    "zone_id": "dock-zone-a",
                    "name": "Dock Zone A",
                    "zone_type": "restricted",
                    "polygon_norm": [[0.3, 0.25], [0.75, 0.25], [0.75, 0.85], [0.3, 0.85]],
                }
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["events_written"] >= 4
    assert body["alerts_fired"] >= 1
    assert body["graph_updates"] >= 4

    sub = client.get("/api/v1/graph/subgraph?min_confidence=0.5", headers=hdr).json()
    assert len(sub["edges"]) >= 1
    first_clip = sub["edges"][0]["clip_uri"]
    clip_resp = client.get("/api/v1/evidence/clips", params={"uri": first_clip}, headers=hdr)
    assert clip_resp.status_code == 200
    assert len(clip_resp.content) > 100

    nl_resp = client.post("/api/v1/query/nl", json={"question": "near_miss dock"}, headers=hdr).json()
    assert len(nl_resp["citations"]) >= 1

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "argus_events_published_total" in metrics_resp.text
