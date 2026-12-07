"""End-to-end Phase 1 test: 5 synthetic feeds -> bus -> event store -> alerts -> graph + clip links."""

from __future__ import annotations

from pathlib import Path

from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig, ZonePolygon
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app, run_feed_pipeline

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_phase1_five_feed_e2e_pipeline(tmp_path: Path) -> None:
    settings = ArgusSettings(
        ARGUS_DEVICE="cpu",
        ARGUS_VLM_PROVIDER="mock",
        ARGUS_LEGACY_AGENT_MODE=True,
        ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
        ARGUS_DISABLE_ONNX_FOR_TESTS=True,
    )
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "e2e_data", settings=settings)

    site = SiteConfig(site_id="site-e2e", name="E2E Warehouse")
    rt.store.upsert_site(site)

    for idx in range(1, 6):
        feed_id = f"feed-e2e-{idx}"
        mp4 = tmp_path / f"sample_{idx}.mp4"
        generate_synthetic_warehouse_mp4(mp4, num_frames=32)
        feed = FeedConfig(
            feed_id=feed_id,
            site_id=site.site_id,
            name=f"Loading Dock {idx}",
            source_type="file",
            source_uri=str(mp4),
            target_fps=5.0,
            zones=[
                ZonePolygon(
                    zone_id=f"dock-{idx}",
                    name=f"Dock {idx}",
                    polygon_norm=[[0.30, 0.25], [0.75, 0.25], [0.75, 0.85], [0.30, 0.85]],
                )
            ],
        )
        rt.store.upsert_feed(feed)
        res = run_feed_pipeline(rt, site, feed)
        assert res["events_written"] >= 3

    # 1. Industry inference & audit trail
    updated_site = rt.store.get_site(site.site_id)
    assert updated_site is not None
    assert updated_site.inferred_industry_id == "warehousing-logistics"
    assert len(rt.store.list_profiling_audits(site.site_id)) == 5

    # 2. Events on bus & event store
    assert rt.bus.stream_length("argus.events.raw") >= 15
    assert rt.bus.stream_length("argus.events.enriched") >= 5
    stored_events = rt.store.list_events(limit=500)
    assert len(stored_events) >= 20

    # 3. Alerts fired
    alerts = rt.store.list_alerts(limit=100)
    assert len(alerts) >= 5
    assert any(a.event_type in {"fire_detected", "near_miss", "zone_intrusion"} for a in alerts)

    # 4. Graph nodes & edges with mandatory deterministic basis and working clip links
    sub = rt.graph_store.query_subgraph(site_id=site.site_id, min_confidence=0.0, limit=1000)
    assert len(sub["nodes"]) >= 15
    assert len(sub["edges"]) >= 15

    client = TestClient(create_app(rt))
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "e2e", "password": "TestPass!2026"}
    ).json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}
    checked_clips: set[str] = set()
    for edge in sub["edges"]:
        assert edge["basis"]
        assert edge["basis_type"] in {"spatial", "temporal", "interaction", "agent_output"}
        assert edge["source_system"]
        assert edge["clip_uri"].startswith("s3://")
        if edge["clip_uri"] not in checked_clips:
            resp = client.get("/api/v1/evidence/clips", params={"uri": edge["clip_uri"]}, headers=hdr)
            assert resp.status_code == 200
            assert len(resp.content) > 100
            checked_clips.add(edge["clip_uri"])
