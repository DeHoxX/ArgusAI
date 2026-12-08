"""Tests proving cross-camera Re-ID is OFF by default and RBAC/audit-gated when opted in."""

from __future__ import annotations

from pathlib import Path

from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app, run_feed_pipeline

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_reid_is_disabled_by_default(tmp_path: Path) -> None:
    cfg = ArgusSettings()
    assert cfg.reid_opt_in is False
    site_default = SiteConfig(site_id="s-default", name="Default Site")
    assert site_default.reid_opt_in is False

    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "reid_off",
        settings=ArgusSettings(
            ARGUS_DEVICE="cpu",
            ARGUS_AUTH_ENABLED=True,
            ARGUS_VLM_PROVIDER="mock",
            ARGUS_LEGACY_AGENT_MODE=True,
            ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
            ARGUS_DISABLE_ONNX_FOR_TESTS=True,
        ),
    )
    rt.store.upsert_site(site_default)
    for idx in (1, 2):
        mp4 = tmp_path / f"cam{idx}.mp4"
        generate_synthetic_warehouse_mp4(mp4, num_frames=16)
        feed = FeedConfig(
            feed_id=f"cam-{idx}", site_id="s-default", name=f"Dock {idx}", source_uri=str(mp4)
        )
        rt.store.upsert_feed(feed)
        run_feed_pipeline(rt, site_default, feed)

    sub = rt.graph_store.query_subgraph(site_id="s-default", limit=500)
    assert all(e["basis_type"] != "identity" for e in sub["edges"])
    assert all(e["rel_type"] != "SAME_ENTITY_AS" for e in sub["edges"])


def test_reid_opt_in_requires_rbac_and_logs_audit(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "reid_on",
        settings=ArgusSettings(
            ARGUS_DEVICE="cpu",
            ARGUS_AUTH_ENABLED=True,
            ARGUS_VLM_PROVIDER="mock",
            ARGUS_LEGACY_AGENT_MODE=True,
            ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
            ARGUS_DISABLE_ONNX_FOR_TESTS=True,
        ),
    )
    site = SiteConfig(site_id="s-optin", name="Opt-in Warehouse", reid_opt_in=False)
    rt.store.upsert_site(site)

    client = TestClient(create_app(rt))
    admin_tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "adm", "password": "AdminPass!2026"}
    ).json()["access_token"]
    client.post(
        "/api/v1/auth/users",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json={"username": "op1", "password": "OpPass!2026", "role": "operator"},
    )
    client.post(
        "/api/v1/auth/users",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json={"username": "an1", "password": "AnPass!2026", "role": "analyst_reid"},
    )
    op_tok = client.post("/api/v1/auth/login", json={"username": "op1", "password": "OpPass!2026"}).json()[
        "access_token"
    ]
    reid_tok = client.post("/api/v1/auth/login", json={"username": "an1", "password": "AnPass!2026"}).json()[
        "access_token"
    ]

    # Opt-in via gateway endpoint -> writes audit log
    resp = client.post(
        "/api/v1/sites/s-optin/reid",
        params={"opt_in": True},
        headers={"Authorization": f"Bearer {admin_tok}"},
    )
    assert resp.status_code == 200
    assert resp.json()["reid_opt_in"] is True
    site_updated = rt.store.get_site("s-optin")
    assert site_updated is not None and site_updated.reid_opt_in is True

    # Process 2 cameras seeing the same synthetic blue person & amber forklift
    for idx in (1, 2):
        mp4 = tmp_path / f"opt_cam{idx}.mp4"
        generate_synthetic_warehouse_mp4(mp4, num_frames=16)
        feed = FeedConfig(
            feed_id=f"opt-cam-{idx}", site_id="s-optin", name=f"Loading Dock {idx}", source_uri=str(mp4)
        )
        rt.store.upsert_feed(feed)
        run_feed_pipeline(rt, site_updated, feed)

    # Viewer/operator role is forbidden from requesting include_reid=true
    r_forbidden = client.get(
        "/api/v1/graph/subgraph",
        params={"site_id": "s-optin", "include_reid": True},
        headers={"Authorization": f"Bearer {op_tok}"},
    )
    assert r_forbidden.status_code == 403

    # analyst_reid can query identity edges, all marked inferred, and audit log is written
    r_allowed = client.get(
        "/api/v1/graph/subgraph",
        params={"site_id": "s-optin", "include_reid": True},
        headers={"Authorization": f"Bearer {reid_tok}"},
    )
    assert r_allowed.status_code == 200
    id_edges = [e for e in r_allowed.json()["edges"] if e["basis_type"] == "identity"]
    assert len(id_edges) >= 1
    for edge in id_edges:
        assert edge["rel_type"] == "SAME_ENTITY_AS"
        assert edge["observed_or_inferred"] == "inferred"
        assert edge["basis"].startswith("identity:osnet-reid-local(")

    actions = [a.action for a in rt.store.list_audit_logs()]
    assert "reid_opt_in_changed" in actions
    assert "reid_edges_queried" in actions
