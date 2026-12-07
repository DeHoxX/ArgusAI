"""Tests for Item 10 Sankey cross-industry reuse catalog API."""

from __future__ import annotations

from pathlib import Path

from argus_common.config import ArgusSettings
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sankey_catalog_cross_industry_reuse(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "sankey_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_VLM_PROVIDER="mock"),
    )
    client = TestClient(create_app(rt))
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "u1", "password": "TestPass!2026"}
    ).json()["access_token"]
    resp = client.get("/api/v1/catalog/sankey", headers={"Authorization": f"Bearer {tok}"})
    assert resp.status_code == 200
    body = resp.json()

    assert len(body["nodes"]) >= 30
    assert len(body["links"]) >= 30
    assert len(body["reuse_summary"]) == 60

    fire_row = next(r for r in body["reuse_summary"] if r["agent_id"] == "fire-smoke-detector")
    assert fire_row["industry_count"] == 7
    forklift_row = next(r for r in body["reuse_summary"] if r["agent_id"] == "forklift-person-near-miss")
    assert forklift_row["industry_count"] == 3
