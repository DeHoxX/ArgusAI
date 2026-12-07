"""Unit tests enforcing honest agent maturity across schema, catalog, scheduler, and API."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig
from argus_common.storage import StateStore
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.orchestrator.scheduler import AgentResolver
from services.registry_sync.sync import sync_catalog, validate_agent_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"


def test_agent_schema_requires_maturity_field() -> None:
    schema = json.loads((CATALOG_DIR / "schemas" / "agent.schema.json").read_text("utf-8"))
    models_doc = yaml.safe_load((CATALOG_DIR / "models" / "models.yaml").read_text("utf-8"))
    models_by_id = {m["model_id"]: m for m in models_doc["models"]}
    sample = yaml.safe_load(
        (CATALOG_DIR / "agents" / "perimeter-access-security" / "person-tracker-core.yaml").read_text("utf-8")
    )
    missing = dict(sample)
    missing.pop("maturity", None)
    res = validate_agent_dict(missing, schema, models_by_id, CATALOG_DIR / "prompts")
    assert res.valid is False
    assert any("maturity" in err for err in res.errors)


def test_all_60_agents_have_truthful_maturity_and_experimental_disabled_by_default(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    sync_catalog(CATALOG_DIR, store)
    agents = store.list_agents(approved_only=True)
    assert len(agents) == 60

    by_id = {a["metadata"]["agent_id"]: a for a in agents}
    # Honest audit: specialized fire/PPE/fall without local permissive ONNX weights must NOT claim real_detector
    assert by_id["fire-smoke-detector"]["maturity"] == "vlm_dependent"
    assert by_id["ppe-helmet-vest-detector"]["maturity"] == "vlm_dependent"
    assert by_id["person-fall-posture"]["maturity"] == "vlm_dependent"

    # Real detectors implemented with Apache-2.0 YOLOX/geometry
    for aid in (
        "person-tracker-core",
        "vehicle-tracker-core",
        "intrusion-zone-breach",
        "forklift-person-near-miss",
        "abandoned-object-detector",
    ):
        assert by_id[aid]["maturity"] == "real_detector"

    # Experimental agents disabled by default and skipped by AgentResolver unless explicitly opted in
    exp_agents = [a for a in agents if a["maturity"] == "experimental"]
    assert len(exp_agents) == 41
    assert all(a["execution"].get("enabled_by_default") is False for a in exp_agents)

    resolver = AgentResolver()
    site = SiteConfig(site_id="s1", name="WH", inferred_industry_id="warehousing-logistics")
    feed = FeedConfig(feed_id="f1", site_id="s1", name="Dock", source_uri="x.mp4", feed_type="loading-dock")
    scheduled_default = resolver.resolve_for_feed(site, feed, agents)
    assert not any(a["maturity"] == "experimental" for a in scheduled_default)

    scheduled_opt_in = resolver.resolve_for_feed(site, feed, agents, include_experimental=True)
    assert any(a["maturity"] == "experimental" for a in scheduled_opt_in)


def test_catalog_and_sankey_apis_expose_maturity_counts(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "data",
        settings=ArgusSettings(ARGUS_VLM_PROVIDER="mock"),
    )
    client = TestClient(create_app(rt))
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "auditor", "password": "TestPass!2026"}
    ).json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    agents_resp = client.get("/api/v1/catalog/agents", headers=hdr)
    assert agents_resp.status_code == 200
    assert len(agents_resp.json()) == 60
    assert all("maturity" in a for a in agents_resp.json())

    sankey_resp = client.get("/api/v1/catalog/sankey", headers=hdr).json()
    assert sankey_resp["maturity_counts"] == {
        "real_detector": 5,
        "vlm_dependent": 14,
        "experimental": 41,
    }
