"""Tests for capability skills schema sync, DAG coordination, resolution, and discovery API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from argus_common.config import ArgusSettings
from argus_common.schemas import EventProvenance, EventV1, EvidenceRef, FeedConfig, SiteConfig
from argus_common.storage import StateStore
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.orchestrator.scheduler import AgentResolver, CapabilitySkillCoordinator
from services.registry_sync.sync import sync_catalog

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"


def test_capability_skills_sync_resolution_and_dag(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    res = sync_catalog(CATALOG_DIR, store)
    assert len(res["approved_skills"]) == 8
    assert res["rejected_skills"] == []

    skills = store.list_capability_skills()
    agents = store.list_agents()
    site = SiteConfig(site_id="s1", name="WH", inferred_industry_id="warehousing-logistics")
    feed = FeedConfig(
        feed_id="f1", site_id="s1", name="Dock 1", source_uri="x.mp4", feed_type="loading-dock"
    )

    resolver = AgentResolver()
    # Multi-skill selection deduplicates shared agents (e.g. person-tracker-core)
    by_skills = resolver.resolve_for_feed(
        site, feed, agents, capability_skills=skills, selected_skill_ids=["ppe-compliance", "loading-dock-operations"]
    )
    ids_by_skills = [a["metadata"]["agent_id"] for a in by_skills]
    assert len(ids_by_skills) == len(set(ids_by_skills))
    assert "forklift-person-near-miss" in ids_by_skills
    assert "ppe-helmet-vest-detector" in ids_by_skills

    # Category-based resolution
    by_cat = resolver.resolve_for_feed(
        site, feed, agents, selected_category_ids=["gauges-meters-ocr"]
    )
    assert any(a["metadata"]["agent_id"] == "ocr-plate-badge-reader" for a in by_cat)

    # DAG workflow evaluation corroborates Tier 1 + Tier 2
    inc_skill = next(s for s in skills if s["skill_id"] == "incident-analysis")
    now = datetime.now(UTC)
    ev1 = EventV1(
        site_id="s1", feed_id="f1", agent_id="fire-smoke-detector",
        event_type="fire_detected", severity="critical",
        timestamp_start=now, timestamp_end=now, confidence=0.72,
        evidence=EvidenceRef(clip_id="c1", clip_uri="s3://argus-evidence/c1.mp4"),
        provenance=EventProvenance(model_id="yolo11n-fire-smoke", model_version="1.0.0"),
    )
    ev2 = EventV1(
        site_id="s1", feed_id="f1", agent_id="vlm-scene-incident-verifier",
        event_type="incident_verified", severity="critical",
        timestamp_start=now, timestamp_end=now, confidence=0.91,
        evidence=EvidenceRef(clip_id="c1", clip_uri="s3://argus-evidence/c1.mp4"),
        provenance=EventProvenance(model_id="mock-vlm-phase1", model_version="1.0.0"),
    )
    wf = CapabilitySkillCoordinator().evaluate_workflow(inc_skill, [ev1], [ev2])
    assert wf["merged_confidence"] >= 0.85
    assert len(wf["triggered_rules"]) == 1


def test_capability_skill_discovery_api(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "cap_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_VLM_PROVIDER="mock"),
    )
    client = TestClient(create_app(rt))
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "u1", "password": "TestPass!2026"}
    ).json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}
    all_skills = client.get("/api/v1/catalog/capability-skills", headers=hdr).json()
    assert len(all_skills) == 8
    health_skills = client.get("/api/v1/catalog/capability-skills?industry=healthcare", headers=hdr).json()
    assert any(s["skill_id"] == "patient-fall-care" for s in health_skills)
    assert not any(s["skill_id"] == "loading-dock-operations" for s in health_skills)
