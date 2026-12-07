"""Unit tests for argus_common schemas, EventBus, GraphStore, and registry_sync guardrails."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from argus_common.bus import InMemoryEventBus
from argus_common.schemas import (
    EntityDetection,
    EventProvenance,
    EventV1,
    EvidenceRef,
    GraphEdge,
    export_event_schema,
)
from argus_common.storage import LocalObjectStore, StateStore
from services.registry_sync.sync import sync_catalog, validate_agent_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"


def test_event_v1_schema_export_and_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "event.schema.json"
    schema = export_event_schema(out)
    assert out.exists()
    assert schema["title"] == "ArgusEventV1"

    ev = EventV1(
        site_id="site-1",
        feed_id="feed-1",
        agent_id="person-tracker-core",
        event_type="person_detected",
        severity="low",
        timestamp_start=datetime.now(UTC),
        timestamp_end=datetime.now(UTC),
        confidence=0.91,
        entities=[
            EntityDetection(
                entity_key="feed-1:person:1",
                track_id="trk-p-1",
                label="person",
                bbox_norm=[0.1, 0.2, 0.3, 0.5],
                confidence=0.91,
            )
        ],
        evidence=EvidenceRef(
            clip_id="clip-1",
            clip_uri="s3://argus-evidence/site-1/clip-1.mp4",
        ),
        provenance=EventProvenance(model_id="cpu-hog-motion", model_version="1.0.0"),
    )
    restored = EventV1.model_validate_json(ev.model_dump_json())
    assert restored.event_id == ev.event_id
    assert restored.entities[0].track_id == "trk-p-1"


def test_inmemory_event_bus_consumer_groups() -> None:
    bus = InMemoryEventBus()
    bus.publish("argus.events.raw", "feed-1", {"event_id": "e1"})
    bus.publish("argus.events.raw", "feed-1", {"event_id": "e2"})

    g1 = bus.consume("argus.events.raw", "cg-graph", "worker-1", count=10)
    g2 = bus.consume("argus.events.raw", "cg-alerts", "worker-1", count=10)
    assert [m.payload["event_id"] for m in g1] == ["e1", "e2"]
    assert [m.payload["event_id"] for m in g2] == ["e1", "e2"]
    assert bus.consume("argus.events.raw", "cg-graph", "worker-1", count=10) == []


def test_graph_edge_identity_must_be_inferred() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="identity basis edges must always be marked inferred"):
        GraphEdge(
            edge_id="e1",
            src_id="n1",
            dst_id="n2",
            rel_type="SAME_ENTITY_AS",
            relation="same_entity_as",
            t_start=now,
            t_end=now,
            confidence=0.88,
            observed_or_inferred="observed",
            basis_type="identity",
            basis="identity:osnet-x0-25",
            source_system="osnet-x0-25",
            clip_uri="s3://argus-evidence/c1.mp4",
        )


def test_local_object_store_blocks_path_traversal(tmp_path: Path) -> None:
    obj = LocalObjectStore(tmp_path)
    uri = obj.put_bytes("clips/test.mp4", b"mp4bytes")
    assert obj.exists(uri)
    assert obj.get_bytes(uri) == b"mp4bytes"
    with pytest.raises(ValueError, match="Path traversal"):
        obj.put_bytes("../../escape.txt", b"bad")


def test_registry_sync_loads_mvp_10_agents(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    result = sync_catalog(CATALOG_DIR, store)
    assert len(result["approved"]) == 10
    assert result["rejected"] == []
    assert len(store.list_agents()) == 10
    assert len(store.list_audit_logs()) >= 1


def test_registry_sync_rejects_protected_traits_and_flags_emotion(tmp_path: Path) -> None:
    schema = json.loads((CATALOG_DIR / "schemas" / "agent.schema.json").read_text("utf-8"))
    models_doc = yaml.safe_load((CATALOG_DIR / "models" / "models.yaml").read_text("utf-8"))
    models_by_id = {m["model_id"]: m for m in models_doc["models"]}
    base = yaml.safe_load(
        (CATALOG_DIR / "agents" / "perimeter-access-security" / "person-tracker-core.yaml").read_text(
            "utf-8"
        )
    )

    # 1. Protected trait violation
    bad_trait = copy.deepcopy(base)
    bad_trait["metadata"]["agent_id"] = "bad-race-classifier"
    bad_trait["metadata"]["description"] = "Classifies ethnicity and nationality from camera crops."
    res_trait = validate_agent_dict(bad_trait, schema, models_by_id, CATALOG_DIR / "prompts")
    assert not res_trait.valid
    assert any("prohibited protected-trait" in e for e in res_trait.errors)

    # 2. Emotion / facial-expression high-risk flagging & rejection
    bad_emo = copy.deepcopy(base)
    bad_emo["metadata"]["agent_id"] = "bad-emotion-detector"
    bad_emo["metadata"]["description"] = "Detects facial expression and emotion state on workers."
    res_emo = validate_agent_dict(bad_emo, schema, models_by_id, CATALOG_DIR / "prompts")
    assert not res_emo.valid
    assert res_emo.risk_level == "high_risk_flagged"
    assert res_emo.guardrail_status == "quarantined"
    assert any("observable alternatives" in e for e in res_emo.errors)

    # 3. Invalid schema rejected
    bad_schema = copy.deepcopy(base)
    bad_schema["execution"]["tier"] = 99
    res_schema = validate_agent_dict(bad_schema, schema, models_by_id, CATALOG_DIR / "prompts")
    assert not res_schema.valid
