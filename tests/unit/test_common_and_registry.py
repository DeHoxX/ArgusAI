"""Unit tests for argus_common schemas, EventBus, GraphStore, and registry_sync guardrails."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from argus_common.bus import BusBackpressureError, InMemoryEventBus, SQLiteEventBus
from argus_common.schemas import (
    EntityDetection,
    EventProvenance,
    EventV1,
    EvidenceRef,
    GraphEdge,
    GraphNode,
    export_event_schema,
)
from argus_common.storage import EmbeddedGraphStore, LocalObjectStore, LocalVectorStore, StateStore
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


def test_registry_sync_loads_60_agents(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    result = sync_catalog(CATALOG_DIR, store)
    assert len(result["approved"]) == 60
    assert result["rejected"] == []
    agents = store.list_agents()
    assert len(agents) == 60
    assert len({a["metadata"]["category_id"] for a in agents}) == 10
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


def test_sqlite_event_bus_durability_replay_and_backpressure(tmp_path: Path) -> None:
    db_path = tmp_path / "bus.db"
    bus1 = SQLiteEventBus(db_path, max_pending=2)
    bus1.publish("argus.events.raw", "f1", {"event_id": "m1"})
    bus1.publish("argus.events.raw", "f1", {"event_id": "m2"})
    with pytest.raises(BusBackpressureError):
        bus1.publish("argus.events.raw", "f1", {"event_id": "m3"})
    bus1.close()

    # Reopen from disk -> messages survive restart
    bus2 = SQLiteEventBus(db_path, max_pending=5)
    batch = bus2.consume("argus.events.raw", "cg-1", "w1", count=10)
    assert [m.payload["event_id"] for m in batch] == ["m1", "m2"]
    for m in batch:
        bus2.ack("argus.events.raw", "cg-1", m.msg_id)
    assert bus2.pending_count("argus.events.raw", "cg-1") == 0

    # Replay from offset 0
    bus2.seek_group("argus.events.raw", "cg-1", 0)
    replay = bus2.consume("argus.events.raw", "cg-1", "w1", count=10)
    assert [m.payload["event_id"] for m in replay] == ["m1", "m2"]
    bus2.close()


def test_embedded_graph_store_persistence_and_khop(tmp_path: Path) -> None:
    gdb = tmp_path / "graph.db"
    now = datetime.now(UTC)
    g1 = EmbeddedGraphStore(gdb)
    g1.upsert_node(
        GraphNode(
            node_id="n1", node_kind="Entity", entity_type="person", label="person:1",
            feed_id="f1", site_id="s1", first_seen=now, last_seen=now, confidence=0.9, source_agent="a1"
        )
    )
    g1.upsert_node(
        GraphNode(
            node_id="n2", node_kind="Zone", label="dock",
            feed_id="f1", site_id="s1", first_seen=now, last_seen=now, confidence=1.0, source_agent="a1"
        )
    )
    g1.upsert_edge(
        GraphEdge(
            edge_id="e1", src_id="n1", dst_id="n2", rel_type="ENTERED", relation="entered",
            t_start=now, t_end=now, confidence=0.9, observed_or_inferred="observed",
            basis_type="spatial", basis="spatial:zone_containment", source_system="rule",
            clip_uri="s3://argus-evidence/c1.mp4",
        )
    )
    g1.close()

    # Reopen from disk -> graph survives restart and k-hop works via NetworkX
    g2 = EmbeddedGraphStore(gdb)
    ego = g2.k_hop_neighbors("n1", hops=1)
    assert len(ego["nodes"]) == 2
    assert len(ego["edges"]) == 1
    g2.close()


def test_local_vector_store_and_duckdb_analytics(tmp_path: Path) -> None:
    vec_store = LocalVectorStore(tmp_path / "vec.db", dim=4)
    vec_store.upsert("item-1", "test", [1.0, 0.0, 0.0, 0.0], {"label": "forklift"})
    vec_store.upsert("item-2", "test", [0.0, 1.0, 0.0, 0.0], {"label": "person"})
    hits = vec_store.search("test", [0.9, 0.1, 0.0, 0.0], top_k=1)
    assert hits[0]["item_id"] == "item-1"
    vec_store.close()

    store = StateStore(tmp_path / "state.db")
    now = datetime.now(UTC)
    store.insert_event(
        EventV1(
            site_id="s1", feed_id="f1", agent_id="person-tracker-core",
            event_type="person_detected", severity="info",
            timestamp_start=now, timestamp_end=now, confidence=0.88,
            evidence=EvidenceRef(clip_id="c1", clip_uri="s3://argus-evidence/c1.mp4"),
            provenance=EventProvenance(model_id="cpu-hog-motion", model_version="1.0.0"),
        )
    )
    summary = store.analytical_event_summary("s1")
    assert summary[0]["event_count"] == 1
    store.close()
