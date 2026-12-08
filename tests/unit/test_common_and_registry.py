"""Unit tests for argus_common schemas, GraphStore, LocalObjectStore, and StateStore."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from argus_common.schemas import AnalysisRunRecord, GraphEdge, GraphNode
from argus_common.storage import EmbeddedGraphStore, LocalObjectStore, StateStore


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


def test_embedded_graph_store_persistence_and_delete_run(tmp_path: Path) -> None:
    gdb = tmp_path / "graph.db"
    now = datetime.now(UTC)
    g1 = EmbeddedGraphStore(gdb)
    g1.upsert_node(
        GraphNode(
            node_id="run-1:n1", run_id="run-1", node_kind="Entity", entity_type="person", label="person:1",
            feed_id="f1", site_id="s1", first_seen=now, last_seen=now, confidence=0.9, source_agent="yolox-s-coco",
        )
    )
    g1.upsert_node(
        GraphNode(
            node_id="run-1:n2", run_id="run-1", node_kind="Zone", label="dock",
            feed_id="f1", site_id="s1", first_seen=now, last_seen=now, confidence=1.0, source_agent="geometry",
        )
    )
    g1.upsert_edge(
        GraphEdge(
            edge_id="run-1:e1", run_id="run-1", src_id="run-1:n1", dst_id="run-1:n2",
            rel_type="ENTERED", relation="entered", t_start=now, t_end=now, confidence=0.9,
            observed_or_inferred="observed", basis_type="spatial", basis="spatial:zone_containment",
            source_system="rule", clip_uri="s3://argus-evidence/c1.mp4",
        )
    )
    g1.close()

    g2 = EmbeddedGraphStore(gdb)
    sub = g2.query_subgraph(run_id="run-1", limit=50)
    assert len(sub["nodes"]) == 2
    assert len(sub["edges"]) == 1
    assert g2.delete_run("run-1") >= 3
    assert g2.query_subgraph(run_id="run-1")["nodes"] == []
    g2.close()


def test_state_store_analysis_runs_roundtrip_and_delete(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.db")
    rec = AnalysisRunRecord(
        run_id="run-abc",
        feed_id="f1",
        site_id="s1",
        source_name="clip.mp4",
        duration_sec=5.5,
        fps=10.0,
        frames_analyzed=55,
        summary_text="1 person walked past 1 parked car.",
        entity_count=2,
        edge_count=1,
    )
    store.upsert_analysis_run(rec)
    loaded = store.get_analysis_run("run-abc")
    assert loaded is not None
    assert loaded.summary_text == rec.summary_text
    assert len(store.list_analysis_runs()) == 1
    assert store.delete_analysis_run("run-abc") is True
    assert store.get_analysis_run("run-abc") is None
    store.close()
