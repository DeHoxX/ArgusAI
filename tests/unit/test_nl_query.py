"""Tests for grounded NL query over run-isolated summary and graph entities/edges."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from argus_common.config import ArgusSettings
from argus_common.schemas import AnalysisRunRecord, GraphEdge, GraphNode
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_nl_query_cites_run_summary_and_graph_edges(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "nl_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu"),
    )
    now = datetime.now(UTC)
    run_id = "run-nl-01"
    rt.graph_store.upsert_node(
        GraphNode(
            node_id=f"{run_id}:track:Person-1",
            run_id=run_id,
            node_kind="Entity",
            entity_type="person",
            label="Person-1",
            feed_id="cam-1",
            site_id="s1",
            track_id="Person-1",
            first_seen=now,
            last_seen=now,
            confidence=0.9,
            source_agent="yolox-s-coco",
        )
    )
    rt.graph_store.upsert_node(
        GraphNode(
            node_id=f"{run_id}:track:Car-1",
            run_id=run_id,
            node_kind="Entity",
            entity_type="car",
            label="Car-1",
            feed_id="cam-1",
            site_id="s1",
            track_id="Car-1",
            first_seen=now,
            last_seen=now,
            confidence=0.92,
            source_agent="yolox-s-coco",
        )
    )
    rt.graph_store.upsert_edge(
        GraphEdge(
            edge_id=f"{run_id}:edge:1",
            run_id=run_id,
            src_id=f"{run_id}:track:Person-1",
            dst_id=f"{run_id}:track:Car-1",
            rel_type="NEAR",
            relation="near",
            t_start=now,
            t_end=now,
            duration_sec=2.5,
            confidence=0.88,
            observed_or_inferred="observed",
            basis_type="spatial",
            basis="min_center_dist=0.14 norm (~2.5s)",
            source_system="geometry",
            clip_uri="s3://argus-evidence/c1.mp4",
        )
    )
    rt.store.upsert_analysis_run(
        AnalysisRunRecord(
            run_id=run_id,
            feed_id="cam-1",
            site_id="s1",
            source_name="driveway.mp4",
            summary_text="Person-1 walked near Car-1 for 2.5s.",
            entity_count=2,
            edge_count=1,
        )
    )

    client = TestClient(create_app(rt))
    resp = client.post(
        "/api/v1/query/nl",
        json={"question": "person near car", "run_id": run_id},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "Person-1 walked near Car-1" in body["answer"]
    assert len(body["graph_edges"]) >= 1
    assert len(body["matched_nodes"]) >= 1
