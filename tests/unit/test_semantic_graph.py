"""Tests for Item 7 semantic edges (OPERATING, CARRYING, LEFT_BEHIND) and edge window merger."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from argus_common.bus import InMemoryEventBus
from argus_common.schemas import EntityDetection, EventProvenance, EventV1, EvidenceRef
from argus_common.storage import InMemoryGraphStore
from services.graph_builder.builder import GraphBuilder


def test_semantic_edges_and_window_coalescing() -> None:
    bus = InMemoryEventBus()
    graph = InMemoryGraphStore()
    gb = GraphBuilder(bus, graph, merge_gap_sec=15.0)
    t0 = datetime.now(UTC)

    # 4 consecutive frames within 6 seconds: overlapping person + forklift -> single merged OPERATING edge
    for i in range(4):
        ts = t0 + timedelta(seconds=i * 2)
        ev = EventV1(
            site_id="s1",
            feed_id="f1",
            agent_id="forklift-person-near-miss",
            event_type="near_miss",
            severity="high",
            timestamp_start=ts,
            timestamp_end=ts,
            confidence=0.88,
            entities=[
                EntityDetection(
                    entity_key="f1:person:trk-p-1", track_id="trk-p-1", label="person",
                    bbox_norm=[0.40, 0.40, 0.52, 0.70], confidence=0.90,
                ),
                EntityDetection(
                    entity_key="f1:forklift:trk-f-1", track_id="trk-f-1", label="forklift",
                    bbox_norm=[0.38, 0.42, 0.58, 0.75], confidence=0.92,
                ),
            ],
            evidence=EvidenceRef(clip_id="c1", clip_uri="s3://argus-evidence/c1.mp4"),
            provenance=EventProvenance(model_id="rule-ttc-proximity", model_version="1.0.0", rule_id="spatial.ttc"),
        )
        gb.process_event(ev)

    sub = graph.query_subgraph(site_id="s1")
    operating_edges = [e for e in sub["edges"] if e["rel_type"] == "OPERATING"]
    assert len(operating_edges) == 1
    assert operating_edges[0]["basis_type"] == "interaction"
    assert operating_edges[0]["source_system"] == "rule.interaction.operating.v1"
    assert operating_edges[0]["t_start"] < operating_edges[0]["t_end"]
    assert gb.raw_edge_updates > gb.merged_edge_count

    # Person + object carrying followed by abandoned_object temporal LEFT_BEHIND
    t_carry = t0 + timedelta(seconds=20)
    gb.process_event(
        EventV1(
            site_id="s1", feed_id="f1", agent_id="person-tracker-core",
            event_type="person_detected", severity="info",
            timestamp_start=t_carry, timestamp_end=t_carry, confidence=0.85,
            entities=[
                EntityDetection(
                    entity_key="f1:person:trk-p-2", track_id="trk-p-2", label="person",
                    bbox_norm=[0.10, 0.20, 0.18, 0.50], confidence=0.88,
                ),
                EntityDetection(
                    entity_key="f1:object:trk-o-1", track_id="trk-o-1", label="object",
                    bbox_norm=[0.15, 0.30, 0.22, 0.45], confidence=0.82,
                ),
            ],
            evidence=EvidenceRef(clip_id="c2", clip_uri="s3://argus-evidence/c2.mp4"),
            provenance=EventProvenance(model_id="yolox-s-coco", model_version="2022nov", rule_id="tracker.iou"),
        )
    )
    t_left = t_carry + timedelta(seconds=4)
    gb.process_event(
        EventV1(
            site_id="s1", feed_id="f1", agent_id="abandoned-object-detector",
            event_type="abandoned_object", severity="medium",
            timestamp_start=t_left, timestamp_end=t_left, confidence=0.80,
            entities=[
                EntityDetection(
                    entity_key="f1:object:trk-o-1", track_id="trk-o-1", label="object",
                    bbox_norm=[0.15, 0.30, 0.22, 0.45], confidence=0.82,
                ),
            ],
            evidence=EvidenceRef(clip_id="c2", clip_uri="s3://argus-evidence/c2.mp4"),
            provenance=EventProvenance(model_id="yolox-s-coco", model_version="2022nov", rule_id="temporal.owner_separation"),
        )
    )
    sub2 = graph.query_subgraph(site_id="s1")
    rels = {e["rel_type"] for e in sub2["edges"]}
    assert "CARRYING" in rels
    assert "LEFT_BEHIND" in rels
