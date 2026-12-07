"""Graph Builder: converts EventV1 into nodes & deterministic basis-backed edges."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime

from argus_common.bus import EventBus
from argus_common.observability import get_logger
from argus_common.schemas import EntityDetection, EventV1, GraphEdge, GraphNode
from argus_common.storage import GraphStore

logger = get_logger("argus.graph_builder")


def _edge_id(src: str, rel: str, dst: str, basis_type: str, ts: datetime, bucket_sec: int = 10) -> str:
    bucket = int(ts.timestamp()) // max(bucket_sec, 1)
    raw = f"{src}|{rel}|{dst}|{basis_type}|{bucket}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _dist(a: EntityDetection, b: EntityDetection) -> float:
    ax = 0.5 * (a.bbox_norm[0] + a.bbox_norm[2])
    ay = 0.5 * (a.bbox_norm[1] + a.bbox_norm[3])
    bx = 0.5 * (b.bbox_norm[0] + b.bbox_norm[2])
    by = 0.5 * (b.bbox_norm[1] + b.bbox_norm[3])
    return math.hypot(ax - bx, ay - by)


class GraphBuilder:
    """Consumer group cg-graph-builder writing nodes and provenance edges to GraphStore."""

    TOPICS = ("argus.events.raw", "argus.events.enriched")
    GROUP = "cg-graph-builder"

    def __init__(self, bus: EventBus, graph_store: GraphStore) -> None:
        self.bus = bus
        self.graph_store = graph_store
        self._last_seen_in_feed: dict[str, list[tuple[str, datetime, str]]] = {}

    def drain_once(self, max_per_topic: int = 200) -> int:
        processed = 0
        for topic in self.TOPICS:
            msgs = self.bus.consume(topic, self.GROUP, "graph-1", count=max_per_topic)
            for msg in msgs:
                ev = EventV1.model_validate(msg.payload)
                self.process_event(ev)
                self.bus.ack(topic, self.GROUP, msg.msg_id)
                processed += 1
        return processed

    def process_event(self, ev: EventV1) -> None:
        """Build Entity/Zone/Event nodes and deterministic edges for a single EventV1."""
        # 1. Upsert Entity nodes
        for ent in ev.entities:
            self.graph_store.upsert_node(
                GraphNode(
                    node_id=ent.entity_key,
                    node_kind="Entity",
                    entity_type=ent.label,
                    label=f"{ent.label}:{ent.track_id}",
                    feed_id=ev.feed_id,
                    site_id=ev.site_id,
                    track_id=ent.track_id,
                    first_seen=ev.timestamp_start,
                    last_seen=ev.timestamp_end,
                    confidence=ent.confidence,
                    source_agent=ev.agent_id,
                    properties={"attributes": ent.attributes, "bbox_norm": ent.bbox_norm},
                )
            )

        # 2. Upsert Zone nodes & deterministic spatial ENTERED edges
        for zid in ev.zone_ids:
            zone_node_id = f"{ev.feed_id}:zone:{zid}"
            self.graph_store.upsert_node(
                GraphNode(
                    node_id=zone_node_id,
                    node_kind="Zone",
                    label=zid,
                    feed_id=ev.feed_id,
                    site_id=ev.site_id,
                    zone_id=zid,
                    first_seen=ev.timestamp_start,
                    last_seen=ev.timestamp_end,
                    confidence=1.0,
                    source_agent="registry.zones",
                )
            )
            for ent in ev.entities:
                self.graph_store.upsert_edge(
                    GraphEdge(
                        edge_id=_edge_id(ent.entity_key, "ENTERED", zone_node_id, "spatial", ev.timestamp_start),
                        src_id=ent.entity_key,
                        dst_id=zone_node_id,
                        rel_type="ENTERED",
                        relation="entered_zone",
                        t_start=ev.timestamp_start,
                        t_end=ev.timestamp_end,
                        confidence=ent.confidence,
                        observed_or_inferred="observed",
                        basis_type="spatial",
                        basis=f"spatial:zone_containment(zone={zid},rule={ev.provenance.rule_id})",
                        source_system=ev.provenance.rule_id,
                        clip_uri=ev.evidence.clip_uri,
                        frame_offset_ms=ev.evidence.frame_offset_ms,
                    )
                )

        # 3. Spatial NEAR / interaction edges between co-located entities in the same event
        if len(ev.entities) >= 2:
            for i in range(len(ev.entities)):
                for j in range(i + 1, len(ev.entities)):
                    a, b = ev.entities[i], ev.entities[j]
                    d = _dist(a, b)
                    if d <= 0.25:
                        basis_type = "interaction" if ev.event_type == "incident_verified" else "spatial"
                        rel = "INTERACTED_WITH" if basis_type == "interaction" else "NEAR"
                        self.graph_store.upsert_edge(
                            GraphEdge(
                                edge_id=_edge_id(a.entity_key, rel, b.entity_key, basis_type, ev.timestamp_start),
                                src_id=a.entity_key,
                                dst_id=b.entity_key,
                                rel_type=rel,
                                relation=rel.lower(),
                                t_start=ev.timestamp_start,
                                t_end=ev.timestamp_end,
                                confidence=round(min(a.confidence, b.confidence, ev.confidence), 3),
                                observed_or_inferred="observed" if ev.claim_kind == "detection" else "inferred",
                                basis_type=basis_type,  # type: ignore[arg-type]
                                basis=f"{basis_type}:bbox_proximity(dist={d:.3f},rule={ev.provenance.rule_id})",
                                source_system=f"{ev.agent_id}@{ev.provenance.model_id}",
                                clip_uri=ev.evidence.clip_uri,
                                frame_offset_ms=ev.evidence.frame_offset_ms,
                            )
                        )

        # 4. Event node & agent_output INVOLVED_IN edges for notable events
        if ev.severity in {"low", "medium", "high", "critical"} or ev.event_type in {"incident_verified", "trailer_id_read"}:
            self.graph_store.upsert_node(
                GraphNode(
                    node_id=ev.event_id,
                    node_kind="Event",
                    label=ev.event_type,
                    feed_id=ev.feed_id,
                    site_id=ev.site_id,
                    first_seen=ev.timestamp_start,
                    last_seen=ev.timestamp_end,
                    confidence=ev.confidence,
                    source_agent=ev.agent_id,
                    properties={
                        "severity": ev.severity,
                        "claim_kind": ev.claim_kind,
                        "clip_uri": ev.evidence.clip_uri,
                        "metadata": ev.metadata,
                    },
                )
            )
            for ent in ev.entities:
                self.graph_store.upsert_edge(
                    GraphEdge(
                        edge_id=_edge_id(ent.entity_key, "INVOLVED_IN", ev.event_id, "agent_output", ev.timestamp_start),
                        src_id=ent.entity_key,
                        dst_id=ev.event_id,
                        rel_type="INVOLVED_IN",
                        relation="involved_in",
                        t_start=ev.timestamp_start,
                        t_end=ev.timestamp_end,
                        confidence=ev.confidence,
                        observed_or_inferred="observed" if ev.claim_kind == "detection" else "inferred",
                        basis_type="agent_output",
                        basis=f"agent_output:{ev.agent_id}({ev.provenance.model_id}@{ev.provenance.model_version})",
                        source_system=ev.agent_id,
                        clip_uri=ev.evidence.clip_uri,
                        frame_offset_ms=ev.evidence.frame_offset_ms,
                    )
                )

            for zid in ev.zone_ids:
                zone_node_id = f"{ev.feed_id}:zone:{zid}"
                self.graph_store.upsert_edge(
                    GraphEdge(
                        edge_id=_edge_id(ev.event_id, "OCCURRED_IN", zone_node_id, "spatial", ev.timestamp_start),
                        src_id=ev.event_id,
                        dst_id=zone_node_id,
                        rel_type="OCCURRED_IN",
                        relation="occurred_in",
                        t_start=ev.timestamp_start,
                        t_end=ev.timestamp_end,
                        confidence=ev.confidence,
                        observed_or_inferred="observed",
                        basis_type="spatial",
                        basis=f"spatial:event_zone(zone={zid})",
                        source_system=ev.agent_id,
                        clip_uri=ev.evidence.clip_uri,
                        frame_offset_ms=ev.evidence.frame_offset_ms,
                    )
                )

        # 5. Temporal co-occurrence edge for abandoned object / sequential feed events
        recent = self._last_seen_in_feed.setdefault(ev.feed_id, [])
        if ev.event_type == "abandoned_object" and ev.entities:
            obj_key = ev.entities[0].entity_key
            for prev_key, prev_ts, prev_clip in reversed(recent):
                dt = (ev.timestamp_start - prev_ts).total_seconds()
                if 0 < dt <= 10.0 and ":person:" in prev_key:
                    self.graph_store.upsert_edge(
                        GraphEdge(
                            edge_id=_edge_id(prev_key, "LEFT_BEHIND", obj_key, "temporal", ev.timestamp_start),
                            src_id=prev_key,
                            dst_id=obj_key,
                            rel_type="LEFT_BEHIND",
                            relation="temporal_co_occurrence",
                            t_start=prev_ts,
                            t_end=ev.timestamp_end,
                            confidence=round(ev.confidence * 0.9, 3),
                            observed_or_inferred="inferred",
                            basis_type="temporal",
                            basis=f"temporal:owner_separation(dt_sec={dt:.1f})",
                            source_system="rule.temporal.v1",
                            clip_uri=ev.evidence.clip_uri or prev_clip,
                            frame_offset_ms=ev.evidence.frame_offset_ms,
                        )
                    )
                    break

        for ent in ev.entities:
            recent.append((ent.entity_key, ev.timestamp_end, ev.evidence.clip_uri))
        if len(recent) > 40:
            del recent[:-40]
