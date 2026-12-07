"""Graph Builder: semantic/relationship edges, window coalescing edge merger, and opt-in Re-ID."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from argus_common.bus import EventBus
from argus_common.observability import get_logger
from argus_common.schemas import EntityDetection, EventV1, GraphEdge, GraphNode
from argus_common.storage import GraphStore, LocalVectorStore

logger = get_logger("argus.graph_builder")


def _dist(a: EntityDetection, b: EntityDetection) -> float:
    ax = 0.5 * (a.bbox_norm[0] + a.bbox_norm[2])
    ay = 0.5 * (a.bbox_norm[1] + a.bbox_norm[3])
    bx = 0.5 * (b.bbox_norm[0] + b.bbox_norm[2])
    by = 0.5 * (b.bbox_norm[1] + b.bbox_norm[3])
    return math.hypot(ax - bx, ay - by)


def _iou(a: EntityDetection, b: EntityDetection) -> float:
    ax1, ay1, ax2, ay2 = a.bbox_norm
    bx1, by1, bx2, by2 = b.bbox_norm
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    aa = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    ab = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (aa + ab - inter + 1e-6)


class GraphBuilder:
    """Consumer group cg-graph-builder writing nodes, deterministic semantic edges, and merged windows."""

    TOPICS = ("argus.events.raw", "argus.events.enriched")
    GROUP = "cg-graph-builder"

    def __init__(
        self,
        bus: EventBus,
        graph_store: GraphStore,
        merge_gap_sec: float = 15.0,
        vector_store: LocalVectorStore | None = None,
    ) -> None:
        self.bus = bus
        self.graph_store = graph_store
        self.merge_gap_sec = merge_gap_sec
        self.vector_store = vector_store
        self._last_seen_in_feed: dict[str, list[tuple[str, datetime, str]]] = {}
        # Active coalescing edge windows: (src, rel, dst, basis_type) -> (edge_id, last_t_end)
        self._active_edge_windows: dict[tuple[str, str, str, str], tuple[str, datetime]] = {}
        self.raw_edge_updates = 0
        self.merged_edge_count = 0

    def _coalesced_edge_id(
        self, src: str, rel: str, dst: str, basis_type: str, ts: datetime
    ) -> str:
        key = (src, rel, dst, basis_type)
        prev = self._active_edge_windows.get(key)
        if prev is not None:
            prev_id, prev_end = prev
            if abs((ts - prev_end).total_seconds()) <= self.merge_gap_sec:
                self._active_edge_windows[key] = (prev_id, max(prev_end, ts))
                return prev_id
        raw = f"{src}|{rel}|{dst}|{basis_type}|{ts.isoformat()}"
        eid = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        self._active_edge_windows[key] = (eid, ts)
        self.merged_edge_count += 1
        return eid

    def _emit_edge(self, edge: GraphEdge) -> None:
        self.raw_edge_updates += 1
        self.graph_store.upsert_edge(edge)

    def drain_once(
        self, max_per_topic: int = 200, reid_site_ids: set[str] | None = None
    ) -> int:
        processed = 0
        allowed_sites = reid_site_ids or set()
        for topic in self.TOPICS:
            msgs = self.bus.consume(topic, self.GROUP, "graph-1", count=max_per_topic)
            for msg in msgs:
                ev = EventV1.model_validate(msg.payload)
                self.process_event(ev, reid_opt_in=(ev.site_id in allowed_sites))
                self.bus.ack(topic, self.GROUP, msg.msg_id)
                processed += 1
        return processed

    def process_event(self, ev: EventV1, reid_opt_in: bool = False) -> None:
        """Build Entity/Zone/Event nodes and deterministic spatial/temporal/semantic/agent edges."""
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

        # Zone nodes & spatial ENTERED edges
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
                self._emit_edge(
                    GraphEdge(
                        edge_id=self._coalesced_edge_id(
                            ent.entity_key, "ENTERED", zone_node_id, "spatial", ev.timestamp_start
                        ),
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

        # Semantic & spatial relationships between co-located entities
        if len(ev.entities) >= 2:
            for i in range(len(ev.entities)):
                for j in range(i + 1, len(ev.entities)):
                    a, b = ev.entities[i], ev.entities[j]
                    d = _dist(a, b)
                    overlap = _iou(a, b)
                    labels = {a.label, b.label}

                    if labels == {"person", "forklift"} and overlap >= 0.08:
                        p_ent = a if a.label == "person" else b
                        v_ent = b if b.label == "forklift" else a
                        self._emit_edge(
                            GraphEdge(
                                edge_id=self._coalesced_edge_id(
                                    p_ent.entity_key, "OPERATING", v_ent.entity_key, "interaction", ev.timestamp_start
                                ),
                                src_id=p_ent.entity_key,
                                dst_id=v_ent.entity_key,
                                rel_type="OPERATING",
                                relation="operating_vehicle",
                                t_start=ev.timestamp_start,
                                t_end=ev.timestamp_end,
                                confidence=round(min(p_ent.confidence, v_ent.confidence), 3),
                                observed_or_inferred="inferred",
                                basis_type="interaction",
                                basis=f"interaction:bbox_overlap_operating(iou={overlap:.2f},dist={d:.3f})",
                                source_system="rule.interaction.operating.v1",
                                clip_uri=ev.evidence.clip_uri,
                                frame_offset_ms=ev.evidence.frame_offset_ms,
                            )
                        )
                    elif labels == {"person", "object"} and d <= 0.14:
                        p_ent = a if a.label == "person" else b
                        o_ent = b if b.label == "object" else a
                        self._emit_edge(
                            GraphEdge(
                                edge_id=self._coalesced_edge_id(
                                    p_ent.entity_key, "CARRYING", o_ent.entity_key, "interaction", ev.timestamp_start
                                ),
                                src_id=p_ent.entity_key,
                                dst_id=o_ent.entity_key,
                                rel_type="CARRYING",
                                relation="carrying_object",
                                t_start=ev.timestamp_start,
                                t_end=ev.timestamp_end,
                                confidence=round(min(p_ent.confidence, o_ent.confidence), 3),
                                observed_or_inferred="inferred",
                                basis_type="interaction",
                                basis=f"interaction:person_object_co_motion(dist={d:.3f})",
                                source_system="rule.interaction.carrying.v1",
                                clip_uri=ev.evidence.clip_uri,
                                frame_offset_ms=ev.evidence.frame_offset_ms,
                            )
                        )

                    if d <= 0.25:
                        basis_type = (
                            "interaction"
                            if ev.event_type in {"incident_verified", "package_handover"}
                            else "spatial"
                        )
                        rel = (
                            "HANDOVER"
                            if ev.event_type == "package_handover"
                            else ("INTERACTED_WITH" if basis_type == "interaction" else "NEAR")
                        )
                        self._emit_edge(
                            GraphEdge(
                                edge_id=self._coalesced_edge_id(
                                    a.entity_key, rel, b.entity_key, basis_type, ev.timestamp_start
                                ),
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

        # Event node & agent_output INVOLVED_IN edges
        if ev.severity in {"low", "medium", "high", "critical"} or ev.event_type in {
            "incident_verified",
            "trailer_id_read",
            "package_handover",
        }:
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
                self._emit_edge(
                    GraphEdge(
                        edge_id=self._coalesced_edge_id(
                            ent.entity_key, "INVOLVED_IN", ev.event_id, "agent_output", ev.timestamp_start
                        ),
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
                self._emit_edge(
                    GraphEdge(
                        edge_id=self._coalesced_edge_id(
                            ev.event_id, "OCCURRED_IN", zone_node_id, "spatial", ev.timestamp_start
                        ),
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

        # Temporal co-occurrence edge for abandoned object
        recent = self._last_seen_in_feed.setdefault(ev.feed_id, [])
        if ev.event_type == "abandoned_object" and ev.entities:
            obj_key = ev.entities[0].entity_key
            for prev_key, prev_ts, prev_clip in reversed(recent):
                dt = (ev.timestamp_start - prev_ts).total_seconds()
                if 0 < dt <= 10.0 and ":person:" in prev_key:
                    self._emit_edge(
                        GraphEdge(
                            edge_id=self._coalesced_edge_id(
                                prev_key, "LEFT_BEHIND", obj_key, "temporal", ev.timestamp_start
                            ),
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

        # Opt-in cross-camera Re-ID linking ONLY when site reid_opt_in=True
        if reid_opt_in and self.vector_store is not None:
            self._link_reid_candidates(ev)

        for ent in ev.entities:
            recent.append((ent.entity_key, ev.timestamp_end, ev.evidence.clip_uri))
        if len(recent) > 40:
            del recent[:-40]

    def _link_reid_candidates(self, ev: EventV1, min_similarity: float = 0.85, max_dt_sec: float = 300.0) -> None:
        """Link anonymous tracks across cameras at the same opt-in site (always inferred/identity)."""
        assert self.vector_store is not None
        ns = f"reid:{ev.site_id}"
        for ent in ev.entities:
            emb_raw = ent.attributes.get("reid_embedding")
            if not isinstance(emb_raw, list) or len(emb_raw) == 0:
                continue
            vec = np.asarray(emb_raw, dtype=np.float32).tolist()
            hits = self.vector_store.search(ns, vec, top_k=5)
            for hit in hits:
                other_key = hit["item_id"]
                meta: dict[str, Any] = hit["metadata"]
                if other_key == ent.entity_key or meta.get("feed_id") == ev.feed_id:
                    continue
                if meta.get("label") != ent.label:
                    continue
                other_ts = datetime.fromisoformat(meta["ts"])
                dt = abs((ev.timestamp_start - other_ts).total_seconds())
                if hit["score"] >= min_similarity and dt <= max_dt_sec:
                    self._emit_edge(
                        GraphEdge(
                            edge_id=self._coalesced_edge_id(
                                other_key, "SAME_ENTITY_AS", ent.entity_key, "identity", ev.timestamp_start
                            ),
                            src_id=other_key,
                            dst_id=ent.entity_key,
                            rel_type="SAME_ENTITY_AS",
                            relation="same_entity_as",
                            t_start=min(other_ts, ev.timestamp_start),
                            t_end=max(other_ts, ev.timestamp_end),
                            confidence=float(hit["score"]),
                            observed_or_inferred="inferred",
                            basis_type="identity",
                            basis=f"identity:osnet-reid-local(cos={hit['score']:.3f},dt={dt:.1f}s)",
                            source_system="osnet-reid-local",
                            clip_uri=ev.evidence.clip_uri,
                            frame_offset_ms=ev.evidence.frame_offset_ms,
                        )
                    )
            self.vector_store.upsert(
                ent.entity_key,
                ns,
                vec,
                {
                    "feed_id": ev.feed_id,
                    "label": ent.label,
                    "ts": ev.timestamp_end.isoformat(),
                },
            )

    def prune_window_cache(self, older_than: datetime) -> int:
        """Remove expired edge coalescing entries for long-running memory hygiene."""
        expired = [k for k, (_eid, t_end) in self._active_edge_windows.items() if t_end < older_than - timedelta(seconds=self.merge_gap_sec)]
        for k in expired:
            del self._active_edge_windows[k]
        return len(expired)
