"""FastAPI router for graph subgraph, events, and grounded NL/summary queries."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from urllib.parse import quote

import networkx as nx
from argus_common.schemas import AuditLogRecord
from argus_common.storage import GraphStore, StateStore
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from services.inference_worker.vlm_client import VLMProvider


class NLQueryRequest(BaseModel):
    question: str
    site_id: str | None = None
    feed_id: str | None = None
    run_id: str | None = None


def enrich_subgraph_louvain(sub: dict[str, Any]) -> dict[str, Any]:
    """Attach NetworkX Louvain community IDs, degree, and clip counts to subgraph response."""
    ug = nx.Graph()
    deg_map: dict[str, int] = {}
    clips_by_node: dict[str, set[str]] = {}
    for n in sub.get("nodes", []):
        nid = n["node_id"]
        ug.add_node(nid)
        deg_map[nid] = 0
        clips_by_node[nid] = set()
    for e in sub.get("edges", []):
        s, d = e["src_id"], e["dst_id"]
        if s in deg_map and d in deg_map:
            w = float(e.get("confidence", 0.5))
            if ug.has_edge(s, d):
                ug[s][d]["weight"] = max(ug[s][d]["weight"], w)
            else:
                ug.add_edge(s, d, weight=w)
            deg_map[s] = deg_map.get(s, 0) + 1
            deg_map[d] = deg_map.get(d, 0) + 1
            if e.get("clip_uri"):
                clips_by_node[s].add(e["clip_uri"])
                clips_by_node[d].add(e["clip_uri"])

    node_comm: dict[str, int] = {}
    communities_meta: list[dict[str, Any]] = []
    if ug.number_of_nodes() > 0:
        try:
            comms = nx.community.louvain_communities(ug, weight="weight", seed=42)
            sorted_comms = sorted(comms, key=lambda c: (-len(c), min(c)))
        except (nx.NetworkXError, ValueError, ZeroDivisionError):
            sorted_comms = [{nid} for nid in ug.nodes()]
        for cid, members in enumerate(sorted_comms):
            communities_meta.append({"community_id": cid, "size": len(members)})
            for nid in members:
                node_comm[nid] = cid

    for n in sub.get("nodes", []):
        nid = n["node_id"]
        n["community_id"] = node_comm.get(nid, 0)
        n["degree"] = deg_map.get(nid, 0)
        n["clip_count"] = len(clips_by_node.get(nid, set()))

    sub["communities"] = communities_meta
    return sub


def create_query_router(
    store: StateStore,
    graph_store: GraphStore,
    vlm: VLMProvider | None = None,
    require_auth: Any = None,
    legacy_agent_mode: bool = False,
    vlm_getter: Any = None,
) -> APIRouter:
    """Create Query Service router mounted by Gateway or standalone service."""
    deps = [Depends(require_auth)] if require_auth is not None else []
    router = APIRouter(prefix="/api/v1", tags=["query"], dependencies=deps)

    @router.get("/graph/subgraph")
    def get_subgraph(
        request: Request,
        site_id: str | None = None,
        feed_id: str | None = None,
        run_id: str | None = None,
        min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        include_reid: bool = False,
        include_demo: bool = False,
        limit: int = Query(default=250, ge=1, le=1000),
    ) -> dict[str, Any]:
        caller = getattr(request.state, "caller", {"role": "admin", "sub": "local"})
        role = str(caller.get("role", "viewer")) if isinstance(caller, dict) else "viewer"
        if include_reid and role not in {"analyst_reid", "admin"}:
            raise HTTPException(
                status_code=403,
                detail="Cross-camera Re-ID identity links require 'analyst_reid' or 'admin' role.",
            )
        if not legacy_agent_mode and not run_id and not include_demo:
            return {"nodes": [], "edges": [], "communities": []}
        sub = graph_store.query_subgraph(
            site_id=site_id,
            feed_id=feed_id,
            run_id=run_id,
            min_confidence=min_confidence,
            window_start=window_start,
            window_end=window_end,
            limit=limit,
        )
        if not include_reid:
            sub["edges"] = [e for e in sub["edges"] if e.get("basis_type") != "identity"]
        else:
            id_edges = [e for e in sub["edges"] if e.get("basis_type") == "identity"]
            if id_edges:
                actor = f"{caller.get('sub', 'user')}:{role}" if isinstance(caller, dict) else role
                store.append_audit_log(
                    AuditLogRecord(
                        actor_id=actor,
                        action="reid_edges_queried",
                        resource_type="graph",
                        resource_id=site_id or "all",
                        details={"identity_edge_count": len(id_edges)},
                    )
                )

        return enrich_subgraph_louvain(sub)

    @router.get("/events")
    def list_events(feed_id: str | None = None, limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
        return [e.model_dump(mode="json") for e in store.list_events(feed_id=feed_id, limit=limit)]

    @router.post("/query/nl")
    def query_nl(req: NLQueryRequest) -> dict[str, Any]:
        """Grounded NL query over stored events and graph relationships with detection/prediction split."""
        events = store.list_events(feed_id=req.feed_id, limit=300)
        if req.site_id:
            events = [e for e in events if e.site_id == req.site_id]
        tokens = [t.lower().strip("?.,!") for t in req.question.split() if len(t.strip("?.,!")) > 2]
        matched = [
            e
            for e in events
            if not tokens
            or any(
                tok in e.event_type.lower()
                or tok in e.feed_id.lower()
                or tok in e.agent_id.lower()
                or tok in e.claim_kind.lower()
                or any(tok in z.lower() for z in e.zone_ids)
                for tok in tokens
            )
        ][:20]

        sub = graph_store.query_subgraph(
            site_id=req.site_id, feed_id=req.feed_id, run_id=req.run_id, min_confidence=0.0, limit=250
        )
        matched_edges = [
            edge
            for edge in sub["edges"]
            if edge.get("basis_type") != "identity"
            and (
                not tokens
                or any(
                    tok in edge["rel_type"].lower()
                    or tok in edge["basis"].lower()
                    or tok in edge["src_id"].lower()
                    or tok in edge["dst_id"].lower()
                    for tok in tokens
                )
            )
        ][:15]
        matched_nodes = [
            n
            for n in sub.get("nodes", [])
            if not tokens
            or any(tok in str(n.get("label", "")).lower() or tok in str(n.get("entity_type", "")).lower() for tok in tokens)
        ]

        def _fmt_ev(e: Any) -> dict[str, Any]:
            return {
                "event_id": e.event_id,
                "feed_id": e.feed_id,
                "agent_id": e.agent_id,
                "event_type": e.event_type,
                "claim_kind": e.claim_kind,
                "label_badge": "PREDICTION" if e.claim_kind == "prediction" else "DETECTION",
                "severity": e.severity,
                "confidence": e.confidence,
                "timestamp": e.timestamp_start.isoformat(),
                "clip_uri": e.evidence.clip_uri,
                "clip_url": f"/api/v1/evidence/clips?uri={quote(e.evidence.clip_uri, safe='')}",
            }

        detections = [_fmt_ev(e) for e in matched if e.claim_kind == "detection"]
        predictions = [_fmt_ev(e) for e in matched if e.claim_kind == "prediction"]
        citations = detections + predictions

        runs = store.list_analysis_runs(include_demo=False, limit=10)
        run_rec = next((r for r in runs if (req.run_id and r.run_id == req.run_id) or (req.feed_id and r.feed_id == req.feed_id)), runs[0] if runs else None)

        active_vlm = vlm_getter() if vlm_getter is not None else vlm
        if active_vlm is not None and active_vlm.status().get("mode") != "none":
            answer = active_vlm.answer_nl_query(req.question, detections, predictions, matched_edges)
        elif run_rec is not None and not detections:
            answer = (
                f"{run_rec.summary_text} Matched {len(matched_nodes)} entity node(s) and "
                f"{len(matched_edges)} geometric relationship edge(s) for '{req.question}'."
            )
        else:
            answer = (
                f"Found {len(detections)} observed detection(s), {len(predictions)} labeled prediction(s), "
                f"and {len(matched_edges)} graph relationship(s)."
            )

        return {
            "question": req.question,
            "answer": answer,
            "detections": detections,
            "predictions": predictions,
            "graph_edges": matched_edges,
            "matched_nodes": matched_nodes,
            "citations": citations,
        }

    return router
