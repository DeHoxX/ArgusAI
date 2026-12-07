"""FastAPI router for graph subgraph, events, and grounded NL/summary queries."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from argus_common.schemas import AuditLogRecord
from argus_common.storage import GraphStore, StateStore
from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel


class NLQueryRequest(BaseModel):
    question: str
    site_id: str | None = None
    feed_id: str | None = None


def create_query_router(store: StateStore, graph_store: GraphStore) -> APIRouter:
    """Create Query Service router mounted by Gateway or standalone service."""
    router = APIRouter(prefix="/api/v1", tags=["query"])

    @router.get("/graph/subgraph")
    def get_subgraph(
        site_id: str | None = None,
        feed_id: str | None = None,
        min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        include_reid: bool = False,
        x_argus_role: str = Header(default="operator"),
        limit: int = Query(default=250, ge=1, le=1000),
    ) -> dict[str, Any]:
        if include_reid and x_argus_role not in {"analyst_reid", "admin"}:
            raise HTTPException(
                status_code=403,
                detail="Cross-camera Re-ID identity links require 'analyst_reid' or 'admin' role.",
            )
        sub = graph_store.query_subgraph(
            site_id=site_id,
            feed_id=feed_id,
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
                store.append_audit_log(
                    AuditLogRecord(
                        actor_id=f"role:{x_argus_role}",
                        action="reid_edges_queried",
                        resource_type="graph",
                        resource_id=site_id or "all",
                        details={"identity_edge_count": len(id_edges)},
                    )
                )
        return sub

    @router.get("/events")
    def list_events(feed_id: str | None = None, limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
        return [e.model_dump(mode="json") for e in store.list_events(feed_id=feed_id, limit=limit)]

    @router.post("/query/nl")
    def query_nl(req: NLQueryRequest) -> dict[str, Any]:
        """Phase 1 grounded keyword/timeline query over stored events and graph."""
        events = store.list_events(feed_id=req.feed_id, limit=200)
        if req.site_id:
            events = [e for e in events if e.site_id == req.site_id]
        tokens = [t.lower() for t in req.question.split() if len(t) > 2]
        matched = [
            e
            for e in events
            if not tokens
            or any(
                tok in e.event_type.lower()
                or tok in e.feed_id.lower()
                or tok in e.agent_id.lower()
                or any(tok in z.lower() for z in e.zone_ids)
                for tok in tokens
            )
        ][:15]
        return {
            "question": req.question,
            "answer": (
                f"Found {len(matched)} matching event(s) grounded in Timescale/SQLite event store."
                if matched
                else "No matching events found for the specified query window."
            ),
            "citations": [
                {
                    "event_id": e.event_id,
                    "feed_id": e.feed_id,
                    "event_type": e.event_type,
                    "claim_kind": e.claim_kind,
                    "severity": e.severity,
                    "timestamp": e.timestamp_start.isoformat(),
                    "clip_uri": e.evidence.clip_uri,
                }
                for e in matched
            ],
        }

    return router
