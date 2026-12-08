"""FastAPI router for graph subgraph and grounded NL/summary queries."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import networkx as nx
from argus_common.storage import GraphStore, StateStore
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel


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
    require_auth: Any = None,
) -> APIRouter:
    """Create Query Service router mounted by Gateway or standalone service."""
    deps = [Depends(require_auth)] if require_auth is not None else []
    router = APIRouter(prefix="/api/v1", tags=["query"], dependencies=deps)

    @router.get("/graph/subgraph")
    def get_subgraph(
        site_id: str | None = None,
        feed_id: str | None = None,
        run_id: str | None = None,
        min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        limit: int = Query(default=250, ge=1, le=1000),
    ) -> dict[str, Any]:
        if not run_id:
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
        return enrich_subgraph_louvain(sub)

    @router.post("/query/nl")
    def query_nl(req: NLQueryRequest) -> dict[str, Any]:
        """Grounded NL query over active run summary, tracked entities, and relationship edges."""
        tokens = [t.lower().strip("?.,!") for t in req.question.split() if len(t.strip("?.,!")) > 2]
        runs = store.list_analysis_runs(limit=20)
        run_rec = next(
            (r for r in runs if (req.run_id and r.run_id == req.run_id) or (req.feed_id and r.feed_id == req.feed_id)),
            runs[0] if runs else None,
        )
        target_run_id = req.run_id or (run_rec.run_id if run_rec else None)

        if target_run_id:
            sub = graph_store.query_subgraph(
                site_id=req.site_id, feed_id=req.feed_id, run_id=target_run_id, min_confidence=0.0, limit=250
            )
        else:
            sub = {"nodes": [], "edges": []}

        matched_edges = [
            edge
            for edge in sub["edges"]
            if not tokens
            or any(
                tok in edge["rel_type"].lower()
                or tok in edge["basis"].lower()
                or tok in edge["src_id"].lower()
                or tok in edge["dst_id"].lower()
                for tok in tokens
            )
        ][:15]
        matched_nodes = [
            n
            for n in sub.get("nodes", [])
            if not tokens
            or any(tok in str(n.get("label", "")).lower() or tok in str(n.get("entity_type", "")).lower() for tok in tokens)
        ]

        if run_rec is not None:
            answer = (
                f"{run_rec.summary_text} Matched {len(matched_nodes)} entity node(s) and "
                f"{len(matched_edges)} geometric relationship edge(s) for '{req.question}'."
            )
        else:
            answer = (
                f"Found {len(matched_nodes)} tracked entity node(s) and "
                f"{len(matched_edges)} graph relationship(s)."
            )

        return {
            "question": req.question,
            "answer": answer,
            "graph_edges": matched_edges,
            "matched_nodes": matched_nodes,
        }

    return router
