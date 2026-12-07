"""Local-only embedded storage backends: SQLite WAL, DuckDB analytics, NetworkX+SQLite graph, LocalObjectStore, and sqlite-vec."""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import numpy as np

from argus_common.schemas import (
    AlertRecord,
    AnalysisRunRecord,
    AuditLogRecord,
    EventV1,
    FeedConfig,
    GraphEdge,
    GraphNode,
    SiteConfig,
    SiteProfilingAuditRecord,
    utc_now,
)


class ObjectStore(ABC):
    """S3-URI-compatible object store interface."""

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Persist bytes and return canonical URI."""

    @abstractmethod
    def get_bytes(self, uri_or_key: str) -> bytes:
        """Retrieve object bytes."""

    @abstractmethod
    def exists(self, uri_or_key: str) -> bool:
        """Return True if object exists."""

    def build_uri(self, key: str) -> str:
        """Return canonical URI for a storage key."""
        return key


class LocalObjectStore(ObjectStore):
    """Local filesystem implementation preserving s3:// URI scheme and path-traversal protection."""

    def __init__(self, root_dir: Path, bucket: str = "argus-evidence") -> None:
        self._root = root_dir / "objects" / bucket
        self._bucket = bucket
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve_key(self, uri_or_key: str) -> str:
        prefix = f"s3://{self._bucket}/"
        if uri_or_key.startswith(prefix):
            return uri_or_key[len(prefix) :]
        return uri_or_key.lstrip("/")

    def build_uri(self, key: str) -> str:
        clean = self._resolve_key(key)
        return f"s3://{self._bucket}/{clean}"

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        del content_type
        clean = self._resolve_key(key)
        target = (self._root / clean).resolve()
        if not str(target).startswith(str(self._root.resolve())):
            raise ValueError("Path traversal blocked in ObjectStore")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return f"s3://{self._bucket}/{clean}"

    def get_bytes(self, uri_or_key: str) -> bytes:
        clean = self._resolve_key(uri_or_key)
        target = (self._root / clean).resolve()
        if not str(target).startswith(str(self._root.resolve())):
            raise ValueError("Path traversal blocked in ObjectStore")
        if not target.exists():
            raise FileNotFoundError(f"Object not found: {uri_or_key}")
        return target.read_bytes()

    def exists(self, uri_or_key: str) -> bool:
        clean = self._resolve_key(uri_or_key)
        target = (self._root / clean).resolve()
        return str(target).startswith(str(self._root.resolve())) and target.exists()


class GraphStore(ABC):
    """Network graph store interface supporting neighborhood queries and edge-window merging."""

    @abstractmethod
    def upsert_node(self, node: GraphNode) -> None:
        """Create or update a node."""

    @abstractmethod
    def upsert_edge(self, edge: GraphEdge) -> None:
        """Create or merge an edge window."""

    @abstractmethod
    def query_subgraph(
        self,
        site_id: str | None = None,
        feed_id: str | None = None,
        run_id: str | None = None,
        min_confidence: float = 0.0,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        limit: int = 250,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return filtered nodes and edges."""

    def k_hop_neighbors(self, node_id: str, hops: int = 2) -> dict[str, list[dict[str, Any]]]:
        """Return k-hop ego subgraph around node_id."""
        del node_id, hops
        return {"nodes": [], "edges": []}

    def delete_run(self, run_id: str) -> int:
        """Delete all nodes and edges belonging to a specific run_id."""
        del run_id
        return 0


class InMemoryGraphStore(GraphStore):
    """Ephemeral in-memory graph store for isolated unit tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}

    def upsert_node(self, node: GraphNode) -> None:
        with self._lock:
            existing = self._nodes.get(node.node_id)
            if existing is None:
                self._nodes[node.node_id] = node
            else:
                existing.last_seen = max(existing.last_seen, node.last_seen)
                existing.first_seen = min(existing.first_seen, node.first_seen)
                existing.confidence = max(existing.confidence, node.confidence)
                existing.properties.update(node.properties)

    def upsert_edge(self, edge: GraphEdge) -> None:
        with self._lock:
            existing = self._edges.get(edge.edge_id)
            if existing is None:
                self._edges[edge.edge_id] = edge
            else:
                existing.t_start = min(existing.t_start, edge.t_start)
                existing.t_end = max(existing.t_end, edge.t_end)
                existing.duration_sec = max(existing.duration_sec, edge.duration_sec)
                existing.observation_count += edge.observation_count
                if edge.time_ranges:
                    existing.time_ranges.extend(edge.time_ranges)
                if edge.min_distance is not None:
                    existing.min_distance = (
                        edge.min_distance
                        if existing.min_distance is None
                        else min(existing.min_distance, edge.min_distance)
                    )
                if edge.confidence >= existing.confidence:
                    existing.confidence = edge.confidence
                    existing.clip_uri = edge.clip_uri
                    existing.frame_offset_ms = edge.frame_offset_ms
                    existing.basis = edge.basis

    def query_subgraph(
        self,
        site_id: str | None = None,
        feed_id: str | None = None,
        run_id: str | None = None,
        min_confidence: float = 0.0,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        limit: int = 250,
    ) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            matched_nodes: dict[str, GraphNode] = {}
            for nid, node in self._nodes.items():
                if site_id and node.site_id != site_id:
                    continue
                if feed_id and node.feed_id != feed_id:
                    continue
                if run_id and node.run_id != run_id:
                    continue
                if node.confidence < min_confidence:
                    continue
                if window_start and node.last_seen < window_start:
                    continue
                if window_end and node.first_seen > window_end:
                    continue
                matched_nodes[nid] = node

            matched_edges: list[GraphEdge] = []
            for edge in self._edges.values():
                if run_id and edge.run_id != run_id:
                    continue
                if edge.confidence < min_confidence:
                    continue
                if window_start and edge.t_end < window_start:
                    continue
                if window_end and edge.t_start > window_end:
                    continue
                if edge.src_id in matched_nodes and edge.dst_id in matched_nodes:
                    matched_edges.append(edge)
                if len(matched_edges) >= limit:
                    break

            return {
                "nodes": [n.model_dump(mode="json") for n in list(matched_nodes.values())[:limit]],
                "edges": [e.model_dump(mode="json") for e in matched_edges],
            }

    def delete_run(self, run_id: str) -> int:
        with self._lock:
            n_del = [nid for nid, n in self._nodes.items() if n.run_id == run_id]
            e_del = [eid for eid, e in self._edges.items() if e.run_id == run_id]
            for eid in e_del:
                self._edges.pop(eid, None)
            for nid in n_del:
                self._nodes.pop(nid, None)
            return len(n_del) + len(e_del)


class EmbeddedGraphStore(GraphStore):
    """Durable embedded graph store backed by SQLite WAL + NetworkX MultiDiGraph (BSD-3-Clause)."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._nx = nx.MultiDiGraph()
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._init_schema()
        self._load_into_memory()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS graph_nodes (
                    node_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    feed_id TEXT NOT NULL,
                    node_kind TEXT NOT NULL,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gnodes_site_feed ON graph_nodes (site_id, feed_id, last_seen DESC);

                CREATE TABLE IF NOT EXISTS graph_edges (
                    edge_id TEXT PRIMARY KEY,
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    rel_type TEXT NOT NULL,
                    basis_type TEXT NOT NULL,
                    t_start TEXT NOT NULL,
                    t_end TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gedges_src_dst ON graph_edges (src_id, dst_id);
                CREATE INDEX IF NOT EXISTS idx_gedges_window ON graph_edges (t_start, t_end, confidence);
                """
            )

    def _load_into_memory(self) -> None:
        with self._lock:
            for r in self._conn.execute("SELECT payload_json FROM graph_nodes").fetchall():
                node = GraphNode.model_validate_json(r["payload_json"])
                self._nodes[node.node_id] = node
                self._nx.add_node(node.node_id, node_kind=node.node_kind, feed_id=node.feed_id)
            for r in self._conn.execute("SELECT payload_json FROM graph_edges").fetchall():
                edge = GraphEdge.model_validate_json(r["payload_json"])
                self._edges[edge.edge_id] = edge
                self._nx.add_edge(edge.src_id, edge.dst_id, key=edge.edge_id, rel_type=edge.rel_type)

    def upsert_node(self, node: GraphNode) -> None:
        with self._lock, self._conn:
            existing = self._nodes.get(node.node_id)
            if existing is None:
                merged = node
            else:
                existing.last_seen = max(existing.last_seen, node.last_seen)
                existing.first_seen = min(existing.first_seen, node.first_seen)
                existing.confidence = max(existing.confidence, node.confidence)
                existing.properties.update(node.properties)
                merged = existing
            self._nodes[merged.node_id] = merged
            self._nx.add_node(merged.node_id, node_kind=merged.node_kind, feed_id=merged.feed_id)
            self._conn.execute(
                """
                INSERT INTO graph_nodes (node_id, site_id, feed_id, node_kind, first_seen, last_seen, confidence, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    first_seen=excluded.first_seen, last_seen=excluded.last_seen,
                    confidence=excluded.confidence, payload_json=excluded.payload_json
                """,
                (
                    merged.node_id,
                    merged.site_id,
                    merged.feed_id,
                    merged.node_kind,
                    merged.first_seen.isoformat(),
                    merged.last_seen.isoformat(),
                    merged.confidence,
                    merged.model_dump_json(),
                ),
            )

    def upsert_edge(self, edge: GraphEdge) -> None:
        with self._lock, self._conn:
            existing = self._edges.get(edge.edge_id)
            if existing is None:
                merged = edge
            else:
                existing.t_start = min(existing.t_start, edge.t_start)
                existing.t_end = max(existing.t_end, edge.t_end)
                existing.duration_sec = max(existing.duration_sec, edge.duration_sec)
                existing.observation_count += edge.observation_count
                if edge.time_ranges:
                    existing.time_ranges.extend(edge.time_ranges)
                if edge.min_distance is not None:
                    existing.min_distance = (
                        edge.min_distance
                        if existing.min_distance is None
                        else min(existing.min_distance, edge.min_distance)
                    )
                if edge.confidence >= existing.confidence:
                    existing.confidence = edge.confidence
                    existing.clip_uri = edge.clip_uri
                    existing.frame_offset_ms = edge.frame_offset_ms
                    existing.basis = edge.basis
                merged = existing
            self._edges[merged.edge_id] = merged
            self._nx.add_edge(merged.src_id, merged.dst_id, key=merged.edge_id, rel_type=merged.rel_type)
            self._conn.execute(
                """
                INSERT INTO graph_edges (edge_id, src_id, dst_id, rel_type, basis_type, t_start, t_end, confidence, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(edge_id) DO UPDATE SET
                    t_start=excluded.t_start, t_end=excluded.t_end,
                    confidence=excluded.confidence, payload_json=excluded.payload_json
                """,
                (
                    merged.edge_id,
                    merged.src_id,
                    merged.dst_id,
                    merged.rel_type,
                    merged.basis_type,
                    merged.t_start.isoformat(),
                    merged.t_end.isoformat(),
                    merged.confidence,
                    merged.model_dump_json(),
                ),
            )

    def query_subgraph(
        self,
        site_id: str | None = None,
        feed_id: str | None = None,
        run_id: str | None = None,
        min_confidence: float = 0.0,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        limit: int = 250,
    ) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            matched_nodes: dict[str, GraphNode] = {}
            for nid, node in self._nodes.items():
                if site_id and node.site_id != site_id:
                    continue
                if feed_id and node.feed_id != feed_id:
                    continue
                if run_id and node.run_id != run_id:
                    continue
                if node.confidence < min_confidence:
                    continue
                if window_start and node.last_seen < window_start:
                    continue
                if window_end and node.first_seen > window_end:
                    continue
                matched_nodes[nid] = node

            matched_edges: list[GraphEdge] = []
            for edge in self._edges.values():
                if run_id and edge.run_id != run_id:
                    continue
                if edge.confidence < min_confidence:
                    continue
                if window_start and edge.t_end < window_start:
                    continue
                if window_end and edge.t_start > window_end:
                    continue
                if edge.src_id in matched_nodes and edge.dst_id in matched_nodes:
                    matched_edges.append(edge)
                if len(matched_edges) >= limit:
                    break

            return {
                "nodes": [n.model_dump(mode="json") for n in list(matched_nodes.values())[:limit]],
                "edges": [e.model_dump(mode="json") for e in matched_edges],
            }

    def k_hop_neighbors(self, node_id: str, hops: int = 2) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            if node_id not in self._nx:
                return {"nodes": [], "edges": []}
            undirected = self._nx.to_undirected(as_view=True)
            ego = nx.ego_graph(undirected, node_id, radius=hops)
            node_ids = set(ego.nodes())
            nodes = [self._nodes[nid].model_dump(mode="json") for nid in node_ids if nid in self._nodes]
            edges = [
                e.model_dump(mode="json")
                for e in self._edges.values()
                if e.src_id in node_ids and e.dst_id in node_ids
            ]
            return {"nodes": nodes, "edges": edges}

    def delete_run(self, run_id: str) -> int:
        with self._lock, self._conn:
            n_del = [nid for nid, n in self._nodes.items() if n.run_id == run_id]
            e_del = [eid for eid, e in self._edges.items() if e.run_id == run_id]
            for eid in e_del:
                edge = self._edges.pop(eid, None)
                if edge is not None and self._nx.has_edge(edge.src_id, edge.dst_id, key=eid):
                    self._nx.remove_edge(edge.src_id, edge.dst_id, key=eid)
                self._conn.execute("DELETE FROM graph_edges WHERE edge_id=?", (eid,))
            for nid in n_del:
                self._nodes.pop(nid, None)
                if nid in self._nx:
                    self._nx.remove_node(nid)
                self._conn.execute("DELETE FROM graph_nodes WHERE node_id=?", (nid,))
            return len(n_del) + len(e_del)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"nodes": len(self._nodes), "edges": len(self._edges)}

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class LocalVectorStore:
    """Vector index backed by sqlite-vec (with pure-numpy fallback if extension unavailable)."""

    def __init__(self, db_path: Path, dim: int = 64) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.sqlite_vec_enabled = False
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            try:
                import sqlite_vec

                self._conn.enable_load_extension(True)
                sqlite_vec.load(self._conn)
                self._conn.enable_load_extension(False)
                self._conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING vec0(embedding float[{dim}])"
                )
                self.sqlite_vec_enabled = True
            except (sqlite3.OperationalError, ImportError, AttributeError):
                self.sqlite_vec_enabled = False
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_records (
                    item_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vec_ns ON vector_records (namespace)"
            )

    def upsert(self, item_id: str, namespace: str, vector: list[float], metadata: dict[str, Any]) -> None:
        arr = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr)) or 1.0
        arr = arr / norm
        blob = struct.pack(f"<{len(arr)}f", *arr.tolist())
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO vector_records (item_id, namespace, metadata_json, embedding_blob)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    namespace=excluded.namespace, metadata_json=excluded.metadata_json, embedding_blob=excluded.embedding_blob
                """,
                (item_id, namespace, json.dumps(metadata), blob),
            )

    def search(self, namespace: str, query_vector: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / (float(np.linalg.norm(q)) or 1.0)
        with self._lock:
            rows = self._conn.execute(
                "SELECT item_id, metadata_json, embedding_blob FROM vector_records WHERE namespace=?",
                (namespace,),
            ).fetchall()
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for r in rows:
            blob = r["embedding_blob"]
            vec = np.frombuffer(blob, dtype=np.float32)
            if len(vec) != len(q):
                continue
            sim = float(np.dot(q, vec))
            scored.append((sim, r["item_id"], json.loads(r["metadata_json"])))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"item_id": iid, "score": round(score, 4), "metadata": meta}
            for score, iid, meta in scored[:top_k]
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class StateStore:
    """SQLite WAL-mode store for Registry and Time-Series Events + DuckDB analytical queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS industries (
                    industry_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    origin TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sites (
                    site_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    inferred_industry_id TEXT NOT NULL,
                    industry_confidence REAL NOT NULL,
                    industry_locked INTEGER NOT NULL DEFAULT 0,
                    reid_opt_in INTEGER NOT NULL DEFAULT 0,
                    timezone TEXT NOT NULL DEFAULT 'UTC'
                );
                CREATE TABLE IF NOT EXISTS feeds (
                    feed_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    feed_type TEXT NOT NULL,
                    feed_type_confidence REAL NOT NULL,
                    zones_json TEXT NOT NULL,
                    target_fps REAL NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS models (
                    model_id TEXT PRIMARY KEY,
                    spec_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    category_id TEXT NOT NULL,
                    tier INTEGER NOT NULL,
                    priority INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    guardrail_status TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    provenance_sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS capability_skills (
                    skill_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    spec_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    feed_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    claim_kind TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    timestamp_start TEXT NOT NULL,
                    timestamp_end TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_feed_ts ON events (feed_id, timestamp_start DESC);
                CREATE INDEX IF NOT EXISTS idx_events_site_type_ts ON events (site_id, event_type, timestamp_start DESC);

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    feed_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    claim_kind TEXT NOT NULL,
                    dedup_key TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    event_count INTEGER NOT NULL,
                    peak_confidence REAL NOT NULL,
                    clip_uri TEXT NOT NULL,
                    frame_offset_ms INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    verification_status TEXT NOT NULL DEFAULT 'verified',
                    summary TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alerts_feed_ts ON alerts (feed_id, last_seen_at DESC);

                CREATE TABLE IF NOT EXISTS site_profiling_audit (
                    audit_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    feed_id TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id TEXT PRIMARY KEY,
                    actor_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS refresh_tokens (
                    jti TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(alerts)").fetchall()}
            if "verification_status" not in cols:
                self._conn.execute(
                    "ALTER TABLE alerts ADD COLUMN verification_status TEXT NOT NULL DEFAULT 'verified'"
                )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_runs (
                    run_id TEXT PRIMARY KEY,
                    feed_id TEXT NOT NULL,
                    site_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def analytical_event_summary(self, site_id: str | None = None) -> list[dict[str, Any]]:
        """Run fast analytical aggregation over SQLite events via DuckDB in-process engine."""
        con = duckdb.connect(":memory:")
        try:
            con.execute(f"ATTACH '{self.db_path.as_posix()}' AS argus_db (TYPE sqlite, READ_ONLY);")
            where = "WHERE site_id = ?" if site_id else ""
            params = [site_id] if site_id else []
            rows = con.execute(
                f"""
                SELECT agent_id, event_type, claim_kind, COUNT(*) AS event_count,
                       ROUND(AVG(confidence), 3) AS avg_confidence
                FROM argus_db.events
                {where}
                GROUP BY agent_id, event_type, claim_kind
                ORDER BY event_count DESC
                """,
                params,
            ).fetchall()
            return [
                {
                    "agent_id": r[0],
                    "event_type": r[1],
                    "claim_kind": r[2],
                    "event_count": int(r[3]),
                    "avg_confidence": float(r[4]),
                }
                for r in rows
            ]
        finally:
            con.close()

    def upsert_industry(self, industry_id: str, display_name: str, description: str, origin: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO industries (industry_id, display_name, description, origin)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(industry_id) DO UPDATE SET
                    display_name=excluded.display_name, description=excluded.description
                """,
                (industry_id, display_name, description, origin),
            )

    def list_industries(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM industries ORDER BY industry_id").fetchall()
            return [dict(r) for r in rows]

    def upsert_site(self, site: SiteConfig) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO sites (site_id, name, inferred_industry_id, industry_confidence, industry_locked, reid_opt_in, timezone)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(site_id) DO UPDATE SET
                    name=excluded.name,
                    inferred_industry_id=excluded.inferred_industry_id,
                    industry_confidence=excluded.industry_confidence,
                    industry_locked=excluded.industry_locked,
                    reid_opt_in=excluded.reid_opt_in,
                    timezone=excluded.timezone
                """,
                (
                    site.site_id,
                    site.name,
                    site.inferred_industry_id,
                    site.industry_confidence,
                    int(site.industry_locked),
                    int(site.reid_opt_in),
                    site.timezone,
                ),
            )

    def get_site(self, site_id: str) -> SiteConfig | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sites WHERE site_id=?", (site_id,)).fetchone()
            if row is None:
                return None
            return SiteConfig(
                site_id=row["site_id"],
                name=row["name"],
                inferred_industry_id=row["inferred_industry_id"],
                industry_confidence=row["industry_confidence"],
                industry_locked=bool(row["industry_locked"]),
                reid_opt_in=bool(row["reid_opt_in"]),
                timezone=row["timezone"],
            )

    def list_sites(self) -> list[SiteConfig]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sites ORDER BY site_id").fetchall()
            return [
                SiteConfig(
                    site_id=r["site_id"],
                    name=r["name"],
                    inferred_industry_id=r["inferred_industry_id"],
                    industry_confidence=r["industry_confidence"],
                    industry_locked=bool(r["industry_locked"]),
                    reid_opt_in=bool(r["reid_opt_in"]),
                    timezone=r["timezone"],
                )
                for r in rows
            ]

    def upsert_feed(self, feed: FeedConfig) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO feeds (feed_id, site_id, name, source_type, source_uri, feed_type, feed_type_confidence, zones_json, target_fps, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(feed_id) DO UPDATE SET
                    name=excluded.name, source_uri=excluded.source_uri,
                    feed_type=excluded.feed_type, feed_type_confidence=excluded.feed_type_confidence,
                    zones_json=excluded.zones_json, target_fps=excluded.target_fps, status=excluded.status
                """,
                (
                    feed.feed_id,
                    feed.site_id,
                    feed.name,
                    feed.source_type,
                    feed.source_uri,
                    feed.feed_type,
                    feed.feed_type_confidence,
                    json.dumps([z.model_dump() for z in feed.zones]),
                    feed.target_fps,
                    feed.status,
                ),
            )

    def list_feeds(self, site_id: str | None = None) -> list[FeedConfig]:
        with self._lock:
            if site_id:
                rows = self._conn.execute("SELECT * FROM feeds WHERE site_id=?", (site_id,)).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM feeds ORDER BY feed_id").fetchall()
            return [
                FeedConfig(
                    feed_id=r["feed_id"],
                    site_id=r["site_id"],
                    name=r["name"],
                    source_type=r["source_type"],
                    source_uri=r["source_uri"],
                    feed_type=r["feed_type"],
                    feed_type_confidence=r["feed_type_confidence"],
                    zones=json.loads(r["zones_json"]),
                    target_fps=r["target_fps"],
                    status=r["status"],
                )
                for r in rows
            ]

    def get_feed(self, feed_id: str) -> FeedConfig | None:
        for feed in self.list_feeds():
            if feed.feed_id == feed_id:
                return feed
        return None

    def upsert_model(self, model_id: str, spec: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO models (model_id, spec_json) VALUES (?, ?)
                ON CONFLICT(model_id) DO UPDATE SET spec_json=excluded.spec_json
                """,
                (model_id, json.dumps(spec)),
            )

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT spec_json FROM models ORDER BY model_id").fetchall()
            return [json.loads(r["spec_json"]) for r in rows]

    def upsert_agent(
        self,
        agent_id: str,
        version: str,
        category_id: str,
        tier: int,
        priority: int,
        risk_level: str,
        guardrail_status: str,
        spec: dict[str, Any],
        sha256: str,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO agents (agent_id, version, category_id, tier, priority, risk_level, guardrail_status, spec_json, provenance_sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    version=excluded.version, category_id=excluded.category_id, tier=excluded.tier,
                    priority=excluded.priority, risk_level=excluded.risk_level,
                    guardrail_status=excluded.guardrail_status, spec_json=excluded.spec_json,
                    provenance_sha256=excluded.provenance_sha256
                """,
                (
                    agent_id,
                    version,
                    category_id,
                    tier,
                    priority,
                    risk_level,
                    guardrail_status,
                    json.dumps(spec),
                    sha256,
                ),
            )

    def list_agents(self, approved_only: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            sql = "SELECT * FROM agents"
            if approved_only:
                sql += " WHERE guardrail_status='approved'"
            rows = self._conn.execute(sql + " ORDER BY priority ASC, agent_id ASC").fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                spec = json.loads(r["spec_json"])
                spec["_guardrail_status"] = r["guardrail_status"]
                spec["_risk_level"] = r["risk_level"]
                spec["_provenance_sha256"] = r["provenance_sha256"]
                out.append(spec)
            return out

    def upsert_capability_skill(self, skill_id: str, display_name: str, spec: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO capability_skills (skill_id, display_name, spec_json)
                VALUES (?, ?, ?)
                ON CONFLICT(skill_id) DO UPDATE SET
                    display_name=excluded.display_name, spec_json=excluded.spec_json
                """,
                (skill_id, display_name, json.dumps(spec)),
            )

    def list_capability_skills(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT spec_json FROM capability_skills ORDER BY skill_id"
            ).fetchall()
            return [json.loads(r["spec_json"]) for r in rows]

    def insert_event(self, event: EventV1) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO events (event_id, site_id, feed_id, agent_id, event_type, claim_kind, severity, timestamp_start, timestamp_end, confidence, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.site_id,
                    event.feed_id,
                    event.agent_id,
                    event.event_type,
                    event.claim_kind,
                    event.severity,
                    event.timestamp_start.isoformat(),
                    event.timestamp_end.isoformat(),
                    event.confidence,
                    event.model_dump_json(),
                ),
            )

    def list_events(self, feed_id: str | None = None, limit: int = 200) -> list[EventV1]:
        with self._lock:
            if feed_id:
                rows = self._conn.execute(
                    "SELECT payload_json FROM events WHERE feed_id=? ORDER BY timestamp_start DESC LIMIT ?",
                    (feed_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM events ORDER BY timestamp_start DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [EventV1.model_validate_json(r["payload_json"]) for r in rows]

    def upsert_alert(self, alert: AlertRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO alerts (alert_id, site_id, feed_id, agent_id, event_type, severity, claim_kind, dedup_key, first_seen_at, last_seen_at, event_count, peak_confidence, clip_uri, frame_offset_ms, status, verification_status, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    last_seen_at=excluded.last_seen_at, event_count=excluded.event_count,
                    peak_confidence=excluded.peak_confidence, severity=excluded.severity,
                    status=excluded.status, verification_status=excluded.verification_status, summary=excluded.summary
                """,
                (
                    alert.alert_id,
                    alert.site_id,
                    alert.feed_id,
                    alert.agent_id,
                    alert.event_type,
                    alert.severity,
                    alert.claim_kind,
                    alert.dedup_key,
                    alert.first_seen_at.isoformat(),
                    alert.last_seen_at.isoformat(),
                    alert.event_count,
                    alert.peak_confidence,
                    alert.clip_uri,
                    alert.frame_offset_ms,
                    alert.status,
                    alert.verification_status,
                    alert.summary,
                ),
            )

    def list_alerts(self, feed_id: str | None = None, limit: int = 100) -> list[AlertRecord]:
        with self._lock:
            if feed_id:
                rows = self._conn.execute(
                    "SELECT * FROM alerts WHERE feed_id=? ORDER BY last_seen_at DESC LIMIT ?",
                    (feed_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM alerts ORDER BY last_seen_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                AlertRecord(
                    alert_id=r["alert_id"],
                    site_id=r["site_id"],
                    feed_id=r["feed_id"],
                    agent_id=r["agent_id"],
                    event_type=r["event_type"],
                    severity=r["severity"],
                    claim_kind=r["claim_kind"],
                    dedup_key=r["dedup_key"],
                    first_seen_at=datetime.fromisoformat(r["first_seen_at"]),
                    last_seen_at=datetime.fromisoformat(r["last_seen_at"]),
                    event_count=r["event_count"],
                    peak_confidence=r["peak_confidence"],
                    clip_uri=r["clip_uri"],
                    frame_offset_ms=r["frame_offset_ms"],
                    status=r["status"],
                    verification_status=(
                        r["verification_status"] if "verification_status" in set(r.keys()) else "verified"
                    ),
                    summary=r["summary"],
                )
                for r in rows
            ]

    def insert_profiling_audit(self, record: SiteProfilingAuditRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO site_profiling_audit (audit_id, site_id, feed_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    record.audit_id,
                    record.site_id,
                    record.feed_id,
                    record.model_dump_json(),
                    record.created_at.isoformat(),
                ),
            )

    def list_profiling_audits(self, site_id: str | None = None) -> list[SiteProfilingAuditRecord]:
        with self._lock:
            if site_id:
                rows = self._conn.execute(
                    "SELECT payload_json FROM site_profiling_audit WHERE site_id=? ORDER BY created_at DESC",
                    (site_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM site_profiling_audit ORDER BY created_at DESC"
                ).fetchall()
            return [SiteProfilingAuditRecord.model_validate_json(r["payload_json"]) for r in rows]

    def upsert_analysis_run(self, run: AnalysisRunRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO analysis_runs (run_id, feed_id, site_id, created_at, is_demo, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    feed_id=excluded.feed_id, site_id=excluded.site_id,
                    is_demo=excluded.is_demo, payload_json=excluded.payload_json
                """,
                (
                    run.run_id,
                    run.feed_id,
                    run.site_id,
                    run.created_at.isoformat(),
                    int(run.is_demo),
                    run.model_dump_json(),
                ),
            )

    def get_analysis_run(self, run_id: str) -> AnalysisRunRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM analysis_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            return AnalysisRunRecord.model_validate_json(row["payload_json"]) if row else None

    def list_analysis_runs(self, include_demo: bool = False, limit: int = 50) -> list[AnalysisRunRecord]:
        with self._lock:
            sql = "SELECT payload_json FROM analysis_runs"
            if not include_demo:
                sql += " WHERE is_demo=0"
            sql += " ORDER BY created_at DESC LIMIT ?"
            rows = self._conn.execute(sql, (limit,)).fetchall()
            return [AnalysisRunRecord.model_validate_json(r["payload_json"]) for r in rows]

    def delete_analysis_run(self, run_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM analysis_runs WHERE run_id=?", (run_id,))
            return cur.rowcount > 0

    def get_app_setting(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM app_settings WHERE key=?", (key,)).fetchone()
            return str(row["value"]) if row else None

    def set_app_setting(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, value, utc_now().isoformat()),
            )

    def append_audit_log(self, entry: AuditLogRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO audit_log (audit_id, actor_id, action, resource_type, resource_id, details_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.audit_id,
                    entry.actor_id,
                    entry.action,
                    entry.resource_type,
                    entry.resource_id,
                    json.dumps(entry.details),
                    entry.created_at.isoformat(),
                ),
            )

    def list_audit_logs(self, limit: int = 100) -> list[AuditLogRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                AuditLogRecord(
                    audit_id=r["audit_id"],
                    actor_id=r["actor_id"],
                    action=r["action"],
                    resource_type=r["resource_type"],
                    resource_id=r["resource_id"],
                    details=json.loads(r["details_json"]),
                    created_at=datetime.fromisoformat(r["created_at"]),
                )
                for r in rows
            ]

    def create_user(self, username: str, password_hash: str, role: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                (username, password_hash, role, datetime.now().isoformat()),
            )

    def get_user(self, username: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
            return dict(row) if row else None

    def count_users(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT username, role, created_at FROM users ORDER BY created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def store_refresh_token(self, jti: str, username: str, expires_at: datetime) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO refresh_tokens (jti, username, expires_at, revoked) VALUES (?, ?, ?, 0)",
                (jti, username, expires_at.isoformat()),
            )

    def is_refresh_token_active(self, jti: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT revoked FROM refresh_tokens WHERE jti=?", (jti,)
            ).fetchone()
            return bool(row is not None and int(row["revoked"]) == 0)

    def revoke_refresh_token(self, jti: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE refresh_tokens SET revoked=1 WHERE jti=?", (jti,))

    def close(self) -> None:
        with self._lock:
            self._conn.close()
