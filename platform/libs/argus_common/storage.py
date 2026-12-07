"""Storage abstractions for Registry, Time-Series Events, Object Store, and Network Graph."""

from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from argus_common.schemas import (
    AlertRecord,
    AuditLogRecord,
    EventV1,
    FeedConfig,
    GraphEdge,
    GraphNode,
    SiteConfig,
    SiteProfilingAuditRecord,
)


class ObjectStore(ABC):
    """S3/MinIO-compatible object store interface."""

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Persist bytes and return canonical URI."""

    @abstractmethod
    def get_bytes(self, uri_or_key: str) -> bytes:
        """Retrieve object bytes."""

    @abstractmethod
    def exists(self, uri_or_key: str) -> bool:
        """Return True if object exists."""


class LocalObjectStore(ObjectStore):
    """Local filesystem implementation of S3/MinIO ObjectStore."""

    def __init__(self, root_dir: Path, bucket: str = "argus-evidence") -> None:
        self._root = root_dir / "objects" / bucket
        self._bucket = bucket
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve_key(self, uri_or_key: str) -> str:
        prefix = f"s3://{self._bucket}/"
        if uri_or_key.startswith(prefix):
            return uri_or_key[len(prefix) :]
        return uri_or_key.lstrip("/")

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
        if not target.exists():
            raise FileNotFoundError(f"Object not found: {uri_or_key}")
        return target.read_bytes()

    def exists(self, uri_or_key: str) -> bool:
        clean = self._resolve_key(uri_or_key)
        return (self._root / clean).resolve().exists()


class MinIOObjectStore(ObjectStore):
    """Production S3/MinIO ObjectStore via boto3."""

    def __init__(self, endpoint: str, bucket: str, access_key: str, secret_key: str) -> None:
        import boto3
        from botocore.exceptions import ClientError

        self._bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )
        try:
            self._client.head_bucket(Bucket=bucket)
        except ClientError:
            self._client.create_bucket(Bucket=bucket)

    def _resolve_key(self, uri_or_key: str) -> str:
        prefix = f"s3://{self._bucket}/"
        return uri_or_key[len(prefix) :] if uri_or_key.startswith(prefix) else uri_or_key.lstrip("/")

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        clean = self._resolve_key(key)
        self._client.put_object(Bucket=self._bucket, Key=clean, Body=data, ContentType=content_type)
        return f"s3://{self._bucket}/{clean}"

    def get_bytes(self, uri_or_key: str) -> bytes:
        clean = self._resolve_key(uri_or_key)
        resp = self._client.get_object(Bucket=self._bucket, Key=clean)
        return bytes(resp["Body"].read())

    def exists(self, uri_or_key: str) -> bool:
        from botocore.exceptions import ClientError

        clean = self._resolve_key(uri_or_key)
        try:
            self._client.head_object(Bucket=self._bucket, Key=clean)
            return True
        except ClientError:
            return False


class GraphStore(ABC):
    """openCypher-compatible network graph store interface (Memgraph / Neo4j / InMemory)."""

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
        min_confidence: float = 0.0,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        limit: int = 250,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return filtered nodes and edges for Cytoscape UI and query service."""


class InMemoryGraphStore(GraphStore):
    """Thread-safe local graph store matching Memgraph/Neo4j MERGE window semantics."""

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
                if edge.confidence >= existing.confidence:
                    existing.confidence = edge.confidence
                    existing.clip_uri = edge.clip_uri
                    existing.frame_offset_ms = edge.frame_offset_ms

    def query_subgraph(
        self,
        site_id: str | None = None,
        feed_id: str | None = None,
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
                if node.confidence < min_confidence:
                    continue
                if window_start and node.last_seen < window_start:
                    continue
                if window_end and node.first_seen > window_end:
                    continue
                matched_nodes[nid] = node

            matched_edges: list[GraphEdge] = []
            for edge in self._edges.values():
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


class CypherGraphStore(GraphStore):
    """Production Bolt/openCypher graph store for Memgraph or Neo4j."""

    def __init__(self, uri: str, user: str = "", password: str = "") -> None:
        from neo4j import GraphDatabase

        auth = (user, password) if user else None
        self._driver = GraphDatabase.driver(uri, auth=auth)

    def upsert_node(self, node: GraphNode) -> None:
        cypher = """
        MERGE (n:ArgusNode {node_id: $node_id})
        ON CREATE SET
            n.node_kind = $node_kind, n.entity_type = $entity_type, n.label = $label,
            n.feed_id = $feed_id, n.site_id = $site_id, n.track_id = $track_id,
            n.zone_id = $zone_id, n.first_seen = $first_seen, n.last_seen = $last_seen,
            n.confidence = $confidence, n.source_agent = $source_agent, n.properties_json = $props
        ON MATCH SET
            n.last_seen = CASE WHEN $last_seen > n.last_seen THEN $last_seen ELSE n.last_seen END,
            n.confidence = CASE WHEN $confidence > n.confidence THEN $confidence ELSE n.confidence END
        """
        with self._driver.session() as session:
            session.run(
                cypher,
                node_id=node.node_id,
                node_kind=node.node_kind,
                entity_type=node.entity_type,
                label=node.label,
                feed_id=node.feed_id,
                site_id=node.site_id,
                track_id=node.track_id,
                zone_id=node.zone_id,
                first_seen=node.first_seen.isoformat(),
                last_seen=node.last_seen.isoformat(),
                confidence=node.confidence,
                source_agent=node.source_agent,
                props=json.dumps(node.properties),
            )

    def upsert_edge(self, edge: GraphEdge) -> None:
        cypher = """
        MATCH (a:ArgusNode {node_id: $src_id}), (b:ArgusNode {node_id: $dst_id})
        MERGE (a)-[r:REL {edge_id: $edge_id}]->(b)
        ON CREATE SET
            r.rel_type = $rel_type, r.relation = $relation,
            r.t_start = $t_start, r.t_end = $t_end,
            r.confidence = $confidence, r.observed_or_inferred = $observed_or_inferred,
            r.basis_type = $basis_type, r.basis = $basis,
            r.source_system = $source_system, r.clip_uri = $clip_uri,
            r.frame_offset_ms = $frame_offset_ms
        ON MATCH SET
            r.t_end = CASE WHEN $t_end > r.t_end THEN $t_end ELSE r.t_end END,
            r.confidence = CASE WHEN $confidence > r.confidence THEN $confidence ELSE r.confidence END
        """
        with self._driver.session() as session:
            session.run(
                cypher,
                src_id=edge.src_id,
                dst_id=edge.dst_id,
                edge_id=edge.edge_id,
                rel_type=edge.rel_type,
                relation=edge.relation,
                t_start=edge.t_start.isoformat(),
                t_end=edge.t_end.isoformat(),
                confidence=edge.confidence,
                observed_or_inferred=edge.observed_or_inferred,
                basis_type=edge.basis_type,
                basis=edge.basis,
                source_system=edge.source_system,
                clip_uri=edge.clip_uri,
                frame_offset_ms=edge.frame_offset_ms,
            )

    def query_subgraph(
        self,
        site_id: str | None = None,
        feed_id: str | None = None,
        min_confidence: float = 0.0,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        limit: int = 250,
    ) -> dict[str, list[dict[str, Any]]]:
        cypher = """
        MATCH (a:ArgusNode)-[r:REL]->(b:ArgusNode)
        WHERE r.confidence >= $min_conf
          AND ($site_id IS NULL OR a.site_id = $site_id)
          AND ($feed_id IS NULL OR a.feed_id = $feed_id)
        RETURN a, r, b
        LIMIT $limit
        """
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        with self._driver.session() as session:
            for rec in session.run(
                cypher, min_conf=min_confidence, site_id=site_id, feed_id=feed_id, limit=limit
            ):
                for key in ("a", "b"):
                    n = dict(rec[key])
                    n["properties"] = json.loads(n.pop("properties_json", "{}"))
                    nodes[n["node_id"]] = n
                r = dict(rec["r"])
                r["src_id"] = dict(rec["a"])["node_id"]
                r["dst_id"] = dict(rec["b"])["node_id"]
                edges.append(r)
        return {"nodes": list(nodes.values()), "edges": edges}


class StateStore:
    """SQLite-backed local store matching Postgres/TimescaleDB DDL for Phase 1."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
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
                    summary TEXT NOT NULL
                );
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
                """
            )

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
                INSERT INTO alerts (alert_id, site_id, feed_id, agent_id, event_type, severity, claim_kind, dedup_key, first_seen_at, last_seen_at, event_count, peak_confidence, clip_uri, frame_offset_ms, status, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    last_seen_at=excluded.last_seen_at, event_count=excluded.event_count,
                    peak_confidence=excluded.peak_confidence, status=excluded.status, summary=excluded.summary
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
