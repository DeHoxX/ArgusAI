"""Argus API Gateway: feeds, profiling, alerts, catalog, evidence streaming, metrics, and UI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from argus_common.bus import EventBus, InMemoryEventBus, RedisStreamsEventBus
from argus_common.config import ArgusSettings, get_settings
from argus_common.observability import get_logger, render_prometheus_metrics
from argus_common.schemas import AuditLogRecord, FeedConfig, SiteConfig, ZonePolygon
from argus_common.storage import (
    CypherGraphStore,
    GraphStore,
    InMemoryGraphStore,
    LocalObjectStore,
    MinIOObjectStore,
    ObjectStore,
    StateStore,
)
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from services.alert_engine.engine import AlertEngine
from services.event_writer.writer import EventStoreWriter
from services.graph_builder.builder import GraphBuilder
from services.inference_worker.vlm_client import HttpVLMProvider, MockVLMProvider, VLMProvider
from services.inference_worker.worker import InferencePipelineWorker
from services.ingest.pipeline import ClipRingBuffer, Tier0MotionGate, read_video_samples
from services.orchestrator.scheduler import AgentResolver, ComputeScheduler
from services.query_service.router import create_query_router
from services.registry_sync.sync import sync_catalog
from services.site_profiler.profiler import SiteProfilerService

logger = get_logger("argus.gateway")


class CreateFeedRequest(BaseModel):
    feed_id: str
    site_id: str = "site-wh-01"
    site_name: str = "Warehouse Site 01"
    name: str
    source_type: str = "file"
    source_uri: str
    target_fps: float = 5.0
    zones: list[ZonePolygon] = Field(default_factory=list)
    process_now: bool = True


class AlertFeedbackRequest(BaseModel):
    status: str = Field(pattern="^(acknowledged|false_positive|open)$")
    actor_id: str = "operator-1"


@dataclass
class ArgusRuntime:
    """Assembled runtime dependencies for Phase 1 Gateway & pipeline."""

    settings: ArgusSettings
    repo_root: Path
    store: StateStore
    bus: EventBus
    object_store: ObjectStore
    graph_store: GraphStore
    vlm: VLMProvider
    profiler: SiteProfilerService
    resolver: AgentResolver
    scheduler: ComputeScheduler
    worker: InferencePipelineWorker
    event_writer: EventStoreWriter
    alert_engine: AlertEngine
    graph_builder: GraphBuilder


def build_runtime(
    repo_root: Path | None = None,
    data_dir: Path | None = None,
    settings: ArgusSettings | None = None,
) -> ArgusRuntime:
    """Assemble Argus Phase 1 runtime in local or infra mode."""
    cfg = settings or get_settings()
    root = repo_root or Path(__file__).resolve().parents[3]
    runtime_dir = data_dir or (root / cfg.local_data_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    store = StateStore(runtime_dir / "argus.db")

    if cfg.backend_mode == "infra":
        bus: EventBus = RedisStreamsEventBus(cfg.redis_url)
        obj_store: ObjectStore = MinIOObjectStore(
            cfg.s3_endpoint, cfg.s3_bucket, cfg.s3_access_key, cfg.s3_secret_key
        )
        graph_store: GraphStore = CypherGraphStore(cfg.graph_uri, cfg.graph_user, cfg.graph_password)
    else:
        bus = InMemoryEventBus()
        obj_store = LocalObjectStore(runtime_dir, cfg.s3_bucket)
        graph_store = InMemoryGraphStore()

    if cfg.vlm_provider == "mock":
        vlm: VLMProvider = MockVLMProvider()
    else:
        vlm = HttpVLMProvider(
            endpoint=cfg.vlm_endpoint,
            allow_cloud_vlm=cfg.allow_cloud_vlm,
            api_key=os.getenv("ARGUS_VLM_API_KEY", ""),
        )

    catalog_dir = root / "catalog"
    sync_catalog(catalog_dir, store, license_policy=cfg.license_policy)

    profiler = SiteProfilerService(store, obj_store, vlm)
    resolver = AgentResolver()
    scheduler = ComputeScheduler(device=cfg.device)
    worker = InferencePipelineWorker(
        bus=bus,
        object_store=obj_store,
        vlm=vlm,
        prompts_dir=catalog_dir / "prompts",
        tmp_dir=runtime_dir / "tmp",
    )
    event_writer = EventStoreWriter(bus, store)
    alert_engine = AlertEngine(bus, store)
    graph_builder = GraphBuilder(bus, graph_store)

    return ArgusRuntime(
        settings=cfg,
        repo_root=root,
        store=store,
        bus=bus,
        object_store=obj_store,
        graph_store=graph_store,
        vlm=vlm,
        profiler=profiler,
        resolver=resolver,
        scheduler=scheduler,
        worker=worker,
        event_writer=event_writer,
        alert_engine=alert_engine,
        graph_builder=graph_builder,
    )


def run_feed_pipeline(rt: ArgusRuntime, site: SiteConfig, feed: FeedConfig) -> dict[str, Any]:
    """Execute profiling -> scheduling -> ingest -> Tier 1/2 -> consumers for one video file feed."""
    video_path = Path(feed.source_uri)
    if not video_path.is_absolute():
        video_path = (rt.repo_root / video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video source not found: {feed.source_uri}")

    site, feed, audit = rt.profiler.profile_site_feed(site, feed, video_path=video_path)
    approved = rt.store.list_agents(approved_only=True)
    resolved = rt.resolver.resolve_for_feed(site, feed, approved)
    plan = rt.scheduler.build_execution_plan(feed, resolved)

    ring = ClipRingBuffer(max_frames=120, fps=10.0)
    gate = Tier0MotionGate()
    samples = read_video_samples(
        video_path=video_path,
        site_id=site.site_id,
        feed_id=feed.feed_id,
        target_fps=feed.target_fps,
        motion_gate=gate,
        ring_buffer=ring,
    )
    events = rt.worker.process_sampled_frames(site, feed, samples, ring, plan)
    events_written = rt.event_writer.drain_once()
    alerts = rt.alert_engine.drain_once()
    graph_updates = rt.graph_builder.drain_once()

    return {
        "site": site.model_dump(mode="json"),
        "feed": feed.model_dump(mode="json"),
        "profiling_audit": audit.model_dump(mode="json"),
        "scheduled_agents": [p.agent_id for p in plan],
        "samples_processed": len(samples),
        "events_emitted": len(events),
        "events_written": events_written,
        "alerts_fired": len(alerts),
        "graph_updates": graph_updates,
    }


def create_app(runtime: ArgusRuntime | None = None) -> FastAPI:
    """Create configured FastAPI application."""
    rt = runtime or build_runtime()
    app = FastAPI(title="Argus Video Intelligence Gateway", version="0.1.0")
    app.state.runtime = rt

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(create_query_router(rt.store, rt.graph_store))

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        return {
            "status": "ready",
            "backend_mode": rt.settings.backend_mode,
            "approved_agents": len(rt.store.list_agents()),
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=render_prometheus_metrics(), media_type="text/plain; version=0.0.4")

    @app.get("/api/v1/sites")
    def list_sites() -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in rt.store.list_sites()]

    @app.get("/api/v1/feeds")
    def list_feeds(site_id: str | None = None) -> list[dict[str, Any]]:
        return [f.model_dump(mode="json") for f in rt.store.list_feeds(site_id=site_id)]

    @app.post("/api/v1/feeds")
    def create_and_process_feed(req: CreateFeedRequest) -> dict[str, Any]:
        site = rt.store.get_site(req.site_id) or SiteConfig(site_id=req.site_id, name=req.site_name)
        rt.store.upsert_site(site)
        feed = FeedConfig(
            feed_id=req.feed_id,
            site_id=req.site_id,
            name=req.name,
            source_type=req.source_type,  # type: ignore[arg-type]
            source_uri=req.source_uri,
            target_fps=req.target_fps,
            zones=req.zones,
        )
        rt.store.upsert_feed(feed)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id="operator-api",
                action="feed_created",
                resource_type="feed",
                resource_id=feed.feed_id,
                details={"site_id": site.site_id, "source_type": feed.source_type},
            )
        )
        if not req.process_now:
            return {"feed": feed.model_dump(mode="json")}
        try:
            return run_feed_pipeline(rt, site, feed)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/feeds/{feed_id}/profiling-audit")
    def feed_profiling_audit(feed_id: str) -> list[dict[str, Any]]:
        audits = [a for a in rt.store.list_profiling_audits() if a.feed_id == feed_id]
        return [a.model_dump(mode="json") for a in audits]

    @app.get("/api/v1/catalog/agents")
    def list_catalog_agents() -> list[dict[str, Any]]:
        return rt.store.list_agents(approved_only=False)

    @app.get("/api/v1/catalog/industries")
    def list_catalog_industries() -> list[dict[str, Any]]:
        return rt.store.list_industries()

    @app.get("/api/v1/alerts")
    def list_alerts(feed_id: str | None = None) -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in rt.store.list_alerts(feed_id=feed_id)]

    @app.post("/api/v1/alerts/{alert_id}/feedback")
    def update_alert_feedback(alert_id: str, req: AlertFeedbackRequest) -> dict[str, Any]:
        alerts = rt.store.list_alerts(limit=500)
        target = next((a for a in alerts if a.alert_id == alert_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        target.status = req.status  # type: ignore[assignment]
        rt.store.upsert_alert(target)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=req.actor_id,
                action="alert_feedback",
                resource_type="alert",
                resource_id=alert_id,
                details={"status": req.status},
            )
        )
        return target.model_dump(mode="json")

    @app.get("/api/v1/evidence/clips")
    def stream_evidence_clip(uri: str = Query(...)) -> StreamingResponse:
        decoded = unquote(uri)
        try:
            data = rt.object_store.get_bytes(decoded)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id="operator-api",
                action="evidence_clip_accessed",
                resource_type="clip",
                resource_id=decoded,
            )
        )
        media_type = "image/jpeg" if decoded.endswith(".jpg") else "video/mp4"
        return StreamingResponse(
            iter([data]),
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", "Content-Length": str(len(data))},
        )

    @app.get("/api/v1/audit-logs")
    def get_audit_logs() -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in rt.store.list_audit_logs()]

    ui_dist = rt.repo_root / "platform" / "ui" / "dist"
    if ui_dist.exists():
        assets_dir = ui_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="ui-assets")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(ui_dist / "index.html")

    return app


app = create_app()
