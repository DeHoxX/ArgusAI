"""Argus API Gateway: feeds, profiling, alerts, catalog, evidence streaming, metrics, and UI."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote, unquote

import jwt
from argus_common.bus import EventBus, SQLiteEventBus
from argus_common.config import ArgusSettings, get_settings, validate_bind_host_and_auth
from argus_common.observability import get_logger, render_prometheus_metrics
from argus_common.schemas import (
    AnalysisRunRecord,
    AuditLogRecord,
    FeedConfig,
    SiteConfig,
    ZonePolygon,
)
from argus_common.security import (
    VALID_ROLES,
    AuthManager,
    CredentialCipher,
    LoginRateLimiter,
    hash_password,
    verify_password,
)
from argus_common.storage import (
    EmbeddedGraphStore,
    GraphStore,
    LocalObjectStore,
    LocalVectorStore,
    ObjectStore,
    StateStore,
)
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from services.alert_engine.engine import AlertEngine
from services.event_writer.writer import EventStoreWriter
from services.graph_builder.builder import GraphBuilder
from services.inference_worker.vlm_client import (
    DisabledVLMProvider,
    HttpVLMProvider,
    MockVLMProvider,
    ResilientVLMProvider,
    VLMProvider,
    detect_hardware_and_recommend_vlm,
)
from services.inference_worker.worker import InferencePipelineWorker
from services.ingest.pipeline import (
    AsyncClipEncoderPool,
    ClipRingBuffer,
    LiveStreamIngestor,
    Tier0MotionGate,
    read_video_samples,
)
from services.orchestrator.scheduler import AgentResolver, ComputeScheduler
from services.query_service.router import create_query_router, enrich_subgraph_louvain
from services.registry_sync.sync import sync_catalog
from services.site_profiler.profiler import SiteProfilerService

logger = get_logger("argus.gateway")


class CreateFeedRequest(BaseModel):
    feed_id: str
    site_id: str = "site-local-01"
    site_name: str = "Local Analysis Site"
    name: str
    source_type: str = "file"
    source_uri: str
    target_fps: float = 10.0
    zones: list[ZonePolygon] = Field(default_factory=list)
    process_now: bool = True
    is_demo: bool = False
    domain_override: str | None = None
    sub_type_override: str | None = None


class RerunDomainRequest(BaseModel):
    domain_id: str
    sub_type: str | None = None


class AlertFeedbackRequest(BaseModel):
    status: str = Field(pattern="^(acknowledged|false_positive|open)$")
    actor_id: str = "operator-1"


class VLMConfigRequest(BaseModel):
    provider_mode: str = Field(pattern="^(none|local_ollama|local_llama_cpp|cloud_openai_compatible|local_http)$")
    endpoint: str = ""
    model_id: str = ""
    allow_cloud_vlm: bool = False
    api_key: str = ""


def _build_vlm_from_config(
    cfg: ArgusSettings,
    store: StateStore,
    cipher: CredentialCipher,
) -> tuple[VLMProvider, dict[str, Any]]:
    """Build active VLM provider from runtime env settings or persisted DB UI config (never mock unless legacy)."""
    raw_saved = store.get_app_setting("vlm_config")
    saved: dict[str, Any] = {}
    if raw_saved:
        try:
            loaded = json.loads(raw_saved)
            if isinstance(loaded, dict):
                saved = loaded
        except json.JSONDecodeError:
            saved = {}

    if cfg.vlm_provider != "none":
        provider_mode = cfg.vlm_provider
        endpoint = cfg.vlm_endpoint
        model_id = cfg.vlm_model
        allow_cloud = cfg.allow_cloud_vlm
        api_key = os.getenv("ARGUS_VLM_API_KEY", "")
    elif saved and saved.get("provider_mode") not in (None, "", "none"):
        provider_mode = str(saved.get("provider_mode", "none"))
        endpoint = str(saved.get("endpoint", cfg.vlm_endpoint))
        model_id = str(saved.get("model_id", cfg.vlm_model))
        allow_cloud = bool(saved.get("allow_cloud_vlm", False))
        enc_key = str(saved.get("api_key_enc", ""))
        api_key = cipher.decrypt_uri(enc_key) if enc_key else os.getenv("ARGUS_VLM_API_KEY", "")
    else:
        provider_mode = "none"
        endpoint = cfg.vlm_endpoint
        model_id = cfg.vlm_model
        allow_cloud = cfg.allow_cloud_vlm
        api_key = ""

    meta = {
        "provider_mode": provider_mode,
        "endpoint": endpoint,
        "model_id": model_id,
        "allow_cloud_vlm": allow_cloud,
        "has_api_key": bool(api_key),
    }
    if provider_mode == "none":
        return DisabledVLMProvider(), meta
    if provider_mode == "mock":
        return ResilientVLMProvider(primary=None, fallback=MockVLMProvider(), configured_mode="mock"), meta

    try:
        primary_vlm = HttpVLMProvider(
            endpoint=endpoint,
            model_id=model_id,
            allow_cloud_vlm=allow_cloud,
            api_key=api_key,
            is_cloud=(provider_mode == "cloud_openai_compatible"),
        )
    except PermissionError:
        return ResilientVLMProvider(primary=None, fallback=DisabledVLMProvider(), configured_mode=provider_mode), meta
    fb_vlm: VLMProvider = MockVLMProvider() if cfg.legacy_agent_mode else DisabledVLMProvider()
    return ResilientVLMProvider(primary=primary_vlm, fallback=fb_vlm, configured_mode=provider_mode), meta


class LoginRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class BootstrapAdminRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=128)


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=128)
    role: str = "operator"


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=10)


@dataclass
class ArgusRuntime:
    """Assembled runtime dependencies for Phase 2 Gateway & pipeline."""

    settings: ArgusSettings
    repo_root: Path
    store: StateStore
    bus: EventBus
    object_store: ObjectStore
    graph_store: GraphStore
    vector_store: LocalVectorStore
    auth: AuthManager
    rate_limiter: LoginRateLimiter
    cipher: CredentialCipher
    vlm: VLMProvider
    profiler: SiteProfilerService
    resolver: AgentResolver
    scheduler: ComputeScheduler
    worker: InferencePipelineWorker
    event_writer: EventStoreWriter
    alert_engine: AlertEngine
    graph_builder: GraphBuilder
    live_ingestor: LiveStreamIngestor
    clip_encoder: AsyncClipEncoderPool
    uploads_dir: Path = Path(".argus_data/uploads")
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    jobs_lock: threading.Lock = field(default_factory=threading.Lock)


def build_runtime(
    repo_root: Path | None = None,
    data_dir: Path | None = None,
    settings: ArgusSettings | None = None,
) -> ArgusRuntime:
    """Assemble Argus Phase 1 runtime in local or infra mode."""
    cfg = settings or get_settings()
    validate_bind_host_and_auth(cfg.gateway_host, cfg)
    root = repo_root or Path(__file__).resolve().parents[3]
    runtime_dir = data_dir or (root / cfg.local_data_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    store = StateStore(runtime_dir / "argus.db")
    bus: EventBus = SQLiteEventBus(runtime_dir / "bus.db", max_pending=cfg.bus_max_pending)
    obj_store: ObjectStore = LocalObjectStore(runtime_dir, cfg.s3_bucket)
    graph_store: GraphStore = EmbeddedGraphStore(runtime_dir / "graph.db")
    vector_store = LocalVectorStore(runtime_dir / "vectors.db")
    auth = AuthManager(secret=cfg.jwt_secret, key_path=runtime_dir / ".jwt_secret")
    rate_limiter = LoginRateLimiter(max_attempts=5, window_sec=60.0)
    cipher = CredentialCipher(key_env=cfg.encryption_key, key_path=runtime_dir / ".enc_key")

    vlm, _vlm_meta = _build_vlm_from_config(cfg, store, cipher)

    catalog_dir = root / "catalog"
    sync_catalog(catalog_dir, store, license_policy=cfg.license_policy)

    profiler = SiteProfilerService(store, obj_store, vlm)
    resolver = AgentResolver()
    scheduler = ComputeScheduler(device=cfg.device)
    clip_encoder = AsyncClipEncoderPool(max_workers=4, max_queue=64)
    worker = InferencePipelineWorker(
        bus=bus,
        object_store=obj_store,
        vlm=vlm,
        prompts_dir=catalog_dir / "prompts",
        tmp_dir=runtime_dir / "tmp",
        clip_encoder=clip_encoder,
        allow_heuristic_fallback=cfg.allow_heuristic_fallback,
        disable_onnx=cfg.disable_onnx_for_tests,
        ir_enhance=cfg.ir_night_enhance,
        tracker_high_conf=cfg.tracker_high_conf,
        tracker_low_conf=cfg.tracker_low_conf,
    )
    event_writer = EventStoreWriter(bus, store)
    alert_engine = AlertEngine(bus, store)
    graph_builder = GraphBuilder(bus, graph_store, vector_store=vector_store)
    live_ingestor = LiveStreamIngestor()
    uploads_dir = runtime_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    return ArgusRuntime(
        settings=cfg,
        repo_root=root,
        store=store,
        bus=bus,
        object_store=obj_store,
        graph_store=graph_store,
        vector_store=vector_store,
        auth=auth,
        rate_limiter=rate_limiter,
        cipher=cipher,
        vlm=vlm,
        profiler=profiler,
        resolver=resolver,
        scheduler=scheduler,
        worker=worker,
        event_writer=event_writer,
        alert_engine=alert_engine,
        graph_builder=graph_builder,
        live_ingestor=live_ingestor,
        clip_encoder=clip_encoder,
        uploads_dir=uploads_dir,
    )


def _update_job(
    rt: ArgusRuntime,
    job_id: str | None,
    stage: str,
    progress_pct: int,
    message: str,
    **extra: Any,
) -> None:
    if not job_id:
        return
    with rt.jobs_lock:
        job = rt.jobs.get(job_id)
        if job is not None:
            job.update({"stage": stage, "progress_pct": progress_pct, "message": message, **extra})


def run_feed_pipeline(
    rt: ArgusRuntime,
    site: SiteConfig,
    feed: FeedConfig,
    job_id: str | None = None,
    run_id: str | None = None,
    is_demo: bool = False,
    force_analysis_only: bool = False,
    domain_override: dict[str, Any] | None = None,
    existing_classifier_output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute video analysis pipeline (analysis-only default/UI jobs, or legacy agent pipeline when opted in)."""
    decrypted_uri = rt.cipher.decrypt_uri(feed.source_uri)
    video_path = Path(decrypted_uri)
    if not video_path.is_absolute():
        video_path = (rt.repo_root / video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video source not found: {rt.cipher.redact_uri(decrypted_uri)}")

    active_run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    plain_feed = feed.model_copy(update={"source_uri": decrypted_uri, "status": "active"})
    encrypted_feed = plain_feed.model_copy(update={"source_uri": rt.cipher.encrypt_uri(decrypted_uri)})

    if force_analysis_only or not rt.settings.legacy_agent_mode:
        # Analysis-Only Default Pipeline: Video -> Sampling -> Detector -> ByteKalmanTracker -> Relationship Graph (+ optional real VLM)
        rt.store.upsert_feed(encrypted_feed)
        effective_fps = max(float(plain_feed.target_fps), float(rt.settings.default_analysis_fps))
        import cv2

        cap_probe = cv2.VideoCapture(str(video_path))
        if cap_probe.isOpened():
            src_total = float(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            src_fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 15.0) or 15.0
            cap_probe.release()
            est_dur = src_total / max(src_fps, 1.0)
            max_frames_budget = 180
            if est_dur > 0 and (est_dur * effective_fps) > max_frames_budget:
                effective_fps = max(1.0, round(max_frames_budget / est_dur, 2))
        else:
            cap_probe.release()

        _update_job(rt, job_id, "reading_frames", 20, f"Decoding video frames @ {effective_fps:.1f} fps...")
        ring = ClipRingBuffer(max_frames=600, fps=effective_fps)
        samples = read_video_samples(
            video_path=video_path,
            site_id=site.site_id,
            feed_id=plain_feed.feed_id,
            target_fps=effective_fps,
            ring_buffer=ring,
            use_motion_gate=False,
        )
        _update_job(
            rt,
            job_id,
            "detecting",
            35,
            f"Running {rt.worker.detector.active_model_id} + ByteKalman tracker on {len(samples)} frames...",
        )
        analysis = rt.worker.run_video_analysis(
            active_run_id,
            site,
            plain_feed,
            samples,
            ring,
            progress_cb=lambda pct, msg: _update_job(rt, job_id, "detecting", pct, msg),
            domain_override=domain_override,
            existing_classifier_output=existing_classifier_output,
        )

        _update_job(rt, job_id, "building_graph", 90, "Computing spatial/kinematic relationships & summary...")
        for node in analysis["nodes"]:
            rt.graph_store.upsert_node(node)
        for edge in analysis["edges"]:
            rt.graph_store.upsert_edge(edge)

        annotated_clip_uri = analysis["annotated_clip_uri"]
        if annotated_clip_uri:
            _update_job(rt, job_id, "encoding_video", 95, "Encoding annotated H.264 playback video...")
            rt.clip_encoder.wait_for_uri(annotated_clip_uri, timeout=20.0)

        vlm_st = rt.vlm.status()
        run_rec = AnalysisRunRecord(
            run_id=active_run_id,
            feed_id=plain_feed.feed_id,
            site_id=site.site_id,
            source_name=video_path.name,
            duration_sec=analysis["duration_sec"],
            fps=analysis["fps"],
            frames_analyzed=len(samples),
            is_grayscale_ir=analysis["is_grayscale_ir"],
            detector_model=analysis["detector_model"],
            vlm_mode=vlm_st.get("mode", "none"),
            vlm_model_id=str(analysis.get("vlm_model_id", vlm_st.get("model_id", "none"))),
            summary_text=analysis["summary_text"],
            vlm_summary=str(analysis.get("vlm_summary", "")),
            scene_captions=list(analysis.get("scene_captions", [])),
            timeline_items=analysis["timeline_items"],
            annotated_clip_uri=annotated_clip_uri,
            raw_clip_uri=analysis["raw_clip_uri"],
            entity_count=len(analysis["tracks"]),
            edge_count=len(analysis["edges"]),
            is_demo=is_demo,
            domain_id=str(analysis.get("domain_id", "general")),
            domain_name=str(analysis.get("domain_name", "General (Fallback)")),
            sub_type=str(analysis.get("sub_type", "general_scene")),
            sub_type_name=str(analysis.get("sub_type_name", "general scene")),
            domain_confidence=float(analysis.get("domain_confidence", 0.0)),
            domain_classification=dict(analysis.get("domain_classification", {})),
            domain_override=analysis.get("domain_override"),
            agent_report=dict(analysis.get("agent_report", {})),
            source_uri_enc=rt.cipher.encrypt_uri(str(video_path)),
        )
        rt.store.upsert_analysis_run(run_rec)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id="local",
                action="run_created",
                resource_type="analysis_run",
                resource_id=active_run_id,
                details={"feed_id": plain_feed.feed_id, "domain_id": run_rec.domain_id},
            )
        )

        result = {
            "mode": "analysis_only",
            "run_id": active_run_id,
            "site": site.model_dump(mode="json"),
            "feed": {**encrypted_feed.model_dump(mode="json"), "source_uri": rt.cipher.redact_uri(decrypted_uri)},
            "samples_processed": len(samples),
            "tracks": [
                {
                    "track_id": t.track_id,
                    "label": t.label,
                    "first_seen_sec": t.first_seen_sec,
                    "last_seen_sec": t.last_seen_sec,
                    "duration_sec": t.duration_sec,
                    "frame_count": t.frame_count,
                    "avg_confidence": t.avg_confidence,
                    "max_confidence": t.max_confidence,
                    "is_moving": t.is_moving,
                    "thumbnail_uri": t.thumbnail_uri,
                    "detector_class": t.detector_class or t.label,
                    "label_provenance": t.label_provenance or f"detector: {analysis['detector_model']}",
                }
                for t in analysis["tracks"]
            ],
            "entity_count": len(analysis["tracks"]),
            "edge_count": len(analysis["edges"]),
            "summary_text": analysis["summary_text"],
            "timeline_items": analysis["timeline_items"],
            "per_frame_detections": analysis["per_frame_detections"],
            "is_grayscale_ir": analysis["is_grayscale_ir"],
            "annotated_clip_uri": annotated_clip_uri,
            "active_detector_model": analysis["detector_model"],
            "vlm_mode": run_rec.vlm_mode,
            "domain_id": run_rec.domain_id,
            "domain_name": run_rec.domain_name,
            "sub_type": run_rec.sub_type,
            "sub_type_name": run_rec.sub_type_name,
            "domain_confidence": run_rec.domain_confidence,
            "domain_classification": run_rec.domain_classification,
            "domain_override": run_rec.domain_override,
            "agent_report": {
                "ran": run_rec.agent_report.get("ran", []),
                "skipped": run_rec.agent_report.get("skipped", []),
                "ran_count": run_rec.agent_report.get("ran_count", 0),
                "skipped_count": run_rec.agent_report.get("skipped_count", 0),
                "not_applicable_count": run_rec.agent_report.get("not_applicable_count", 0),
            },
        }
        _update_job(
            rt,
            job_id,
            "done",
            100,
            f"Analysis complete: {len(analysis['tracks'])} tracked entity(ies), {len(analysis['edges'])} relationship(s).",
            status="done",
            run_id=active_run_id,
            feed_id=plain_feed.feed_id,
            result=result,
        )
        return result

    _update_job(rt, job_id, "profiling", 15, "Identifying scene context and active detectors...")
    site, plain_feed, audit = rt.profiler.profile_site_feed(site, plain_feed, video_path=video_path)
    # Persist feed with encrypted source_uri so credentials stay encrypted at rest
    encrypted_feed = plain_feed.model_copy(update={"source_uri": rt.cipher.encrypt_uri(decrypted_uri)})
    rt.store.upsert_feed(encrypted_feed)
    approved = rt.store.list_agents(approved_only=True)
    resolved = rt.resolver.resolve_for_feed(site, plain_feed, approved)
    plan = rt.scheduler.build_execution_plan(plain_feed, resolved)

    _update_job(rt, job_id, "reading_frames", 35, "Reading video frames and filtering static intervals...")
    ring = ClipRingBuffer(max_frames=120, fps=10.0)
    gate = Tier0MotionGate()
    samples = read_video_samples(
        video_path=video_path,
        site_id=site.site_id,
        feed_id=plain_feed.feed_id,
        target_fps=plain_feed.target_fps,
        motion_gate=gate,
        ring_buffer=ring,
    )

    _update_job(
        rt,
        job_id,
        "detecting",
        60,
        f"Running {rt.worker.detector.active_model_id} detector across {len(samples)} active frames...",
    )
    events = rt.worker.process_sampled_frames(site, plain_feed, samples, ring, plan)

    _update_job(rt, job_id, "building_graph", 82, "Saving alerts and building entity relationship graph...")
    events_written = rt.event_writer.drain_once()
    alerts = rt.alert_engine.drain_once()
    reid_sites = {s.site_id for s in rt.store.list_sites() if s.reid_opt_in}
    graph_updates = rt.graph_builder.drain_once(reid_site_ids=reid_sites)

    annotated_clip_uri = rt.worker.last_annotated_uri_by_feed.get(plain_feed.feed_id, "")
    if annotated_clip_uri:
        _update_job(rt, job_id, "encoding_video", 92, "Encoding annotated H.264 playback video...")
        rt.clip_encoder.wait_for_uri(annotated_clip_uri, timeout=15.0)

    result = {
        "mode": "legacy_agent",
        "run_id": active_run_id,
        "site": site.model_dump(mode="json"),
        "feed": {**encrypted_feed.model_dump(mode="json"), "source_uri": rt.cipher.redact_uri(decrypted_uri)},
        "profiling_audit": audit.model_dump(mode="json"),
        "scheduled_agents": [p.agent_id for p in plan],
        "samples_processed": len(samples),
        "events_emitted": len(events),
        "events_written": events_written,
        "alerts_fired": len(alerts),
        "graph_updates": graph_updates,
        "annotated_clip_uri": annotated_clip_uri,
        "active_detector_model": rt.worker.detector.active_model_id,
        "vlm_mode": rt.vlm.status().get("mode", "none"),
    }
    _update_job(
        rt,
        job_id,
        "done",
        100,
        f"Analysis complete: {len(alerts)} alert(s), {graph_updates} graph update(s).",
        status="done",
        run_id=active_run_id,
        feed_id=plain_feed.feed_id,
        result=result,
    )
    return result


def _auth_dep(request: Request, token: str | None = Query(default=None)) -> dict[str, Any]:
    """Optional Bearer JWT when ARGUS_AUTH_ENABLED=true; no-auth local caller on loopback default."""
    rt: ArgusRuntime = request.app.state.runtime
    if not rt.settings.auth_enabled:
        caller = {"sub": "local", "role": "admin"}
        request.state.caller = caller
        return caller
    raw_auth = request.headers.get("authorization", "")
    bearer = raw_auth[7:].strip() if raw_auth.lower().startswith("bearer ") else ""
    jwt_token = bearer or (token or "")
    if not jwt_token:
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id="anonymous",
                action="auth_rejected_missing_token",
                resource_type="route",
                resource_id=request.url.path,
            )
        )
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        caller = rt.auth.verify_token(jwt_token, expected_type="access")
    except Exception as exc:
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id="anonymous",
                action="auth_rejected_invalid_token",
                resource_type="route",
                resource_id=request.url.path,
            )
        )
        raise HTTPException(status_code=401, detail=f"Invalid token: {exc}") from exc
    request.state.caller = caller
    return caller


AuthCaller = Annotated[dict[str, Any], Depends(_auth_dep)]


def _ensure_roles(rt: ArgusRuntime, caller: dict[str, Any], *allowed_roles: str) -> dict[str, Any]:
    role = str(caller.get("role", ""))
    if role not in allowed_roles:
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "unknown")),
                action="rbac_forbidden",
                resource_type="role_check",
                resource_id=",".join(allowed_roles),
                details={"caller_role": role},
            )
        )
        raise HTTPException(status_code=403, detail=f"Role '{role}' lacks permission")
    return caller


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

    app.include_router(
        create_query_router(
            rt.store,
            rt.graph_store,
            rt.vlm,
            require_auth=_auth_dep,
            legacy_agent_mode=rt.settings.legacy_agent_mode,
            vlm_getter=lambda: rt.vlm,
        )
    )

    @app.get("/api/v1/auth/status")
    def auth_status() -> dict[str, Any]:
        return {"initialized": rt.store.count_users() > 0, "auth_enabled": rt.settings.auth_enabled}

    @app.post("/api/v1/auth/bootstrap-admin")
    def bootstrap_admin(req: BootstrapAdminRequest) -> dict[str, Any]:
        if rt.store.count_users() > 0:
            raise HTTPException(
                status_code=409,
                detail="Admin already initialized; sign in as an existing admin to create users.",
            )
        try:
            pw_hash = hash_password(req.password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rt.store.create_user(req.username, pw_hash, "admin")
        pair = rt.auth.issue_token_pair(subject=req.username, role="admin")
        rt.store.store_refresh_token(pair["refresh_jti"], req.username, pair["refresh_expires_at"])
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=req.username,
                action="admin_bootstrapped",
                resource_type="user",
                resource_id=req.username,
            )
        )
        return {
            "access_token": pair["access_token"],
            "refresh_token": pair["refresh_token"],
            "token_type": "bearer",
            "expires_in": pair["expires_in"],
            "role": "admin",
            "username": req.username,
        }

    @app.post("/api/v1/auth/users")
    def create_local_user(req: CreateUserRequest, caller: AuthCaller) -> dict[str, str]:
        _ensure_roles(rt, caller, "admin")
        if req.role not in VALID_ROLES:
            raise HTTPException(status_code=400, detail=f"Invalid role: {req.role}")
        if rt.store.get_user(req.username) is not None:
            raise HTTPException(status_code=409, detail=f"User '{req.username}' already exists")
        try:
            pw_hash = hash_password(req.password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rt.store.create_user(req.username, pw_hash, req.role)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "admin")),
                action="user_created",
                resource_type="user",
                resource_id=req.username,
                details={"role": req.role},
            )
        )
        return {"username": req.username, "role": req.role}

    @app.post("/api/v1/auth/login")
    def login(req: LoginRequest, request: Request) -> dict[str, Any]:
        client_host = request.client.host if request.client else "local"
        rate_key = f"{client_host}:{req.username}"
        allowed, retry_after = rt.rate_limiter.check_allowed(rate_key)
        if not allowed:
            rt.store.append_audit_log(
                AuditLogRecord(
                    actor_id=req.username,
                    action="auth_rate_limited",
                    resource_type="auth",
                    resource_id=client_host,
                )
            )
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts",
                headers={"Retry-After": str(retry_after)},
            )

        user = rt.store.get_user(req.username)
        if user is None or not verify_password(str(user["password_hash"]), req.password):
            rt.rate_limiter.record_failure(rate_key)
            rt.store.append_audit_log(
                AuditLogRecord(
                    actor_id=req.username,
                    action="auth_login_failed",
                    resource_type="auth",
                    resource_id=req.username,
                )
            )
            raise HTTPException(status_code=401, detail="Invalid username or password")

        rt.rate_limiter.reset(rate_key)
        role = str(user["role"])
        pair = rt.auth.issue_token_pair(subject=req.username, role=role)
        rt.store.store_refresh_token(pair["refresh_jti"], req.username, pair["refresh_expires_at"])
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=req.username,
                action="auth_token_issued",
                resource_type="auth",
                resource_id=role,
            )
        )
        return {
            "access_token": pair["access_token"],
            "refresh_token": pair["refresh_token"],
            "token_type": "bearer",
            "expires_in": pair["expires_in"],
            "role": role,
            "username": req.username,
        }

    @app.post("/api/v1/auth/refresh")
    def refresh_access_token(req: RefreshRequest) -> dict[str, Any]:
        try:
            payload = rt.auth.verify_token(req.refresh_token, expected_type="refresh")
        except Exception as exc:
            raise HTTPException(status_code=401, detail=f"Invalid refresh token: {exc}") from exc
        jti = str(payload.get("jti", ""))
        username = str(payload.get("sub", ""))
        if not jti or not rt.store.is_refresh_token_active(jti):
            raise HTTPException(status_code=401, detail="Refresh token revoked or unknown")
        user = rt.store.get_user(username)
        if user is None:
            raise HTTPException(status_code=401, detail="User no longer exists")
        rt.store.revoke_refresh_token(jti)
        role = str(user["role"])
        pair = rt.auth.issue_token_pair(subject=username, role=role)
        rt.store.store_refresh_token(pair["refresh_jti"], username, pair["refresh_expires_at"])
        return {
            "access_token": pair["access_token"],
            "refresh_token": pair["refresh_token"],
            "token_type": "bearer",
            "expires_in": pair["expires_in"],
            "role": role,
            "username": username,
        }

    @app.post("/api/v1/auth/logout")
    def logout(req: RefreshRequest) -> dict[str, str]:
        try:
            payload = rt.auth.verify_token(req.refresh_token, expected_type="refresh")
            jti = str(payload.get("jti", ""))
            if jti:
                rt.store.revoke_refresh_token(jti)
        except jwt.PyJWTError:
            pass
        return {"status": "logged_out"}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        return {
            "status": "ready",
            "mode": "local-embedded",
            "approved_agents": len(rt.store.list_agents()),
            "vlm": rt.vlm.status(),
        }

    @app.get("/status")
    def status_dashboard() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "local-embedded",
            "vlm": rt.vlm.status(),
            "sites": len(rt.store.list_sites()),
            "feeds": len(rt.store.list_feeds()),
            "approved_agents": len(rt.store.list_agents()),
            "events_total": len(rt.store.list_events(limit=10000)),
            "alerts_total": len(rt.store.list_alerts(limit=1000)),
            "bus_raw_length": rt.bus.stream_length("argus.events.raw"),
            "bus_enriched_length": rt.bus.stream_length("argus.events.enriched"),
            "scheduler_degrade_level": rt.scheduler.state.degrade_level,
            "clip_encoder": rt.clip_encoder.metrics(),
            "duckdb_summary": rt.store.analytical_event_summary(),
        }

    @app.get("/api/v1/vlm/status")
    def get_vlm_status(_caller: AuthCaller) -> dict[str, Any]:
        return rt.vlm.status()

    @app.get("/api/v1/vlm/config")
    def get_vlm_config(_caller: AuthCaller) -> dict[str, Any]:
        raw_saved = rt.store.get_app_setting("vlm_config")
        saved: dict[str, Any] = {}
        if raw_saved:
            try:
                loaded = json.loads(raw_saved)
                if isinstance(loaded, dict):
                    saved = loaded
            except json.JSONDecodeError:
                saved = {}
        return {
            "provider_mode": saved.get("provider_mode", rt.settings.vlm_provider),
            "endpoint": saved.get("endpoint", rt.settings.vlm_endpoint),
            "model_id": saved.get("model_id", rt.settings.vlm_model),
            "allow_cloud_vlm": bool(saved.get("allow_cloud_vlm", rt.settings.allow_cloud_vlm)),
            "has_api_key": bool(saved.get("api_key_enc") or os.getenv("ARGUS_VLM_API_KEY")),
            "status": rt.vlm.status(),
            "hardware": detect_hardware_and_recommend_vlm().to_dict(),
        }

    @app.post("/api/v1/vlm/config")
    def update_vlm_config(req: VLMConfigRequest, caller: AuthCaller) -> dict[str, Any]:
        _ensure_roles(rt, caller, "admin", "operator")
        mode = req.provider_mode
        endpoint = req.endpoint.strip()
        model_id = req.model_id.strip()
        if mode == "local_ollama":
            endpoint = endpoint or "http://127.0.0.1:11434/v1"
            model_id = model_id or "moondream:v2"
        elif mode == "local_llama_cpp":
            endpoint = endpoint or "http://127.0.0.1:8080/v1"
            model_id = model_id or "moondream:v2"
        elif mode == "cloud_openai_compatible":
            if not req.allow_cloud_vlm:
                raise HTTPException(status_code=400, detail="Cloud VLM requires explicit opt-in checkbox (allow_cloud_vlm=true).")
            if not endpoint:
                raise HTTPException(status_code=400, detail="Cloud VLM endpoint URL is required.")
            model_id = model_id or "gpt-4o-mini"

        # Preserve prior encrypted key if user leaves api_key blank when updating URL/model
        prev_enc = ""
        raw_prev = rt.store.get_app_setting("vlm_config")
        if raw_prev:
            try:
                prev_enc = str(json.loads(raw_prev).get("api_key_enc", ""))
            except (json.JSONDecodeError, ValueError):
                prev_enc = ""
        api_key_plain = req.api_key.strip()
        if api_key_plain:
            api_key_enc = rt.cipher.encrypt_uri(api_key_plain)
        elif mode == "none":
            api_key_enc = ""
        else:
            api_key_enc = prev_enc

        if mode == "cloud_openai_compatible" and not api_key_enc and not os.getenv("ARGUS_VLM_API_KEY"):
            raise HTTPException(status_code=400, detail="Cloud VLM requires an API key.")

        payload = {
            "provider_mode": mode,
            "endpoint": endpoint,
            "model_id": model_id,
            "allow_cloud_vlm": bool(req.allow_cloud_vlm),
            "api_key_enc": api_key_enc,
        }
        rt.store.set_app_setting("vlm_config", json.dumps(payload))

        if mode == "none":
            new_vlm: VLMProvider = DisabledVLMProvider()
        else:
            decrypted_key = rt.cipher.decrypt_uri(api_key_enc) if api_key_enc else os.getenv("ARGUS_VLM_API_KEY", "")
            primary = HttpVLMProvider(
                endpoint=endpoint,
                model_id=model_id,
                allow_cloud_vlm=bool(req.allow_cloud_vlm),
                api_key=decrypted_key,
                is_cloud=(mode == "cloud_openai_compatible"),
            )
            new_vlm = ResilientVLMProvider(primary=primary, fallback=DisabledVLMProvider(), configured_mode=mode)

        rt.vlm = new_vlm
        rt.worker.vlm = new_vlm
        rt.profiler.vlm = new_vlm
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "admin")),
                action="vlm_config_updated",
                resource_type="vlm",
                resource_id=mode,
                details={"endpoint": endpoint, "model_id": model_id, "allow_cloud_vlm": req.allow_cloud_vlm},
            )
        )
        hw = detect_hardware_and_recommend_vlm()
        st = rt.vlm.status()
        endpoint_ok = st.get("mode") == "real" and bool(st.get("healthy"))
        ram_ok = hw.fits_with_headroom or (st.get("is_cloud") is True)
        return {
            "ok": endpoint_ok and ram_ok,
            "endpoint_ok": endpoint_ok,
            "ram_ok": ram_ok,
            "status": st,
            "hardware": hw.to_dict(),
            "guidance": [],
        }

    @app.post("/api/v1/vlm/test")
    def test_vlm_connection(_caller: AuthCaller) -> dict[str, Any]:
        hw = detect_hardware_and_recommend_vlm()
        st = rt.vlm.status()
        ok = st.get("mode") == "real" and bool(st.get("healthy"))
        ram_ok = hw.fits_with_headroom or (st.get("is_cloud") is True)
        guidance: list[str] = []
        if not st.get("is_cloud"):
            if not hw.ollama_running:
                guidance.append("Start Ollama locally (`ollama serve`) or launch llama.cpp `llama-server --port 8080`.")
            if hw.ollama_running and not hw.ollama_models:
                guidance.append(f"Pull an Apache-2.0 vision model: `ollama pull {hw.recommended_model or 'moondream:v2'}`")
            if not hw.fits_with_headroom:
                guidance.append(
                    f"Free RAM is {hw.ram_available_gb} GB (< {hw.recommended_min_free_gb} GB needed for local VLM). "
                    "Close background apps to free RAM, or configure an explicit cloud API key."
                )
        return {
            "ok": ok and ram_ok,
            "endpoint_ok": ok,
            "ram_ok": ram_ok,
            "status": st,
            "hardware": hw.to_dict(),
            "guidance": guidance,
        }

    @app.get("/api/v1/capabilities")
    def get_capabilities(_caller: AuthCaller) -> dict[str, Any]:
        return {
            "legacy_agent_mode": rt.settings.legacy_agent_mode,
            "vlm": rt.vlm.status(),
            "hardware_vlm": detect_hardware_and_recommend_vlm().to_dict(),
            "detector_model": rt.worker.detector.active_model_id,
            "default_analysis_fps": rt.settings.default_analysis_fps,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=render_prometheus_metrics(), media_type="text/plain; version=0.0.4")

    @app.get("/api/v1/videos/available")
    def list_available_videos(_caller: AuthCaller) -> list[dict[str, Any]]:
        """List locally available real clips (evals/real_clips) and uploaded files (synthetic separated)."""
        items: list[dict[str, Any]] = []
        exts = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
        real_dir = rt.repo_root / "evals" / "real_clips"
        if real_dir.exists():
            for p in sorted(real_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    items.append(
                        {
                            "label": f"{p.name} (Real clip)",
                            "path": str(p.relative_to(rt.repo_root).as_posix()),
                            "kind": "real",
                            "size_bytes": p.stat().st_size,
                        }
                    )
        if rt.uploads_dir.exists():
            for p in sorted(rt.uploads_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    items.append(
                        {
                            "label": f"{p.name} (Uploaded)",
                            "path": str(p.resolve()),
                            "kind": "uploaded",
                            "size_bytes": p.stat().st_size,
                        }
                    )
        return items

    @app.post("/api/v1/videos/upload")
    async def upload_video(
        caller: AuthCaller,
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        """Upload a local video file securely for analysis without leaving the workspace."""
        _ensure_roles(rt, caller, "operator", "admin")
        raw_name = Path(file.filename or "upload.mp4").name
        safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name).stem)[:48] or "video"
        ext = Path(raw_name).suffix.lower()
        if ext not in {".mp4", ".avi", ".mkv", ".mov", ".webm"}:
            raise HTTPException(status_code=400, detail="Unsupported video extension (use .mp4, .avi, .mkv, .mov, or .webm)")
        dest = rt.uploads_dir / f"{safe_stem}_{uuid.uuid4().hex[:8]}{ext}"
        data = await file.read()
        if not data or len(data) > 250 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Video file must be non-empty and <= 250 MB")
        dest.write_bytes(data)
        return {"filename": raw_name, "source_uri": str(dest.resolve()), "size_bytes": len(data)}

    @app.post("/api/v1/jobs/analyze")
    def start_analysis_job(
        req: CreateFeedRequest,
        caller: AuthCaller,
    ) -> dict[str, Any]:
        """Start asynchronous video analysis with live step-by-step progress."""
        _ensure_roles(rt, caller, "operator", "admin")
        site = rt.store.get_site(req.site_id) or SiteConfig(site_id=req.site_id, name=req.site_name)
        rt.store.upsert_site(site)
        encrypted_uri = rt.cipher.encrypt_uri(req.source_uri)
        feed = FeedConfig(
            feed_id=req.feed_id,
            site_id=req.site_id,
            name=req.name,
            source_type=req.source_type,  # type: ignore[arg-type]
            source_uri=encrypted_uri,
            target_fps=req.target_fps,
            zones=req.zones,
        )
        rt.store.upsert_feed(feed)

        run_id = f"run-{uuid.uuid4().hex[:10]}"
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        with rt.jobs_lock:
            rt.jobs[job_id] = {
                "job_id": job_id,
                "run_id": run_id,
                "feed_id": req.feed_id,
                "status": "running",
                "stage": "queued",
                "progress_pct": 5,
                "message": "Queued video analysis...",
            }

        override_payload = (
            {"domain_id": req.domain_override, "sub_type": req.sub_type_override or ""}
            if req.domain_override
            else None
        )

        def _worker_thread() -> None:
            try:
                run_feed_pipeline(
                    rt,
                    site,
                    feed,
                    job_id=job_id,
                    run_id=run_id,
                    is_demo=req.is_demo,
                    force_analysis_only=True,
                    domain_override=override_payload,
                )
            except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
                _update_job(rt, job_id, "failed", 100, str(exc), status="failed", error=str(exc))

        threading.Thread(target=_worker_thread, daemon=True).start()
        return {"job_id": job_id, "run_id": run_id, "feed_id": req.feed_id, "status": "running"}

    @app.get("/api/v1/jobs/{job_id}")
    def get_job_status(job_id: str, _caller: AuthCaller) -> dict[str, Any]:
        with rt.jobs_lock:
            job = rt.jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return dict(job)

    @app.get("/api/v1/runs")
    def list_runs(_caller: AuthCaller, include_demo: bool = False) -> list[dict[str, Any]]:
        return [r.model_dump(mode="json", exclude={"source_uri_enc"}) for r in rt.store.list_analysis_runs(include_demo=include_demo)]

    @app.delete("/api/v1/runs/{run_id}")
    def delete_run(run_id: str, caller: AuthCaller) -> dict[str, Any]:
        _ensure_roles(rt, caller, "operator", "admin")
        deleted_run = rt.store.delete_analysis_run(run_id)
        deleted_graph = rt.graph_store.delete_run(run_id)
        if not deleted_run and deleted_graph == 0:
            raise HTTPException(status_code=404, detail="Analysis run not found")
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id="local",
                action="run_deleted",
                resource_type="analysis_run",
                resource_id=run_id,
                details={"graph_items_removed": deleted_graph},
            )
        )
        return {"deleted": True, "run_id": run_id, "graph_items_removed": deleted_graph}

    @app.post("/api/v1/runs/{run_id}/rerun")
    def rerun_with_domain_override(
        run_id: str,
        req: RerunDomainRequest,
        caller: AuthCaller,
    ) -> dict[str, Any]:
        """Re-run analysis for run_id under a user-overridden domain/sub-type while preserving classifier output for audit."""
        _ensure_roles(rt, caller, "operator", "admin")
        from datetime import UTC, datetime

        from services.inference_worker.domain_classifier import load_domain_registry

        run_rec = rt.store.get_analysis_run(run_id)
        if run_rec is None:
            raise HTTPException(status_code=404, detail="Analysis run not found")

        domains_by_id = {str(d["id"]): d for d in load_domain_registry(rt.repo_root / "platform" / "registry" / "domains.yaml")}
        if req.domain_id not in domains_by_id:
            raise HTTPException(status_code=400, detail=f"Unknown domain_id '{req.domain_id}'")

        # Locate source clip from encrypted original path or ObjectStore raw_clip_uri
        src_path = Path(rt.cipher.decrypt_uri(run_rec.source_uri_enc)) if run_rec.source_uri_enc else None
        if src_path is None or not src_path.exists():
            feed_rec = rt.store.get_feed(run_rec.feed_id)
            if feed_rec is not None:
                cand = Path(rt.cipher.decrypt_uri(feed_rec.source_uri))
                if cand.exists() and cand.name == run_rec.source_name:
                    src_path = cand
        if (src_path is None or not src_path.exists()) and run_rec.raw_clip_uri:
            raw_bytes = rt.object_store.get_bytes(run_rec.raw_clip_uri)
            tmp_vid = rt.tmp_dir / f"rerun_{run_id}.mp4"
            tmp_vid.write_bytes(raw_bytes)
            src_path = tmp_vid
        if src_path is None or not src_path.exists():
            raise HTTPException(status_code=404, detail="Original video source for re-run not available")

        site = rt.store.get_site(run_rec.site_id) or SiteConfig(site_id=run_rec.site_id, name="Local Site")
        feed_rec = rt.store.get_feed(run_rec.feed_id) or FeedConfig(
            feed_id=run_rec.feed_id,
            site_id=run_rec.site_id,
            name=run_rec.source_name,
            source_type="file",
            source_uri=rt.cipher.encrypt_uri(str(src_path)),
            target_fps=max(5.0, run_rec.fps or 10.0),
        )
        feed_for_rerun = feed_rec.model_copy(update={"source_uri": rt.cipher.encrypt_uri(str(src_path))})

        rt.graph_store.delete_run(run_id)
        override_info = {
            "domain_id": req.domain_id,
            "sub_type": req.sub_type or domains_by_id[req.domain_id]["sub_types"][0]["id"],
            "overridden_by": "local",
            "overridden_at": datetime.now(UTC).isoformat(),
        }
        preserved_clf = dict(run_rec.domain_classification)
        if not preserved_clf and run_rec.domain_id:
            preserved_clf = {
                "domain_id": run_rec.domain_id,
                "domain_name": run_rec.domain_name,
                "sub_type": run_rec.sub_type,
                "sub_type_name": run_rec.sub_type_name,
                "confidence": run_rec.domain_confidence,
            }

        run_feed_pipeline(
            rt,
            site,
            feed_for_rerun,
            run_id=run_id,
            is_demo=run_rec.is_demo,
            force_analysis_only=True,
            domain_override=override_info,
            existing_classifier_output=preserved_clf,
        )
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id="local",
                action="domain_override_rerun",
                resource_type="analysis_run",
                resource_id=run_id,
                details=override_info,
            )
        )
        return get_run_results(run_id, caller)

    @app.get("/api/v1/runs/{run_id}/results")
    def get_run_results(run_id: str, _caller: AuthCaller) -> dict[str, Any]:
        run_rec = rt.store.get_analysis_run(run_id)
        if run_rec is None:
            raise HTTPException(status_code=404, detail="Analysis run not found")
        raw_sub = rt.graph_store.query_subgraph(run_id=run_id, limit=500)
        graph = enrich_subgraph_louvain(raw_sub)
        playback_uri = run_rec.annotated_clip_uri or run_rec.raw_clip_uri
        return {
            "run": run_rec.model_dump(mode="json", exclude={"source_uri_enc"}),
            "graph": graph,
            "annotated_clip_url": f"/api/v1/evidence/clips?uri={quote(playback_uri, safe='')}" if playback_uri else "",
            "raw_clip_url": f"/api/v1/evidence/clips?uri={quote(run_rec.raw_clip_uri, safe='')}" if run_rec.raw_clip_uri else "",
            "vlm_status": rt.vlm.status(),
            "legacy_agent_mode": rt.settings.legacy_agent_mode,
        }

    @app.get("/api/v1/feeds/{feed_id}/results")
    def get_feed_results(feed_id: str, _caller: AuthCaller) -> dict[str, Any]:
        """Return analysis run results (or legacy alert/event summary if legacy_agent_mode is enabled)."""
        feed = rt.store.get_feed(feed_id)
        if feed is None:
            raise HTTPException(status_code=404, detail="Feed not found")
        runs = [r for r in rt.store.list_analysis_runs(include_demo=True, limit=100) if r.feed_id == feed_id]
        latest_run = runs[0] if runs else None
        if latest_run is not None and not rt.settings.legacy_agent_mode:
            playback_uri = latest_run.annotated_clip_uri or latest_run.raw_clip_uri
            return {
                "mode": "analysis_only",
                "run_id": latest_run.run_id,
                "run": latest_run.model_dump(mode="json", exclude={"source_uri_enc"}),
                "feed": {**feed.model_dump(mode="json"), "source_uri": rt.cipher.redact_uri(rt.cipher.decrypt_uri(feed.source_uri))},
                "annotated_clip_uri": latest_run.annotated_clip_uri,
                "annotated_clip_url": f"/api/v1/evidence/clips?uri={quote(playback_uri, safe='')}" if playback_uri else "",
                "raw_clip_uri": latest_run.raw_clip_uri,
                "alerts": [],
                "events_count": latest_run.frames_analyzed,
                "vlm_status": rt.vlm.status(),
                "active_detector_model": latest_run.detector_model,
            }
        alerts = sorted(rt.store.list_alerts(feed_id=feed_id, limit=500), key=lambda a: a.frame_offset_ms)
        events = rt.store.list_events(feed_id=feed_id, limit=1000)
        ann_uri = rt.worker.last_annotated_uri_by_feed.get(feed_id, "")
        if not ann_uri:
            for ev in events:
                uri = ev.metadata.get("annotated_clip_uri")
                if isinstance(uri, str) and uri:
                    ann_uri = uri
                    break
        raw_uri = alerts[0].clip_uri if alerts else (events[0].evidence.clip_uri if events else "")
        playback_uri = ann_uri or raw_uri
        return {
            "mode": "legacy_agent",
            "run_id": latest_run.run_id if latest_run else None,
            "feed": {**feed.model_dump(mode="json"), "source_uri": rt.cipher.redact_uri(rt.cipher.decrypt_uri(feed.source_uri))},
            "annotated_clip_uri": ann_uri,
            "annotated_clip_url": f"/api/v1/evidence/clips?uri={quote(playback_uri, safe='')}" if playback_uri else "",
            "raw_clip_uri": raw_uri,
            "alerts": [
                {
                    **a.model_dump(mode="json"),
                    "clip_url": f"/api/v1/evidence/clips?uri={quote(a.clip_uri, safe='')}",
                }
                for a in alerts
            ],
            "events_count": len(events),
            "vlm_status": rt.vlm.status(),
            "active_detector_model": rt.worker.detector.active_model_id,
        }

    @app.get("/api/v1/sites")
    def list_sites(_caller: AuthCaller) -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in rt.store.list_sites()]

    @app.post("/api/v1/sites/{site_id}/reid")
    def set_site_reid_opt_in(
        site_id: str,
        caller: AuthCaller,
        opt_in: bool = Query(...),
    ) -> dict[str, Any]:
        _ensure_roles(rt, caller, "admin")
        site = rt.store.get_site(site_id)
        if site is None:
            raise HTTPException(status_code=404, detail="Site not found")
        site.reid_opt_in = opt_in
        rt.store.upsert_site(site)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "admin")),
                action="reid_opt_in_changed",
                resource_type="site",
                resource_id=site_id,
                details={"reid_opt_in": opt_in},
            )
        )
        return site.model_dump(mode="json")

    @app.get("/api/v1/feeds")
    def list_feeds(
        _caller: AuthCaller, site_id: str | None = None
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for f in rt.store.list_feeds(site_id=site_id):
            d = f.model_dump(mode="json")
            decrypted = rt.cipher.decrypt_uri(f.source_uri)
            d["source_uri"] = rt.cipher.redact_uri(decrypted)
            out.append(d)
        return out

    @app.post("/api/v1/feeds")
    def create_and_process_feed(
        req: CreateFeedRequest,
        caller: AuthCaller,
    ) -> dict[str, Any]:
        _ensure_roles(rt, caller, "operator", "admin")
        site = rt.store.get_site(req.site_id) or SiteConfig(site_id=req.site_id, name=req.site_name)
        rt.store.upsert_site(site)
        encrypted_uri = rt.cipher.encrypt_uri(req.source_uri)
        feed = FeedConfig(
            feed_id=req.feed_id,
            site_id=req.site_id,
            name=req.name,
            source_type=req.source_type,  # type: ignore[arg-type]
            source_uri=encrypted_uri,
            target_fps=req.target_fps,
            zones=req.zones,
        )
        rt.store.upsert_feed(feed)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "operator")),
                action="feed_created",
                resource_type="feed",
                resource_id=feed.feed_id,
                details={"site_id": site.site_id, "source_type": feed.source_type},
            )
        )
        if not req.process_now:
            return {"feed": {**feed.model_dump(mode="json"), "source_uri": rt.cipher.redact_uri(req.source_uri)}}
        try:
            return run_feed_pipeline(rt, site, feed)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/feeds/{feed_id}/profiling-audit")
    def feed_profiling_audit(
        feed_id: str, _caller: AuthCaller
    ) -> list[dict[str, Any]]:
        audits = [a for a in rt.store.list_profiling_audits() if a.feed_id == feed_id]
        return [a.model_dump(mode="json") for a in audits]

    @app.post("/api/v1/feeds/{feed_id}/reprofile")
    def reprofile_feed(
        feed_id: str,
        caller: AuthCaller,
        trigger: str = Query(default="manual_recheck"),
    ) -> dict[str, Any]:
        _ensure_roles(rt, caller, "operator", "admin")
        feed = rt.store.get_feed(feed_id)
        if feed is None:
            raise HTTPException(status_code=404, detail="Feed not found")
        site = rt.store.get_site(feed.site_id)
        if site is None:
            raise HTTPException(status_code=404, detail="Site not found")
        decrypted_uri = rt.cipher.decrypt_uri(feed.source_uri)
        video_path = Path(decrypted_uri)
        if not video_path.is_absolute():
            video_path = (rt.repo_root / video_path).resolve()
        plain_feed = feed.model_copy(update={"source_uri": decrypted_uri})
        site, plain_feed, audit = rt.profiler.profile_site_feed(
            site,
            plain_feed,
            video_path=video_path if video_path.exists() else None,
            trigger=trigger,
        )
        encrypted_feed = plain_feed.model_copy(update={"source_uri": rt.cipher.encrypt_uri(decrypted_uri)})
        rt.store.upsert_feed(encrypted_feed)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "operator")),
                action="feed_reprofiled",
                resource_type="feed",
                resource_id=feed_id,
                details={"trigger": trigger, "industry": site.inferred_industry_id},
            )
        )
        return {
            "site": site.model_dump(mode="json"),
            "feed": {**encrypted_feed.model_dump(mode="json"), "source_uri": rt.cipher.redact_uri(decrypted_uri)},
            "audit": audit.model_dump(mode="json"),
        }

    @app.get("/api/v1/feeds/{feed_id}/health")
    def feed_health(
        feed_id: str, _caller: AuthCaller
    ) -> dict[str, Any]:
        feed = rt.store.get_feed(feed_id)
        if feed is None:
            raise HTTPException(status_code=404, detail="Feed not found")
        h = rt.live_ingestor.health.get(feed_id)
        if h is None:
            return {"feed_id": feed_id, "status": feed.status, "reconnect_attempts": 0, "frames_dropped": 0}
        return {
            "feed_id": h.feed_id,
            "status": h.status,
            "reconnect_attempts": h.reconnect_attempts,
            "frames_decoded": h.frames_decoded,
            "frames_dropped": h.frames_dropped,
            "last_error": h.last_error,
        }

    @app.get("/api/v1/catalog/agents")
    def list_catalog_agents(_caller: AuthCaller, maturity: str | None = None) -> list[dict[str, Any]]:
        agents = rt.store.list_agents(approved_only=False)
        out: list[dict[str, Any]] = []
        for ag in agents:
            m = ag.get("maturity", "experimental")
            if maturity and m != maturity:
                continue
            enabled = ag.get("execution", {}).get("enabled_by_default", m != "experimental")
            out.append({**ag, "maturity": m, "enabled_by_default": enabled})
        return out

    @app.get("/api/v1/catalog/industries")
    def list_catalog_industries(_caller: AuthCaller) -> list[dict[str, Any]]:
        return rt.store.list_industries()

    @app.get("/api/v1/catalog/capability-skills")
    def list_capability_skills(
        _caller: AuthCaller,
        industry: str | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        skills = rt.store.list_capability_skills()
        agents_by_id = {a["metadata"]["agent_id"]: a for a in rt.store.list_agents(approved_only=False)}
        feeds = rt.store.list_feeds()
        sites = {s.site_id: s for s in rt.store.list_sites()}
        out: list[dict[str, Any]] = []
        for sk in skills:
            inds = sk.get("supported_industries", [])
            if industry and "*" not in inds and industry not in inds:
                continue
            member_ids = [a["agent_id"] for a in sk.get("agents", [])]
            if category:
                member_cats = {
                    agents_by_id[aid]["metadata"]["category_id"]
                    for aid in member_ids
                    if aid in agents_by_id
                }
                if category not in member_cats:
                    continue
            matching_feeds = [
                f.feed_id
                for f in feeds
                if "*" in inds
                or (f.site_id in sites and sites[f.site_id].inferred_industry_id in inds)
            ]
            out.append(
                {
                    **sk,
                    "agents": [
                        {
                            **a,
                            "maturity": agents_by_id.get(a["agent_id"], {}).get("maturity", "experimental"),
                            "enabled_by_default": agents_by_id.get(a["agent_id"], {})
                            .get("execution", {})
                            .get("enabled_by_default", True),
                        }
                        for a in sk.get("agents", [])
                    ],
                    "active_feed_count": len(matching_feeds),
                    "active_feeds": matching_feeds,
                }
            )
        return out

    @app.get("/api/v1/domains")
    def list_domains_registry(_caller: AuthCaller) -> dict[str, Any]:
        """Return declarative 16-domain taxonomy, sub-types, and agent summary counts."""
        from services.inference_worker.domain_agents import build_domain_sankey_data
        from services.inference_worker.domain_classifier import load_domain_registry

        domains_yaml = rt.repo_root / "platform" / "registry" / "domains.yaml"
        agents_dir = rt.repo_root / "platform" / "registry" / "domain_agents"
        return {
            "domains": load_domain_registry(domains_yaml),
            "sankey": build_domain_sankey_data(domains_yaml, agents_dir),
        }

    @app.get("/api/v1/catalog/sankey")
    def catalog_sankey(_caller: AuthCaller, scope: str = "legacy") -> dict[str, Any]:
        """Compute cross-industry/domain reuse Sankey nodes and links from declarative registries."""
        from services.inference_worker.domain_agents import build_domain_sankey_data

        domains_yaml = rt.repo_root / "platform" / "registry" / "domains.yaml"
        agents_dir = rt.repo_root / "platform" / "registry" / "domain_agents"
        domain_sankey = build_domain_sankey_data(domains_yaml, agents_dir)
        if scope == "domains":
            return domain_sankey

        agents = rt.store.list_agents(approved_only=True)
        industries = [
            i["industry_id"] for i in rt.store.list_industries() if i["industry_id"] != "generic-fallback"
        ]
        ind_cat_counts: dict[tuple[str, str], int] = {}
        cat_agent_counts: dict[tuple[str, str], int] = {}
        reuse_rows: list[dict[str, Any]] = []
        maturity_counts: dict[str, int] = {"real_detector": 0, "vlm_dependent": 0, "experimental": 0}

        for ag in agents:
            aid = ag["metadata"]["agent_id"]
            cat = ag["metadata"]["category_id"]
            maturity = ag.get("maturity", "experimental")
            enabled_default = bool(ag.get("execution", {}).get("enabled_by_default", maturity != "experimental"))
            maturity_counts[maturity] = maturity_counts.get(maturity, 0) + 1
            supp = ag["compatibility"]["supported_industries"]
            matched_inds = industries if "*" in supp else [i for i in supp if i in industries]
            for ind in matched_inds:
                ind_cat_counts[(ind, cat)] = ind_cat_counts.get((ind, cat), 0) + 1
            cat_agent_counts[(cat, aid)] = len(matched_inds)
            reuse_rows.append(
                {
                    "agent_id": aid,
                    "category_id": cat,
                    "tier": ag["execution"]["tier"],
                    "maturity": maturity,
                    "enabled_by_default": enabled_default,
                    "industry_count": len(matched_inds),
                    "industries": matched_inds,
                }
            )

        categories = sorted({a["metadata"]["category_id"] for a in agents})
        reuse_rows.sort(key=lambda r: (-r["industry_count"], r["agent_id"]))
        top_agents = [r["agent_id"] for r in reuse_rows[:18]]
        maturity_by_id = {r["agent_id"]: r["maturity"] for r in reuse_rows}

        nodes = (
            [{"id": f"ind:{i}", "label": i, "column": 0} for i in industries]
            + [{"id": f"cat:{c}", "label": c, "column": 1} for c in categories]
            + [{"id": f"agt:{a}", "label": a, "column": 2, "maturity": maturity_by_id.get(a, "experimental")} for a in top_agents]
        )
        links = [
            {"source": f"ind:{ind}", "target": f"cat:{cat}", "value": val}
            for (ind, cat), val in sorted(ind_cat_counts.items())
        ] + [
            {"source": f"cat:{cat}", "target": f"agt:{aid}", "value": val}
            for (cat, aid), val in sorted(cat_agent_counts.items())
            if aid in set(top_agents)
        ]
        return {
            "nodes": nodes,
            "links": links,
            "reuse_summary": reuse_rows,
            "maturity_counts": maturity_counts,
            "domain_sankey": domain_sankey,
        }

    @app.get("/api/v1/alerts")
    def list_alerts(
        _caller: AuthCaller, feed_id: str | None = None
    ) -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in rt.store.list_alerts(feed_id=feed_id)]

    @app.post("/api/v1/alerts/{alert_id}/feedback")
    def update_alert_feedback(
        alert_id: str,
        req: AlertFeedbackRequest,
        caller: AuthCaller,
    ) -> dict[str, Any]:
        _ensure_roles(rt, caller, "operator", "analyst", "analyst_reid", "admin")
        alerts = rt.store.list_alerts(limit=500)
        target = next((a for a in alerts if a.alert_id == alert_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        target.status = req.status  # type: ignore[assignment]
        rt.store.upsert_alert(target)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", req.actor_id)),
                action="alert_feedback",
                resource_type="alert",
                resource_id=alert_id,
                details={"status": req.status},
            )
        )
        return target.model_dump(mode="json")

    @app.get("/api/v1/evidence/clips")
    def stream_evidence_clip(
        request: Request,
        caller: AuthCaller,
        uri: str = Query(...),
    ) -> Response:
        decoded = unquote(uri)
        rt.clip_encoder.wait_for_uri(decoded, timeout=8.0)
        try:
            data = rt.object_store.get_bytes(decoded)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "operator")),
                action="evidence_clip_accessed",
                resource_type="clip",
                resource_id=decoded,
            )
        )
        media_type = "image/jpeg" if decoded.endswith(".jpg") else "video/mp4"
        total = len(data)
        range_header = request.headers.get("range")
        if range_header and range_header.startswith("bytes="):
            spec = range_header.replace("bytes=", "").split(",")[0].strip()
            parts = spec.split("-")
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if len(parts) > 1 and parts[1] else total - 1
            start = max(0, min(start, total - 1))
            end = max(start, min(end, total - 1))
            chunk = data[start : end + 1]
            return Response(
                content=chunk,
                status_code=206,
                media_type=media_type,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Content-Length": str(len(chunk)),
                },
            )
        return StreamingResponse(
            iter([data]),
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", "Content-Length": str(total)},
        )

    @app.get("/api/v1/audit-logs")
    def get_audit_logs(caller: AuthCaller) -> list[dict[str, Any]]:
        _ensure_roles(rt, caller, "admin", "analyst")
        return [a.model_dump(mode="json") for a in rt.store.list_audit_logs()]

    ui_dist = rt.repo_root / "platform" / "ui" / "dist"
    if ui_dist.exists():
        assets_dir = ui_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="ui-assets")

        @app.get("/favicon.ico", include_in_schema=False)
        def serve_favicon() -> Response:
            return Response(status_code=204)

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(ui_dist / "index.html")

    return app


app = create_app()
