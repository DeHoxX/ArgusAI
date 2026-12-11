"""Argus API Gateway: video analysis jobs, run-isolated results, evidence streaming, metrics, and UI."""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote, unquote

import jwt
from argus_common.config import (
    ArgusSettings,
    get_settings,
    validate_bind_host_and_auth,
    validate_loopback_vlm_url,
)
from argus_common.observability import render_prometheus_metrics
from argus_common.schemas import (
    AnalysisRunRecord,
    AuditLogRecord,
    ContextMapSummaryResponse,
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
    ObjectStore,
    StateStore,
)
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from services.inference_worker.worker import InferencePipelineWorker
from services.ingest.pipeline import (
    AsyncClipEncoderPool,
    LiveStreamIngestor,
    read_video_samples,
)
from services.query_service.router import create_query_router, enrich_subgraph_louvain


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
    domain_override: str | None = None
    sub_type_override: str | None = None


class RerunDomainRequest(BaseModel):
    domain_id: str
    sub_type: str | None = None


class BuildContextMapRequest(BaseModel):
    run_ids: list[str] = Field(default_factory=list)
    name: str | None = None
    include_sensitive: bool = True
    include_vlm_signal: bool = True


class VlmConfigRequest(BaseModel):
    enabled: bool
    url: str | None = None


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
    """Assembled runtime dependencies for Argus Gateway & analysis pipeline."""

    settings: ArgusSettings
    repo_root: Path
    store: StateStore
    object_store: ObjectStore
    graph_store: GraphStore
    auth: AuthManager
    rate_limiter: LoginRateLimiter
    cipher: CredentialCipher
    worker: InferencePipelineWorker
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
    """Assemble Argus local-only runtime."""
    cfg = settings or get_settings()
    validate_bind_host_and_auth(cfg.gateway_host, cfg)
    root = repo_root or Path(__file__).resolve().parents[3]
    runtime_dir = data_dir or (root / cfg.local_data_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    store = StateStore(runtime_dir / "argus.db")
    obj_store: ObjectStore = LocalObjectStore(runtime_dir, cfg.s3_bucket)
    graph_store: GraphStore = EmbeddedGraphStore(runtime_dir / "graph.db")
    auth = AuthManager(secret=cfg.jwt_secret, key_path=runtime_dir / ".jwt_secret")
    rate_limiter = LoginRateLimiter(max_attempts=5, window_sec=60.0)
    cipher = CredentialCipher(key_env=cfg.encryption_key, key_path=runtime_dir / ".enc_key")

    clip_encoder = AsyncClipEncoderPool(max_workers=4, max_queue=64)
    worker = InferencePipelineWorker(
        object_store=obj_store,
        tmp_dir=runtime_dir / "tmp",
        models_cache_dir=root / "models_cache",
        clip_encoder=clip_encoder,
        allow_heuristic_fallback=cfg.allow_heuristic_fallback,
        disable_onnx=cfg.disable_onnx_for_tests,
        ir_enhance=cfg.ir_night_enhance,
        tracker_high_conf=cfg.tracker_high_conf,
        tracker_low_conf=cfg.tracker_low_conf,
    )
    live_ingestor = LiveStreamIngestor()
    uploads_dir = runtime_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    return ArgusRuntime(
        settings=cfg,
        repo_root=root,
        store=store,
        object_store=obj_store,
        graph_store=graph_store,
        auth=auth,
        rate_limiter=rate_limiter,
        cipher=cipher,
        worker=worker,
        live_ingestor=live_ingestor,
        clip_encoder=clip_encoder,
        uploads_dir=uploads_dir,
    )


def _get_vlm_settings(rt: ArgusRuntime) -> tuple[bool, str]:
    """Read persisted local VLM enabled state and validated loopback URL (default ON)."""
    enabled_raw = rt.store.get_app_setting("vlm_enabled")
    enabled = (enabled_raw.lower() == "true") if enabled_raw is not None else bool(rt.settings.vlm_enabled)
    url_raw = rt.store.get_app_setting("vlm_url") or rt.settings.vlm_url
    try:
        url = validate_loopback_vlm_url(url_raw)
    except ValueError:
        url = "http://127.0.0.1:8081"
    return enabled, url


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
    domain_override: dict[str, Any] | None = None,
    existing_classifier_output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute video analysis pipeline (sampling -> detector -> ByteKalmanTracker -> domain agents -> graph)."""
    decrypted_uri = rt.cipher.decrypt_uri(feed.source_uri)
    video_path = Path(decrypted_uri)
    if not video_path.is_absolute():
        video_path = (rt.repo_root / video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video source not found: {rt.cipher.redact_uri(decrypted_uri)}")

    active_run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    plain_feed = feed.model_copy(update={"source_uri": decrypted_uri, "status": "active"})
    encrypted_feed = plain_feed.model_copy(update={"source_uri": rt.cipher.encrypt_uri(decrypted_uri)})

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
    samples = read_video_samples(
        video_path=video_path,
        site_id=site.site_id,
        feed_id=plain_feed.feed_id,
        target_fps=effective_fps,
        ring_buffer=None,
        use_motion_gate=False,
        sampled_only_ring=True,
        max_edge=960,
    )
    _update_job(
        rt,
        job_id,
        "detecting",
        35,
        f"Running {rt.worker.detector.active_model_id} + ByteKalman tracker on {len(samples)} frames...",
    )
    vlm_enabled, vlm_url = _get_vlm_settings(rt)
    analysis = rt.worker.run_video_analysis(
        active_run_id,
        site,
        plain_feed,
        samples,
        None,
        progress_cb=lambda pct, msg: _update_job(rt, job_id, "detecting", pct, msg),
        domain_override=domain_override,
        existing_classifier_output=existing_classifier_output,
        vlm_enabled=vlm_enabled,
        vlm_url=vlm_url,
        vlm_entity_cap=rt.settings.vlm_entity_cap,
        vlm_keyframe_cap=rt.settings.vlm_keyframe_cap,
        vlm_time_budget_s=rt.settings.vlm_time_budget_s,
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
        summary_text=analysis["summary_text"],
        timeline_items=analysis["timeline_items"],
        annotated_clip_uri=annotated_clip_uri,
        raw_clip_uri=analysis["raw_clip_uri"],
        entity_count=len(analysis["tracks"]),
        edge_count=len(analysis["edges"]),
        domain_id=str(analysis.get("domain_id", "general")),
        domain_name=str(analysis.get("domain_name", "General (Fallback)")),
        sub_type=str(analysis.get("sub_type", "general_scene")),
        sub_type_name=str(analysis.get("sub_type_name", "general scene")),
        domain_confidence=float(analysis.get("domain_confidence", 0.0)),
        domain_classification=dict(analysis.get("domain_classification", {})),
        domain_override=analysis.get("domain_override"),
        agent_report=dict(analysis.get("agent_report", {})),
        vlm_report=dict(analysis.get("vlm_report", {})),
        source_uri_enc=rt.cipher.encrypt_uri(str(video_path)),
    )
    rt.store.upsert_analysis_run(run_rec)
    if analysis.get("run_fingerprint") is not None:
        run_fp = analysis["run_fingerprint"]
        if getattr(run_fp, "source_name", "") != video_path.name:
            run_fp = run_fp.model_copy(update={"source_name": video_path.name})
        rt.store.upsert_run_fingerprint(run_fp)
    if analysis.get("entity_fingerprints"):
        rt.store.upsert_entity_fingerprints(active_run_id, analysis["entity_fingerprints"])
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
        "vlm_report": run_rec.vlm_report,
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
    app = FastAPI(title="Argus Video Intelligence Gateway", version="0.9.2")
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
            require_auth=_auth_dep,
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
            "detector_model": rt.worker.detector.active_model_id,
        }

    @app.get("/status")
    def status_dashboard() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "local-embedded",
            "sites": len(rt.store.list_sites()),
            "feeds": len(rt.store.list_feeds()),
            "runs_total": len(rt.store.list_analysis_runs(limit=1000)),
            "clip_encoder": rt.clip_encoder.metrics(),
        }

    @app.get("/api/v1/capabilities")
    def get_capabilities(_caller: AuthCaller) -> dict[str, Any]:
        vlm_enabled, vlm_url = _get_vlm_settings(rt)
        return {
            "detector_model": rt.worker.detector.active_model_id,
            "default_analysis_fps": rt.settings.default_analysis_fps,
            "vlm_enabled": vlm_enabled,
            "vlm_url": vlm_url,
        }

    @app.get("/api/v1/vlm/status")
    def get_vlm_status(_caller: AuthCaller) -> dict[str, Any]:
        from services.inference_worker.vlm_client import (
            DEFAULT_VLM_MODEL_LABEL,
            LocalLlamaVlmClient,
        )

        enabled, url = _get_vlm_settings(rt)
        health = LocalLlamaVlmClient(url).probe_health(enabled=enabled)
        return {
            "enabled": health.enabled,
            "url": health.url,
            "reachable": health.reachable,
            "status_code": health.status_code,
            "status_label": health.status_label,
            "model_name": health.model_name or DEFAULT_VLM_MODEL_LABEL,
            "error": health.error,
            "start_command": "uv run python scripts/start_vlm_server.py --port 8081",
        }

    @app.post("/api/v1/vlm/config")
    def configure_vlm(req: VlmConfigRequest, caller: AuthCaller) -> dict[str, Any]:
        _ensure_roles(rt, caller, "operator", "admin")
        from services.inference_worker.vlm_client import (
            DEFAULT_VLM_MODEL_LABEL,
            LocalLlamaVlmClient,
        )

        cur_enabled, cur_url = _get_vlm_settings(rt)
        del cur_enabled
        target_url = req.url.strip() if (req.url and req.url.strip()) else cur_url
        try:
            validated_url = validate_loopback_vlm_url(target_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rt.store.set_app_setting("vlm_enabled", "true" if req.enabled else "false")
        rt.store.set_app_setting("vlm_url", validated_url)
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "local")),
                action="vlm_config_updated",
                resource_type="vlm",
                resource_id="local_llama_server",
                details={"enabled": req.enabled, "url": validated_url},
            )
        )
        health = LocalLlamaVlmClient(validated_url).probe_health(enabled=req.enabled)
        return {
            "enabled": health.enabled,
            "url": health.url,
            "reachable": health.reachable,
            "status_code": health.status_code,
            "status_label": health.status_label,
            "model_name": health.model_name or DEFAULT_VLM_MODEL_LABEL,
            "error": health.error,
            "start_command": "uv run python scripts/start_vlm_server.py --port 8081",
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
    def list_runs(_caller: AuthCaller) -> list[dict[str, Any]]:
        return [r.model_dump(mode="json", exclude={"source_uri_enc"}) for r in rt.store.list_analysis_runs()]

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
        }

    @app.get("/api/v1/feeds/{feed_id}/results")
    def get_feed_results(feed_id: str, _caller: AuthCaller) -> dict[str, Any]:
        """Return analysis run results for a feed."""
        feed = rt.store.get_feed(feed_id)
        if feed is None:
            raise HTTPException(status_code=404, detail="Feed not found")
        runs = [r for r in rt.store.list_analysis_runs(limit=100) if r.feed_id == feed_id]
        latest_run = runs[0] if runs else None
        if latest_run is None:
            raise HTTPException(status_code=404, detail="No analysis run found for feed")
        playback_uri = latest_run.annotated_clip_uri or latest_run.raw_clip_uri
        return {
            "mode": "analysis_only",
            "run_id": latest_run.run_id,
            "run": latest_run.model_dump(mode="json", exclude={"source_uri_enc"}),
            "feed": {**feed.model_dump(mode="json"), "source_uri": rt.cipher.redact_uri(rt.cipher.decrypt_uri(feed.source_uri))},
            "annotated_clip_uri": latest_run.annotated_clip_uri,
            "annotated_clip_url": f"/api/v1/evidence/clips?uri={quote(playback_uri, safe='')}" if playback_uri else "",
            "raw_clip_uri": latest_run.raw_clip_uri,
            "active_detector_model": latest_run.detector_model,
        }

    @app.get("/api/v1/sites")
    def list_sites(_caller: AuthCaller) -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in rt.store.list_sites()]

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

    @app.get("/api/v1/domains")
    def list_domains_registry(_caller: AuthCaller) -> dict[str, Any]:
        """Return declarative 16-domain taxonomy and sub-types."""
        from services.inference_worker.domain_agents import build_domain_sankey_data
        from services.inference_worker.domain_classifier import load_domain_registry

        domains_yaml = rt.repo_root / "platform" / "registry" / "domains.yaml"
        agents_dir = rt.repo_root / "platform" / "registry" / "domain_agents"
        return {
            "domains": load_domain_registry(domains_yaml),
            "summary": build_domain_sankey_data(domains_yaml, agents_dir),
        }

    @app.get("/api/v1/concepts")
    def list_concepts_registry(_caller: AuthCaller) -> dict[str, Any]:
        """Return declarative Concept Registry entries and Context Map weights configuration."""
        from services.inference_worker.concepts import load_concept_registry
        from services.inference_worker.context_map import load_context_map_weights

        reg = load_concept_registry(rt.repo_root / "platform" / "registry" / "concepts.yaml")
        weights = load_context_map_weights(rt.repo_root / "platform" / "registry" / "context_map_weights.yaml")
        return {
            "schema_version": reg.get("schema_version", "1.0"),
            "confidence_calibration": reg.get("confidence_calibration", {}),
            "concepts": reg.get("concepts", []),
            "weights": weights,
        }

    @app.post("/api/v1/context-maps")
    def create_context_map(req: BuildContextMapRequest, caller: AuthCaller) -> dict[str, Any]:
        """Build and persist a Cross-Video Context Map over 2+ selected analysis runs."""
        _ensure_roles(rt, caller, "operator", "admin")
        from services.inference_worker.context_map import (
            build_context_map,
            filter_context_map_graph,
        )

        try:
            cm = build_context_map(
                store=rt.store,
                graph_store=rt.graph_store,
                object_store=rt.object_store,
                run_ids=req.run_ids,
                name=req.name,
                weights_path=rt.repo_root / "platform" / "registry" / "context_map_weights.yaml",
                models_cache_dir=rt.repo_root / "models_cache",
                include_sensitive=req.include_sensitive,
                include_vlm_signal=req.include_vlm_signal,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "local")),
                action="context_map_created",
                resource_type="context_map",
                resource_id=cm.context_map_id,
                details={"run_ids": cm.run_ids, "stats": cm.stats},
            )
        )
        default_conf = float(cm.stats.get("default_min_confidence", 0.58))
        return filter_context_map_graph(
            cm,
            min_confidence=default_conf,
            include_sensitive=req.include_sensitive,
            include_vlm_signal=req.include_vlm_signal,
        )

    @app.get("/api/v1/context-maps")
    def list_context_maps_endpoint(_caller: AuthCaller) -> list[dict[str, Any]]:
        """List saved Context Maps with status and invalidation reason."""
        items = rt.store.list_context_maps(limit=100)
        return [
            {
                "context_map_id": cm.context_map_id,
                "name": cm.name,
                "run_ids": cm.run_ids,
                "status": cm.status,
                "invalidated_reason": cm.invalidated_reason,
                "weights_version": cm.weights_version,
                "created_at": cm.created_at.isoformat(),
                "stats": cm.stats,
            }
            for cm in items
        ]

    @app.get("/api/v1/context-maps/{context_map_id}/graph")
    def get_context_map_graph(
        context_map_id: str,
        _caller: AuthCaller,
        min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
        include_sensitive: bool = Query(default=False),
        include_vlm_signal: bool = Query(default=True),
        concept_types: str = Query(default=""),
        run_ids: str = Query(default=""),
    ) -> dict[str, Any]:
        """Return filtered Context Map nodes, edges, and Louvain communities."""
        from services.inference_worker.context_map import filter_context_map_graph

        cm = rt.store.get_context_map(context_map_id)
        if cm is None:
            raise HTTPException(status_code=404, detail="Context Map not found")
        ct_set = {x.strip() for x in concept_types.split(",") if x.strip()} or None
        run_set = {x.strip() for x in run_ids.split(",") if x.strip()} or None
        return filter_context_map_graph(
            cm,
            min_confidence=min_confidence,
            include_sensitive=include_sensitive,
            include_vlm_signal=include_vlm_signal,
            concept_types=ct_set,
            run_filter=run_set,
        )

    @app.get("/api/v1/context-maps/{context_map_id}/summary", response_model=ContextMapSummaryResponse)
    def get_context_map_summary(
        context_map_id: str,
        _caller: AuthCaller,
        min_strength: float = Query(default=0.0, ge=0.0, le=1.0),
        include_possible: bool = Query(default=True),
        include_vlm: bool = Query(default=True),
        concept_filter: str = Query(default=""),
        run_filter: str = Query(default=""),
    ) -> ContextMapSummaryResponse:
        """Return a deterministic, model-free summary of the filtered Context Map."""
        from services.inference_worker.context_map_summary import build_context_map_summary

        cm = rt.store.get_context_map(context_map_id)
        if cm is None:
            raise HTTPException(status_code=404, detail="Context Map not found")
        try:
            payload = build_context_map_summary(
                cm,
                cm.edges,
                cm.nodes,
                {
                    "min_strength": min_strength,
                    "include_possible": include_possible,
                    "include_vlm": include_vlm,
                    "concept_filter": concept_filter,
                    "run_filter": run_filter,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ContextMapSummaryResponse.model_validate(payload)

    @app.get("/api/v1/context-maps/{context_map_id}/edges/{edge_id}/evidence")
    def get_context_map_edge_evidence(
        context_map_id: str,
        edge_id: str,
        _caller: AuthCaller,
    ) -> dict[str, Any]:
        """Return side-by-side dual clip evidence and transparent component breakdown for an edge."""
        cm = rt.store.get_context_map(context_map_id)
        if cm is None:
            raise HTTPException(status_code=404, detail="Context Map not found")
        edge = next((e for e in cm.edges if str(e.get("edge_id", "")) == edge_id), None)
        if edge is None:
            raise HTTPException(status_code=404, detail="Context Map edge not found")
        ev = dict(edge.get("evidence") or {})
        return {
            "context_map_id": context_map_id,
            "edge_id": edge_id,
            "rel_type": edge.get("rel_type", ""),
            "confidence": edge.get("confidence", 0.0),
            "basis": edge.get("basis", ""),
            "is_cross_run": bool(edge.get("is_cross_run", False)),
            **ev,
        }

    @app.delete("/api/v1/context-maps/{context_map_id}")
    def delete_context_map_endpoint(context_map_id: str, caller: AuthCaller) -> dict[str, Any]:
        """Delete a Context Map without touching underlying analysis runs or fingerprints."""
        _ensure_roles(rt, caller, "operator", "admin")
        deleted = rt.store.delete_context_map(context_map_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Context Map not found")
        rt.store.append_audit_log(
            AuditLogRecord(
                actor_id=str(caller.get("sub", "local")),
                action="context_map_deleted",
                resource_type="context_map",
                resource_id=context_map_id,
            )
        )
        return {"deleted": True, "context_map_id": context_map_id}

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
