"""Centralized local-only settings for Project Argus Phase 2."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ArgusSettings(BaseSettings):
    """Configuration loaded from environment variables or defaults (zero Docker/external infra)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    local_data_dir: Path = Field(default=Path(".argus_data"), alias="ARGUS_LOCAL_DATA_DIR")
    s3_bucket: str = Field(default="argus-evidence", alias="ARGUS_S3_BUCKET")

    device: str = Field(default="cpu", alias="ARGUS_DEVICE")
    allow_heuristic_fallback: bool = Field(default=False, alias="ARGUS_ALLOW_HEURISTIC_FALLBACK")
    disable_onnx_for_tests: bool = Field(default=False, alias="ARGUS_DISABLE_ONNX_FOR_TESTS")
    ir_night_enhance: bool = Field(default=True, alias="ARGUS_IR_NIGHT_ENHANCE")
    tracker_high_conf: float = Field(default=0.32, alias="ARGUS_TRACKER_HIGH_CONF")
    tracker_low_conf: float = Field(default=0.18, alias="ARGUS_TRACKER_LOW_CONF")
    default_analysis_fps: float = Field(default=10.0, alias="ARGUS_DEFAULT_ANALYSIS_FPS")

    vlm_enabled: bool = Field(default=True, alias="ARGUS_VLM_ENABLED")
    vlm_url: str = Field(default="http://127.0.0.1:8081", alias="ARGUS_VLM_URL")
    vlm_time_budget_s: float = Field(default=180.0, alias="ARGUS_VLM_TIME_BUDGET_S")
    vlm_entity_cap: int = Field(default=12, alias="ARGUS_VLM_ENTITY_CAP")
    vlm_keyframe_cap: int = Field(default=8, alias="ARGUS_VLM_KEYFRAME_CAP")

    gateway_host: str = Field(default="127.0.0.1", alias="ARGUS_GATEWAY_HOST")
    gateway_port: int = Field(default=8000, alias="ARGUS_GATEWAY_PORT")
    auth_enabled: bool = Field(default=False, alias="ARGUS_AUTH_ENABLED")
    jwt_secret: str = Field(default="", alias="ARGUS_JWT_SECRET")
    encryption_key: str = Field(default="", alias="ARGUS_ENCRYPTION_KEY")


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_loopback_vlm_url(url: str) -> str:
    """Validate that an optional local VLM URL targets HTTP(S) on loopback only (no cloud/LAN)."""
    raw = (url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("VLM URL cannot be empty")
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"VLM URL must use http:// or https:// (got '{parsed.scheme}')")
    if parsed.username or parsed.password:
        raise ValueError("VLM URL must not include embedded credentials or userinfo")
    host = (parsed.hostname or "").strip().lower().strip("[]")
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback VLM URL '{url}'. Argus local VLM permits loopback only (127.0.0.1, localhost, ::1)."
        )
    if parsed.query or parsed.fragment:
        raise ValueError("VLM URL must be a clean base origin (no query or fragment)")
    return f"{parsed.scheme.lower()}://{parsed.netloc}{parsed.path}".rstrip("/")


def validate_bind_host_and_auth(host: str, settings: ArgusSettings) -> None:
    """Refuse non-loopback bind unless ARGUS_AUTH_ENABLED=true is set explicitly."""
    normalized = host.strip().lower().strip("[]")
    if normalized not in LOOPBACK_HOSTS and not settings.auth_enabled:
        raise ValueError(
            f"Refusing to bind non-loopback host '{host}' without ARGUS_AUTH_ENABLED=true. "
            "Use 127.0.0.1 for local no-login mode or set ARGUS_AUTH_ENABLED=true explicitly."
        )


@lru_cache(maxsize=1)
def get_settings() -> ArgusSettings:
    """Return cached settings instance."""
    return ArgusSettings()
