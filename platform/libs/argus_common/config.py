"""Centralized local-only settings for Project Argus Phase 2."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ArgusSettings(BaseSettings):
    """Configuration loaded from environment variables or defaults (zero Docker/external infra)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    local_data_dir: Path = Field(default=Path(".argus_data"), alias="ARGUS_LOCAL_DATA_DIR")
    s3_bucket: str = Field(default="argus-evidence", alias="ARGUS_S3_BUCKET")
    bus_max_pending: int = Field(default=50000, alias="ARGUS_BUS_MAX_PENDING")

    device: str = Field(default="cpu", alias="ARGUS_DEVICE")
    cpu_ram_budget_mb: int = Field(default=2048, alias="ARGUS_CPU_RAM_BUDGET_MB")
    legacy_agent_mode: bool = Field(default=False, alias="ARGUS_LEGACY_AGENT_MODE")
    vlm_provider: Literal["none", "mock", "local_http", "cloud_http"] = Field(
        default="none", alias="ARGUS_VLM_PROVIDER"
    )
    vlm_endpoint: str = Field(default="http://127.0.0.1:11434/v1", alias="ARGUS_VLM_ENDPOINT")
    vlm_model: str = Field(default="moondream:v2", alias="ARGUS_VLM_MODEL")
    allow_cloud_vlm: bool = Field(default=False, alias="ARGUS_ALLOW_CLOUD_VLM")
    allow_heuristic_fallback: bool = Field(default=False, alias="ARGUS_ALLOW_HEURISTIC_FALLBACK")
    disable_onnx_for_tests: bool = Field(default=False, alias="ARGUS_DISABLE_ONNX_FOR_TESTS")
    ir_night_enhance: bool = Field(default=True, alias="ARGUS_IR_NIGHT_ENHANCE")
    tracker_high_conf: float = Field(default=0.32, alias="ARGUS_TRACKER_HIGH_CONF")
    tracker_low_conf: float = Field(default=0.18, alias="ARGUS_TRACKER_LOW_CONF")
    default_analysis_fps: float = Field(default=10.0, alias="ARGUS_DEFAULT_ANALYSIS_FPS")
    reid_opt_in: bool = Field(default=False, alias="ARGUS_REID_OPT_IN")
    license_policy: Literal["permissive_or_copyleft", "commercial_only"] = Field(
        default="permissive_or_copyleft", alias="ARGUS_LICENSE_POLICY"
    )

    gateway_host: str = Field(default="127.0.0.1", alias="ARGUS_GATEWAY_HOST")
    gateway_port: int = Field(default=8000, alias="ARGUS_GATEWAY_PORT")
    auth_enabled: bool = Field(default=False, alias="ARGUS_AUTH_ENABLED")
    jwt_secret: str = Field(default="", alias="ARGUS_JWT_SECRET")
    encryption_key: str = Field(default="", alias="ARGUS_ENCRYPTION_KEY")


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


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
