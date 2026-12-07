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
    vlm_provider: Literal["mock", "local_http", "cloud_http"] = Field(
        default="mock", alias="ARGUS_VLM_PROVIDER"
    )
    vlm_endpoint: str = Field(default="http://127.0.0.1:11434/v1", alias="ARGUS_VLM_ENDPOINT")
    vlm_model: str = Field(default="moondream:v2", alias="ARGUS_VLM_MODEL")
    allow_cloud_vlm: bool = Field(default=False, alias="ARGUS_ALLOW_CLOUD_VLM")
    allow_heuristic_fallback: bool = Field(default=False, alias="ARGUS_ALLOW_HEURISTIC_FALLBACK")
    disable_onnx_for_tests: bool = Field(default=False, alias="ARGUS_DISABLE_ONNX_FOR_TESTS")
    reid_opt_in: bool = Field(default=False, alias="ARGUS_REID_OPT_IN")
    license_policy: Literal["permissive_or_copyleft", "commercial_only"] = Field(
        default="permissive_or_copyleft", alias="ARGUS_LICENSE_POLICY"
    )

    gateway_host: str = Field(default="127.0.0.1", alias="ARGUS_GATEWAY_HOST")
    gateway_port: int = Field(default=8000, alias="ARGUS_GATEWAY_PORT")
    auth_enabled: bool = Field(default=True, alias="ARGUS_AUTH_ENABLED")
    jwt_secret: str = Field(default="", alias="ARGUS_JWT_SECRET")
    encryption_key: str = Field(default="", alias="ARGUS_ENCRYPTION_KEY")


@lru_cache(maxsize=1)
def get_settings() -> ArgusSettings:
    """Return cached settings instance."""
    return ArgusSettings()
