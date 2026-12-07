"""Centralized settings for Project Argus Phase 1."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ArgusSettings(BaseSettings):
    """Configuration loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    backend_mode: Literal["local", "infra"] = Field(default="local", alias="ARGUS_BACKEND_MODE")
    local_data_dir: Path = Field(default=Path(".argus_data"), alias="ARGUS_LOCAL_DATA_DIR")

    postgres_dsn: str = Field(
        default="postgresql://argus:changeme_local_dev_only@localhost:5432/argus",
        alias="ARGUS_POSTGRES_DSN",
    )
    redis_url: str = Field(default="redis://localhost:6379/0", alias="ARGUS_REDIS_URL")
    s3_endpoint: str = Field(default="http://localhost:9000", alias="ARGUS_S3_ENDPOINT")
    s3_bucket: str = Field(default="argus-evidence", alias="ARGUS_S3_BUCKET")
    s3_access_key: str = Field(default="argusminio", alias="ARGUS_S3_ACCESS_KEY")
    s3_secret_key: str = Field(default="changeme_minio_dev_only", alias="ARGUS_S3_SECRET_KEY")
    graph_uri: str = Field(default="bolt://localhost:7687", alias="ARGUS_GRAPH_URI")
    graph_user: str = Field(default="", alias="ARGUS_GRAPH_USER")
    graph_password: str = Field(default="", alias="ARGUS_GRAPH_PASSWORD")

    device: str = Field(default="cpu", alias="ARGUS_DEVICE")
    vlm_provider: Literal["mock", "local_http", "cloud_http"] = Field(
        default="mock", alias="ARGUS_VLM_PROVIDER"
    )
    vlm_endpoint: str = Field(default="http://localhost:8081/v1", alias="ARGUS_VLM_ENDPOINT")
    allow_cloud_vlm: bool = Field(default=False, alias="ARGUS_ALLOW_CLOUD_VLM")
    reid_opt_in: bool = Field(default=False, alias="ARGUS_REID_OPT_IN")
    license_policy: Literal["permissive_or_copyleft", "commercial_only"] = Field(
        default="permissive_or_copyleft", alias="ARGUS_LICENSE_POLICY"
    )

    gateway_host: str = Field(default="0.0.0.0", alias="ARGUS_GATEWAY_HOST")
    gateway_port: int = Field(default=8000, alias="ARGUS_GATEWAY_PORT")


@lru_cache(maxsize=1)
def get_settings() -> ArgusSettings:
    """Return cached settings instance."""
    return ArgusSettings()
