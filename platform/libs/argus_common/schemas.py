"""Canonical Pydantic v2 schemas for Graph nodes/edges, Analysis runs, Feeds, and Audits."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

BasisType = Literal["spatial", "temporal", "kinematic", "semantic", "interaction", "agent_output", "identity"]
ObservedOrInferred = Literal["observed", "inferred"]


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class GraphNode(BaseModel):
    """Node in the Argus network graph (Entity, Zone, or Scene)."""

    node_id: str
    run_id: str | None = None
    node_kind: Literal["Entity", "Zone", "Scene"]
    entity_type: str | None = None  # person, car, bicycle, object, etc.
    label: str
    feed_id: str
    site_id: str
    track_id: str | None = None
    zone_id: str | None = None
    first_seen: datetime
    last_seen: datetime
    confidence: float = Field(ge=0.0, le=1.0)
    source_agent: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """Provenance-backed relationship between two graph nodes."""

    edge_id: str
    run_id: str | None = None
    src_id: str
    dst_id: str
    rel_type: str
    relation: str
    t_start: datetime
    t_end: datetime
    duration_sec: float = 0.0
    observation_count: int = 1
    time_ranges: list[list[float]] = Field(default_factory=list)
    min_distance: float | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    observed_or_inferred: ObservedOrInferred
    basis_type: BasisType
    basis: str = Field(min_length=3)
    source_system: str = Field(min_length=2)
    clip_uri: str = Field(min_length=3)
    frame_offset_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_basis_and_identity_rules(self) -> GraphEdge:
        if self.basis_type == "identity" and self.observed_or_inferred != "inferred":
            raise ValueError("identity basis edges must always be marked inferred")
        return self


class AnalysisRunRecord(BaseModel):
    """Self-contained analysis run metadata isolating each video run and timeline summary."""

    run_id: str
    feed_id: str
    site_id: str
    source_name: str
    created_at: datetime = Field(default_factory=utc_now)
    duration_sec: float = 0.0
    fps: float = 0.0
    frames_analyzed: int = 0
    is_grayscale_ir: bool = False
    detector_model: str = "yolox-s-coco"
    summary_text: str = ""
    timeline_items: list[dict[str, Any]] = Field(default_factory=list)
    annotated_clip_uri: str = ""
    raw_clip_uri: str = ""
    entity_count: int = 0
    edge_count: int = 0
    domain_id: str = "general"
    domain_name: str = "General (Fallback)"
    sub_type: str = "general_scene"
    sub_type_name: str = "general scene"
    domain_confidence: float = 0.0
    domain_classification: dict[str, Any] = Field(default_factory=dict)
    domain_override: dict[str, Any] | None = None
    agent_report: dict[str, Any] = Field(default_factory=dict)
    source_uri_enc: str = ""


class ZonePolygon(BaseModel):
    """Named normalized polygon zone on a camera feed."""

    zone_id: str
    name: str
    zone_type: str = "restricted"
    polygon_norm: list[list[float]] = Field(min_length=3)


class SiteConfig(BaseModel):
    """Site registry model."""

    site_id: str
    name: str
    inferred_industry_id: str = "generic-fallback"
    industry_confidence: float = 0.0
    industry_locked: bool = False
    reid_opt_in: bool = False
    timezone: str = "UTC"


class FeedConfig(BaseModel):
    """Camera feed registry model."""

    feed_id: str
    site_id: str
    name: str
    source_type: Literal["rtsp", "webcam", "file", "web_stream"] = "file"
    source_uri: str
    feed_type: str = "unknown"
    feed_type_confidence: float = 0.0
    zones: list[ZonePolygon] = Field(default_factory=list)
    target_fps: float = 5.0
    status: str = "profiling"


class AuditLogRecord(BaseModel):
    """Immutable audit log record for registry/config changes."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    action: str
    resource_type: str
    resource_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
