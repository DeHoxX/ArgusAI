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
    edge_source: Literal["geometry", "domain_agent", "vlm_proposed"] = "geometry"
    claim: str = ""
    geometry_consistent: bool | None = None
    geometry_verification_detail: str = ""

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
    vlm_report: dict[str, Any] = Field(default_factory=dict)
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


class EntityFingerprint(BaseModel):
    """Versioned compact per-entity context fingerprint computed once per run."""

    schema_version: str = "1.0"
    fingerprint_id: str
    run_id: str
    feed_id: str
    track_id: str
    node_id: str
    entity_class: str
    refined_label: str
    label_provenance: str = ""
    relabel_score: float | None = None
    first_seen_sec: float = 0.0
    last_seen_sec: float = 0.0
    duration_sec: float = 0.0
    best_frame_index: int = 0
    best_bbox_norm: list[float] = Field(default_factory=list)
    thumbnail_uri: str = ""
    motion: dict[str, Any] = Field(default_factory=dict)
    relations: dict[str, Any] = Field(default_factory=dict)
    posture: dict[str, Any] = Field(default_factory=dict)
    appearance: dict[str, Any] = Field(default_factory=dict)
    embedding_f16_b64: str = ""
    embedding_dim: int = 0
    concept_scores: list[dict[str, Any]] = Field(default_factory=list)
    vlm_attributes: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class RunFingerprint(BaseModel):
    """Versioned compact run-level context fingerprint."""

    schema_version: str = "1.0"
    run_id: str
    source_name: str
    domain_id: str = "general"
    domain_name: str = "General (Fallback)"
    sub_type: str = "general_scene"
    sub_type_name: str = "general scene"
    camera_motion: str = "static_camera"
    environment: str = "mixed"
    lighting: str = "day_color"
    is_grayscale_ir: bool = False
    duration_sec: float = 0.0
    entity_count: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    scene_embedding_f16_b64: str = ""
    embedding_dim: int = 0
    run_concepts: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ContextMapRecord(BaseModel):
    """Persisted cross-video Context Map built by reading isolated analysis runs."""

    context_map_id: str
    name: str
    run_ids: list[str] = Field(default_factory=list)
    config_version: str = "1.0"
    weights_version: str = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    status: Literal["ready", "outdated"] = "ready"
    invalidated_reason: str = ""
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class ContextMapSummaryChip(BaseModel):
    """Clickable chip linking a summary term to a Context Map concept or class-group node."""

    kind: Literal["concept", "group"]
    node_id: str
    label: str
    run_id: str | None = None
    count: int | None = None
    confidence_pct: int | None = None
    relabelled: bool = False
    unidentified: bool = False
    sensitive: bool = False


class ContextMapSummaryItem(BaseModel):
    """Single structured line item inside a Context Map summary section."""

    text: str
    node_id: str | None = None
    run_id: str | None = None
    edge_id: str | None = None
    rel_type: str | None = None
    confidence_pct: int | None = None
    basis: str | None = None
    chips: list[ContextMapSummaryChip] = Field(default_factory=list)


class ContextMapSummarySection(BaseModel):
    """Ordered section of a deterministic Context Map summary."""

    key: str
    heading: str
    items: list[ContextMapSummaryItem] = Field(default_factory=list)


class ContextMapSummaryBasedOn(BaseModel):
    """Filter state snapshot used to build the Context Map summary."""

    edge_count: int
    total_edge_count: int
    min_strength: float
    min_strength_pct: int
    include_possible: bool
    include_vlm: bool
    concept_filter: list[str] = Field(default_factory=list)
    run_filter: list[str] = Field(default_factory=list)
    line: str


class ContextMapSummaryResponse(BaseModel):
    """Schema for GET /api/v1/context-maps/{id}/summary."""

    context_map_id: str
    name: str
    status: str
    invalidated_reason: str = ""
    built_notice: str
    similarity_notice: str
    text: str
    sections: list[ContextMapSummarySection] = Field(default_factory=list)
    based_on: ContextMapSummaryBasedOn

