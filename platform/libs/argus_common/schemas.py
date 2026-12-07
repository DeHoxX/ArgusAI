"""Canonical Pydantic v2 schemas for Event v1, Graph nodes/edges, Registry, and Audits."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

ClaimKind = Literal["detection", "prediction"]
Severity = Literal["info", "low", "medium", "high", "critical"]
BasisType = Literal["spatial", "temporal", "kinematic", "semantic", "interaction", "agent_output", "identity"]
ObservedOrInferred = Literal["observed", "inferred"]


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class EntityDetection(BaseModel):
    """Single tracked entity inside an Event v1 payload."""

    entity_key: str
    track_id: str
    label: str
    bbox_norm: list[float] = Field(min_length=4, max_length=4)
    confidence: float = Field(ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)


class EvidenceRef(BaseModel):
    """Immutable references to video clip and keyframe evidence."""

    clip_id: str
    clip_uri: str
    keyframe_uris: list[str] = Field(default_factory=list)
    frame_indices: list[int] = Field(default_factory=list)
    frame_offset_ms: int = Field(default=0, ge=0)


class EventProvenance(BaseModel):
    """Exact model, prompt, and rule lineage that produced the event."""

    model_id: str
    model_version: str
    prompt_id: str = "none"
    prompt_version: str = "0"
    rule_id: str = "none"


class EventV1(BaseModel):
    """Common normalized event emitted by every Tier 1 and Tier 2 agent."""

    schema_version: Literal["1.0"] = "1.0"
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    site_id: str
    feed_id: str
    agent_id: str
    capability_skill_id: str | None = None
    event_type: str
    claim_kind: ClaimKind = "detection"
    severity: Severity = "info"
    timestamp_start: datetime
    timestamp_end: datetime
    confidence: float = Field(ge=0.0, le=1.0)
    entities: list[EntityDetection] = Field(default_factory=list)
    zone_ids: list[str] = Field(default_factory=list)
    evidence: EvidenceRef
    provenance: EventProvenance
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphNode(BaseModel):
    """Node in the Argus network graph (Entity, Zone, Scene, or legacy Event)."""

    node_id: str
    run_id: str | None = None
    node_kind: Literal["Entity", "Zone", "Scene", "Event"]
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
    vlm_mode: str = "none"
    vlm_model_id: str = "none"
    summary_text: str = ""
    vlm_summary: str = ""
    scene_captions: list[dict[str, Any]] = Field(default_factory=list)
    timeline_items: list[dict[str, Any]] = Field(default_factory=list)
    annotated_clip_uri: str = ""
    raw_clip_uri: str = ""
    entity_count: int = 0
    edge_count: int = 0
    is_demo: bool = False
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


class AlertRecord(BaseModel):
    """Deduplicated alert produced by argus-alert-engine."""

    alert_id: str = Field(default_factory=lambda: str(uuid4()))
    site_id: str
    feed_id: str
    agent_id: str
    event_type: str
    severity: Severity
    claim_kind: ClaimKind
    dedup_key: str
    first_seen_at: datetime
    last_seen_at: datetime
    event_count: int = 1
    peak_confidence: float = Field(ge=0.0, le=1.0)
    clip_uri: str
    frame_offset_ms: int = 0
    status: Literal["open", "acknowledged", "false_positive"] = "open"
    verification_status: str = "verified"
    summary: str = ""


class SiteProfilingAuditRecord(BaseModel):
    """Audit row for VLM industry and feed-type inference."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    site_id: str
    feed_id: str | None = None
    sampled_clip_uris: list[str] = Field(default_factory=list)
    vlm_model_id: str
    prompt_version: str
    proposed_industry_id: str
    proposed_feed_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    vote_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class AuditLogRecord(BaseModel):
    """Immutable audit log record for registry/config changes."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    actor_id: str
    action: str
    resource_type: str
    resource_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


def export_event_schema(output_path: Path | None = None) -> dict[str, Any]:
    """Generate JSON Schema for EventV1 and optionally write it to disk."""
    schema = EventV1.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "ArgusEventV1"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema
