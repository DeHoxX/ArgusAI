"""Tier 1 & Tier 2 Inference Worker executing scheduled agents and emitting EventV1."""

from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from argus_common.bus import EventBus
from argus_common.observability import FRAMES_PROCESSED, INFERENCE_LATENCY, get_logger
from argus_common.schemas import (
    EntityDetection,
    EventProvenance,
    EventV1,
    EvidenceRef,
    FeedConfig,
    SiteConfig,
    ZonePolygon,
)
from argus_common.storage import ObjectStore

from services.inference_worker.detectors import (
    HybridCpuDetector,
    IoUTracker,
    TrackedEntity,
    compute_appearance_embedding,
)
from services.inference_worker.prompt_builder import render_prompt_template
from services.inference_worker.vlm_client import VLMProvider
from services.ingest.pipeline import AsyncClipEncoderPool, ClipRingBuffer, SampledFrame
from services.orchestrator.scheduler import ScheduledAgentPlan

logger = get_logger("argus.inference_worker")


def _point_in_polygon(px: float, py: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _bbox_center(box: list[float]) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _center_dist(b1: list[float], b2: list[float]) -> float:
    c1x, c1y = _bbox_center(b1)
    c2x, c2y = _bbox_center(b2)
    return math.hypot(c1x - c2x, c1y - c2y)


class InferencePipelineWorker:
    """Runs Tier 1 detection+tracking, trigger gate, Tier 2 verification, and EventBus emission."""

    def __init__(
        self,
        bus: EventBus,
        object_store: ObjectStore,
        vlm: VLMProvider,
        prompts_dir: Path,
        tmp_dir: Path,
        models_cache_dir: Path | None = None,
        clip_encoder: AsyncClipEncoderPool | None = None,
    ) -> None:
        self.bus = bus
        self.object_store = object_store
        self.vlm = vlm
        self.prompts_dir = prompts_dir
        self.tmp_dir = tmp_dir
        cache_dir = models_cache_dir or (prompts_dir.parents[1] / "models_cache")
        self.detector = HybridCpuDetector(models_cache_dir=cache_dir)
        self.tracker = IoUTracker()
        self.clip_encoder = clip_encoder or AsyncClipEncoderPool()
        self._last_trigger_ts: dict[tuple[str, str], datetime] = {}

    def _cooldown_ready(self, feed_id: str, agent_id: str, now: datetime, cooldown_sec: float) -> bool:
        last = self._last_trigger_ts.get((feed_id, agent_id))
        if last is None or (now - last).total_seconds() >= cooldown_sec:
            self._last_trigger_ts[(feed_id, agent_id)] = now
            return True
        return False

    def process_sampled_frames(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        sampled_frames: list[SampledFrame],
        ring_buffer: ClipRingBuffer,
        plan: list[ScheduledAgentPlan],
    ) -> list[EventV1]:
        """Run scheduled Tier 1 + Tier 2 agents across sampled frames and publish EventV1s."""
        if not sampled_frames:
            return []

        plan_by_id = {p.agent_id: p for p in plan}
        emitted: list[EventV1] = []

        # Enqueue H.264 clip transcode asynchronously so inference & alerting never block on ffmpeg
        clip_id = f"clip-{feed.feed_id}-{sampled_frames[0].frame_index}"
        clip_uri, kf_uris, offset_ms, _encode_fut = self.clip_encoder.submit_flush(
            ring_buffer, self.object_store, site.site_id, feed.feed_id, clip_id, self.tmp_dir
        )

        for sf in sampled_frames:
            t0 = time.perf_counter()
            FRAMES_PROCESSED.labels(feed_id=feed.feed_id, tier="1").inc()
            raw_dets = self.detector.detect(sf.image_bgr)
            tracked = self.tracker.update(sf.feed_id, raw_dets)
            INFERENCE_LATENCY.labels(model_id=self.detector.active_model_id).observe(
                time.perf_counter() - t0
            )

            entities = [
                EntityDetection(
                    entity_key=f"{feed.feed_id}:{e.label}:{e.track_id}",
                    track_id=e.track_id,
                    label=e.label,
                    bbox_norm=e.bbox_norm,
                    confidence=e.confidence,
                    attributes=(
                        {
                            **e.attributes,
                            "reid_embedding": compute_appearance_embedding(sf.image_bgr, e.bbox_norm),
                        }
                        if site.reid_opt_in
                        else e.attributes
                    ),
                )
                for e in tracked
            ]

            ev_ref = EvidenceRef(
                clip_id=clip_id,
                clip_uri=clip_uri,
                keyframe_uris=kf_uris,
                frame_indices=[sf.frame_index],
                frame_offset_ms=offset_ms,
            )

            # 1. Core tracking events
            persons = [e for e in tracked if e.label == "person"]
            vehicles = [e for e in tracked if e.label == "forklift"]
            fires = [e for e in tracked if e.label == "fire"]
            objs = [e for e in tracked if e.label == "object"]

            if persons and "person-tracker-core" in plan_by_id:
                emitted.append(
                    self._emit(
                        site, feed, "person-tracker-core", "person_detected", "info",
                        sf.timestamp, max(p.confidence for p in persons),
                        [e for e in entities if e.label == "person"], [], ev_ref,
                        plan_by_id["person-tracker-core"].model_id, "tracker.iou",
                    )
                )

            if vehicles and "vehicle-tracker-core" in plan_by_id:
                emitted.append(
                    self._emit(
                        site, feed, "vehicle-tracker-core", "vehicle_detected", "info",
                        sf.timestamp, max(v.confidence for v in vehicles),
                        [e for e in entities if e.label == "forklift"], [], ev_ref,
                        plan_by_id["vehicle-tracker-core"].model_id, "tracker.iou",
                    )
                )

            # 2. Fire & smoke
            if (
                fires
                and "fire-smoke-detector" in plan_by_id
                and self._cooldown_ready(feed.feed_id, "fire-smoke-detector", sf.timestamp, 10)
            ):
                ev = self._emit(
                    site, feed, "fire-smoke-detector", "fire_detected", "critical",
                    sf.timestamp, max(f.confidence for f in fires),
                    [e for e in entities if e.label == "fire"], [], ev_ref,
                    plan_by_id["fire-smoke-detector"].model_id, "detector.fire_hsv",
                )
                emitted.append(ev)
                self._maybe_run_tier2(site, feed, ev, sf, plan_by_id, emitted, ev_ref)

            # 3. Zone intrusion
            if persons and feed.zones and "intrusion-zone-breach" in plan_by_id:
                breached_zones, intruding = self._check_zones(persons, feed.zones)
                if breached_zones and self._cooldown_ready(feed.feed_id, "intrusion-zone-breach", sf.timestamp, 5):
                    intr_entities = [e for e in entities if e.track_id in {p.track_id for p in intruding}]
                    ev = self._emit(
                        site, feed, "intrusion-zone-breach", "zone_intrusion", "high",
                        sf.timestamp, max(p.confidence for p in intruding),
                        intr_entities, breached_zones, ev_ref,
                        "rule-zone-polygon", "spatial.zone_containment",
                    )
                    emitted.append(ev)
                    self._maybe_run_tier2(site, feed, ev, sf, plan_by_id, emitted, ev_ref)

            # 4. Forklift-person near-miss
            if persons and vehicles and "forklift-person-near-miss" in plan_by_id:
                pair = self._check_near_miss(persons, vehicles)
                if pair is not None and self._cooldown_ready(feed.feed_id, "forklift-person-near-miss", sf.timestamp, 5):
                    p_ent, v_ent, dist = pair
                    pair_entities = [e for e in entities if e.track_id in {p_ent.track_id, v_ent.track_id}]
                    conf = round(min(0.95, max(0.70, 1.0 - dist * 2.0)), 3)
                    ev = self._emit(
                        site, feed, "forklift-person-near-miss", "near_miss", "high",
                        sf.timestamp, conf, pair_entities, [], ev_ref,
                        "rule-ttc-proximity", f"spatial.ttc_proximity(dist={dist:.3f})",
                    )
                    emitted.append(ev)
                    self._maybe_run_tier2(site, feed, ev, sf, plan_by_id, emitted, ev_ref)

            # 5. PPE helmet/vest check
            if persons and "ppe-helmet-vest-detector" in plan_by_id:
                no_vest = [p for p in persons if not p.attributes.get("ppe_vest", False)]
                if no_vest and self._cooldown_ready(feed.feed_id, "ppe-helmet-vest-detector", sf.timestamp, 10):
                    ev = self._emit(
                        site, feed, "ppe-helmet-vest-detector", "ppe_violation", "medium",
                        sf.timestamp, 0.82,
                        [e for e in entities if e.track_id in {p.track_id for p in no_vest}],
                        [], ev_ref, plan_by_id["ppe-helmet-vest-detector"].model_id, "detector.ppe_vest",
                    )
                    emitted.append(ev)

            # 6. Person fall posture
            if persons and "person-fall-posture" in plan_by_id:
                fallen = [p for p in persons if p.attributes.get("posture_prone", False)]
                if fallen and self._cooldown_ready(feed.feed_id, "person-fall-posture", sf.timestamp, 10):
                    ev = self._emit(
                        site, feed, "person-fall-posture", "person_fall", "critical",
                        sf.timestamp, 0.85,
                        [e for e in entities if e.track_id in {p.track_id for p in fallen}],
                        [], ev_ref, plan_by_id["person-fall-posture"].model_id, "pose.aspect_collapse",
                    )
                    emitted.append(ev)

            # 7. Abandoned object
            if objs and "abandoned-object-detector" in plan_by_id:
                unattended = [
                    o for o in objs
                    if o.age_frames >= 3 and all(_center_dist(o.bbox_norm, p.bbox_norm) > 0.18 for p in persons)
                ]
                if unattended and self._cooldown_ready(feed.feed_id, "abandoned-object-detector", sf.timestamp, 15):
                    ev = self._emit(
                        site, feed, "abandoned-object-detector", "abandoned_object", "medium",
                        sf.timestamp, 0.78,
                        [e for e in entities if e.track_id in {o.track_id for o in unattended}],
                        [], ev_ref, plan_by_id["abandoned-object-detector"].model_id, "temporal.owner_separation",
                    )
                    emitted.append(ev)

            # 8. Tier 2 OCR stub on vehicles if enabled
            if (
                vehicles
                and "ocr-plate-badge-reader" in plan_by_id
                and self._cooldown_ready(feed.feed_id, "ocr-plate-badge-reader", sf.timestamp, 15)
            ):
                ev = self._emit(
                    site, feed, "ocr-plate-badge-reader", "trailer_id_read", "info",
                    sf.timestamp, 0.84,
                    [e for e in entities if e.label == "forklift"], [], ev_ref,
                    "paddleocr", "ocr.stub_crop_read",
                    topic="argus.events.enriched",
                    metadata={"ocr_text": "FL-07"},
                )
                emitted.append(ev)

        return emitted

    def _check_zones(
        self, persons: list[TrackedEntity], zones: list[ZonePolygon]
    ) -> tuple[list[str], list[TrackedEntity]]:
        hit_zones: list[str] = []
        hit_persons: list[TrackedEntity] = []
        for z in zones:
            for p in persons:
                cx, cy = _bbox_center(p.bbox_norm)
                if _point_in_polygon(cx, cy, z.polygon_norm):
                    if z.zone_id not in hit_zones:
                        hit_zones.append(z.zone_id)
                    if p not in hit_persons:
                        hit_persons.append(p)
        return hit_zones, hit_persons

    def _check_near_miss(
        self, persons: list[TrackedEntity], vehicles: list[TrackedEntity], max_dist: float = 0.22
    ) -> tuple[TrackedEntity, TrackedEntity, float] | None:
        for p in persons:
            for v in vehicles:
                d = _center_dist(p.bbox_norm, v.bbox_norm)
                if d <= max_dist:
                    return p, v, d
        return None

    def _maybe_run_tier2(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        trigger_ev: EventV1,
        sf: SampledFrame,
        plan_by_id: dict[str, ScheduledAgentPlan],
        emitted: list[EventV1],
        ev_ref: EvidenceRef,
    ) -> None:
        if "vlm-scene-incident-verifier" not in plan_by_id:
            return
        if not self._cooldown_ready(feed.feed_id, "vlm-scene-incident-verifier", sf.timestamp, 15):
            return

        import cv2

        ok, jpg = cv2.imencode(".jpg", sf.image_bgr)
        frames = [jpg.tobytes()] if ok else []
        prompt_path = self.prompts_dir / "incident-verifier-vlm" / "v1.0.0.md"
        prompt_text = render_prompt_template(
            prompt_path,
            {
                "industry_display_name": site.inferred_industry_id,
                "feed_type": feed.feed_type,
                "local_time": sf.timestamp.isoformat(),
                "capability_skill_name": "incident-analysis",
                "trigger_event_summary": f"{trigger_ev.event_type} conf={trigger_ev.confidence}",
            },
        )
        res = self.vlm.verify_incident(prompt_text, frames, trigger_ev.event_type, trigger_ev.confidence)
        ev_type = "incident_verified" if res.get("confirmed") else "incident_dismissed"
        ev = self._emit(
            site,
            feed,
            "vlm-scene-incident-verifier",
            ev_type,
            trigger_ev.severity if res.get("confirmed") else "info",
            sf.timestamp,
            float(res.get("confidence", 0.8)),
            trigger_ev.entities,
            trigger_ev.zone_ids,
            ev_ref,
            self.vlm.model_id,
            "vlm.incident_verification",
            prompt_id="incident-verifier-vlm",
            prompt_version="1.0.0",
            topic="argus.events.enriched",
            metadata={"observed_summary": res.get("observed_summary", ""), "trigger_event_id": trigger_ev.event_id},
        )
        emitted.append(ev)

    def _emit(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        agent_id: str,
        event_type: str,
        severity: str,
        ts: datetime,
        confidence: float,
        entities: list[EntityDetection],
        zone_ids: list[str],
        evidence: EvidenceRef,
        model_id: str,
        rule_id: str,
        prompt_id: str = "none",
        prompt_version: str = "0",
        topic: str = "argus.events.raw",
        metadata: dict[str, Any] | None = None,
    ) -> EventV1:
        ev = EventV1(
            site_id=site.site_id,
            feed_id=feed.feed_id,
            agent_id=agent_id,
            capability_skill_id="incident-analysis" if agent_id in {"fire-smoke-detector", "vlm-scene-incident-verifier", "forklift-person-near-miss", "person-fall-posture"} else None,
            event_type=event_type,
            claim_kind="detection",
            severity=severity,  # type: ignore[arg-type]
            timestamp_start=ts,
            timestamp_end=ts,
            confidence=confidence,
            entities=entities,
            zone_ids=zone_ids,
            evidence=evidence,
            provenance=EventProvenance(
                model_id=model_id,
                model_version="1.0.0",
                prompt_id=prompt_id,
                prompt_version=prompt_version,
                rule_id=rule_id,
            ),
            metadata=metadata or {},
        )
        self.bus.publish(topic, feed.feed_id, ev.model_dump(mode="json"))
        return ev
