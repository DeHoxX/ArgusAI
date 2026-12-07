"""Alert Engine: consumes EventV1, applies severity & cooldown deduplication, publishes alerts."""

from __future__ import annotations

import hashlib
from datetime import datetime

from argus_common.bus import EventBus
from argus_common.observability import ALERTS_FIRED, get_logger
from argus_common.schemas import AlertRecord, EventV1
from argus_common.storage import StateStore

logger = get_logger("argus.alert_engine")

ALERTABLE_SEVERITIES = {"low", "medium", "high", "critical"}
SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


class AlertEngine:
    """Consumer group cg-alert-engine performing deduplication and alert routing."""

    TOPICS = ("argus.events.raw", "argus.events.enriched")
    GROUP = "cg-alert-engine"

    def __init__(self, bus: EventBus, store: StateStore, cooldown_sec: float = 20.0) -> None:
        self.bus = bus
        self.store = store
        self.cooldown_sec = cooldown_sec
        self._active_by_dedup: dict[str, AlertRecord] = {}

    def _dedup_key(self, ev: EventV1) -> str:
        zone = ev.zone_ids[0] if ev.zone_ids else "global"
        raw = f"{ev.feed_id}|{ev.agent_id}|{ev.event_type}|{zone}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def drain_once(self, max_per_topic: int = 200) -> list[AlertRecord]:
        created_or_updated: list[AlertRecord] = []
        for topic in self.TOPICS:
            msgs = self.bus.consume(topic, self.GROUP, "alert-1", count=max_per_topic)
            for msg in msgs:
                ev = EventV1.model_validate(msg.payload)
                self.bus.ack(topic, self.GROUP, msg.msg_id)
                if ev.severity not in ALERTABLE_SEVERITIES:
                    continue
                alert = self._process_event(ev)
                created_or_updated.append(alert)
        return created_or_updated

    def _process_event(self, ev: EventV1) -> AlertRecord:
        # Prediction guard: never escalate uncorroborated predictions above medium
        sev = ev.severity
        if ev.claim_kind == "prediction" and SEVERITY_ORDER[sev] > SEVERITY_ORDER["medium"]:
            sev = "medium"

        is_mock = (
            ev.metadata.get("vlm_mode") == "mock"
            or "mock" in str(ev.metadata.get("verification_status", "")).lower()
            or "mock" in ev.provenance.model_id.lower()
        )
        ver_status = "unverified (mock VLM)" if is_mock else str(ev.metadata.get("verification_status") or "verified")
        if is_mock and sev == "critical":
            sev = "high"

        dkey = self._dedup_key(ev)
        existing = self._active_by_dedup.get(dkey)
        now_ts: datetime = ev.timestamp_end

        if existing is not None and (now_ts - existing.last_seen_at).total_seconds() <= self.cooldown_sec:
            existing.last_seen_at = now_ts
            existing.event_count += 1
            existing.peak_confidence = max(existing.peak_confidence, ev.confidence)
            if SEVERITY_ORDER[sev] > SEVERITY_ORDER[existing.severity]:
                existing.severity = sev
            if is_mock:
                existing.verification_status = "unverified (mock VLM)"
            self.store.upsert_alert(existing)
            return existing

        prefix = "[PREDICTION] " if ev.claim_kind == "prediction" else ""
        unv_tag = "[unverified (mock VLM)] " if is_mock else ""
        summary = f"{prefix}{unv_tag}{ev.event_type} on {ev.feed_id} by {ev.agent_id} (conf={ev.confidence:.2f})"
        if ev.metadata.get("observed_summary"):
            obs = str(ev.metadata["observed_summary"])
            summary = f"{prefix}{obs}" if "unverified (mock vlm)" in obs.lower() or not is_mock else f"{prefix}{unv_tag}{obs}"

        alert = AlertRecord(
            site_id=ev.site_id,
            feed_id=ev.feed_id,
            agent_id=ev.agent_id,
            event_type=ev.event_type,
            severity=sev,  # type: ignore[arg-type]
            claim_kind=ev.claim_kind,
            dedup_key=dkey,
            first_seen_at=ev.timestamp_start,
            last_seen_at=ev.timestamp_end,
            event_count=1,
            peak_confidence=ev.confidence,
            clip_uri=ev.evidence.clip_uri,
            frame_offset_ms=ev.evidence.frame_offset_ms,
            verification_status=ver_status,
            summary=summary,
        )
        self._active_by_dedup[dkey] = alert
        self.store.upsert_alert(alert)
        self.bus.publish("argus.alerts", ev.feed_id, alert.model_dump(mode="json"))
        ALERTS_FIRED.labels(severity=alert.severity, event_type=alert.event_type).inc()
        return alert
