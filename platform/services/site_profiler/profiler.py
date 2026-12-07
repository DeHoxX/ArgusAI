"""Site Profiler: samples frames, calls configurable VLM, runs site voting, logs audit."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
from argus_common.observability import get_logger
from argus_common.schemas import FeedConfig, SiteConfig, SiteProfilingAuditRecord
from argus_common.storage import ObjectStore, StateStore

from services.inference_worker.vlm_client import VLMProvider

logger = get_logger("argus.site_profiler")


def sample_representative_frames(video_path: Path, count: int = 4) -> list[bytes]:
    """Sample evenly spaced JPEG keyframes from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = sorted({min(total - 1, int(i * total / max(count, 1))) for i in range(count)})
    frames: list[bytes] = []
    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            if ok:
                enc_ok, buf = cv2.imencode(".jpg", img)
                if enc_ok:
                    frames.append(buf.tobytes())
    finally:
        cap.release()
    return frames


class SiteProfilerService:
    """Infers per-feed feed_type and per-site industry via weighted VLM voting."""

    def __init__(
        self,
        store: StateStore,
        object_store: ObjectStore,
        vlm: VLMProvider,
        confidence_threshold: float = 0.70,
    ) -> None:
        self.store = store
        self.object_store = object_store
        self.vlm = vlm
        self.confidence_threshold = confidence_threshold

    def profile_site_feed(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        video_path: Path | None = None,
    ) -> tuple[SiteConfig, FeedConfig, SiteProfilingAuditRecord]:
        """Sample feed frames, invoke VLM, vote across site feeds, and persist audit trail."""
        frame_bytes: list[bytes] = []
        if video_path is not None and video_path.exists():
            frame_bytes = sample_representative_frames(video_path, count=4)

        sample_uris: list[str] = []
        for idx, data in enumerate(frame_bytes):
            uri = self.object_store.put_bytes(
                f"profiling/{site.site_id}/{feed.feed_id}/sample_{idx}.jpg", data, "image/jpeg"
            )
            sample_uris.append(uri)

        industries = self.store.list_industries()
        vlm_resp = self.vlm.classify_site_feed(
            feed_name=feed.name,
            available_industries=industries,
            frame_jpegs=frame_bytes,
        )

        feed.feed_type = str(vlm_resp.get("feed_type", "unknown"))
        feed.feed_type_confidence = float(vlm_resp.get("feed_type_confidence", 0.5))
        feed.status = "active"
        self.store.upsert_feed(feed)

        proposed_ind = str(vlm_resp.get("industry_id", "generic-fallback"))
        proposed_conf = float(vlm_resp.get("confidence", 0.0))
        reasoning = str(vlm_resp.get("reasoning", "No reasoning supplied"))

        # Record audit row first
        audit = SiteProfilingAuditRecord(
            site_id=site.site_id,
            feed_id=feed.feed_id,
            sampled_clip_uris=sample_uris,
            vlm_model_id=self.vlm.model_id,
            prompt_version="1.0.0",
            proposed_industry_id=proposed_ind,
            proposed_feed_type=feed.feed_type,
            confidence=proposed_conf,
            reasoning=reasoning,
            vote_summary={},
        )

        # Aggregate site-level votes across all profiling audits for this site
        prior_audits = self.store.list_profiling_audits(site.site_id)
        all_votes: dict[str, tuple[str, float]] = {}
        for a in reversed(prior_audits):
            if a.feed_id:
                all_votes[a.feed_id] = (a.proposed_industry_id, a.confidence)
        all_votes[feed.feed_id] = (proposed_ind, proposed_conf)

        scores: dict[str, float] = defaultdict(float)
        total_w = 0.0
        for ind, conf in all_votes.values():
            if conf >= 0.45:
                scores[ind] += conf
                total_w += conf

        vote_summary: dict[str, Any] = {
            "feed_votes": {k: {"industry": v[0], "confidence": v[1]} for k, v in all_votes.items()},
            "normalized_scores": {},
        }

        if not site.industry_locked:
            if total_w > 0 and scores:
                norm = {k: round(v / total_w, 4) for k, v in scores.items()}
                vote_summary["normalized_scores"] = norm
                winner, win_score = max(norm.items(), key=lambda kv: kv[1])
                max_feed_conf = max(v[1] for v in all_votes.values() if v[0] == winner)
                if win_score >= self.confidence_threshold and max_feed_conf >= 0.65:
                    site.inferred_industry_id = winner
                    site.industry_confidence = round(max_feed_conf, 3)
                else:
                    site.inferred_industry_id = "generic-fallback"
                    site.industry_confidence = round(max_feed_conf, 3)
            else:
                site.inferred_industry_id = "generic-fallback"
                site.industry_confidence = 0.0
            self.store.upsert_site(site)

        audit.vote_summary = vote_summary
        self.store.insert_profiling_audit(audit)
        logger.info(
            "Completed site profiling",
            extra={
                "extra_fields": {
                    "site_id": site.site_id,
                    "industry": site.inferred_industry_id,
                    "confidence": site.industry_confidence,
                }
            },
        )
        return site, feed, audit
