"""Site Profiler: multi-sample keyframe extraction, scene-shift re-check, VLM voting, and audit."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from argus_common.observability import get_logger
from argus_common.schemas import FeedConfig, SiteConfig, SiteProfilingAuditRecord
from argus_common.storage import ObjectStore, StateStore

from services.inference_worker.vlm_client import VLMProvider
from services.ingest.pipeline import SceneShiftDetector

logger = get_logger("argus.site_profiler")


def sample_representative_frames(video_path: Path, count: int = 4) -> list[bytes]:
    """Sample evenly spaced JPEG keyframes from a video file."""
    jpegs, _timestamps, _baseline = sample_multi_window_frames(video_path=video_path, count=count)
    return jpegs


def sample_multi_window_frames(
    video_path: Path | None = None,
    in_memory_frames: list[np.ndarray] | None = None,
    count: int = 6,
) -> tuple[list[bytes], list[float], np.ndarray | None]:
    """Sample keyframes across time windows, returning (jpegs, timestamps_sec, baseline_bgr)."""
    frames_bgr: list[np.ndarray] = []
    timestamps_sec: list[float] = []

    if in_memory_frames:
        total = len(in_memory_frames)
        indices = sorted({min(total - 1, int(i * total / max(count, 1))) for i in range(count)})
        for idx in indices:
            frames_bgr.append(in_memory_frames[idx])
            timestamps_sec.append(round(float(idx) / 5.0, 3))
    elif video_path is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return [], [], None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
        if fps <= 0:
            fps = 10.0
        indices = sorted({min(total - 1, int(i * total / max(count, 1))) for i in range(count)})
        try:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, img = cap.read()
                if ok:
                    frames_bgr.append(img)
                    timestamps_sec.append(round(float(idx) / fps, 3))
        finally:
            cap.release()

    jpegs: list[bytes] = []
    for img in frames_bgr:
        enc_ok, buf = cv2.imencode(".jpg", img)
        if enc_ok:
            jpegs.append(buf.tobytes())
    baseline_bgr = frames_bgr[-1].copy() if frames_bgr else None
    return jpegs, timestamps_sec, baseline_bgr


class SiteProfilerService:
    """Infers per-feed feed_type and per-site industry via multi-sample weighted VLM voting."""

    def __init__(
        self,
        store: StateStore,
        object_store: ObjectStore,
        vlm: VLMProvider,
        confidence_threshold: float = 0.70,
        scene_shift_threshold: float = 0.35,
    ) -> None:
        self.store = store
        self.object_store = object_store
        self.vlm = vlm
        self.confidence_threshold = confidence_threshold
        self.shift_detector = SceneShiftDetector(shift_threshold=scene_shift_threshold)

    def detect_scene_shift(self, feed_id: str, image_bgr: np.ndarray) -> tuple[bool, float]:
        """Expose scene-shift check for live/periodic ingest monitoring."""
        return self.shift_detector.check_shift(feed_id, image_bgr)

    def check_scene_shift_and_reprofile(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        current_frame_bgr: np.ndarray,
        extra_frames_bgr: list[np.ndarray] | None = None,
    ) -> tuple[bool, float, SiteConfig, FeedConfig, SiteProfilingAuditRecord | None]:
        """Trigger automatic re-profiling when camera scene shifts beyond threshold."""
        shifted, score = self.shift_detector.check_shift(feed.feed_id, current_frame_bgr)
        if not shifted:
            return False, score, site, feed, None
        frames = list(extra_frames_bgr) if extra_frames_bgr else [current_frame_bgr]
        updated_site, updated_feed, audit = self.profile_site_feed(
            site,
            feed,
            in_memory_frames=frames,
            trigger="scene_shift",
            shift_score=score,
        )
        return True, score, updated_site, updated_feed, audit

    def profile_site_feed(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        video_path: Path | None = None,
        in_memory_frames: list[np.ndarray] | None = None,
        sample_count: int = 6,
        trigger: str = "initial",
        shift_score: float | None = None,
    ) -> tuple[SiteConfig, FeedConfig, SiteProfilingAuditRecord]:
        """Sample feed frames across time, invoke VLM, vote across site feeds, and persist audit trail."""
        frame_bytes, sample_timestamps_sec, baseline_bgr = sample_multi_window_frames(
            video_path=video_path,
            in_memory_frames=in_memory_frames,
            count=sample_count,
        )
        if baseline_bgr is not None:
            self.shift_detector.register_baseline(feed.feed_id, baseline_bgr)

        sample_uris: list[str] = []
        prior_count = len([a for a in self.store.list_profiling_audits(site.site_id) if a.feed_id == feed.feed_id])
        for idx, data in enumerate(frame_bytes):
            uri = self.object_store.put_bytes(
                f"profiling/{site.site_id}/{feed.feed_id}/r{prior_count}_sample_{idx}.jpg",
                data,
                "image/jpeg",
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

        # Aggregate site-level votes using latest vote per feed across persisted audits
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
            "trigger": trigger,
            "sample_count": len(frame_bytes),
            "sample_timestamps_sec": sample_timestamps_sec,
            "feed_votes": {k: {"industry": v[0], "confidence": v[1]} for k, v in all_votes.items()},
            "normalized_scores": {},
        }
        if shift_score is not None:
            vote_summary["scene_shift_score"] = shift_score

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
                    "trigger": trigger,
                    "industry": site.inferred_industry_id,
                    "confidence": site.industry_confidence,
                }
            },
        )
        return site, feed, audit
