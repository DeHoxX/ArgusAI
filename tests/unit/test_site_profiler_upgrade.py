"""Unit tests for Site Profiler multi-sample timing, scene-shift recheck, and audit persistence."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from argus_common.schemas import FeedConfig, SiteConfig
from argus_common.storage import LocalObjectStore, StateStore
from services.inference_worker.vlm_client import MockVLMProvider
from services.registry_sync.sync import sync_catalog
from services.site_profiler.profiler import SiteProfilerService


def test_site_profiler_multi_sample_and_scene_shift_reprofile(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    obj = LocalObjectStore(tmp_path / "objects")
    repo_root = Path(__file__).resolve().parents[2]
    sync_catalog(repo_root / "catalog", store)

    profiler = SiteProfilerService(store, obj, MockVLMProvider(), scene_shift_threshold=0.35)
    site = SiteConfig(site_id="site-up-1", name="Multi Sample Facility")
    store.upsert_site(site)

    # Initial warehouse scene (cool blue/grey tones)
    wh_frame = np.full((120, 160, 3), (180, 90, 40), dtype=np.uint8)
    cv2.rectangle(wh_frame, (20, 20), (140, 100), (200, 120, 60), -1)
    feed = FeedConfig(
        feed_id="cam-shift-1",
        site_id=site.site_id,
        name="Warehouse Loading Bay",
        source_uri="synthetic.mp4",
    )
    store.upsert_feed(feed)

    site, feed, initial_audit = profiler.profile_site_feed(
        site,
        feed,
        in_memory_frames=[wh_frame.copy() for _ in range(12)],
        sample_count=6,
    )
    assert initial_audit.vote_summary["sample_count"] == 6
    assert len(initial_audit.vote_summary["sample_timestamps_sec"]) == 6
    assert initial_audit.vote_summary["trigger"] == "initial"
    assert site.inferred_industry_id == "warehousing-logistics"

    # Slight illumination jitter -> should NOT trigger scene shift
    jitter_frame = np.clip(wh_frame.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    shifted, score, _s, _f, re_audit = profiler.check_scene_shift_and_reprofile(site, feed, jitter_frame)
    assert shifted is False
    assert score < 0.35
    assert re_audit is None

    # Dramatic scene shift (camera repurposed to bright orange/red retail floor)
    retail_frame = np.full((120, 160, 3), (15, 210, 240), dtype=np.uint8)
    repurposed_feed = feed.model_copy(update={"name": "Retail Checkout Counter"})
    shifted2, score2, updated_site, _uf, shift_audit = profiler.check_scene_shift_and_reprofile(
        site,
        repurposed_feed,
        retail_frame,
        extra_frames_bgr=[retail_frame.copy() for _ in range(8)],
    )
    assert shifted2 is True
    assert score2 >= 0.35
    assert shift_audit is not None
    assert shift_audit.vote_summary["trigger"] == "scene_shift"
    assert shift_audit.vote_summary["scene_shift_score"] >= 0.35
    assert updated_site.inferred_industry_id == "retail"

    # Both audits must persist in chronological history
    audits = store.list_profiling_audits(site.site_id)
    assert len(audits) == 2
    assert {a.vote_summary["trigger"] for a in audits} == {"initial", "scene_shift"}
