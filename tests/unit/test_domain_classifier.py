from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil
import pytest

from services.inference_worker.domain_classifier import (
    SiglipZeroShotClassifier,
    classify_clip_domain,
    sample_evenly_spaced,
)


@dataclass
class _DummyTrack:
    track_id: str
    label: str
    is_moving: bool = False
    duration_sec: float = 3.0
    trajectory: list[dict] = field(default_factory=list)


def _blank_frames(n: int = 4, luma: int = 128, grayscale_ir: bool = False) -> list[np.ndarray]:
    frames = []
    for _ in range(n):
        if grayscale_ir:
            arr = np.full((180, 320, 3), luma, dtype=np.uint8)
        else:
            arr = np.full((180, 320, 3), (luma, max(0, luma - 20), min(255, luma + 15)), dtype=np.uint8)
        frames.append(arr)
    return frames


def test_sample_evenly_spaced_spans_full_clip() -> None:
    items = list(range(100))
    picked = sample_evenly_spaced(items, max_items=6)
    assert picked[0] == 0
    assert picked[-1] == 99
    assert len(picked) == 6
    assert picked[2] > 30 and picked[3] < 80


def test_classifier_scoring_rule_and_reasons() -> None:
    tracks = [
        _DummyTrack("Person-1", "person", is_moving=True),
        _DummyTrack("Person-2", "person", is_moving=True),
        _DummyTrack("Sports_ball-1", "sports ball", is_moving=True),
    ]
    precomputed = {
        "available": True,
        "frames_scored": 4,
        "domain_scores": {"sports": 0.085, "office_corporate": 0.01, "traffic_road": -0.02},
        "subtype_scores": {("sports", "court_sports"): 0.085, ("sports", "athletics"): 0.03},
        "ood_max": -0.02,
        "env_scores": {"indoor": 0.04, "outdoor": 0.01},
    }
    res = classify_clip_domain(
        frames_bgr=_blank_frames(4),
        tracks=tracks,
        precomputed_siglip=precomputed,
    )
    assert res.fallback_used is False
    assert res.domain_id == "sports"
    assert res.sub_type == "court_sports"
    assert res.confidence > 0.5
    assert len(res.top_domains) >= 2
    assert any("SigLIP" in r for r in res.reasons)
    assert any("sports ball" in r for r in res.reasons)


def test_classifier_fallback_to_general_on_low_score_ood_and_tie() -> None:
    # Case 1: OOD beats every domain
    res_ood = classify_clip_domain(
        frames_bgr=_blank_frames(4, luma=18),
        tracks=[],
        precomputed_siglip={
            "available": True,
            "frames_scored": 4,
            "domain_scores": {"home_residential": 0.002, "sports": -0.01},
            "subtype_scores": {("home_residential", "backyard"): 0.002},
            "ood_max": 0.095,
            "env_scores": {"indoor": 0.01, "outdoor": 0.03},
        },
    )
    assert res_ood.fallback_used is True
    assert res_ood.domain_id == "general"
    assert "out-of-domain" in res_ood.fallback_reason.lower()

    # Case 2: Tight tie between two indoor domains
    res_tie = classify_clip_domain(
        frames_bgr=_blank_frames(4, luma=140),
        tracks=[
            _DummyTrack("Chair-1", "chair"),
            _DummyTrack("Chair-2", "chair"),
            _DummyTrack("Chair-3", "chair"),
            _DummyTrack("Dining_table-1", "dining table"),
        ],
        precomputed_siglip={
            "available": True,
            "frames_scored": 4,
            "domain_scores": {"education_campus": 0.055, "office_corporate": 0.058},
            "subtype_scores": {
                ("education_campus", "classroom"): 0.055,
                ("office_corporate", "meeting_room"): 0.058,
            },
            "ood_max": -0.02,
            "env_scores": {"indoor": 0.05, "outdoor": 0.01},
        },
    )
    assert res_tie.fallback_used is True
    assert res_tie.domain_id == "general"
    assert "too close" in res_tie.fallback_reason.lower()


def test_siglip_lazy_load_and_unload_memory_budget() -> None:
    models_dir = Path(__file__).resolve().parents[2] / "models_cache"
    if not (models_dir / "siglip_vision_int8.onnx").exists():
        pytest.skip("SigLIP ONNX weights not cached locally")
    proc = psutil.Process(os.getpid())
    before = proc.memory_info().rss / (1024 * 1024)
    clf = SiglipZeroShotClassifier(models_cache_dir=models_dir)
    out = clf.score_frames(_blank_frames(3))
    after = proc.memory_info().rss / (1024 * 1024)
    assert out["available"] is True
    assert out["frames_scored"] == 3
    assert (after - before) < 400.0
