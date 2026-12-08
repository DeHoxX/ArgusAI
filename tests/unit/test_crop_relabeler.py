"""Unit tests for VLM-free SigLIP crop relabeling, schema validation, provenance, and tracklet merging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from argus_common.contrib_cli import validate_contribution
from services.inference_worker.crop_relabeler import relabel_entity_tracks
from services.inference_worker.detectors import RawDetection
from services.inference_worker.tracker import (
    ByteKalmanTracker,
    EntityTrackSummary,
    KalmanBoxTracker,
    TrackRecord,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_relabel_groups_yaml_validates_with_contrib_cli() -> None:
    res = validate_contribution(REPO_ROOT / "platform" / "registry" / "relabel_groups.yaml", repo_root=REPO_ROOT)
    assert res["passed"] is True, res


def test_high_iou_non_overlapping_tracklet_merge_reduces_fragmentation() -> None:
    trk = ByteKalmanTracker()
    box = [0.20, 0.20, 0.36, 0.45]
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    # Segment 1: frames 0..4
    for i in range(5):
        trk.update("f1", [RawDetection("chair", box, 0.62)], frame_index=i, t_sec=i * 0.2, image_bgr=img)
    # 20 empty occluded frames (> track_buffer=18, <= 8.0s gap) so segment 1 archives cleanly
    for i in range(5, 25):
        trk.update("f1", [], frame_index=i, t_sec=i * 0.2, image_bgr=img)
    # Segment 2: frames 25..29 at almost identical stationary location
    box2 = [0.205, 0.202, 0.362, 0.448]
    for i in range(25, 30):
        trk.update("f1", [RawDetection("chair", box2, 0.58)], frame_index=i, t_sec=i * 0.2, image_bgr=img)

    raw_created = trk.raw_tracks_created("f1")
    merged = trk.finalize_and_merge_tracks("f1")
    assert raw_created >= 2
    assert len(merged) == 1, f"Expected stationary high-IoU same-class tracklets to merge, got {len(merged)}"


class _FakeVisionSession:
    def __init__(self, emb_dark: list[float], emb_bright: list[float]) -> None:
        self.session = True
        self._dark = np.array(emb_dark, dtype=np.float32)
        self._bright = np.array(emb_bright, dtype=np.float32)

    def encode_bgr_images(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        rows = [self._dark if float(img.mean()) < 100.0 else self._bright for img in images_bgr]
        return np.stack(rows, axis=0)


def test_relabel_conservative_decision_rule_and_unidentified_fallback(monkeypatch) -> None:
    from services.inference_worker import crop_relabeler

    monkeypatch.setattr(
        crop_relabeler,
        "_load_or_encode_relabel_texts",
        lambda prompts, _dir: np.eye(len(prompts), dtype=np.float32),
    )

    img_dark = np.full((120, 160, 3), 20, dtype=np.uint8)
    img_bright = np.full((120, 160, 3), 220, dtype=np.uint8)

    # 1. Truck track whose crop matches "cardboard box" (score 0.25 vs truck 0.00)
    t1 = EntityTrackSummary(
        track_id="Truck-1",
        label="truck",
        first_seen_sec=0.0,
        last_seen_sec=2.0,
        duration_sec=2.0,
        frame_count=6,
        avg_confidence=0.45,
        max_confidence=0.45,
        is_moving=False,
        trajectory=[],
        best_frame_index=0,
        best_bbox_norm=[0.1, 0.1, 0.5, 0.5],
        detector_class="truck",
    )
    # 2. Low-conf truck track whose SigLIP scores are all below confidence floor -> Object (unidentified)
    t2 = EntityTrackSummary(
        track_id="Truck-2",
        label="truck",
        first_seen_sec=0.0,
        last_seen_sec=2.0,
        duration_sec=2.0,
        frame_count=5,
        avg_confidence=0.25,
        max_confidence=0.25,
        is_moving=False,
        trajectory=[],
        best_frame_index=0,
        best_bbox_norm=[0.55, 0.1, 0.85, 0.5],
        detector_class="truck",
    )
    r1 = TrackRecord(internal_id=1, coarse_label="vehicle", kf=KalmanBoxTracker(t1.best_bbox_norm), best_image_bgr=img_dark)
    r2 = TrackRecord(internal_id=2, coarse_label="vehicle", kf=KalmanBoxTracker(t2.best_bbox_norm), best_image_bgr=img_bright)

    cfg = crop_relabeler.load_relabel_config()
    prompts: list[str] = []
    for grp in cfg["groups"].values():
        for c in grp["candidates"]:
            if c["prompt"] not in prompts:
                prompts.append(c["prompt"])
    box_idx = prompts.index(next(c["prompt"] for c in cfg["groups"]["truck"]["candidates"] if c["label"] == "cardboard box"))

    e1 = [0.0] * len(prompts)
    e1[box_idx] = 0.25
    e2 = [0.02] * len(prompts)  # all below 0.085 floor & detector conf 0.25 < 0.40

    updated_recs, report = relabel_entity_tracks(
        [t1, t2],
        {"Truck-1": r1, "Truck-2": r2},
        detector_model="yolox-s-coco",
        vision_session=_FakeVisionSession(e1, e2),  # type: ignore[arg-type]
    )
    assert t1.label == "cardboard box"
    assert t1.detector_class == "truck"
    assert t1.track_id == "Box-1"
    assert "crop relabel: siglip-base-patch16-224, score" in t1.label_provenance

    assert t2.label == "unidentified object"
    assert t2.detector_class == "truck"
    assert t2.track_id == "Object-1"
    assert "Object-1" in updated_recs
    assert report["relabeled"] == 1
    assert report["unidentified"] == 1
