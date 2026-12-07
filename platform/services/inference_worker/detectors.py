"""CPU-friendly Tier 1 detectors and ByteTrack-style IoU tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class RawDetection:
    """Single frame detection before tracking."""

    label: str  # person | forklift | fire | object
    bbox_norm: list[float]  # [x1, y1, x2, y2]
    confidence: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackedEntity:
    """Tracked detection with anonymous per-camera track ID and velocity."""

    track_id: str
    label: str
    bbox_norm: list[float]
    confidence: float
    vx: float = 0.0
    vy: float = 0.0
    age_frames: int = 1
    attributes: dict[str, Any] = field(default_factory=dict)


def _iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


class IoUTracker:
    """Per-camera ByteTrack-style IoU tracker assigning anonymous track IDs."""

    def __init__(self, iou_thresh: float = 0.25, max_missed: int = 8) -> None:
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self._next_id: dict[str, int] = {}
        self._tracks: dict[str, dict[str, Any]] = {}

    def update(self, feed_id: str, detections: list[RawDetection]) -> list[TrackedEntity]:
        active = self._tracks.setdefault(feed_id, {})
        matched_tracks: set[str] = set()
        results: list[TrackedEntity] = []

        for det in detections:
            best_tid: str | None = None
            best_score = self.iou_thresh
            for tid, state in active.items():
                if state["label"] != det.label or tid in matched_tracks:
                    continue
                score = _iou(state["bbox"], det.bbox_norm)
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is None:
                seq = self._next_id.get(feed_id, 0) + 1
                self._next_id[feed_id] = seq
                prefix = det.label[0]
                best_tid = f"trk-{prefix}-{seq}"
                vx, vy = 0.0, 0.0
                age = 1
            else:
                prev_box = active[best_tid]["bbox"]
                cx_prev = 0.5 * (prev_box[0] + prev_box[2])
                cy_prev = 0.5 * (prev_box[1] + prev_box[3])
                cx_now = 0.5 * (det.bbox_norm[0] + det.bbox_norm[2])
                cy_now = 0.5 * (det.bbox_norm[1] + det.bbox_norm[3])
                vx = cx_now - cx_prev
                vy = cy_now - cy_prev
                age = active[best_tid]["age"] + 1

            matched_tracks.add(best_tid)
            active[best_tid] = {
                "label": det.label,
                "bbox": det.bbox_norm,
                "missed": 0,
                "age": age,
                "vx": vx,
                "vy": vy,
            }
            results.append(
                TrackedEntity(
                    track_id=best_tid,
                    label=det.label,
                    bbox_norm=det.bbox_norm,
                    confidence=det.confidence,
                    vx=vx,
                    vy=vy,
                    age_frames=age,
                    attributes=det.attributes,
                )
            )

        # Age unmatched tracks
        stale: list[str] = []
        for tid, state in active.items():
            if tid not in matched_tracks:
                state["missed"] += 1
                if state["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del active[tid]

        return results


class CpuEntityDetector:
    """CPU-friendly OpenCV detector for persons, forklifts/vehicles, PPE vest, and fire hues."""

    def detect(self, image_bgr: np.ndarray) -> list[RawDetection]:
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        detections: list[RawDetection] = []

        # 1. Person silhouettes (blue/slate worker clothing or tall aspect contours)
        blue_mask = cv2.inRange(hsv, np.array([95, 70, 50]), np.array([135, 255, 255]))
        detections.extend(self._extract_boxes(blue_mask, hsv, w, h, label="person", min_area=350))

        # 2. Forklift / industrial vehicle (amber/yellow/orange vehicle body)
        amber_mask = cv2.inRange(hsv, np.array([14, 110, 90]), np.array([34, 255, 255]))
        detections.extend(self._extract_boxes(amber_mask, hsv, w, h, label="forklift", min_area=700))

        # 3. Fire / flame candidate (bright red-orange core)
        red1 = cv2.inRange(hsv, np.array([0, 150, 150]), np.array([10, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([168, 150, 150]), np.array([180, 255, 255]))
        fire_mask = cv2.bitwise_or(red1, red2)
        detections.extend(self._extract_boxes(fire_mask, hsv, w, h, label="fire", min_area=250))

        # 4. Bag / box object (purple/cyan or distinct package marker)
        box_mask = cv2.inRange(hsv, np.array([140, 80, 70]), np.array([165, 255, 255]))
        detections.extend(self._extract_boxes(box_mask, hsv, w, h, label="object", min_area=200))

        return detections

    def _extract_boxes(
        self,
        mask: np.ndarray,
        hsv: np.ndarray,
        w: int,
        h: int,
        label: str,
        min_area: int,
    ) -> list[RawDetection]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[RawDetection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            box_norm = [
                round(x / w, 4),
                round(y / h, 4),
                round((x + bw) / w, 4),
                round((y + bh) / h, 4),
            ]
            aspect = bw / max(bh, 1)
            attrs: dict[str, Any] = {"aspect_ratio": round(aspect, 2)}
            if label == "person":
                # Check if neon-green hi-vis vest pixels exist in torso ROI
                roi_hsv = hsv[y : y + bh, x : x + bw]
                vest_mask = cv2.inRange(roi_hsv, np.array([40, 120, 120]), np.array([80, 255, 255]))
                attrs["ppe_vest"] = float(np.count_nonzero(vest_mask)) / max(roi_hsv.shape[0] * roi_hsv.shape[1], 1) > 0.05
                attrs["posture_prone"] = aspect > 1.35
            conf = round(min(0.95, 0.65 + (area / float(w * h)) * 2.5), 3)
            out.append(RawDetection(label=label, bbox_norm=box_norm, confidence=conf, attributes=attrs))
        return out
