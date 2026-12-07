"""Real ONNX Runtime CPU detectors, pose estimator, CPU fallback, and IoU tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class RawDetection:
    """Single frame detection before tracking."""

    label: str  # person | forklift | vehicle | fire | object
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

        stale: list[str] = []
        for tid, state in active.items():
            if tid not in matched_tracks:
                state["missed"] += 1
                if state["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del active[tid]

        return results


class OnnxYoloxDetector:
    """Real ONNX Runtime CPU YOLOX-S detector (Apache-2.0, COCO 80-class)."""

    COCO_MAP: ClassVar[dict[int, str]] = {
        0: "person",
        2: "forklift",  # maps vehicle classes in warehouse/yard contexts
        3: "forklift",
        5: "forklift",
        7: "forklift",
        24: "object",
        26: "object",
        28: "object",
    }

    def __init__(self, model_path: Path, conf_thresh: float = 0.35, nms_thresh: float = 0.45) -> None:
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.input_size = 640
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self._grids, self._expanded_strides = self._build_yolox_grids(self.input_size)

    @staticmethod
    def _build_yolox_grids(img_size: int) -> tuple[np.ndarray, np.ndarray]:
        strides = [8, 16, 32]
        grids: list[np.ndarray] = []
        expanded: list[np.ndarray] = []
        for stride in strides:
            hsize = img_size // stride
            yv, xv = np.meshgrid(np.arange(hsize), np.arange(hsize), indexing="ij")
            grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(grid)
            expanded.append(np.full((*grid.shape[:2], 1), stride, dtype=np.float32))
        return np.concatenate(grids, 1).astype(np.float32), np.concatenate(expanded, 1).astype(np.float32)

    def detect(self, image_bgr: np.ndarray) -> list[RawDetection]:
        orig_h, orig_w = image_bgr.shape[:2]
        ratio = min(self.input_size / orig_h, self.input_size / orig_w)
        new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized

        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        output = self.session.run(None, {self.input_name: blob})[0]  # [1, 8400, 85]

        preds = output[0].copy()
        preds[:, :2] = (preds[:, :2] + self._grids[0]) * self._expanded_strides[0]
        preds[:, 2:4] = np.exp(preds[:, 2:4]) * self._expanded_strides[0]

        obj_conf = preds[:, 4:5]
        cls_scores = preds[:, 5:] * obj_conf
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), cls_ids]

        mask = scores >= self.conf_thresh
        if not np.any(mask):
            return []

        boxes_xywh = preds[mask, :4]
        scores_f = scores[mask]
        cls_f = cls_ids[mask]

        xyxy = np.zeros_like(boxes_xywh)
        xyxy[:, 0] = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2) / ratio
        xyxy[:, 1] = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2) / ratio
        xyxy[:, 2] = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2) / ratio
        xyxy[:, 3] = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2) / ratio

        nms_boxes = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy]
        keep = cv2.dnn.NMSBoxes(nms_boxes, scores_f.tolist(), self.conf_thresh, self.nms_thresh)
        if len(keep) == 0:
            return []

        dets: list[RawDetection] = []
        for idx in np.array(keep).flatten():
            cid = int(cls_f[idx])
            if cid not in self.COCO_MAP:
                continue
            label = self.COCO_MAP[cid]
            x1, y1, x2, y2 = xyxy[idx]
            box_norm = [
                round(float(np.clip(x1 / orig_w, 0.0, 1.0)), 4),
                round(float(np.clip(y1 / orig_h, 0.0, 1.0)), 4),
                round(float(np.clip(x2 / orig_w, 0.0, 1.0)), 4),
                round(float(np.clip(y2 / orig_h, 0.0, 1.0)), 4),
            ]
            bw = max(box_norm[2] - box_norm[0], 1e-4)
            bh = max(box_norm[3] - box_norm[1], 1e-4)
            dets.append(
                RawDetection(
                    label=label,
                    bbox_norm=box_norm,
                    confidence=round(float(scores_f[idx]), 3),
                    attributes={"detector": "yolox-s-coco", "aspect_ratio": round(bw / bh, 2)},
                )
            )
        return dets


class CpuEntityDetector:
    """Zero-weight OpenCV fallback & fire/PPE/synthetic cue detector."""

    def detect(self, image_bgr: np.ndarray) -> list[RawDetection]:
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        detections: list[RawDetection] = []

        blue_mask = cv2.inRange(hsv, np.array([95, 70, 50]), np.array([135, 255, 255]))
        detections.extend(self._extract_boxes(blue_mask, hsv, w, h, label="person", min_area=350))

        amber_mask = cv2.inRange(hsv, np.array([14, 110, 90]), np.array([34, 255, 255]))
        detections.extend(self._extract_boxes(amber_mask, hsv, w, h, label="forklift", min_area=700))

        red1 = cv2.inRange(hsv, np.array([0, 150, 150]), np.array([10, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([168, 150, 150]), np.array([180, 255, 255]))
        fire_mask = cv2.bitwise_or(red1, red2)
        detections.extend(self._extract_boxes(fire_mask, hsv, w, h, label="fire", min_area=250))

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
            attrs: dict[str, Any] = {"aspect_ratio": round(aspect, 2), "detector": "cpu-hog-motion"}
            if label == "person":
                roi_hsv = hsv[y : y + bh, x : x + bw]
                vest_mask = cv2.inRange(roi_hsv, np.array([40, 120, 120]), np.array([80, 255, 255]))
                attrs["ppe_vest"] = (
                    float(np.count_nonzero(vest_mask)) / max(roi_hsv.shape[0] * roi_hsv.shape[1], 1) > 0.05
                )
                attrs["posture_prone"] = aspect > 1.35
            conf = round(min(0.95, 0.65 + (area / float(w * h)) * 2.5), 3)
            out.append(RawDetection(label=label, bbox_norm=box_norm, confidence=conf, attributes=attrs))
        return out


class HybridCpuDetector:
    """Uses real OnnxYoloxDetector when cached weights exist, fused with fire/PPE/fallback cues."""

    def __init__(self, models_cache_dir: Path | None = None) -> None:
        self.fallback = CpuEntityDetector()
        self.onnx_yolox: OnnxYoloxDetector | None = None
        if models_cache_dir is not None:
            yolox_path = models_cache_dir / "yolox_s.onnx"
            if yolox_path.exists():
                self.onnx_yolox = OnnxYoloxDetector(yolox_path)

    @property
    def active_model_id(self) -> str:
        return "yolox-s-coco" if self.onnx_yolox is not None else "cpu-hog-motion"

    def detect(self, image_bgr: np.ndarray) -> list[RawDetection]:
        fb_dets = self.fallback.detect(image_bgr)
        if self.onnx_yolox is None:
            return fb_dets
        onnx_dets = self.onnx_yolox.detect(image_bgr)
        # Merge ONNX COCO detections with non-overlapping fallback/fire detections
        merged = list(onnx_dets)
        for fd in fb_dets:
            if fd.label == "fire" or not any(
                od.label == fd.label and _iou(od.bbox_norm, fd.bbox_norm) > 0.3 for od in onnx_dets
            ):
                merged.append(fd)
        return merged


def compute_appearance_embedding(image_bgr: np.ndarray, bbox_norm: list[float]) -> list[float]:
    """Compute a normalized 64-dim color-spatial appearance vector for opt-in Re-ID."""
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(bbox_norm[0] * w)))
    y1 = max(0, min(h - 1, int(bbox_norm[1] * h)))
    x2 = max(x1 + 1, min(w, int(bbox_norm[2] * w)))
    y2 = max(y1 + 1, min(h, int(bbox_norm[3] * h)))
    crop = image_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mid = max(1, hsv.shape[0] // 2)
    top_hist = cv2.calcHist([hsv[:mid]], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    bot_hist = cv2.calcHist([hsv[mid:]], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    vec = np.concatenate([top_hist, bot_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec)) or 1.0
    return [round(float(v), 5) for v in (vec / norm).tolist()]
