"""Real ONNX Runtime CPU detectors, pose estimator, CPU fallback, and IoU tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import onnxruntime as ort
from argus_common.onnx_utils import create_cpu_session

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)


def is_ir_grayscale(image: np.ndarray) -> bool:
    """Detect monochrome / night-IR streams stored as 1-channel or equal-channel 3-channel frames."""
    if image.ndim == 2 or image.shape[2] == 1:
        return True
    # Subsample strided pixels in uint8 via cv2.absdiff to avoid allocating full-frame int16 arrays
    sub = image[::16, ::16]
    diff = max(
        float(cv2.absdiff(sub[:, :, 0], sub[:, :, 1]).mean()),
        float(cv2.absdiff(sub[:, :, 1], sub[:, :, 2]).mean()),
    )
    return diff <= 2.5


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def prepare_ir_or_lowres_bgr(
    image: np.ndarray,
    ir_enhance: bool = True,
    upscale_min_dim: int = 280,
    ir_hint: bool | None = None,
) -> tuple[np.ndarray, bool]:
    """Ensure 3-channel BGR, normalize crushed-range IR contrast gently, and upscale sub-280p frames."""
    if image.ndim == 2 or image.shape[2] == 1:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        ir_flag = True
    else:
        bgr = image
        ir_flag = is_ir_grayscale(image) if ir_hint is None else ir_hint

    if ir_enhance and ir_flag:
        gray = bgr[:, :, 0]
        p5, p95 = np.percentile(gray[::4, ::4], [5, 95])
        if (p95 - p5) < 55.0:
            eq = _CLAHE.apply(gray)
            bgr = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)

    h, w = bgr.shape[:2]
    if ir_enhance and upscale_min_dim > 0 and min(h, w) < upscale_min_dim:
        scale = float(upscale_min_dim) / max(1, min(h, w))
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    return bgr, ir_flag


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


COCO_CORE_ACTORS_AND_VEHICLES = {"person", "bicycle", "car", "motorcycle", "bus", "train", "truck"}
COCO_SCENE_OBJECTS = {
    "traffic light", "stop sign", "bench", "bird", "cat", "dog", "horse", "cow", "sheep",
    "backpack", "umbrella", "handbag", "suitcase", "skateboard", "chair", "couch",
    "dining table", "laptop", "cell phone", "book", "bottle",
}

def _min_conf_for_coco_label(
    label: str,
    base_conf: float,
    scene_object_floor: float = 0.35,
    foliage_floor: float = 0.78,
) -> float:
    """Keep full sensitivity for people/vehicles while suppressing low-conf foliage/tableware noise."""
    if label in COCO_CORE_ACTORS_AND_VEHICLES:
        return base_conf
    if label in COCO_SCENE_OBJECTS:
        return max(base_conf, scene_object_floor)
    return max(base_conf, foliage_floor)


class OnnxYoloxDetector:
    """Real ONNX Runtime CPU YOLOX-S detector (Apache-2.0, full COCO 80-class)."""

    COCO_MAP: ClassVar[dict[int, str]] = {idx: name for idx, name in enumerate(COCO_CLASSES)}

    def __init__(
        self,
        model_path: Path,
        conf_thresh: float = 0.18,
        nms_thresh: float = 0.45,
        ir_enhance: bool = True,
        scene_object_floor: float = 0.35,
        foliage_floor: float = 0.78,
    ) -> None:
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.ir_enhance = ir_enhance
        self.scene_object_floor = scene_object_floor
        self.foliage_floor = foliage_floor
        self.input_size = 640
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "images"
        self._grids, self._expanded_strides = self._build_yolox_grids(self.input_size)
        self._padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        self._blob = np.empty((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self._last_hw: tuple[int, int] | None = None

    @property
    def session(self) -> ort.InferenceSession:
        """Lazily initialize tuned CPU ONNX Runtime session on first inference."""
        if self._session is None:
            self._session = create_cpu_session(self.model_path)
            self._input_name = self._session.get_inputs()[0].name
        return self._session

    @property
    def input_name(self) -> str:
        _ = self.session
        return self._input_name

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

    def detect(self, image_bgr: np.ndarray, *, ir_hint: bool | None = None) -> list[RawDetection]:
        proc_bgr, is_ir = prepare_ir_or_lowres_bgr(image_bgr, ir_enhance=self.ir_enhance, ir_hint=ir_hint)
        orig_h, orig_w = proc_bgr.shape[:2]
        ratio = min(self.input_size / orig_h, self.input_size / orig_w)
        new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
        if self._last_hw != (new_w, new_h):
            self._padded.fill(114)
            self._last_hw = (new_w, new_h)
        cv2.resize(proc_bgr, (new_w, new_h), dst=self._padded[:new_h, :new_w], interpolation=cv2.INTER_LINEAR)

        np.copyto(self._blob[0], self._padded.transpose(2, 0, 1))
        sess = self.session
        output = sess.run(None, {self._input_name: self._blob})[0]  # [1, 8400, 85]

        raw_preds = output[0]
        # Prefilter anchors by objectness >= 0.9 * conf_thresh to skip exp() and class multiply on ~99% background rows
        cand_mask = raw_preds[:, 4] >= (self.conf_thresh * 0.9)
        if not np.any(cand_mask):
            return []

        cand = raw_preds[cand_mask]
        cand_grids = self._grids[0, cand_mask]
        cand_strides = self._expanded_strides[0, cand_mask]

        cls_scores = cand[:, 5:] * cand[:, 4:5]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(cand)), cls_ids]

        mask = scores >= self.conf_thresh
        if not np.any(mask):
            return []

        xy = (cand[mask, :2] + cand_grids[mask]) * cand_strides[mask]
        wh = np.exp(cand[mask, 2:4]) * cand_strides[mask]
        scores_f = scores[mask]
        cls_f = cls_ids[mask]

        xyxy = np.empty((len(xy), 4), dtype=np.float32)
        half_w = wh[:, 0] * 0.5
        half_h = wh[:, 1] * 0.5
        xyxy[:, 0] = (xy[:, 0] - half_w) / ratio
        xyxy[:, 1] = (xy[:, 1] - half_h) / ratio
        xyxy[:, 2] = (xy[:, 0] + half_w) / ratio
        xyxy[:, 3] = (xy[:, 1] + half_h) / ratio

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
            score_val = float(scores_f[idx])
            if score_val < _min_conf_for_coco_label(
                label,
                self.conf_thresh,
                scene_object_floor=self.scene_object_floor,
                foliage_floor=self.foliage_floor,
            ):
                continue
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
                    attributes={
                        "detector": "yolox-s-coco",
                        "aspect_ratio": round(bw / bh, 2),
                        "ir_grayscale": is_ir,
                    },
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
    """Uses OnnxYoloxDetector exclusively when loaded; optional heuristic fallback only when explicitly enabled."""

    def __init__(
        self,
        models_cache_dir: Path | None = None,
        allow_heuristic_fallback: bool = False,
        conf_thresh: float = 0.18,
        ir_enhance: bool = True,
        scene_object_floor: float = 0.35,
        foliage_floor: float = 0.78,
    ) -> None:
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.fallback = CpuEntityDetector()
        self.onnx_yolox: OnnxYoloxDetector | None = None
        if models_cache_dir is not None:
            yolox_path = models_cache_dir / "yolox_s.onnx"
            if yolox_path.exists():
                self.onnx_yolox = OnnxYoloxDetector(
                    yolox_path,
                    conf_thresh=conf_thresh,
                    ir_enhance=ir_enhance,
                    scene_object_floor=scene_object_floor,
                    foliage_floor=foliage_floor,
                )

    @property
    def active_model_id(self) -> str:
        if self.onnx_yolox is not None:
            return "yolox-s-coco"
        return "cpu-hog-motion" if self.allow_heuristic_fallback else "none"

    def detect(self, image_bgr: np.ndarray, *, ir_hint: bool | None = None) -> list[RawDetection]:
        if self.onnx_yolox is not None:
            return self.onnx_yolox.detect(image_bgr, ir_hint=ir_hint)
        if self.allow_heuristic_fallback:
            return self.fallback.detect(image_bgr)
        return []
