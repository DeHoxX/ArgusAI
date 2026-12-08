"""ByteTrack-style multi-object tracker with 8-state Kalman filter, tracklet merger, and privacy crops."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from argus_common.storage import ObjectStore

VEHICLE_COARSE_CLASSES = {"car", "truck", "bus"}


def bbox_iou(a: list[float], b: list[float]) -> float:
    """Intersection-over-Union between normalized [x1, y1, x2, y2] boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def _coarse_class(label: str) -> str:
    return "vehicle" if label in VEHICLE_COARSE_CLASSES else label


def _appearance_vector(image_bgr: np.ndarray, bbox_norm: list[float]) -> np.ndarray:
    """Normalized luminance + edge/color spatial histogram (works on both BGR and grayscale IR)."""
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(bbox_norm[0] * w)))
    y1 = max(0, min(h - 1, int(bbox_norm[1] * h)))
    x2 = max(x1 + 1, min(w, int(bbox_norm[2] * w)))
    y2 = max(y1 + 1, min(h, int(bbox_norm[3] * h)))
    crop = image_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mid = max(1, gray.shape[0] // 2)
    h_top = cv2.calcHist([gray[:mid]], [0], None, [16], [0, 256]).flatten()
    h_bot = cv2.calcHist([gray[mid:]], [0], None, [16], [0, 256]).flatten()
    # Add coarse HSV hue/sat bins too when chromatic color is present
    if crop.ndim == 3:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        c_top = cv2.calcHist([hsv[:mid]], [0, 1], None, [8, 2], [0, 180, 0, 256]).flatten()
        c_bot = cv2.calcHist([hsv[mid:]], [0, 1], None, [8, 2], [0, 180, 0, 256]).flatten()
        vec = np.concatenate([h_top, h_bot, c_top, c_bot]).astype(np.float32)
    else:
        vec = np.concatenate([h_top, h_bot]).astype(np.float32)
    norm = float(np.linalg.norm(vec)) or 1.0
    return vec / norm


def _cosine_sim(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)


class KalmanBoxTracker:
    """8-state constant-velocity Kalman filter [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox_norm: list[float]) -> None:
        cx = 0.5 * (bbox_norm[0] + bbox_norm[2])
        cy = 0.5 * (bbox_norm[1] + bbox_norm[3])
        bw = max(0.005, bbox_norm[2] - bbox_norm[0])
        bh = max(0.005, bbox_norm[3] - bbox_norm[1])
        self.state = np.array([cx, cy, bw, bh, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.01, 0.01, 0.01, 0.01, 0.005, 0.005, 0.002, 0.002]).astype(np.float64)
        self.F = np.eye(8, dtype=np.float64)
        self.Q = np.diag([1e-4, 1e-4, 1e-4, 1e-4, 4e-4, 4e-4, 1e-4, 1e-4]).astype(np.float64)
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0
        self.R = np.diag([0.0015, 0.0015, 0.0025, 0.0025]).astype(np.float64)

    def predict(self, dt_steps: float = 1.0) -> list[float]:
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = dt_steps
        self.state = self.F @ self.state
        self.state[2] = max(0.005, min(1.0, self.state[2]))
        self.state[3] = max(0.005, min(1.0, self.state[3]))
        self.P = self.F @ self.P @ self.F.T + self.Q * max(1.0, dt_steps)
        return self.bbox()

    def update(self, bbox_norm: list[float]) -> list[float]:
        z = np.array(
            [
                0.5 * (bbox_norm[0] + bbox_norm[2]),
                0.5 * (bbox_norm[1] + bbox_norm[3]),
                max(0.005, bbox_norm[2] - bbox_norm[0]),
                max(0.005, bbox_norm[3] - bbox_norm[1]),
            ],
            dtype=np.float64,
        )
        y = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return self.bbox()

    def bbox(self) -> list[float]:
        cx, cy, w, h = self.state[:4]
        x1 = float(np.clip(cx - 0.5 * w, 0.0, 1.0))
        y1 = float(np.clip(cy - 0.5 * h, 0.0, 1.0))
        x2 = float(np.clip(cx + 0.5 * w, 0.0, 1.0))
        y2 = float(np.clip(cy + 0.5 * h, 0.0, 1.0))
        return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.state[4]), float(self.state[5])


@dataclass
class TrackObservation:
    """Single tracked sample point for trajectory & relationship calculation."""

    frame_index: int
    t_sec: float
    bbox_norm: list[float]
    confidence: float
    label: str


@dataclass
class TrackRecord:
    """Full lifecycle of a ByteTrack track across frames."""

    internal_id: int
    coarse_label: str
    kf: KalmanBoxTracker
    confirmed: bool = False
    missed: int = 0
    last_frame_idx: int = 0
    last_t_sec: float = 0.0
    label_votes: dict[str, float] = field(default_factory=dict)
    observations: list[TrackObservation] = field(default_factory=list)
    appearances: list[np.ndarray] = field(default_factory=list)
    best_frame_index: int = 0
    best_conf: float = 0.0
    best_bbox_norm: list[float] = field(default_factory=list)
    best_image_bgr: np.ndarray | None = None
    last_attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def dominant_label(self) -> str:
        if not self.label_votes:
            return self.coarse_label
        return max(self.label_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def avg_confidence(self) -> float:
        if not self.observations:
            return 0.0
        return round(sum(o.confidence for o in self.observations) / len(self.observations), 3)

    @property
    def mean_appearance(self) -> np.ndarray | None:
        if not self.appearances:
            return None
        stacked = np.mean(np.stack(self.appearances, axis=0), axis=0)
        norm = float(np.linalg.norm(stacked)) or 1.0
        return stacked / norm


@dataclass
class EntityTrackSummary:
    """Clean, user-facing summary of one physical object/person tracked in a video."""

    track_id: str  # e.g. Person-1, Car-1
    label: str
    first_seen_sec: float
    last_seen_sec: float
    duration_sec: float
    frame_count: int
    avg_confidence: float
    max_confidence: float
    is_moving: bool
    trajectory: list[dict[str, Any]]
    best_frame_index: int
    best_bbox_norm: list[float]
    thumbnail_uri: str = ""
    last_attributes: dict[str, Any] = field(default_factory=dict)
    detector_class: str = ""
    label_provenance: str = ""
    relabel_score: float | None = None


def _match_pairs(
    tracks: list[TrackRecord],
    dets: list[Any],
    iou_thresh: float = 0.20,
    max_center_dist: float = 0.22,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Associate compatible tracks and detections via IoU + normalized center distance."""
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    candidates: list[tuple[float, int, int]] = []
    for ti, trk in enumerate(tracks):
        pred = trk.kf.bbox()
        pcx = 0.5 * (pred[0] + pred[2])
        pcy = 0.5 * (pred[1] + pred[3])
        for di, det in enumerate(dets):
            if _coarse_class(det.label) != trk.coarse_label:
                continue
            dcx = 0.5 * (det.bbox_norm[0] + det.bbox_norm[2])
            dcy = 0.5 * (det.bbox_norm[1] + det.bbox_norm[3])
            cdist = math.hypot(dcx - pcx, dcy - pcy)
            ov = bbox_iou(pred, det.bbox_norm)
            if ov >= iou_thresh or (cdist <= max_center_dist and ov >= 0.05):
                cost = (1.0 - ov) + 0.5 * cdist
                candidates.append((cost, ti, di))
            elif cdist <= 0.12:
                # Tiny box fast motion recovery via center proximity + Kalman prediction
                cost = 1.0 + cdist
                candidates.append((cost, ti, di))

    candidates.sort(key=lambda item: item[0])
    used_t: set[int] = set()
    used_d: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _cost, ti, di in candidates:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        matches.append((ti, di))

    unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
    unmatched_d = [j for j in range(len(dets)) if j not in used_d]
    return matches, unmatched_t, unmatched_d


def _track_is_moving(observations: list[TrackObservation]) -> bool:
    if len(observations) < 3:
        return False
    centers = [
        (0.5 * (o.bbox_norm[0] + o.bbox_norm[2]), 0.5 * (o.bbox_norm[1] + o.bbox_norm[3]))
        for o in observations
    ]
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    return span >= 0.055


def _blur_person_head(crop: np.ndarray, label: str) -> np.ndarray:
    """Apply Gaussian blur to the upper head/face region of person crops for privacy."""
    if label != "person" or crop.size == 0:
        return crop
    out = crop.copy()
    ch, cw = out.shape[:2]
    head_h = max(8, int(ch * 0.36))
    roi = out[:head_h, :]
    k = max(11, (min(head_h, cw) // 2) | 1)
    out[:head_h, :] = cv2.GaussianBlur(roi, (k, k), sigmaX=0)
    return out


def save_privacy_crop(
    image_bgr: np.ndarray,
    bbox_norm: list[float],
    label: str,
    track_id: str,
    run_id: str,
    object_store: ObjectStore,
) -> str:
    """Save a face-blurred JPEG thumbnail crop for a tracked entity into ObjectStore."""
    h, w = image_bgr.shape[:2]
    bw = bbox_norm[2] - bbox_norm[0]
    bh = bbox_norm[3] - bbox_norm[1]
    pad_x = bw * 0.12
    pad_y = bh * 0.12
    x1 = max(0, min(w - 2, int((bbox_norm[0] - pad_x) * w)))
    y1 = max(0, min(h - 2, int((bbox_norm[1] - pad_y) * h)))
    x2 = max(x1 + 2, min(w, int((bbox_norm[2] + pad_x) * w)))
    y2 = max(y1 + 2, min(h, int((bbox_norm[3] + pad_y) * h)))
    crop = _blur_person_head(image_bgr[y1:y2, x1:x2], label=label)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    return object_store.put_bytes(f"thumbnails/{run_id}/{track_id}.jpg", buf.tobytes(), "image/jpeg")


class ByteKalmanTracker:
    """Per-feed ByteTrack tracker with high/low confidence stages, Kalman prediction, and tracklet merging."""

    def __init__(
        self,
        high_thresh: float = 0.32,
        low_thresh: float = 0.18,
        track_buffer: int = 18,
        iou_thresh: float = 0.20,
        person_glare_conf_floor: float = 0.55,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.track_buffer = track_buffer
        self.iou_thresh = iou_thresh
        self.person_glare_conf_floor = person_glare_conf_floor
        self._seq: dict[str, int] = {}
        self._active: dict[str, list[TrackRecord]] = {}
        self._finished: dict[str, list[TrackRecord]] = {}

    def raw_tracks_created(self, feed_id: str) -> int:
        """Total raw tracklets spawned for feed_id before filtering and tracklet merging."""
        return int(self._seq.get(feed_id, 0))

    def reset_feed(self, feed_id: str) -> None:
        self._seq.pop(feed_id, None)
        self._active.pop(feed_id, None)
        self._finished.pop(feed_id, None)

    def _new_track(
        self,
        feed_id: str,
        det: Any,
        frame_index: int,
        t_sec: float,
        image_bgr: np.ndarray | None,
        confirmed: bool,
    ) -> TrackRecord:
        seq = self._seq.get(feed_id, 0) + 1
        self._seq[feed_id] = seq
        kf = KalmanBoxTracker(det.bbox_norm)
        rec = TrackRecord(
            internal_id=seq,
            coarse_label=_coarse_class(det.label),
            kf=kf,
            confirmed=confirmed,
            last_frame_idx=frame_index,
            last_t_sec=t_sec,
            best_frame_index=frame_index,
            best_conf=det.confidence,
            best_bbox_norm=list(det.bbox_norm),
            best_image_bgr=image_bgr.copy() if image_bgr is not None else None,
            last_attributes=dict(getattr(det, "attributes", {})),
        )
        rec.label_votes[det.label] = det.confidence
        rec.observations.append(
            TrackObservation(
                frame_index=frame_index,
                t_sec=round(t_sec, 3),
                bbox_norm=list(det.bbox_norm),
                confidence=det.confidence,
                label=det.label,
            )
        )
        if image_bgr is not None:
            rec.appearances.append(_appearance_vector(image_bgr, det.bbox_norm))
        return rec

    def _apply_match(
        self,
        trk: TrackRecord,
        det: Any,
        frame_index: int,
        t_sec: float,
        image_bgr: np.ndarray | None,
    ) -> None:
        trk.kf.update(det.bbox_norm)
        trk.missed = 0
        trk.last_frame_idx = frame_index
        trk.last_t_sec = t_sec
        trk.label_votes[det.label] = trk.label_votes.get(det.label, 0.0) + det.confidence
        trk.observations.append(
            TrackObservation(
                frame_index=frame_index,
                t_sec=round(t_sec, 3),
                bbox_norm=list(det.bbox_norm),
                confidence=det.confidence,
                label=det.label,
            )
        )
        if image_bgr is not None:
            trk.appearances.append(_appearance_vector(image_bgr, det.bbox_norm))
            if det.confidence >= trk.best_conf:
                trk.best_conf = det.confidence
                trk.best_frame_index = frame_index
                trk.best_bbox_norm = list(det.bbox_norm)
                trk.best_image_bgr = image_bgr.copy()
        elif det.confidence >= trk.best_conf:
            trk.best_conf = det.confidence
            trk.best_frame_index = frame_index
            trk.best_bbox_norm = list(det.bbox_norm)

        trk.last_attributes = dict(getattr(det, "attributes", {}))
        # Promote persistent stationary objects / tentative tracks cleanly
        if not trk.confirmed:
            if trk.coarse_label == "person":
                if len(trk.observations) >= 2 and trk.best_conf >= self.high_thresh:
                    trk.confirmed = True
            elif len(trk.observations) >= 4 and trk.best_conf >= 0.24 or len(trk.observations) >= 6 and trk.avg_confidence >= self.low_thresh:
                trk.confirmed = True

    def update(
        self,
        feed_id: str,
        detections: list[Any],
        frame_index: int = 0,
        t_sec: float = 0.0,
        image_bgr: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Update tracker for one frame and return currently visible tracked boxes."""
        pool = self._active.setdefault(feed_id, [])
        for trk in pool:
            dt = max(1.0, float(frame_index - trk.last_frame_idx)) if frame_index > trk.last_frame_idx else 1.0
            trk.kf.predict(dt_steps=1.0 if trk.missed == 0 else min(dt, 3.0))

        confirmed_pool = [t for t in pool if t.confirmed]
        tentative_pool = [t for t in pool if not t.confirmed]

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Stage 1: match high-confidence detections to confirmed active/lost tracks
        m1, rem_t1, rem_d_high = _match_pairs(confirmed_pool, high_dets, iou_thresh=self.iou_thresh)
        matched_tracks: set[int] = set()
        updated_this_frame: list[TrackRecord] = []
        for ti, di in m1:
            trk = confirmed_pool[ti]
            self._apply_match(trk, high_dets[di], frame_index, t_sec, image_bgr)
            matched_tracks.add(trk.internal_id)
            updated_this_frame.append(trk)

        # Stage 2: ByteTrack recovery — match low-confidence detections to remaining confirmed tracks
        rem_confirmed = [confirmed_pool[i] for i in rem_t1]
        m2, _rem_t2, rem_d_low = _match_pairs(rem_confirmed, low_dets, iou_thresh=0.15, max_center_dist=0.18)
        for ti, di in m2:
            trk = rem_confirmed[ti]
            self._apply_match(trk, low_dets[di], frame_index, t_sec, image_bgr)
            matched_tracks.add(trk.internal_id)
            updated_this_frame.append(trk)

        # Stage 3: associate remaining detections against tentative tracks
        rem_all_dets = [high_dets[i] for i in rem_d_high] + [low_dets[j] for j in rem_d_low]
        m3, _rem_tent, rem_d_final = _match_pairs(tentative_pool, rem_all_dets, iou_thresh=0.18, max_center_dist=0.18)
        for ti, di in m3:
            trk = tentative_pool[ti]
            self._apply_match(trk, rem_all_dets[di], frame_index, t_sec, image_bgr)
            matched_tracks.add(trk.internal_id)
            if trk.confirmed:
                updated_this_frame.append(trk)

        # Unmatched detections spawn confirmed (if high conf + not duplicate) or tentative tracks
        for di in rem_d_final:
            det = rem_all_dets[di]
            is_high = det.confidence >= max(self.high_thresh, 0.45)
            new_t = self._new_track(
                feed_id, det, frame_index, t_sec, image_bgr, confirmed=(is_high and _coarse_class(det.label) != "person")
            )
            # Note: person starts tentative so 1-2 frame windshield glare isn't promoted immediately;
            # on frame 2 at high conf it becomes confirmed while preserving observation #1!
            pool.append(new_t)
            if new_t.confirmed:
                matched_tracks.add(new_t.internal_id)
                updated_this_frame.append(new_t)

        # Age missed tracks & archive stale ones cleanly
        kept: list[TrackRecord] = []
        finished = self._finished.setdefault(feed_id, [])
        for trk in pool:
            if trk.internal_id not in matched_tracks:
                trk.missed += 1
            limit = self.track_buffer if trk.confirmed else 4
            if trk.missed <= limit:
                kept.append(trk)
            elif trk.confirmed:
                finished.append(trk)
        self._active[feed_id] = kept

        out: list[dict[str, Any]] = []
        for trk in updated_this_frame:
            last_obs = trk.observations[-1]
            vx, vy = trk.kf.velocity
            out.append(
                {
                    "track_id": f"{trk.dominant_label.capitalize()}-{trk.internal_id}",
                    "internal_id": trk.internal_id,
                    "label": trk.dominant_label,
                    "bbox_norm": last_obs.bbox_norm,
                    "confidence": last_obs.confidence,
                    "vx": vx,
                    "vy": vy,
                    "age_frames": len(trk.observations),
                    "attributes": trk.last_attributes,
                }
            )
        return out

    def finalize_and_merge_tracks(
        self,
        feed_id: str,
        max_merge_gap_sec: float = 2.5,
        min_confirmed_frames: int = 3,
    ) -> list[EntityTrackSummary]:
        """Filter short noise, merge broken tracklets using motion+appearance, and format entity tracks."""
        all_tracks = [t for t in self._finished.get(feed_id, []) + self._active.get(feed_id, [])]

        # Accept genuine tracks (eliminates 1-2 frame glare or fleeting reflections)
        valid: list[TrackRecord] = []
        for t in all_tracks:
            if not t.observations:
                continue
            dom = t.dominant_label
            if dom == "person":
                dur_sec = t.observations[-1].t_sec - t.observations[0].t_sec
                # Require temporal persistence (>= 0.45s or >= 8 frames when fast FPS, or >= 3 frames when low FPS)
                # and high peak confidence so brief vehicle windshield/mirror glares never spawn a phantom person
                is_dense = len(t.observations) >= 8 or (dur_sec >= 0.45 and len(t.observations) >= min_confirmed_frames)
                low_fps_ok = dur_sec == 0.0 and len(t.observations) >= min_confirmed_frames
                if (is_dense or low_fps_ok) and t.best_conf >= self.person_glare_conf_floor:
                    valid.append(t)
            else:
                if (len(t.observations) >= 4 and t.best_conf >= 0.24) or (
                    len(t.observations) >= 6 and t.avg_confidence >= self.low_thresh
                ):
                    valid.append(t)

        valid.sort(key=lambda t: t.observations[0].t_sec)

        # Post-pass tracklet merger:
        # 1) Same-class high-IoU non-overlapping segments (reduces stationary & occlusion fragmentation)
        # 2) Extrapolated Kalman motion + appearance similarity
        merged: list[TrackRecord] = []
        for cand in valid:
            c_start = cand.observations[0]
            c_cx = 0.5 * (c_start.bbox_norm[0] + c_start.bbox_norm[2])
            c_cy = 0.5 * (c_start.bbox_norm[1] + c_start.bbox_norm[3])
            c_app = cand.mean_appearance
            c_moving = _track_is_moving(cand.observations)

            best_idx: int | None = None
            best_score = -1.0
            for idx, target in enumerate(merged):
                if target.coarse_label != cand.coarse_label:
                    continue
                t_end = target.observations[-1]
                # Require strictly non-overlapping time interval
                if c_start.frame_index <= t_end.frame_index:
                    continue
                gap_sec = c_start.t_sec - t_end.t_sec
                if gap_sec < -0.05:
                    continue

                t_moving = _track_is_moving(target.observations)
                edge_iou = bbox_iou(t_end.bbox_norm, c_start.bbox_norm)
                same_dom = target.dominant_label == cand.dominant_label

                # High-IoU non-overlapping same-class merge:
                # - Stationary objects flickering across dropout up to 8s
                # - Moving objects with strong spatial IoU (>=0.48) across brief dropout <= 3s
                if same_dom and (not t_moving and not c_moving) and gap_sec <= 8.0 and edge_iou >= 0.45:
                    score = 1.0 + edge_iou - 0.02 * gap_sec
                    if score > best_score:
                        best_score = score
                        best_idx = idx
                    continue
                if same_dom and gap_sec <= max(max_merge_gap_sec, 3.0) and edge_iou >= 0.48:
                    score = 0.9 + edge_iou
                    if score > best_score:
                        best_score = score
                        best_idx = idx
                    continue

                if gap_sec > max_merge_gap_sec:
                    continue

                # Extrapolate end position by recent velocity
                if len(target.observations) >= 2:
                    p1 = target.observations[-2]
                    p2 = target.observations[-1]
                    dt_prev = max(0.05, p2.t_sec - p1.t_sec)
                    vx = (0.5 * (p2.bbox_norm[0] + p2.bbox_norm[2]) - 0.5 * (p1.bbox_norm[0] + p1.bbox_norm[2])) / dt_prev
                    vy = (0.5 * (p2.bbox_norm[1] + p2.bbox_norm[3]) - 0.5 * (p1.bbox_norm[1] + p1.bbox_norm[3])) / dt_prev
                else:
                    vx, vy = 0.0, 0.0
                bw = max(0.01, t_end.bbox_norm[2] - t_end.bbox_norm[0])
                bh = max(0.01, t_end.bbox_norm[3] - t_end.bbox_norm[1])
                end_cx = 0.5 * (t_end.bbox_norm[0] + t_end.bbox_norm[2]) + vx * gap_sec
                end_cy = 0.5 * (t_end.bbox_norm[1] + t_end.bbox_norm[3]) + vy * gap_sec
                extrap_box = [end_cx - 0.5 * bw, end_cy - 0.5 * bh, end_cx + 0.5 * bw, end_cy + 0.5 * bh]
                extrap_iou = bbox_iou(extrap_box, c_start.bbox_norm)
                dist = math.hypot(c_cx - end_cx, c_cy - end_cy)
                app_sim = _cosine_sim(target.mean_appearance, c_app)
                if (dist <= 0.22 and app_sim >= 0.45) or (same_dom and extrap_iou >= 0.28 and dist <= 0.20):
                    score = max(app_sim, extrap_iou) - dist
                    if score > best_score:
                        best_score = score
                        best_idx = idx

            if best_idx is not None:
                tgt = merged[best_idx]
                tgt.observations.extend(cand.observations)
                tgt.observations.sort(key=lambda o: o.frame_index)
                for lbl, score in cand.label_votes.items():
                    tgt.label_votes[lbl] = tgt.label_votes.get(lbl, 0.0) + score
                tgt.appearances.extend(cand.appearances)
                if cand.best_conf > tgt.best_conf:
                    tgt.best_conf = cand.best_conf
                    tgt.best_frame_index = cand.best_frame_index
                    tgt.best_bbox_norm = list(cand.best_bbox_norm)
                    tgt.best_image_bgr = cand.best_image_bgr
            else:
                merged.append(cand)

        # Assign readable sequential track IDs per class: Person-1, Car-1, ...
        class_counts: dict[str, int] = {}
        summaries: list[EntityTrackSummary] = []
        for rec in merged:
            lbl = rec.dominant_label
            seq = class_counts.get(lbl, 0) + 1
            class_counts[lbl] = seq
            pretty_prefix = lbl.replace(" ", "_").capitalize()
            readable_id = f"{pretty_prefix}-{seq}"
            first_sec = rec.observations[0].t_sec
            last_sec = rec.observations[-1].t_sec
            summaries.append(
                EntityTrackSummary(
                    track_id=readable_id,
                    label=lbl,
                    first_seen_sec=round(first_sec, 2),
                    last_seen_sec=round(last_sec, 2),
                    duration_sec=round(max(0.0, last_sec - first_sec), 2),
                    frame_count=len(rec.observations),
                    avg_confidence=rec.avg_confidence,
                    max_confidence=round(rec.best_conf, 3),
                    is_moving=_track_is_moving(rec.observations),
                    trajectory=[
                        {
                            "frame_index": o.frame_index,
                            "t_sec": o.t_sec,
                            "bbox_norm": o.bbox_norm,
                            "cx": round(0.5 * (o.bbox_norm[0] + o.bbox_norm[2]), 4),
                            "cy": round(0.5 * (o.bbox_norm[1] + o.bbox_norm[3]), 4),
                            "confidence": o.confidence,
                        }
                        for o in rec.observations
                    ],
                    best_frame_index=rec.best_frame_index,
                    best_bbox_norm=rec.best_bbox_norm,
                    last_attributes=rec.last_attributes,
                    detector_class=lbl,
                    label_provenance="",
                )
            )
            # Store reference back to image for thumbnail saving if needed
            rec._assigned_id = readable_id  # type: ignore[attr-defined]

        # Keep reference to finalized records on feed for thumbnail generation
        self._last_finalized = getattr(self, "_last_finalized", {})
        self._last_finalized[feed_id] = merged
        return summaries

    def get_finalized_records(self, feed_id: str) -> list[TrackRecord]:
        return list(getattr(self, "_last_finalized", {}).get(feed_id, []))


def reassign_track_ids_after_relabel(
    tracks: list[EntityTrackSummary],
    rec_by_id: dict[str, TrackRecord],
    display_prefixes: dict[str, str] | None = None,
) -> dict[str, TrackRecord]:
    """Re-number entity track_id prefixes (e.g. Box-1, Forklift-1, Object-3) consistently after crop relabeling."""
    prefix_counts: dict[str, int] = {}
    new_rec_by_id: dict[str, TrackRecord] = {}
    custom_map = display_prefixes or {}
    for trk in tracks:
        old_id = trk.track_id
        prefix = custom_map.get(trk.label) or trk.label.replace(" ", "_").capitalize()
        seq = prefix_counts.get(prefix, 0) + 1
        prefix_counts[prefix] = seq
        new_id = f"{prefix}-{seq}"
        trk.track_id = new_id
        rec = rec_by_id.get(old_id)
        if rec is not None:
            rec._assigned_id = new_id  # type: ignore[attr-defined]
            new_rec_by_id[new_id] = rec
    return new_rec_by_id
