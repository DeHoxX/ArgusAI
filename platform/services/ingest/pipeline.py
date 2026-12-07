"""Video ingest service: file reader, frame sampler, Tier 0 CPU motion gate, and clip buffer."""

from __future__ import annotations

import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import httpx
import imageio_ffmpeg
import numpy as np
from argus_common.observability import (
    CLIP_ENCODE_DROPPED,
    CLIP_ENCODE_FAILED,
    CLIP_ENCODE_LATENCY,
    FRAMES_DROPPED,
    FRAMES_PROCESSED,
    get_logger,
)
from argus_common.storage import ObjectStore

logger = get_logger("argus.ingest")


@dataclass
class SampledFrame:
    """Frame emitted after Tier 0 motion/heartbeat gating."""

    feed_id: str
    site_id: str
    frame_index: int
    timestamp: datetime
    fps: float
    image_bgr: np.ndarray
    motion_score: float
    is_heartbeat: bool


class ClipRingBuffer:
    """Rolling ring buffer storing recent frames and encoding MP4 evidence clips."""

    def __init__(self, max_frames: int = 150, fps: float = 10.0) -> None:
        self._frames: deque[tuple[int, datetime, np.ndarray]] = deque(maxlen=max_frames)
        self._fps = fps

    def push(self, frame_index: int, timestamp: datetime, image_bgr: np.ndarray) -> None:
        self._frames.append((frame_index, timestamp, image_bgr.copy()))

    def flush_mp4(
        self,
        object_store: ObjectStore,
        site_id: str,
        feed_id: str,
        clip_id: str,
        tmp_dir: Path,
    ) -> tuple[str, list[str], int]:
        """Encode buffered frames to MP4, upload to ObjectStore, and return (clip_uri, keyframe_uris, offset_ms)."""
        frames = list(self._frames)
        if not frames:
            raise ValueError("ClipRingBuffer is empty")

        tmp_dir.mkdir(parents=True, exist_ok=True)
        raw_mp4 = tmp_dir / f"{clip_id}_raw.mp4"
        mp4_path = tmp_dir / f"{clip_id}.mp4"
        h, w = frames[0][2].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_mp4), fourcc, max(self._fps, 1.0), (w, h))
        for _idx, _ts, img in frames:
            writer.write(img)
        writer.release()

        # Transcode to browser-compatible H.264 (yuv420p + faststart) via bundled ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(raw_mp4),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not mp4_path.exists():
            logger.warning(
                "H.264 transcode failed, falling back to raw mp4v",
                extra={"extra_fields": {"stderr": proc.stderr.decode("utf-8", errors="ignore")[:300]}},
            )
            mp4_path = raw_mp4

        clip_key = f"clips/{site_id}/{feed_id}/{clip_id}.mp4"
        clip_uri = object_store.put_bytes(clip_key, mp4_path.read_bytes(), "video/mp4")

        # Save middle/latest keyframe
        kf_idx, _kf_ts, kf_img = frames[-1]
        ok, buf = cv2.imencode(".jpg", kf_img)
        keyframe_uris: list[str] = []
        if ok:
            kf_key = f"keyframes/{site_id}/{feed_id}/{clip_id}_f{kf_idx}.jpg"
            keyframe_uris.append(object_store.put_bytes(kf_key, buf.tobytes(), "image/jpeg"))

        offset_ms = int((len(frames) - 1) * (1000.0 / max(self._fps, 1.0)))
        return clip_uri, keyframe_uris, offset_ms

    def snapshot_frames(self) -> tuple[list[tuple[int, datetime, np.ndarray]], float]:
        """Return a thread-safe shallow copy of buffered frames and nominal FPS."""
        return [(idx, ts, img.copy()) for idx, ts, img in self._frames], self._fps


def _encode_frames_to_h264(
    frames: list[tuple[int, datetime, np.ndarray]],
    fps: float,
    object_store: ObjectStore,
    clip_key: str,
    clip_id: str,
    tmp_dir: Path,
) -> str:
    """Encode snapshotted frames to H.264 MP4 and write to ObjectStore."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = tmp_dir / f"{clip_id}_raw.mp4"
    mp4_path = tmp_dir / f"{clip_id}.mp4"
    h, w = frames[0][2].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, max(fps, 1.0), (w, h))
    for _idx, _ts, img in frames:
        writer.write(img)
    writer.release()

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_mp4),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not mp4_path.exists():
        logger.warning(
            "H.264 async transcode failed, falling back to raw mp4v",
            extra={"extra_fields": {"stderr": proc.stderr.decode("utf-8", errors="ignore")[:300]}},
        )
        mp4_path = raw_mp4
    return object_store.put_bytes(clip_key, mp4_path.read_bytes(), "video/mp4")


_LABEL_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (246, 130, 59),     # blue
    "forklift": (8, 179, 234),    # amber
    "car": (8, 179, 234),
    "truck": (8, 179, 234),
    "bus": (8, 179, 234),
    "motorcycle": (8, 179, 234),
    "bicycle": (8, 179, 234),
    "vehicle": (8, 179, 234),
    "backpack": (94, 197, 34),    # green
    "handbag": (94, 197, 34),
    "suitcase": (94, 197, 34),
    "dog": (94, 197, 34),
    "cat": (94, 197, 34),
    "object": (94, 197, 34),
    "fire": (68, 68, 239),        # red
}


def draw_frame_annotations(
    image_bgr: np.ndarray,
    entities: list[dict[str, object]],
    zones: list[list[list[float]]] | None = None,
    caption: str = "",
) -> np.ndarray:
    """Draw normalized detection boxes, track IDs, labels, confidence, and zones onto a BGR frame."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]

    if zones:
        for poly in zones:
            pts = np.array([[int(px * w), int(py * h)] for px, py in poly], dtype=np.int32)
            if len(pts) >= 3:
                cv2.polylines(canvas, [pts], isClosed=True, color=(239, 70, 217), thickness=2)

    for ent in entities:
        bbox = ent.get("bbox_norm")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x1 = max(0, min(w - 1, int(float(bbox[0]) * w)))
        y1 = max(0, min(h - 1, int(float(bbox[1]) * h)))
        x2 = max(x1 + 1, min(w, int(float(bbox[2]) * w)))
        y2 = max(y1 + 1, min(h, int(float(bbox[3]) * h)))
        label = str(ent.get("label", "entity"))
        tid = str(ent.get("track_id", ""))
        conf = float(ent.get("confidence", 0.0))
        color = _LABEL_COLORS_BGR.get(label, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{label} #{tid} {conf:.2f}".strip()
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (min(w, x1 + tw + 8), ty), color, -1)
        cv2.putText(canvas, tag, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)

    if caption:
        cv2.rectangle(canvas, (0, 0), (min(w, len(caption) * 8 + 18), 24), (16, 14, 12), -1)
        cv2.putText(canvas, caption, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (223, 232, 237), 1, cv2.LINE_AA)
    return canvas


class AsyncClipEncoderPool:
    """Bounded async/multiprocess ffmpeg clip encoder keeping detection/alerts non-blocking."""

    def __init__(self, max_workers: int = 4, max_queue: int = 64) -> None:
        self.max_workers = max(1, max_workers)
        self.max_queue = max(1, max_queue)
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="argus-ffmpeg")
        self._slots = threading.BoundedSemaphore(self.max_queue)
        self._lock = threading.Lock()
        self._in_flight: dict[str, Future[str | None]] = {}
        self.submitted_count = 0
        self.completed_count = 0
        self.dropped_count = 0
        self.failed_count = 0

    def submit_flush(
        self,
        ring_buffer: ClipRingBuffer,
        object_store: ObjectStore,
        site_id: str,
        feed_id: str,
        clip_id: str,
        tmp_dir: Path,
    ) -> tuple[str, list[str], int, Future[str | None] | None]:
        """Write keyframe immediately and enqueue async H.264 encode under bounded backpressure."""
        frames, fps = ring_buffer.snapshot_frames()
        if not frames:
            raise ValueError("ClipRingBuffer is empty")

        clip_key = f"clips/{site_id}/{feed_id}/{clip_id}.mp4"
        clip_uri = object_store.build_uri(clip_key)
        offset_ms = int((len(frames) - 1) * (1000.0 / max(fps, 1.0)))

        # Persist fast JPEG keyframe synchronously (~1ms) so visual thumbnail is immediate
        kf_idx, _kf_ts, kf_img = frames[-1]
        ok, buf = cv2.imencode(".jpg", kf_img)
        keyframe_uris: list[str] = []
        if ok:
            kf_key = f"keyframes/{site_id}/{feed_id}/{clip_id}_f{kf_idx}.jpg"
            keyframe_uris.append(object_store.put_bytes(kf_key, buf.tobytes(), "image/jpeg"))

        if not self._slots.acquire(blocking=False):
            self.dropped_count += 1
            CLIP_ENCODE_DROPPED.inc()
            logger.warning(
                "Clip encoder queue full; dropped background H.264 encode under backpressure",
                extra={"extra_fields": {"clip_id": clip_id, "dropped_total": self.dropped_count}},
            )
            return clip_uri, keyframe_uris, offset_ms, None

        self.submitted_count += 1

        def _task() -> str | None:
            t0 = time.perf_counter()
            try:
                uri = _encode_frames_to_h264(frames, fps, object_store, clip_key, clip_id, tmp_dir)
                self.completed_count += 1
                CLIP_ENCODE_LATENCY.observe(time.perf_counter() - t0)
                return uri
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.failed_count += 1
                CLIP_ENCODE_FAILED.inc()
                logger.warning(
                    "Background clip encode failed (events unaffected)",
                    extra={"extra_fields": {"clip_id": clip_id, "error": str(exc)}},
                )
                return None
            finally:
                self._slots.release()
                with self._lock:
                    self._in_flight.pop(clip_uri, None)

        fut = self._executor.submit(_task)
        with self._lock:
            self._in_flight[clip_uri] = fut
        return clip_uri, keyframe_uris, offset_ms, fut

    def submit_frames(
        self,
        frames: list[tuple[int, datetime, np.ndarray]],
        fps: float,
        object_store: ObjectStore,
        clip_key: str,
        clip_id: str,
        tmp_dir: Path,
    ) -> tuple[str, Future[str | None] | None]:
        """Encode an explicit list of frames (e.g. annotated full video) to H.264 MP4 asynchronously."""
        clip_uri = object_store.build_uri(clip_key)
        if not frames:
            return clip_uri, None
        snap = [(idx, ts, img.copy()) for idx, ts, img in frames]
        if not self._slots.acquire(blocking=False):
            self.dropped_count += 1
            CLIP_ENCODE_DROPPED.inc()
            return clip_uri, None
        self.submitted_count += 1

        def _task() -> str | None:
            t0 = time.perf_counter()
            try:
                uri = _encode_frames_to_h264(snap, fps, object_store, clip_key, clip_id, tmp_dir)
                self.completed_count += 1
                CLIP_ENCODE_LATENCY.observe(time.perf_counter() - t0)
                return uri
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.failed_count += 1
                CLIP_ENCODE_FAILED.inc()
                logger.warning(
                    "Background annotated clip encode failed",
                    extra={"extra_fields": {"clip_id": clip_id, "error": str(exc)}},
                )
                return None
            finally:
                self._slots.release()
                with self._lock:
                    self._in_flight.pop(clip_uri, None)

        fut = self._executor.submit(_task)
        with self._lock:
            self._in_flight[clip_uri] = fut
        return clip_uri, fut

    def wait_for_uri(self, clip_uri: str, timeout: float = 5.0) -> None:
        """Wait briefly for an in-flight clip encode if an API caller requests playback immediately."""
        with self._lock:
            fut = self._in_flight.get(clip_uri)
        if fut is not None and not fut.done():
            try:
                fut.result(timeout=timeout)
            except (OSError, subprocess.SubprocessError, ValueError, TimeoutError):
                return

    def drain(self, timeout: float = 30.0) -> None:
        """Wait for all queued background clip encodes to complete."""
        with self._lock:
            pending = list(self._in_flight.values())
        for fut in pending:
            try:
                fut.result(timeout=timeout)
            except (OSError, subprocess.SubprocessError, ValueError, TimeoutError):
                continue

    def metrics(self) -> dict[str, int]:
        with self._lock:
            in_flight = len(self._in_flight)
        return {
            "submitted": self.submitted_count,
            "completed": self.completed_count,
            "dropped": self.dropped_count,
            "failed": self.failed_count,
            "in_flight": in_flight,
        }

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)


class Tier0MotionGate:
    """Fast CPU motion and scene-change gate."""

    def __init__(self, motion_threshold: float = 0.004, heartbeat_every_n: int = 15) -> None:
        self.motion_threshold = motion_threshold
        self.heartbeat_every_n = heartbeat_every_n
        self._prev_gray: dict[str, np.ndarray] = {}
        self._since_heartbeat: dict[str, int] = {}

    def evaluate(self, feed_id: str, image_bgr: np.ndarray) -> tuple[bool, float, bool]:
        """Return (should_process, motion_score, is_heartbeat)."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        prev = self._prev_gray.get(feed_id)
        self._prev_gray[feed_id] = gray

        count = self._since_heartbeat.get(feed_id, 0) + 1
        if prev is None:
            self._since_heartbeat[feed_id] = 0
            return True, 1.0, True

        diff = cv2.absdiff(prev, gray)
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        motion_score = float(np.count_nonzero(thresh)) / float(thresh.size)

        is_heartbeat = count >= self.heartbeat_every_n
        if is_heartbeat or motion_score >= self.motion_threshold:
            self._since_heartbeat[feed_id] = 0
            return True, motion_score, is_heartbeat

        self._since_heartbeat[feed_id] = count
        return False, motion_score, False


class SceneShiftDetector:
    """Detects major camera scene/lighting/angle shifts against a registered baseline histogram."""

    def __init__(self, shift_threshold: float = 0.35) -> None:
        self.shift_threshold = shift_threshold
        self._baselines: dict[str, np.ndarray] = {}

    @staticmethod
    def _compute_hist(image_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        return hist

    def register_baseline(self, feed_id: str, image_bgr: np.ndarray) -> None:
        """Store or refresh the reference histogram baseline for a feed."""
        self._baselines[feed_id] = self._compute_hist(image_bgr)

    def check_shift(self, feed_id: str, image_bgr: np.ndarray) -> tuple[bool, float]:
        """Compare frame against baseline histogram; returns (shifted, distance in [0, 1])."""
        baseline = self._baselines.get(feed_id)
        if baseline is None:
            self.register_baseline(feed_id, image_bgr)
            return False, 0.0
        current = self._compute_hist(image_bgr)
        distance = float(cv2.compareHist(baseline, current, cv2.HISTCMP_BHATTACHARYYA))
        distance = max(0.0, min(1.0, distance))
        return distance >= self.shift_threshold, round(distance, 4)


def read_video_samples(
    video_path: Path,
    site_id: str,
    feed_id: str,
    target_fps: float = 5.0,
    start_time: datetime | None = None,
    motion_gate: Tier0MotionGate | None = None,
    ring_buffer: ClipRingBuffer | None = None,
    use_motion_gate: bool = True,
) -> list[SampledFrame]:
    """Read video file, maintain ring buffer, apply optional Tier 0 gate, and return sampled frames."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video stream: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    step = max(1, round(src_fps / max(target_fps, 0.5)))
    base_ts = start_time or datetime.now(UTC)
    gate = motion_gate or Tier0MotionGate()
    sampled: list[SampledFrame] = []

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = base_ts + timedelta(seconds=frame_idx / src_fps)
            if ring_buffer is not None:
                ring_buffer.push(frame_idx, ts, frame)

            if frame_idx % step == 0:
                FRAMES_PROCESSED.labels(feed_id=feed_id, tier="0").inc()
                if use_motion_gate:
                    passed, score, hb = gate.evaluate(feed_id, frame)
                else:
                    passed, score, hb = True, 1.0, False
                if passed:
                    sampled.append(
                        SampledFrame(
                            feed_id=feed_id,
                            site_id=site_id,
                            frame_index=frame_idx,
                            timestamp=ts,
                            fps=src_fps,
                            image_bgr=frame,
                            motion_score=score,
                            is_heartbeat=hb,
                        )
                    )
            frame_idx += 1
    finally:
        cap.release()

    logger.info(
        "Ingested video samples",
        extra={"extra_fields": {"feed_id": feed_id, "total_frames": frame_idx, "passed_t0": len(sampled)}},
    )
    return sampled


@dataclass
class FeedHealthStatus:
    """Per-feed ingest health and backpressure telemetry."""

    feed_id: str
    status: str = "active"  # active | reconnecting | error | paused
    reconnect_attempts: int = 0
    frames_decoded: int = 0
    frames_dropped: int = 0
    last_frame_at: datetime | None = None
    last_error: str | None = None
    backoff_history_sec: list[float] = field(default_factory=list)


class BoundedFrameBuffer:
    """Bounded FIFO queue that drops oldest frames on downstream backpressure."""

    def __init__(self, feed_id: str, max_frames: int = 16) -> None:
        self.feed_id = feed_id
        self.max_frames = max(1, max_frames)
        self._buf: deque[SampledFrame] = deque()
        self.dropped_count = 0

    def push(self, frame: SampledFrame) -> None:
        if len(self._buf) >= self.max_frames:
            self._buf.popleft()
            self.dropped_count += 1
            FRAMES_DROPPED.labels(feed_id=self.feed_id).inc()
        self._buf.append(frame)

    def drain(self, limit: int | None = None) -> list[SampledFrame]:
        out: list[SampledFrame] = []
        while self._buf and (limit is None or len(out) < limit):
            out.append(self._buf.popleft())
        return out

    def __len__(self) -> int:
        return len(self._buf)


def iter_mjpeg_http_frames(url: str, timeout: float = 5.0) -> Iterator[np.ndarray]:
    """Decode frames from an HTTP multipart MJPEG stream."""
    buf = bytearray()
    with httpx.stream("GET", url, timeout=timeout) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_bytes(chunk_size=4096):
            buf.extend(chunk)
            while True:
                soi = buf.find(b"\xff\xd8")
                eoi = buf.find(b"\xff\xd9", soi + 2) if soi != -1 else -1
                if soi == -1 or eoi == -1:
                    break
                jpg = bytes(buf[soi : eoi + 2])
                del buf[: eoi + 2]
                arr = np.frombuffer(jpg, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    yield img


class LiveStreamIngestor:
    """Ingests RTSP, webcam, or HTTP web streams with exponential backoff and health tracking."""

    def __init__(
        self,
        base_backoff_sec: float = 0.05,
        max_backoff_sec: float = 5.0,
        max_retries: int = 4,
    ) -> None:
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec
        self.max_retries = max_retries
        self.health: dict[str, FeedHealthStatus] = {}

    def ingest_stream(
        self,
        site_id: str,
        feed_id: str,
        source_type: str,
        source_uri: str,
        max_frames: int = 10,
        queue_capacity: int = 8,
        target_fps: float = 5.0,
        motion_gate: Tier0MotionGate | None = None,
        ring_buffer: ClipRingBuffer | None = None,
    ) -> tuple[BoundedFrameBuffer, FeedHealthStatus]:
        """Consume up to max_frames from a live stream with reconnect backoff and frame-drop policy."""
        health = self.health.setdefault(feed_id, FeedHealthStatus(feed_id=feed_id))
        queue = BoundedFrameBuffer(feed_id=feed_id, max_frames=queue_capacity)
        gate = motion_gate or Tier0MotionGate(motion_threshold=0.002)

        attempt = 0
        decoded = 0
        while decoded < max_frames:
            try:
                if source_type == "web_stream" and source_uri.startswith("http"):
                    frame_iter: Iterator[np.ndarray] = iter_mjpeg_http_frames(source_uri)
                else:
                    cap_target: int | str = int(source_uri) if source_type == "webcam" else source_uri
                    cap = cv2.VideoCapture(cap_target)
                    if not cap.isOpened():
                        raise ConnectionError(f"Failed to open {source_type} source: {source_uri}")

                    def _cap_iter(capture: cv2.VideoCapture = cap) -> Iterator[np.ndarray]:
                        try:
                            while True:
                                ok, frame = capture.read()
                                if not ok:
                                    break
                                yield frame
                        finally:
                            capture.release()

                    frame_iter = _cap_iter()

                got_any = False
                for img in frame_iter:
                    got_any = True
                    health.status = "active"
                    health.last_error = None
                    ts = datetime.now(UTC)
                    health.frames_decoded += 1
                    health.last_frame_at = ts
                    if ring_buffer is not None:
                        ring_buffer.push(decoded, ts, img)
                    FRAMES_PROCESSED.labels(feed_id=feed_id, tier="0").inc()
                    passed, score, hb = gate.evaluate(feed_id, img)
                    if passed:
                        queue.push(
                            SampledFrame(
                                feed_id=feed_id,
                                site_id=site_id,
                                frame_index=decoded,
                                timestamp=ts,
                                fps=target_fps,
                                image_bgr=img,
                                motion_score=score,
                                is_heartbeat=hb,
                            )
                        )
                    decoded += 1
                    if decoded >= max_frames:
                        break
                if not got_any:
                    raise ConnectionError(f"Stream yielded zero frames: {source_uri}")
            except (ConnectionError, httpx.HTTPError, ValueError) as exc:
                attempt += 1
                health.reconnect_attempts += 1
                health.last_error = str(exc)
                if attempt > self.max_retries:
                    health.status = "error"
                    break
                health.status = "reconnecting"
                delay = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** (attempt - 1)))
                health.backoff_history_sec.append(delay)
                time.sleep(delay)

        health.frames_dropped = queue.dropped_count
        return queue, health
