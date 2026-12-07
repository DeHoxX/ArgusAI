"""Video ingest service: file reader, frame sampler, Tier 0 CPU motion gate, and clip buffer."""

from __future__ import annotations

import subprocess
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from argus_common.observability import FRAMES_PROCESSED, get_logger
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


def read_video_samples(
    video_path: Path,
    site_id: str,
    feed_id: str,
    target_fps: float = 5.0,
    start_time: datetime | None = None,
    motion_gate: Tier0MotionGate | None = None,
    ring_buffer: ClipRingBuffer | None = None,
) -> list[SampledFrame]:
    """Read video file, maintain ring buffer, apply Tier 0 gate, and return sampled frames."""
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
                passed, score, hb = gate.evaluate(feed_id, frame)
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
