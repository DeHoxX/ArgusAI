"""Structured JSON logging and Prometheus metrics helpers."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from prometheus_client import Counter, Histogram, generate_latest

FRAMES_PROCESSED = Counter(
    "argus_frames_processed_total", "Frames evaluated by analysis worker", ["feed_id", "tier"]
)
FRAMES_DROPPED = Counter(
    "argus_ingest_frames_dropped_total", "Frames dropped under bounded queue backpressure", ["feed_id"]
)
INFERENCE_LATENCY = Histogram(
    "argus_inference_latency_seconds", "Inference latency by model", ["model_id"]
)
CLIP_ENCODE_DROPPED = Counter(
    "argus_clip_encode_dropped_total", "Clip H.264 encodes dropped under bounded queue backpressure"
)
CLIP_ENCODE_FAILED = Counter(
    "argus_clip_encode_failed_total", "Clip H.264 background encode failures (non-blocking)"
)
CLIP_ENCODE_LATENCY = Histogram(
    "argus_clip_encode_seconds", "Async H.264 clip encode latency in seconds"
)


class JsonFormatter(logging.Formatter):
    """Emit structured JSON log lines."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    """Return a configured structured JSON logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def render_prometheus_metrics() -> bytes:
    """Return latest Prometheus text exposition payload."""
    return generate_latest()
