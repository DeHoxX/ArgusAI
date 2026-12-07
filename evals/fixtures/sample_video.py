"""Synthetic CC0/Apache-2.0 warehouse video fixture generator (zero real faces or plates)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_synthetic_warehouse_mp4(output_path: Path, num_frames: int = 36) -> Path:
    """Create a synthetic warehouse loading-dock MP4 with moving person, forklift, and fire."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 10.0, (320, 240))
    for f in range(num_frames):
        frame = np.full((240, 320, 3), 38, dtype=np.uint8)
        # Floor dock lane markings
        cv2.rectangle(frame, (96, 60), (240, 204), (65, 65, 65), 1)
        # Moving blue person entering dock zone
        px = 28 + min(f, 24) * 5
        cv2.rectangle(frame, (px, 90), (px + 28, 175), (210, 90, 30), -1)
        # Moving amber forklift approaching person
        fx = 250 - min(f, 24) * 4
        cv2.rectangle(frame, (fx, 95), (fx + 48, 175), (20, 175, 245), -1)
        # Fire hotspot in second half
        if f >= 18:
            cv2.circle(frame, (275, 55), 14, (20, 30, 250), -1)
        writer.write(frame)
    writer.release()
    return output_path
