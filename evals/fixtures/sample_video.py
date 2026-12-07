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


def generate_eval_clip(clip_id: str, output_path: Path, num_frames: int = 24) -> Path:
    """Generate a tailored synthetic CC0/Apache-2.0 evaluation clip matching clips_manifest.yaml."""
    if clip_id == "eval-synth-wh-01":
        return generate_synthetic_warehouse_mp4(output_path, num_frames=max(num_frames, 32))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 10.0, (320, 240))
    for f in range(num_frames):
        frame = np.full((240, 320, 3), 38, dtype=np.uint8)
        if clip_id == "eval-synth-fire-01":
            # Moving smoke/flame red contour (H in red range)
            r = 16 + (f % 4) * 2
            cv2.circle(frame, (180, 110), r, (20, 30, 250), -1)
        elif clip_id in {"eval-synth-fall-01", "eval-synth-health-01"}:
            # Horizontal prone blue silhouette (bw=90, bh=26 -> aspect_ratio ~3.46 > 1.35)
            dx = (f % 3) * 2
            cv2.rectangle(frame, (100 + dx, 150), (190 + dx, 176), (210, 90, 30), -1)
            cv2.rectangle(frame, (120 + dx, 154), (160 + dx, 170), (40, 220, 40), -1)
        elif clip_id == "eval-synth-safe-01":
            # Compliant walking blue worker WITH bright green PPE vest, NO fire/forklift/zone breach
            px = 20 + min(f, 16) * 3
            cv2.rectangle(frame, (px, 85), (px + 28, 175), (210, 90, 30), -1)
            cv2.rectangle(frame, (px + 5, 105), (px + 23, 145), (40, 220, 40), -1)
        elif clip_id == "eval-synth-retail-01":
            # Stationary magenta parcel (HSV H~150) at left while person moves away far right
            px = 220 + min(f, 12) * 3
            cv2.rectangle(frame, (px, 85), (px + 28, 175), (210, 90, 30), -1)
            cv2.rectangle(frame, (px + 5, 105), (px + 23, 145), (40, 220, 40), -1)
            cv2.rectangle(frame, (30, 145), (65, 175), (210, 40, 190), -1)
        writer.write(frame)
    writer.release()
    return output_path
