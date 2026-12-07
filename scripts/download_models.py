"""Download and SHA-256 verify permissive ONNX CPU models defined in catalog/models/models.yaml."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_YAML = REPO_ROOT / "catalog" / "models" / "models.yaml"
DEFAULT_CACHE_DIR = REPO_ROOT / "models_cache"


def verify_sha256(file_path: Path, expected_hex: str) -> bool:
    """Return True if file SHA-256 matches expected hex digest."""
    actual = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return actual.lower() == expected_hex.lower()


def download_and_verify_models(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    benchmark: bool = False,
) -> list[dict[str, Any]]:
    """Download enabled_by_default ONNX models with URL+sha256, verify checksums, and optionally benchmark FPS."""
    doc = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for m in doc.get("models", []):
        if not m.get("enabled_by_default", False):
            continue
        url = m.get("download_url")
        expected_sha = m.get("sha256")
        fname = m.get("local_filename")
        if not (url and expected_sha and fname):
            continue

        target = cache_dir / fname
        if target.exists() and verify_sha256(target, expected_sha):
            status = "cached_verified"
        else:
            resp = httpx.get(url, follow_redirects=True, timeout=60.0)
            resp.raise_for_status()
            target.write_bytes(resp.content)
            if not verify_sha256(target, expected_sha):
                target.unlink(missing_ok=True)
                raise ValueError(f"Checksum mismatch for {m['model_id']} from {url}")
            status = "downloaded_verified"

        fps: float | None = None
        if benchmark:
            sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            shape = [1 if isinstance(d, str) or d is None else d for d in inp.shape]
            x = np.zeros(shape, dtype=np.float32)
            sess.run(None, {inp.name: x})
            t0 = time.perf_counter()
            for _ in range(10):
                sess.run(None, {inp.name: x})
            dt = max(time.perf_counter() - t0, 1e-6)
            fps = round(10.0 / dt, 2)

        results.append(
            {
                "model_id": m["model_id"],
                "license_spdx": m["license_spdx"],
                "file": str(target),
                "status": status,
                "cpu_fps": fps,
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download & verify Apache-2.0 ONNX models.")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark CPU FPS per model.")
    args = parser.parse_args()
    import json

    print(json.dumps(download_and_verify_models(benchmark=args.benchmark), indent=2))
