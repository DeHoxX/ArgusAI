"""Hardware detector, local VLM setup guide (no silent installs), and endpoint verifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from argus_common.config import get_settings
from services.inference_worker.vlm_client import (
    HttpVLMProvider,
    detect_hardware_and_recommend_vlm,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect hardware and verify local OpenAI-compatible VLM")
    parser.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL (default from settings)")
    parser.add_argument("--model", default=None, help="Model tag (default from hardware recommendation)")
    parser.add_argument("--verify", action="store_true", help="Probe endpoint and run a sample vision call")
    args = parser.parse_args()

    cfg = get_settings()
    profile = detect_hardware_and_recommend_vlm()
    endpoint = args.endpoint or cfg.vlm_endpoint
    model = args.model or profile.recommended_model or cfg.vlm_model

    print("=== Hardware & Local VLM Assessment (No Changes Applied) ===")
    print(json.dumps(profile.to_dict(), indent=2))
    print("\n=== Manual Setup Commands (Run Explicitly Yourself) ===")
    print("Option 1 — Ollama (Windows / Linux / macOS):")
    print("  1. Install Ollama from https://ollama.com/download (skip if already installed).")
    print("  2. Start the server:       ollama serve")
    print(f"  3. Pull permissive model:  ollama pull {model}")
    print("  4. Enable in Argus (.env): ARGUS_VLM_PROVIDER=local_http")
    print(f"                             ARGUS_VLM_ENDPOINT={endpoint}")
    print(f"                             ARGUS_VLM_MODEL={model}")
    print("\nOption 2 — llama.cpp server:")
    print("  1. Build/download llama-server with vision GGUF support.")
    print("  2. Run: llama-server -hf ggml-org/Qwen2.5-VL-3B-Instruct-GGUF --port 11434")
    print("  3. Point ARGUS_VLM_ENDPOINT=http://127.0.0.1:11434/v1")

    if args.verify:
        client = HttpVLMProvider(endpoint=endpoint, model_id=model, timeout_sec=30.0)
        ok, lat_ms, detail = client.health_check()
        print(f"\n=== Endpoint Verification ({endpoint}) ===")
        print(json.dumps({"healthy": ok, "health_latency_ms": lat_ms, "detail": detail}, indent=2))
        if ok:
            img = np.full((64, 64, 3), 80, dtype=np.uint8)
            _, jpg = cv2.imencode(".jpg", img)
            res = client.verify_incident(
                "Check image briefly.", [jpg.tobytes()], "fire_detected", 0.85
            )
            print(
                json.dumps(
                    {
                        "sample_inference_ok": True,
                        "inference_latency_ms": client.last_latency_ms,
                        "response": res,
                    },
                    indent=2,
                )
            )
        else:
            print("VLM server unreachable; Argus will automatically run in 'VLM: mock' fallback mode.")


if __name__ == "__main__":
    main()
