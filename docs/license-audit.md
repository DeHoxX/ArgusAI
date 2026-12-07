# Dependency & Model License Audit Report (v0.5.0)

Generated reproducibly via `uv run python scripts/audit_licenses_and_sbom.py`.

- **Python dependencies audited**: 65 (0 GPL/AGPL Python libraries)
- **Node UI lockfile packages audited**: 185
- **Model registry entries audited**: 16 (all AGPL/non-commercial models disabled by default)
- **External subprocess note**: `imageio-ffmpeg` (BSD-2-Clause) invokes a bundled `ffmpeg` executable cleanly out-of-process over subprocess pipes (`H.264` encoding).

## Model SPDX Status

| Model ID | License SPDX | Commercial OK | Enabled Default | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `yolox-s-coco` | `Apache-2.0` | `True` | `True` | OpenCV Zoo YOLOX-S COCO (80 classes) ONNX, Apache-2.0. |
| `mediapipe-person-det` | `Apache-2.0` | `True` | `True` | OpenCV Zoo MediaPipe Person Detector ONNX, Apache-2.0. |
| `mediapipe-pose` | `Apache-2.0` | `True` | `True` | OpenCV Zoo MediaPipe Pose Estimator ONNX, Apache-2.0. |
| `cpu-hog-motion` | `Apache-2.0` | `True` | `True` | Zero-weight CPU fallback heuristic for fire/PPE/offline CI. |
| `rule-zone-polygon` | `Apache-2.0` | `True` | `True` |  |
| `rule-ttc-proximity` | `Apache-2.0` | `True` | `True` |  |
| `yolo11n` | `AGPL-3.0` | `False` | `False` | Flagged AGPL-3.0 upstream weights; disabled by default in favor of yolox-s-coco (Apache-2.0). |
| `yolo11s-ppe` | `AGPL-3.0` | `False` | `False` | Flagged AGPL-3.0; disabled by default. |
| `yolo11n-fire-smoke` | `AGPL-3.0` | `False` | `False` | No verified local Apache-2.0 fire/smoke ONNX weights bundled (community weights often AGPL/HF-gated); disabled by default. Fire agents use HSV pre-trigger + VLM verification. |
| `yolo11n-pose` | `AGPL-3.0` | `False` | `False` | Flagged AGPL-3.0; disabled by default in favor of mediapipe-pose (Apache-2.0). |
| `paddleocr` | `Apache-2.0` | `True` | `True` |  |
| `moondream-v2` | `Apache-2.0` | `True` | `True` | Lightweight Apache-2.0 vision-language model (~1.7 GB download, ~2.6 GB RAM via Ollama/llama.cpp); automatic fallback to MockVLMProvider when unavailable. |
| `qwen2.5vl-3b` | `Apache-2.0` | `True` | `True` | Recommended Apache-2.0 local VLM (~3.2 GB download) on hosts with >=12 GB RAM and >=6 GB free headroom. |
| `qwen2.5-vl-7b` | `Apache-2.0` | `True` | `True` | Configurable VLM interface; defaults to MockVLMProvider on CPU. |
| `osnet-reid-local` | `Apache-2.0` | `True` | `True` | Opt-in cross-camera crop appearance embedding extractor (disabled unless site.reid_opt_in=true). |
| `siglip-base-patch16-224` | `Apache-2.0` | `True` | `True` | Apache-2.0 INT8 zero-shot vision/text domain classifier (Xenova/siglip-base-patch16-224, lazy load/unload <150 MB delta RAM). |

## Python Packages

| Package | Version | License |
| :--- | :--- | :--- |
| `annotated-doc` | `0.0.7` | `MIT` |
| `annotated-types` | `0.8.0` | `MIT` |
| `anyio` | `4.16.0` | `MIT` |
| `argon2-cffi` | `25.1.0` | `MIT` |
| `argon2-cffi-bindings` | `26.2.0` | `MIT` |
| `attrs` | `26.1.0` | `MIT` |
| `certifi` | `2026.11.20` | `MPL-2.0` |
| `cffi` | `2.1.1` | `MIT-0` |
| `click` | `8.5.1` | `BSD-3-Clause` |
| `colorama` | `0.4.6` | `BSD License` |
| `cryptography` | `46.0.7` | `Apache-2.0 OR BSD-3-Clause` |
| `duckdb` | `1.5.6` | `MIT License` |
| `fastapi` | `0.165.2` | `MIT` |
| `filelock` | `4.3.3` | `MIT` |
| `flatbuffers` | `25.12.19` | `Apache 2.0` |
| `fsspec` | `2026.9.0` | `BSD-3-Clause` |
| `greenlet` | `3.5.6` | `MIT AND PSF-2.0` |
| `h11` | `0.16.0` | `MIT` |
| `hf-xet` | `1.8.0` | `Apache-2.0` |
| `httpcore` | `1.0.9` | `BSD-3-Clause` |
| `httpcore2` | `2.18.1` | `BSD-3-Clause` |
| `httptools` | `0.9.0` | `MIT` |
| `httpx` | `0.29.0` | `BSD-3-Clause` |
| `httpx2` | `2.18.1` | `BSD-3-Clause` |
| `huggingface_hub` | `2.6.0` | `Apache-2.0` |
| `idna` | `3.21` | `BSD-3-Clause` |
| `imageio-ffmpeg` | `0.8.2` | `BSD-2-Clause` |
| `iniconfig` | `2.3.1` | `MIT` |
| `jsonschema` | `4.26.0` | `MIT` |
| `jsonschema-specifications` | `2025.9.1` | `MIT` |
| `networkx` | `3.7` | `BSD-3-Clause` |
| `numpy` | `2.5.5` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` |
| `onnxruntime` | `1.32.0` | `MIT License` |
| `opencv-python-headless` | `4.14.0.94` | `Apache 2.0` |
| `opentelemetry-api` | `1.46.1` | `Apache-2.0` |
| `packaging` | `26.4` | `Apache-2.0 OR BSD-2-Clause` |
| `playwright` | `1.65.3` | `Apache-2.0` |
| `pluggy` | `1.7.0` | `MIT` |
| `prometheus_client` | `0.26.0` | `Apache-2.0 AND BSD-2-Clause` |
| `protobuf` | `7.36.2` | `3-Clause BSD License` |
| `psutil` | `7.2.2` | `BSD-3-Clause` |
| `pycparser` | `3.12` | `BSD-3-Clause` |
| `pydantic` | `2.14.4` | `MIT` |
| `pydantic-settings` | `2.16.4` | `MIT` |
| `pydantic_core` | `2.50.5` | `MIT` |
| `Pygments` | `2.21.0` | `BSD-2-Clause` |
| `PyJWT` | `2.15.1` | `MIT` |
| `pytest` | `8.4.2` | `MIT` |
| `pytest-asyncio` | `0.26.0` | `Apache-2.0` |
| `python-dotenv` | `1.2.4` | `BSD-3-Clause` |
| `python-multipart` | `0.0.34` | `Apache-2.0` |
| `PyYAML` | `6.0.4` | `MIT` |
| `referencing` | `0.37.0` | `MIT` |
| `rpds-py` | `2026.9.1` | `MIT` |
| `ruff` | `0.17.6` | `MIT` |
| `sqlite-vec` | `0.1.9` | `MIT License, Apache License, Version 2.0` |
| `starlette` | `1.10.0` | `BSD-3-Clause` |
| `tokenizers` | `0.23.3` | `Apache Software License` |
| `tqdm` | `4.70.1` | `MPL-2.0 AND MIT` |
| `truststore` | `0.10.5` | `MIT` |
| `typing-inspection` | `0.4.5` | `MIT` |
| `typing_extensions` | `4.16.0` | `PSF-2.0` |
| `uvicorn` | `0.55.0` | `BSD-3-Clause` |
| `watchfiles` | `1.3.0` | `MIT` |
| `websockets` | `17.4` | `BSD-3-Clause` |
