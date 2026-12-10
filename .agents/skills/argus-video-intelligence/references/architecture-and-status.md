# Architecture & Honest Component Status (`v0.9.0`)

## Embedded Local Data Stack (No Docker)
- **Registry, Runs & Users**: SQLite WAL (`argus_common.storage.StateStore`).
- **Object Store**: `LocalObjectStore` (`local://...` / `s3://...` mapped cleanly with path-traversal protection).
- **Network Graph**: `EmbeddedGraphStore` (SQLite WAL persistence + NetworkX `MultiDiGraph` with `run_id` isolation, k-hop queries, and Louvain clustering).
- **ONNX Runtime Factory**: `argus_common.onnx_utils.create_cpu_session()` (`ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `intra_op_num_threads=0` auto physical cores).

## Privacy, Licensing, and Safety Guardrails
- Core repository license: **Apache-2.0**. Permissive weights (`yolox-s-coco`, `siglip-base-patch16-224` INT8, `mediapipe-person-det`, `mediapipe-pose`, and optional unbundled `smolvlm2-500m-instruct` Q8_0 GGUF) carry explicit SPDX tags in `catalog/models/models.yaml`.
- Copyleft/non-commercial weights (e.g. `yolo11n` AGPL-3.0, `yolo11n-fire-smoke` unbundled) remain **disabled by default** (`enabled_by_default: false`).
- People are tracked only with anonymous per-camera track IDs (`reid_opt_in = false` default) and upper-head Gaussian blur on all entity/relabel thumbnails.
- Protected-trait inference (race, ethnicity, nationality, religion, health condition, age, gender), emotion inference, and faked `maturity: real` non-COCO classes are rejected at `validate-contribution` time.
- Shared eval fixtures must be CC0 or synthetic only, with faces and license plates blurred or absent.

## Observed v0.6.0 CPU Optimization Baselines (8-Thread CPU, 8.42 GB RAM)
- **Startup Footprint**: `126.4 MB` RSS (`-38.8%` vs `206.6 MB`).
- **Real Clips (`evals/real_clips_split.yaml` `tune`)**:
  - `8MP-4K-Dahua-SnapYT.App.mp4` (`640x360`, `11.87s`): `15.08s`, `427.8 MB` peak RSS, `2` entities.
  - `tareno-media.mp4` (`1280x720`, `59.16s`): `36.63s` (`-38.8%`), `880.2 MB` peak RSS (`-55.2%`), `25` entities, `304` raw edges (`46` aggregated pairs).
  - `store-aisle-detection.mp4` (`720x404`, `65.42s`): `28.23s` (`-28.3%`), `552.6 MB` peak RSS (`-54.4%`), `9` entities.
  - `car-detection.mp4` (`768x432`, `30.16s`): `29.96s` (`-21.3%`), `620.8 MB` peak RSS (`-47.4%`), `6` entities.
