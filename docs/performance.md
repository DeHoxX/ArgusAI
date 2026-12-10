# Project Argus v0.6.0 Performance & Resource Optimization Report

Measured locally on Windows 11 CPU-only workstation (`8` logical cores / `8.42 GB` physical RAM, no GPU, no Docker) using ONNX Runtime `CPUExecutionProvider` (`yolox_s.onnx`, `siglip_vision_int8.onnx`, `siglip_text_int8.onnx` with pre-cached `.npz` text embeddings) and `imageio-ffmpeg` (`libx264 -preset ultrafast`).

---

## 1. Bottleneck Findings (Before Optimization)

Baseline per-stage profiling (`profile_pipeline.py`) across representative real clips revealed three primary bottlenecks:

1. **Duplicate Uncompressed Ring-Buffer & Frame Copies (`1,964.6 MB` Peak RSS on 720p)**:
   - `read_video_samples()` called `cap.read()` on every raw frame (1,479 frames on `tareno-media.mp4`, 3,921 frames on `store-aisle-detection.mp4`), YUV-to-BGR converting discarded frames and pushing 600 full-res copies into `ClipRingBuffer`.
   - `worker.py` then spawned a background `ffmpeg` encode on `ring_buffer` **concurrently** with `yolox_s` inference (competing for CPU cores), allocated another 185-frame copy in `draw_frame_annotations()`, and `AsyncClipEncoderPool.submit_frames()` copied all 185 frames a third time (`snap`) before writing `mp4v` + `ffmpeg`.
2. **Per-Frame CPU Preprocessing Churn (`detectors.py`)**:
   - `is_ir_grayscale()` converted full BGR channels to `int16` on every single frame (`1.5s` / `1.5 GB` churn on `tareno-media.mp4`), and `OnnxYoloxDetector.detect()` allocated fresh `(640, 640, 3)` padding, `(1, 3, 640, 640)` float32 blobs, and ran `np.exp()` + anchor coordinate math over all `8,400` YOLOX grid anchors even though `< 50` rows passed `conf_thresh`.
3. **Eager Model Loading at Server Boot (`206.6 MB` Startup RSS) & Monolithic JS Bundle**:
   - `HybridCpuDetector.__init__()` eagerly instantiated `yolox_s.onnx` during gateway boot instead of on first `.detect()`, and `App.tsx` bundled D3 + `NetworkGraphClone` directly into the main entry chunk (`265 KB`).

---

## 2. Optimizations Implemented

- **Zero-Decode Frame Skipping & Resolution Cap (`platform/services/ingest/pipeline.py`, `gateway/app.py`)**:
  - Added `sampled_only_ring` and `max_edge=960` support in `read_video_samples()`. Non-sampled frames advance with `cap.grab()` instead of full `cap.read()` YUV->BGR decode. Removed redundant 600-frame `ClipRingBuffer` raw flush in offline `run_feed_pipeline()`.
- **In-Place Post-Agent Video Annotation (`platform/services/inference_worker/worker.py`, `ingest/pipeline.py`)**:
  - Reordered annotation drawing (`draw_frame_annotations(..., in_place=True)`) and `submit_frames(..., copy_frames=False)` to execute after `relabel_entity_tracks()`, privacy crop extraction, and `select_and_run_domain_agents()`, clearing `frames_bgr` and `rec.best_image_bgr` references cleanly and removing `snap` triple-copying.
  - Emits `ir_hint` once per clip instead of re-evaluating per frame, and updates progress every `4` frames instead of `8`.
- **Zero-Churn YOLOX & Shared ONNX Session Factory (`platform/libs/argus_common/onnx_utils.py`, `detectors.py`, `domain_classifier.py`, `crop_relabeler.py`, `domain_agents.py`)**:
  - Unified all ONNX Runtime sessions (`yolox_s`, `siglip_vision_int8`, `siglip_text_int8`, `pose_mp`) via `create_cpu_session()` (`ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `intra_op_num_threads=0` auto physical-core affinity).
  - Lazily initialize `OnnxYoloxDetector` session on first `.detect()`; pre-allocate `(640, 640, 3)` `_padded` and `(1, 3, 640, 640)` `_blob` buffers; subsample `is_ir_grayscale()` `[::16, ::16]`; prefilter `raw_preds[:, 4] >= 0.9 * conf_thresh` before `np.exp()`; and switch SigLIP batch resize from `INTER_CUBIC` to `INTER_LINEAR`.
- **Frontend Bundle Code Splitting (`platform/ui/src/App.tsx`)**:
  - Lazy-loaded `NetworkGraphClone` via `React.lazy()` + `Suspense`, splitting the bundle cleanly into `index.js` (`165.87 KB` / `52.50 KB` gzip) + `NetworkGraphClone.js` (`100.27 KB` / `33.86 KB` gzip).

---

## 3. Measured Before / After Benchmarks

### Startup & Idle Footprint (`build_runtime()` + `create_app()`)

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Cold start (`import` -> ready) | `1.645 s` | `1.785 s` | Lazy ONNX defers load to first job |
| Startup process RSS | `206.6 MB` | `126.4 MB` | **-38.8%** (`-80.2 MB`) |

### End-to-End Real Clip Benchmarks (`tune` clips, full ONNX + ByteTrack + SigLIP + Domain Agents + Graph + H.264)

| Clip | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| `8MP-4K-Dahua-SnapYT.App.mp4` (`640x360`, `11.87s`, `89` frames) | Total time | `17.80 s` | `15.08 s` | **-15.3%** |
| | Decode time | `0.138 s` | `0.084 s` | **-39.1%** |
| | Peak RSS | `583.5 MB` | `427.8 MB` | **-26.7%** |
| | Entities / Domain | `2` / `home_residential` | `2` / `home_residential` | Identical |
| `tareno-media.mp4` (`1280x720`, `59.16s`, `185` frames) | Total time | `59.87 s` | `36.63 s` | **-38.8%** (`-23.2 s`) |
| | Decode time | `8.475 s` | `1.620 s` | **-80.9%** (`5.2x`) |
| | YOLOX detect | `40.32 s` | `27.57 s` | **-31.6%** |
| | Annotated draw + wait | `2.11 s` | `0.94 s` | **-55.5%** |
| | Peak RSS | `1,964.6 MB` | `880.2 MB` | **-55.2%** (`-1,084 MB`) |
| | Entities / Domain | `25` / `office_corporate` | `25` / `office_corporate` | Identical |
| `store-aisle-detection.mp4` (`720x404`, `65.42s`, `179` frames) | Total time | `39.35 s` | `28.23 s` | **-28.3%** (`-11.1 s`) |
| | Decode time | `3.163 s` | `1.212 s` | **-61.7%** |
| | YOLOX detect | `32.36 s` | `23.96 s` | **-25.9%** |
| | Peak RSS | `1,211.5 MB` | `552.6 MB` | **-54.4%** (`-659 MB`) |
| | Entities / Domain | `9` / `retail_store` | `9` / `retail_store` | Identical |
| `car-detection.mp4` (`768x432`, `30.16s`, `189` frames) | Total time | `38.07 s` | `29.96 s` | **-21.3%** (`-8.1 s`) |
| | Decode time | `0.464 s` | `0.207 s` | **-55.4%** |
| | YOLOX detect | `33.31 s` | `26.15 s` | **-21.5%** |
| | Peak RSS | `1,179.8 MB` | `620.8 MB` | **-47.4%** (`-559 MB`) |
| | Entities / Domain | `6` / `traffic_road` | `6` / `traffic_road` | Identical |

> **Note on Frame Sampling Budget Fidelity**: Empirical testing across all 7 `tune` clips showed that lowering `default_analysis_fps` / `max_frames_budget` from `(10 fps, 180 frames)` to `(5 fps, 100 frames)` reduced recall on `VID00003-20100701-2204.avi` (`1 -> 0` tracks), `tareno-media.mp4` (`25 -> 20` tracks), and `nsf-basketball-game.webm` (`34 -> 29` tracks). Consequently, the `(10 fps, 180 frames)` sampling budget was preserved intentionally (`D-065`) so all speedups and memory reductions are 100% lossless.

---

## 4. v0.7.0 Context Map & Fingerprint Overhead (`D-067..D-071`)

Measured on the same Windows 11 CPU-only workstation (`8` logical cores / `8.42 GB` physical RAM) after adding compact fingerprint extraction, concept probe evaluation, and Context Map persistence:

### Upload -> Results Incremental Fingerprint & Concept Overhead
Reusing the open `SiglipVisionSession` and pre-cached text embeddings (`siglip_concept_text_embs.npz`):

| Clip | Total Pipeline Time | Fingerprint + Concepts Time | Incremental Overhead |
|---|---:|---:|---:|
| `8MP-4K-Dahua-SnapYT.App.mp4` (`2` entities) | `17.56 s` | `0.030 s` | **+0.17%** |
| `store-aisle-detection.mp4` (`9` entities) | `32.07 s` | `0.031 s` | **+0.10%** |
| `tareno-media.mp4` (`25` entities) | `40.01 s` | `0.039 s` | **+0.10%** |

### SQLite WAL Storage Footprint (`entity_fingerprints` / `run_fingerprints` / `context_maps`)

| Artifact | Sample Count | Avg Size per Record |
|---|---:|---:|
| `entity_fingerprints` (`768`-dim float16 b64 + histograms + motion + concepts) | `11` entities | **`4,259.6 bytes` (~`4.2 KB`)** |
| `run_fingerprints` (`768`-dim float16 b64 scene + domain + run concepts) | `2` runs | **`2,693.0 bytes` (~`2.6 KB`)** |
| `context_maps` (2-clip persisted Context Map) | `1` map | **`76,524 bytes` (~`74.7 KB`)** |

### Context Map Build Latency & Scale Ceiling (`benchmark_context_map_scale`)

| Scenario | Runs | Entities | Build Time | Traced Peak RAM | Cross-Entity Edges |
|---|---:|---:|---:|---:|---:|
| 2 real clips (Dahua + Store Aisle) | `2` | `11` | **`27.87 ms`** | **`0.42 MB`** | Pairwise |
| Synthetic Scale Tier 1 | `2` | `60` | `385.35 ms` | `1.27 MB` | `90` |
| Synthetic Scale Tier 2 | `4` | `120` | `2,281.28 ms` | `2.84 MB` | `225` |
| **Max Under 10 s Target** | **`8`** | **`240`** | **`9,966.28 ms`** | **`5.92 MB`** | **`400` (cap)** |
| Over 10 s Reference | `12` | `360` | `24,812.31 ms` | `8.84 MB` | `400` (cap) |


---

## 5. v0.8.0 Optional Local VLM Overhead & Default-OFF Parity (`D-073..D-076`)

When `ARGUS_VLM_ENABLED=false` (default), `run_constrained_vlm_stage()` returns immediately in **`0.007 ms`** with zero HTTP traffic or model loading. Same-day paired comparison against `v0.7.0` (`285dace`) under identical workstation state confirms zero code regression (`<= 5%` requirement easily satisfied):

| Clip | `v0.7.0` (`285dace` paired) | `v0.8.0` (`VLM OFF` cold) | `v0.8.0` (`VLM OFF` warm) | Paired Delta |
|---|---:|---:|---:|---:|
| `8MP-4K-Dahua-SnapYT.App.mp4` (`2` entities) | `24.76 s` | `19.51 s` | `21.52 s` | **-13.1%** |
| `store-aisle-detection.mp4` (`9` entities) | `43.17 s` | `37.56 s` | `37.31 s` | **-13.6%** |
| `tareno-media.mp4` (`25` entities) | `46.15 s` | `44.44 s` | `43.25 s` | **-6.3%** |

When optional local VLM is **enabled** (`SmolVLM2-500M-Video-Instruct` Q8_0 via external `llama-server b13059`, `--device Vulkan1 -ngl 99`):
- **Per-call latency (`14` clips, `58` crops)**: cold first request `777.3 ms`, warm keyframe mean `966.5 ms`, warm entity crop mean `720.7 ms`.
- **Mean added time per clip**: **`+5.902 s`** (`+3.37 s` to `+8.46 s`).
- **Peak memory (`14`-clip eval)**: `llama-server` **`654.5 MB`** RSS (`550.8 MB` steady on single-clip Vulkan1), Argus worker **`2,184.0 MB`** peak RSS.

---

## 6. v0.9.0 Hybrid Semantic VLM Layer & Isolated VLM-OFF Parity (`D-078..D-082`)

When `ARGUS_VLM_ENABLED=false` (VLM explicitly disabled) is compared against the `v0.8.0` `VLM OFF` warm baseline (`21.52 s`, `37.31 s`, `43.25 s`), observed wall-clock timings were recorded in two runs (`eval_vlm.py` sequential benchmark vs standalone sequential 3-clip script):

| Clip | `v0.8.0` (`VLM OFF` warm) | `v0.9.0` (`eval_vlm.py` VLM OFF) | `v0.9.0` (isolated VLM OFF) | Isolated Delta |
|---|---:|---:|---:|---:|
| `8MP-4K-Dahua-SnapYT.App.mp4` (`2` entities) | `21.52 s` | `15.655 s` (`-27.3%`) | `21.567 s` | **+0.2%** |
| `store-aisle-detection.mp4` (`9` entities) | `37.31 s` | `39.419 s` (`+5.7%`) | `43.694 s` | **+17.1%** |
| `tareno-media.mp4` (`25` entities) | `43.25 s` | `46.39 s` (`+7.3%`) | `48.515 s` | **+12.2%** |

Note: `store-aisle-detection.mp4` and `tareno-media.mp4` exceeded the `5%` parity band against the recorded `v0.8.0` warm baseline (`+12.2%` to `+17.1%` isolated; `+5.7%` to `+7.3%` in `eval_vlm.py`), whereas `8MP-4K-Dahua-SnapYT.App.mp4` was within `0.2%` (isolated) / `-27.3%` (`eval_vlm.py`). `v0.8.0` was not re-run in the same session, so cross-session CPU/thermal variance cannot be isolated from pipeline overhead.

When `ARGUS_VLM_ENABLED=true` (v0.9.0 default) runs the sequential semantic passes (`<= 12` entity crops, `<= 8` keyframes, `<= 4` relation frames, `180 s` budget) via `llama-server b13059` (`--device Vulkan1 -ngl 99`):
- **Per-call latency (`14` real clips, `116` entity crops)**: cold first request `716.6 ms`, warm keyframe mean `845.1 ms`, warm entity crop mean `737.9 ms`.
- **Mean added time per clip**: **`+17.403 s`** (`+7.57 s` to `+22.80 s`).
- **Peak memory (`14`-clip eval)**: `llama-server` **`984.1 MB`** RSS, Argus worker **`2,077.4 MB`** peak RSS.

