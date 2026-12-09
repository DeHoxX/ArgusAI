# Project Argus v0.8.0 — Optional Local VLM Spec (`SmolVLM2-500M` via `llama-server`)

> **Default State**: **OFF** (`ARGUS_VLM_ENABLED=false`). Argus requires zero VLM to run its core video detection, tracking, domain classification, domain agents, timeline summary, entity graph, or Cross-Video Context Maps.

---

## 1. Architecture & Isolation Invariants

1. **Out-of-Process User-Started Server (`scripts/start_vlm_server.py`)**:
   - Uses `ggml-org/SmolVLM2-500M-Video-Instruct-GGUF` (`Q8_0` `436.8 MB` + `mmproj` `108.8 MB`, `Apache-2.0`, unbundled) served by an externally user-installed `llama.cpp` `llama-server` (`MIT`).
   - Argus **never** auto-starts `llama-server` and bundles zero heavy Python inference frameworks (`torch`, `transformers`, `flash-attn`).
   - Helper locates `llama-server.exe` via `ARGUS_LLAMA_SERVER_EXE` -> `PATH` -> Windows WinGet `Packages` (`ggml.llamacpp*`) and prints the exact CLI command.
2. **Loopback-Only Enforcement (`ARGUS_VLM_URL`)**:
   - `validate_loopback_vlm_url()` permits only `http://127.0.0.1...`, `http://localhost...`, and `http://[::1]...`. Non-loopback hosts, non-HTTP schemes, and cloud endpoints are rejected with HTTP `400` / `VlmInvalidUrlError`.
3. **Constrained Sequential Execution (`platform/services/inference_worker/vlm_client.py`)**:
   - Stage executes after core pipeline & fingerprints (`90–91%` progress) ONLY when enabled AND `GET /health` succeeds (`2.0 s` check timeout).
   - Declarative prompt definitions live strictly in `platform/registry/vlm_prompts.yaml` (validated against `catalog/schemas/vlm-prompts.schema.json` by `scripts/argus_cli.py validate-contribution`):
     - `keyframe_scene_caption`: at most `3` evenly spaced frames, `max_tokens=60`, `<= 2` sentences, `<= 45` words, `<= 240` chars.
     - `entity_crop_brief`: at most `5` ranked entity crops, `max_tokens=16`, `<= 8` words, `<= 80` chars.
   - `temperature=0`, sequential lock (`max_concurrent == 1`), `20.0 s` request timeout, zero retry storms. Any HTTP error/timeout isolates cleanly (`"VLM failed for this item"` / `"VLM: server unreachable"`) and **never** fails the analysis run.
4. **Non-Overwrite & Non-Contamination Rule**:
   - VLM outputs are stored solely in `AnalysisRunRecord.vlm_report` and displayed in separate `"VLM-described (SmolVLM2-500M)"` UI cards (`results-vlm-panel`, `flashcard-vlm-box`) with latency tooltips.
   - VLM text **never** modifies `detector_class`, `label`, `label_provenance`, `summary_text` facts, geometric/domain `edge.basis`, `EntityFingerprint`, `Concept`, or Context Map similarity scores.
5. **Privacy & Guardrails**:
   - Person upper-head regions (`blur_person_heads_in_frame`) and crop face zones (`_blur_faces_in_crop`) are always Gaussian-blurred before encoding JPEG bytes for loopback transfer.
   - `sanitize_and_guard_vlm_output()` rejects empty responses, word/bigram repetition loops (`>=3` consecutive identical words or `>=45%` bigram repetition), non-ASCII gibberish (`<80%` ASCII), over-length output, and strips/rejects protected-trait & emotion vocabulary (gender, age-group descriptors, ethnicity, religion, health/emotion states) while keeping non-racial object colors (`"white sedan"`, `"black tires"`).

---

## 2. Empirical Hardware & Vulkan GPU Investigation (Local Host)

Measured on Windows 11 (`7.84 GB` RAM, `Intel UHD Graphics` `Vulkan0` + `NVIDIA GeForce GTX 1650` 4 GB `Vulkan1`, `llama-server b13059`):

| Configuration | Prompt Eval | Generation | Warm Request Time | Process RSS | Notes |
|---|---:|---:|---:|---:|---|
| Default (`-ngl 99`, auto) | `560.69 ms / 218 tok` (`388.8 tok/s`) | `219.60 ms / 32 tok` (`141.2 tok/s`) | `0.444–0.458 s` | `550.8 MB` | Offloads to GPU automatically |
| Explicit `--device Vulkan1 -ngl 99` (GTX 1650) | `550.06 ms` (`396.3 tok/s`) | `217.19 ms` (`142.7 tok/s`) | `0.459–0.466 s` | `550.8 MB` | **Recommended** for dual-GPU laptops |
| Forced CPU (`--device none -ngl 0 --no-mmproj-offload`) | `6,493.30 ms` (`33.6 tok/s`) | `493.69 ms` (`36.5 tok/s`) | `~7.0 s` | `634.7 MB` | **11.8x slower** prompt eval vs Vulkan1 |
| Integrated iGPU (`--device Vulkan0 -ngl 99`) | Staging fallback logged | — | — | — | Logs `W ggml_vulkan: Vulkan0: host memory import failed, using staging` |

**Recommended Manual Launch Command**:
```powershell
uv run python scripts/start_vlm_server.py --port 8081 --device Vulkan1
```

---

## 3. Honest Evaluation & Hallucination Findings (`scripts/eval_vlm.py`)

Measured end-to-end against live `llama-server` (`--device Vulkan1 -ngl 99`) using `evals/real_clips_split.yaml` (zero tuning on `held_out` clips). **All metrics below are indicative lexical match observations only (no ground-truth VLM captions or boxes).**

### Control Tests (Ambiguous / Blank Inputs)
1. **Control (a) — Uniform Gray `320x240` (`keyframe_scene_caption`)**:
   - Raw output (`777.3 ms`): `"The scene is devoid of any discernible objects, vehicles, people, or surroundings."` (Honest refusal.)
2. **Control (a) — Uniform Gray `320x240` (`entity_crop_brief`)**:
   - Raw output (`654.3 ms`): **`"The object is a black and white cat."`** (**Hallucination**: short object prompt guesses an invented animal on uniform flat gray!)
3. **Control (b) — Heavily Blurred Real Crop (`sigma=25`, `entity_crop_brief`)**:
   - Raw output (`682.6 ms`): **`"The object is a black and white dog."`** (**Hallucination**: guesses an animal when silhouette is unreadable!)

> Note: During this eval run, `_SENSITIVE_TERM_RE` had bare `black|white` and converted those color words into `"subject"` (`"The object is a subject and subject cat."`); after `D-076` that pattern was scoped strictly to contextual person phrases so object colors stay intact.

### 14-Clip Indicative Crop Agreement (`tune` 7 vs `held_out` 7, `58` total crops)
- **Latency & Peak Memory**:
  - Cold first request: `777.3 ms`
  - Warm keyframe mean: `966.5 ms` | Warm entity crop mean: `720.7 ms`
  - Mean added runtime per clip (VLM stage wall time): **`+5.902 s/clip`** (`+3.37 s` to `+8.46 s`)
  - Peak RSS across eval: `llama-server` **`654.5 MB`**, Argus worker **`2,184.0 MB`**
- **`tune` split (`7` clips, `28` crops)**: **`17/28` (`60.7%` indicative)** — `car` `4/4`, `person` `13/17`, `chair` `0/2`, `cell phone` `0/2`, `pallet` `0/1`, `stack of boxes` `0/1`, `umbrella` `0/1`.
- **Frozen `held_out` split (`7` clips, `30` crops)**: **`27/30` (`90.0%` indicative)** — `person` `13/16`, `car` `6/6`, `bottle` `5/5`, `chair` `1/1`, `bicycle` `1/1`, `truck` `1/1`.

### Concrete Disagreement Examples & Known Failure Modes
- **Misread context on background/tight crops**:
  - `tareno-media.mp4` (`Chair-3`): expected `chair`, VLM answered `"A subject in a blue jacket is sitting"` (described seated person near chair).
  - `vidssave.com ... CCTVDOC 1080P.mp4` (`Pallet-1` & `Box-2`): expected `pallet` / `stack of boxes`, VLM answered `"The visible object type is a cardboard box"` (helpful physical description, missed exact plural/pallet keyword).
  - `classroom.mp4` (`Person-4`): VLM described the foreground blue `"chair"` instead of the partially occluded person.
- **Helpful disagreement revealing COCO false detections**:
  - `car-detection.mp4` (`Cell_phone-1`): YOLOX misclassified a distant white car patch as `cell phone`; VLM answered `"The car is a white sedan."` (raw prior to `D-076` fix).
  - `VID00003-20100701-2204.avi` (`Umbrella-1`): YOLOX flagged fireworks against night sky as `umbrella`; VLM answered `"fireworks"`.
- **Unseen-view hallucination**:
  - `tree.avi` keyframe 2: VLM guessed `"view from inside a vehicle, likely a car"` on window foliage motion (`0` COCO objects detected).
