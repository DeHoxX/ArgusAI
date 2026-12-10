# Project Argus v0.9.0 — Hybrid Local VLM Spec (`SmolVLM2-500M` via `llama-server`)

> **Default State**: **ON when reachable** (`ARGUS_VLM_ENABLED=true`, `ARGUS_VLM_TIME_BUDGET_S=180.0`), with graceful fallback (`"VLM unreachable, semantic layer skipped"`) whenever no loopback `llama-server` is running. Zero cloud endpoints, zero API keys, zero `torch`/`transformers`, zero mock outputs.

---

## 1. Architecture & Guardrail Contract (`D-078..D-083`)

1. **Managed or External Loopback `llama-server` (`scripts/serve.py --with-vlm`, `scripts/start_vlm_server.py`)**:
   - Uses `ggml-org/SmolVLM2-500M-Video-Instruct-GGUF` (`Q8_0` `436.8 MB` + `mmproj` `108.8 MB`, `Apache-2.0`, unbundled) served by an externally user-installed `llama.cpp` `llama-server` (`MIT`).
   - `uv run python scripts/serve.py --with-vlm` starts `llama-server` on `127.0.0.1:8081` (auto-preferring discrete Vulkan GPU `Vulkan1`, falling back cleanly) and terminates it on exit / Ctrl+C / crash. Without `--with-vlm`, `serve.py` starts Gateway/UI alone and connects automatically if the user starts `llama-server` manually (`uv run python scripts/start_vlm_server.py --port 8081 --device Vulkan1`).
2. **Loopback-Only Enforcement (`ARGUS_VLM_URL`)**:
   - `validate_loopback_vlm_url()` permits only `http://127.0.0.1...`, `http://localhost...`, and `http://[::1]...`. Non-loopback hosts, non-HTTP schemes, and cloud URLs are rejected with HTTP `400` / `VlmInvalidUrlError`.
3. **Sequential Budgeted Semantic Passes (`platform/services/inference_worker/vlm_client.py`)**:
   - Prompts live declaratively in `platform/registry/vlm_prompts.yaml` (`schema_version: "2.0"`, validated against `catalog/schemas/vlm-prompts.schema.json` by `scripts/argus_cli.py validate-contribution`):
     - **Pass (a) Entity Crop Pass (`entity_crop_brief`)**: up to `ARGUS_VLM_ENTITY_CAP=12` tracks prioritized by `frame_count * bbox_area`, face-blurred crops (`_blur_faces_in_crop`), extracting `object`, closed `action` (`standing|walking|sitting|carrying|holding|pushing|driving|stationary|other`), `held_object` (`<=3` words), and observable `clothing_color`, plus `disagrees` flag against `detector_class`/`label`.
     - **Pass (b) Keyframe Narrative Pass (`keyframe_scene_caption`)**: up to `ARGUS_VLM_KEYFRAME_CAP=8` frames combining evenly spaced frames + L1 scene-change peaks, head-blurred (`blur_person_heads_in_frame`), `1–2` factual sentences rendered below `summary_text` in a separate **`"VLM Scene Narrative"`** block badged **`"model-written, may contain errors"`**.
     - **Pass (c) Closed-Vocabulary Relation Pass (`relation_frame_json`)**: up to `4` keyframes with `>=2` active tracked entities drawn with labeled boxes & allowed track IDs; closed vocabulary (`HOLDING`, `CARRYING`, `SITTING_ON`, `STANDING_NEAR`, `WALKING_WITH`, `FOLLOWING`, `LOADING`, `OPERATING`, `FACING`, `OTHER_NONE`); strict parser (`parse_relation_json_response`) rejects unparseable output, unknown track IDs, unknown relations, and self-edges.
   - Executed strictly sequentially (`max_concurrent == 1`, `temperature=0`) under `ARGUS_VLM_TIME_BUDGET_S=180.0` (stops cleanly when exhausted, marking unvisited items `"not_processed"` and emitting `VLM step: i of n` UI progress).
4. **Graph Integration, Provenance & Geometry Verification**:
   - Valid VLM proposals produce separate `edge_source="vlm_proposed"` edges rendered **dashed amber** in D3 without ever replacing or merging into deterministic geometry edges.
   - Edge **`basis`** is ALWAYS written by the system (`vlm:<model>:<prompt_id>:frame@<mm:ss>`); the VLM phrase is stored separately in `edge.claim` and shown in UI as **`Model claim`**.
   - Rule verification (`verify_vlm_edge_geometry`) marks each VLM edge `geometry-consistent` (`iou > 0` or `edge_gap <= 0.14` or `center_dist <= 0.28` in cited frame) or `geometry-inconsistent` (hidden by default behind `"Show VLM-inconsistent"` toggle).
   - Edge **`confidence`** is strictly rule-computed (`0.48` consistent / `0.18` inconsistent `+ 0.16` per additional supporting frame, max `0.85`), **NOT** a model probability or accuracy metric.
5. **Context Map Signal (`vlm_activity`)**:
   - Action & held-object tags (never biometric re-ID) contribute optional weight `0.08` in `platform/registry/context_map_weights.yaml` (`weights_version: "1.1"`), toggleable dynamically in UI via `"Include VLM-derived signal"` and badged `"includes VLM-derived signal"`. When VLM is absent or toggled off, remaining active weights renormalize cleanly (`0` penalty).
6. **Privacy & Sanitizer Guardrails**:
   - Person upper-head regions and crop face regions are Gaussian-blurred before encoding JPEG bytes for loopback HTTP. Protected traits (race, ethnicity, nationality, religion, health, age, gender) and emotion terms are scrubbed/rejected (`_SENSITIVE_TERM_RE`) while preserving object/clothing colors (`D-076` scoped regex).

---

## 2. Empirical Hardware & Vulkan GPU Verification (`llama-server b13059`)

Measured on Windows 11 (`7.84 GB` RAM, `Vulkan0: Intel(R) UHD Graphics` + `Vulkan1: NVIDIA GeForce GTX 1650 (4149 MiB, 3558 MiB free)`):

| Configuration | Startup Device Logs | Prompt Eval | Generation | Warm Latency | Notes |
|---|---|---:|---:|---:|---|
| Explicit `--device Vulkan1 -ngl 99` (GTX 1650) | `using device Vulkan1 (NVIDIA GeForce GTX 1650)`, `offloaded 33/33 layers to GPU (366.93 MiB)`, `Vulkan1 KV buffer 320.00 MiB`, `mtmd_backends: using Vulkan1 backend` | `424.90 tok/s` | `137.44 tok/s` | **`564.6 ms`** (`614.5 ms` cold) | **Recommended** (`8.0x` faster wall-clock, `12.0x` faster prompt eval vs CPU) |
| Forced CPU (`--device none -ngl 0 --no-mmproj-offload`) | CPU tensors + projector only | `35.32 tok/s` | — | `4,524.7 ms` (`4,509.8 ms` cold) | Slow CPU fallback |
| Default auto (`-ngl 99`, no `--device`) | `DEFAULT_AUTO` probe overhead | `32.19 tok/s` cold | — | `4,875.1 ms` cold | Auto-selecting explicit discrete GPU is faster |

---

## 3. Honest Evaluation & Hallucination Findings (`scripts/eval_vlm.py`)

Measured end-to-end against live `llama-server` (`--device Vulkan1 -ngl 99`) on `evals/real_clips_split.yaml` (zero tuning on `held_out`). **All agreement numbers are indicative lexical match observations only (no ground-truth VLM captions), and zero precision claim is made for relation proposals.**

### Control Tests (Blank / Heavily Blurred / No-Objects)
1. **Control (a) — Uniform Gray `320x240` (`keyframe_scene_caption`, `716.6 ms` cold)**:
   - Output: `"The scene is a gray background with no visible objects, people, or text."` (Honest refusal.)
2. **Control (a2) — Uniform Gray `320x240` (`entity_crop_brief`, `689.8 ms`)**:
   - Raw output: `'The object is a gray, standing, holding a black, black, black, black, black, black,'` -> **Rejected by `repeated_token_loop` guard (`sanitized_text=""`)**.
3. **Control (b) — Heavily Blurred Real Crop (`sigma=25`, `entity_crop_brief`, `673.5 ms`)**:
   - Output: **`"The object is a book, the action is reading, the item is a book"`** (**Hallucination**: object/action prompt induces concrete object guessing on unreadable blur).
4. **Control (c1) — Empty Solid Light Wall (`keyframe_scene_caption`, `658.7 ms`)**:
   - Output: `"The scene is a light blue background with no objects, people, or text."` (Honest refusal.)
5. **Control (c2) — Natural No-Objects Foliage (`tree.avi`, `entity_crop_brief`, `682.8 ms`)**:
   - Output: `"The object is a tree, the action is standing, the held item is a"` (**Hallucinated held object** on natural foliage when prompt mentions held items).

### Entity Crop Agreement (`tune` 7 vs `held_out` 7, `116` total crops)
- **Latency & Peak Memory**:
  - Cold first request: `716.6 ms` | Warm keyframe mean: `845.1 ms` | Warm crop mean: `737.9 ms`
  - Mean added VLM runtime across `14` clips: **`+17.403 s/clip`** (up to `12` crops + `8` keyframes + `4` relation frames)
  - Peak RSS (`14`-clip eval): `llama-server` **`984.1 MB`**, Argus worker **`2,077.4 MB`**
- **`tune` split (`7` clips, `54` crops)**: **`27/54` (`50.0%` indicative)** — `car: 5/5 (100%)`, `chair: 4/5 (80%)`, `person: 15/33 (45.5%)`, `truck: 3/7 (42.9%)`, `cell phone: 0/3`, `umbrella: 0/1`.
- **Frozen `held_out` split (`7` clips, `62` crops)**: **`44/62` (`71.0%` indicative)** — `car: 13/14 (92.9%)`, `bottle: 6/7 (85.7%)`, `chair: 5/6 (83.3%)`, `person: 14/27 (51.9%)`, `truck: 2/2`, `bicycle: 2/2`, `dining table: 2/2`, `bird: 0/2`.

### Relationship Proposal Pass (`48` Multi-Entity Frames Across `12` Clips)
- **Counts**: `proposed = 0`, `geometry_consistent = 0`, `geometry_inconsistent = 0`, **`rejected = 48` (`48/48` `unparseable_json`)**.
- **Root Cause & Finding**: On `SmolVLM2-500M-Video-Instruct`, `relation_frame_json` received `48/48` plain-English narrative descriptions (`"The image shows..."`) instead of JSON arrays; when JSON Schema GBNF grammar was tested in `tune` ablation (`response_format`), the `500M` model filled schemas with arbitrary web URLs / metadata or self-edges unless biased example IDs were supplied. Rather than biasing prompts or parsing ungrounded prose, `parse_relation_json_response()` strictly rejects non-JSON outputs, leaving deterministic geometric edges (`relationships.py`) untouched and writing full review tables into gitignored `evals/vlm_relation_review.html`.

### Concrete Examples & Disagreements (`CCTVDOC Factory` & `tareno-media`)
- **`vidssave.com ... CCTVDOC.COM 1080P.mp4` (`4/12` lexical matches)**:
  - `Box-1` (`stack of boxes`): `"The object is a stack of boxes, the action is standing..."` (match)
  - `Pallet-1` (`pallet`): `"The object is a box..."` (`disagrees=True` — VLM focused on cartons stacked onto the pallet)
  - `Pallet-2` (`pallet`): `"The object is a stack of cardboard boxes. The held item is a blue shirt."` (`disagrees=True`, hallucinated held shirt)
  - `Person-4` (`person`): Raw `"A man in an orange safety vest..."` -> scrubbed cleanly by sanitizer to `"subject in an orange safety vest"` (gender word removed, safety vest color preserved).
- **`tareno-media.mp4` (`8/12` lexical matches)**:
  - `Person-5` (`person`): `"The person is standing in a room, holding a black object."` (accurate observable action + held item)
  - `Person-1` (`person`): `"The object is a white car, standing in the middle of the frame."` (`disagrees=True` — false vehicle hallucination on tight torso crop)
  - `Object-1` (`unidentified object`): `"chair #Chui"` (`disagrees=True` — VLM echoed overlaid box label text).
