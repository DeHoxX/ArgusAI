# Project Argus v0.9.2 — Cross-Video Context Map Specification

**Release**: `0.9.2`  
**Status**: Implemented & Verified Locally (CPU ONNX + Optional/Default Hybrid `SmolVLM2-500M` via Loopback `llama-server`, Zero Docker, Zero Cloud)

---

## 1. Purpose & Guardrails

The Cross-Video Context Map connects multiple completed single-video analysis runs (`run_id`) in a unified graph around **shared visual/behavioral concepts**, **observable attribute & motion similarity**, and **scene similarity** — without ever asserting cross-camera entity identity.

### Non-Negotiable Constraints
1. **Anti-Identity Rule**: Context Map edges NEVER assert `"same person"`, `"same individual"`, `"same vehicle"`, or biometric re-identification across videos. Allowed cross-run entity edge types are strictly `SAME_CLASS`, `SIMILAR_MOTION`, `SIMILAR_APPEARANCE_ATTRIBUTES`, and `SHARES_CONCEPT`, plus `SIMILAR_SCENE` between `Video` nodes and `APPEARED_IN` within a run (`_assert_safe_relation()`).
2. **Confidence Means Similarity, Not Accuracy**: Every numeric score on a Context Map node or edge is a calibrated probe similarity or weighted multi-modal affinity score `[0.0..1.0]`, never a ground-truth accuracy percentage or probability estimate.
3. **No Protected-Trait / Emotion Inference**: Contributor validation (`argus_common.contrib_cli`) rejects protected traits (race, ethnicity, nationality, religion, health condition, age, gender), emotion inference, disallowed copyleft licenses (`GPL`/`AGPL`), and YAML anchors/tags across both `concepts.yaml` and `context_map_weights.yaml`.
4. **No Trained Weapon Detector**: `person_holding_weapon_like_object` (`sensitivity: sensitive`) is a conservative **zero-shot SigLIP + spatial geometry probe** only. It requires BOTH SigLIP margin agreement (`>= 0.03`, floor `>= 0.55`) AND person track partner/overlap geometry, is **hidden by default** in the UI (`Show possible/unverified concepts = false`), and is always badged **`possible, unverified`** (never `"confirmed"`, `"alert"`, or `"threat"`).

---

## 2. Compact Fingerprints (`D-067`)

Extracted once at the end of `InferencePipelineWorker.run_video_analysis()` reusing the already-open `SiglipVisionSession`, crop embeddings (`crop_relabeler.py`), and keyframe mean scene embedding (`domain_classifier.py`) — zero duplicate video decoding:

- **`EntityFingerprint` (`schema_version: "1.0"`, SQLite `entity_fingerprints`)**:
  - Track identifiers (`run_id`, `track_id`, `node_id`, `entity_class`, `refined_label`, `label_provenance`, `best_frame_index`, face-blurred `thumbnail_uri`).
  - `motion`: `mean_speed`, `max_speed`, `dir_hist_8bin`, `stationary_ratio`, `straightness`, `enter_side`, `leave_side`, `dwell_sec`, `size_change_ratio`, `dominant_dir`.
  - `relations`: per-`rel_type` counts, cumulative durations, `partner_classes`.
  - `posture`: `posture_geometry` (`upright` / `horizontal` / `unknown`), `pose_confidence`, `upright_ratio`, `horizontal_ratio`, `bbox_aspect_ratio`.
  - `appearance`: 12-bin upper & lower torso HSV color histograms computed below upper head region (excludes blurred head/face), `dominant_hue_deg`.
  - `embedding_f16_b64`: Normalized 768-dim SigLIP vision vector encoded as float16 base64 (~2.0 KB/entity).
  - `concept_scores`: Matched declarative concepts with rule/SigLIP basis and sensitivity flags.
- **`RunFingerprint` (`schema_version: "1.0"`, SQLite `run_fingerprints`)**:
  - Domain & sub-type classification (`domain_id`, `sub_type`), `camera_motion`, `environment`, `lighting`, `is_grayscale_ir`, `duration_sec`, `entity_count`, `class_counts`, float16 `scene_embedding_f16_b64`, and run-level `scene` concepts.
- **Lazy Migration**: Older pre-v0.7.0 runs lacking fingerprint rows are lazily backfilled on first Context Map request via `ensure_run_fingerprints()`.

---

## 3. Declarative Concept Registry (`platform/registry/concepts.yaml`, `D-068`)

Validated against `catalog/schemas/concepts.schema.json`:
- **23 Concepts** across `object`, `held_or_carried_object`, `activity`, `relation_pattern`, and `scene`.
- Deterministic rules (`class_match`, `motion_threshold`, `stationary_threshold`, `dwell_threshold`, `person_with_partner_class`, `person_near_small_handheld_or_upper_crop`, `relation_match`, `relation_partner`, `domain_match`, `domain_sub_match`) execute cleanly without requiring ONNX vision weights.
- Text prompts for `SigLIP Base INT8` are encoded lazily once per registry hash and cached in `models_cache/siglip_concept_text_embs.npz`.

---

## 4. Cross-Run Similarity Engine & REST API (`D-069`)

Fusion weights & thresholds live declaratively in `platform/registry/context_map_weights.yaml` (validated against `catalog/schemas/context-map-weights.schema.json`):

| Component | Default Weight (`v1.1`) | Description |
|---|---:|---|
| `class_match` | `0.14` | Exact/coarse COCO/relabeled class match |
| `visual_cosine` | `0.32` | Vectorized float16->float32 SigLIP cosine `[0..1]` |
| `motion_sim` | `0.18` | 8-bin direction cosine, speed similarity, stationary ratio, entry/exit side |
| `relation_sim` | `0.10` | In-run relationship type + partner class overlap |
| `attribute_sim` | `0.09` | Face-excluded torso/lower HSV cosine + posture geometry |
| `shared_concept` | `0.09` | Min-weighted overlap of matched concept confidences |
| `vlm_activity` | `0.08` | Observable VLM action + held-object tag similarity (active only when VLM enabled + tags present; cleanly renormalized out when OFF or unavailable; never uses clothing/identity re-ID; edges badged `includes VLM-derived signal`) |

- **Thresholds & Scaling**: `default_min_confidence = 0.58` (UI slider default), `build_min_confidence = 0.42` (retained floor in DB), `top_k_per_entity = 3`, `max_cross_edges = 400`, `max_runs_full_pair = 8` (capped above 8 runs).
- **REST Endpoints**:
  - `GET /api/v1/concepts`
  - `POST /api/v1/context-maps` (requires `>= 2` runs; returns HTTP `400` otherwise)
  - `GET /api/v1/context-maps`
  - `GET /api/v1/context-maps/{context_map_id}/graph?min_confidence=...&include_sensitive=...&include_vlm_signal=...&concept_types=...&run_ids=...`
  - `GET /api/v1/context-maps/{context_map_id}/edges/{edge_id}/evidence` (dual H.264 clip URIs + offsets + component breakdown)
  - `DELETE /api/v1/context-maps/{context_map_id}` (deletes map only; underlying runs untouched)
- **Deletion Invalidation**: `DELETE /api/v1/runs/{run_id}` removes that run's fingerprints and transitions any referencing Context Map to `status = "outdated"` with an explanatory `invalidated_reason`.

---

## 5. Indicative Evaluation & Scaling Summary (`evals/context_map_eval_report.json`, `D-071`)

Evaluated strictly on `evals/context_map_pairs.yaml` honoring `evals/real_clips_split.yaml`:

- **`tune` Split (`4` pairs, `0.58` threshold)**: Precision `1.00`, Recall `1.00` (`2 TP, 0 FP, 2 TN, 0 FN`); invariant across `±20%` perturbations of threshold (`0.464 / 0.58 / 0.696`), `visual_cosine` weight (`0.28 / 0.35 / 0.42`), and concept confidence floors (`11` rule matches across `-20% / baseline / +20%`).
- **Frozen `held_out` Split (`6` pairs, untouched by threshold choices)**: Indicative Precision `0.667` (`2/3`), Recall `0.667` (`2/3`) (`2 TP, 1 FP, 2 TN, 1 FN`).
- **Sensitive Probe Audit (`person_holding_weapon_like_object`)**: `0 / 98` entities flagged across all `14` public clips (`0` false positives; *no real weapon footage is available to measure recall*).
- **10-Second Build Scale Benchmark (`benchmark_context_map_scale`)**: Up to **`240` entities** (`8` runs × `30` entities) built in **`9.97 s`** (`5.92 MB` traced Python allocation).

---

## 6. Structured UI Layout & Before/After Readability Metrics (`v0.9.1`, `D-084`)

Starting in `v0.9.1`, `mode="context_map"` in [`NetworkGraphClone.tsx`](../platform/ui/src/components/NetworkGraphClone.tsx) uses a dedicated structured layout pipeline ([`contextMapLayout.ts`](../platform/ui/src/components/contextMapLayout.ts)) without altering backend similarity scores, weights, or the single-run epsteinexposed.com graph clone (`mode="run"`):

- **Fixed Video Anchors & Bridge Concepts**: Video nodes (`■`) are pinned deterministically (`Clustered`: left/right for 2 runs, ellipse for `3+`; `Side by side`: alternating outer video columns flanking central concepts). `2+`-run shared concepts (`◆`) sit in the central bridge zone sized by member count; single-run concepts sit near their owning video dimmed (`0.5`).
- **Collapsible Class-Groups**: Entities default collapsed per `(run_id, class)` into `Group` circles (`●` with centered class glyphs `P`, `C`, `T`, etc., e.g. `"Car x16"`, `"Person x7"`). Clicking or double-clicking a group expands/collapses its entity ring; `"Expand all entities"` expands/collapses all groups.
- **Aggregated Edges & `<= 40` Budget**: `APPEARED_IN` edges are omitted from permanent links (membership shown via soft dashed hulls per run and dynamic hover/selected tethers `cm-appeared-in-tether`). Collapsed entity `SHARES_CONCEPT` edges aggregate into `Video <-> Concept` edges weighted by entity count; collapsed cross-run entity similarities aggregate onto clickable `Group <-> Group` links preserving dual H.264 clip evidence & component tables. Default `minStrength` auto-calibrates (`>= 58%`) to keep drawn edges `<= 40`.
- **Short Labels, Collision Avoidance & WCAG Run Palettes**: Entity labels strip clip filename suffixes (`"Car-3"`), appear by default only on Videos, Concepts, Class-Groups, hovered, or selected nodes (entity labels appear on hover/selection or zoom `>= 1.65`), scale font sizes cleanly with zoom, and run rectangle occlusion avoidance (`resolveVisibleLabels`). Each run receives one WCAG-AA-verified color-blind-safe accent (`RUN_PALETTE_DARK` / `RUN_PALETTE_LIGHT`) across Video square, hull, Group circle, and Entities, paired with neutral Concept diamonds (`#cbd5e1` dark / `#475569` light) and a collapsible Legend card (`cm-legend-panel`).

Measured via Playwright DOM bounding-box probe ([`scripts/measure_context_map_layout.py`](../scripts/measure_context_map_layout.py)) on the exact same SQLite dataset (`evals/real_clips/`, `1440×900` viewport, `0` console errors):

| Scenario | Layout / Theme | Node Overlaps (`before -> after`) | Visible Label Overlaps (`before -> after`) | Edges Drawn (`before -> after`) | Nodes Outside Viewport (`before -> after`) |
|---|---|---:|---:|---:|---:|
| **2 runs** (`highway-traffic.webm` + `tareno-media.mp4`, `167` raw edges) | Clustered Dark | `4 -> 0` | `34 -> 0` | `138 -> 14` | `0 -> 0` |
| | Clustered Light | `— -> 0` | `— -> 0` | `— -> 14` | `— -> 0` |
| | Side by side Dark | `— -> 0` | `— -> 0` | `— -> 14` | `— -> 0` |
| | Side by side Light | `— -> 0` | `— -> 0` | `— -> 14` | `— -> 0` |
| **3 runs** (`+ car-detection.mp4`, `200` raw edges) | Clustered Dark | `4 -> 0` | `35 -> 0` | `177 -> 18` | `0 -> 0` |
| | Clustered Light | `— -> 0` | `— -> 0` | `— -> 18` | `— -> 0` |
| | Side by side Dark | `— -> 0` | `— -> 0` | `— -> 18` | `— -> 0` |
| | Side by side Light | `— -> 0` | `— -> 0` | `— -> 18` | `— -> 0` |
| **4 runs** (`car-detection`, `highway-traffic`, `8MP-4K-Dahua`, `store-aisle`, `166` raw edges) | Clustered Dark | `4 -> 0` | `24 -> 0` | `127 -> 19` | `0 -> 0` |
| | Side by side Dark | `— -> 0` | `— -> 0` | `— -> 19` | `— -> 0` |

---

## 7. Deterministic Context Map Summary (`v0.9.2`, `D-086..D-089`)

Starting in `v0.9.2`, the Context Map view includes a pure template summary generated without any VLM or LLM:

- **Endpoint & Builder**: `GET /api/v1/context-maps/{id}/summary` validates against `ContextMapSummaryResponse` ([`schemas.py`](../platform/libs/argus_common/schemas.py)) and delegates to `build_context_map_summary(map_record, edges, nodes, filters)` ([`context_map_summary.py`](../platform/services/inference_worker/context_map_summary.py)). Single-run maps return HTTP `400`.
- **Filter Parity & Based-On Audit**: Evaluates the active `min_strength`, `include_possible`, `include_vlm` (mirroring `vlm_activity` weight renormalization), `concept_filter`, and `run_filter` state over non-structural similarity/concept edges (`APPEARED_IN` excluded), reporting `"Based on: <N> edges at min strength X%, possible/unverified: ON|OFF, VLM signal: ON|OFF"`.
- **Sections & Provenance**: Produces deterministic sorted sections (`Overview`, `Shared concepts`, top-3 `Strongest cross-video links` with verbatim `basis`, `Only in one video`, `Notes`), omits empty sections (except reporting `"No shared concepts above the current threshold."` when 0 shared concepts pass), strips upload hex suffixes, preserves `(relabelled)` / `Object (unidentified)` provenance badges, caps `5+`-run lists with `"+N more"`, enforces anti-identity wording (`_assert_no_banned_phrases()`), and renders inside the collapsible [`ContextMapSummaryCard.tsx`](../platform/ui/src/components/ContextMapSummaryCard.tsx) with clickable Concept/Group focus chips and clipboard copy.

