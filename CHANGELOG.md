# Changelog

All notable changes to Project Argus are documented in this file (SemVer `MAJOR.MINOR.PATCH`).

## [0.7.0] - 2026-12-08 (Cross-Video Context Map & Concept Probes)

### Added & Changed
- **Compact Entity & Run Fingerprints (`D-067`)**: Added `EntityFingerprint` & `RunFingerprint` (`schema_version="1.0"`, motion trajectories, face-excluded torso/lower HSV appearance histograms, posture geometry, float16 base64 SigLIP embeddings ~`4.2 KB`/entity) persisted in SQLite WAL with lazy backfill (`ensure_run_fingerprints`) and automatic `outdated` Context Map invalidation when source runs are deleted.
- **Declarative Concept Registry & Sensitive Probe Guardrails (`D-068`)**: Added [`platform/registry/concepts.yaml`](platform/registry/concepts.yaml) (`23` concepts across objects, handheld items, activities, relation patterns, and scenes) validated by [`catalog/schemas/concepts.schema.json`](catalog/schemas/concepts.schema.json) and `argus_common.contrib_cli`; gated `sensitivity: sensitive` probes (`person_holding_weapon_like_object`) on BOTH SigLIP margin and geometric partner agreement, badged `"possible, unverified"` cleanly without false weapon-detector claims.
- **Cross-Run Similarity Engine, YAML Weights & Context Map API (`D-069`)**: Added [`platform/registry/context_map_weights.yaml`](platform/registry/context_map_weights.yaml) + `platform/services/inference_worker/context_map.py` (vectorized float16 cosine + 6-component fusion strictly across `run_i != run_j`, anti-identity enforcement banning `SAME_PERSON`/`SAME_VEHICLE`, top-k pruning, `SIMILAR_SCENE`, and `240` entities built in `9.97 s`) plus Gateway `/api/v1/concepts` and `/api/v1/context-maps*` endpoints.
- **Context Map UI Tab & Side-by-Side Evidence Player (`D-070`)**: Reused [`NetworkGraphClone.tsx`](platform/ui/src/components/NetworkGraphClone.tsx) in the new top-bar `Context Map` tab with `Video` (square), `Concept` (diamond), and `Entity` (circle) nodes, run multi-select & build, confidence slider, concept/run filters, `"Show possible/unverified concepts"` toggle (off by default), and dual H.264 `<video>` comparison + component breakdown popover across Dark and Light WCAG AA themes.
- **Pair-Set Evaluation & ±20% Sensitivity Sweep (`D-071`)**: Added [`evals/context_map_pairs.yaml`](evals/context_map_pairs.yaml) and [`scripts/eval_context_map.py`](scripts/eval_context_map.py) (`tune` `1.00/1.00`, frozen `held_out` indicative `0.667/0.667`, `0/98` sensitive probe FPs on `14` benign clips) plus [`docs/context-map-spec.md`](docs/context-map-spec.md) and [`docs/performance.md`](docs/performance.md) updates (`+0.10%–0.17%` fingerprint+concept step overhead).

## [0.6.0] - 2026-12-08 (Hardening, Cleanup, Optimization, VLM Removal & WCAG Themes)

### Added, Removed & Changed
- **Overfitting Audit & Held-Out Split Baseline (`D-059`)**:
  - Audited `detectors.py`, `tracker.py`, `relationships.py`, `domain_classifier.py`, `domain_agents.py`, and tests into [`docs/overfitting-audit.md`](docs/overfitting-audit.md); split real clips into `tune` (`7`) and frozen `held_out` (`7`) via [`evals/real_clips_split.yaml`](evals/real_clips_split.yaml); removed clip-literal OOD prompts; replaced single-clip exact E2E locks with property/range checks; added [`scripts/eval_pipeline_sanity.py`](scripts/eval_pipeline_sanity.py).
- **VLM-Free SigLIP Crop Relabeling & Tracklet Merge (`D-060`)**:
  - Added same-class non-overlapping static/re-detected tracklet merge (`max_gap <= 10.0s`, `iou >= 0.55`) in `tracker.py` and conservative CPU `SigLIP Base INT8` crop relabeler (`platform/services/inference_worker/crop_relabeler.py`, `platform/registry/relabel_groups.yaml`, face-blurred crops, `unidentified object` fallback, explicit `detector_class` provenance badges in flash cards & hover tooltips).
- **Loopback No-Login Default & Non-Loopback Auth Guard (`D-061`)**:
  - Set `ARGUS_AUTH_ENABLED=false` default on loopback (`127.0.0.1` opens straight to Upload without login) and enforced `validate_bind_host_and_auth()` refusing non-loopback binds without explicit auth.
- **Legacy, VLM, Alert & Dead-Code Removal (`D-062`)**:
  - Archived `16` `needs_vlm` agent specs into [`docs/planned-agents.md`](docs/planned-agents.md); deleted VLM client/prompts/UI, `alert_engine`, `event_writer`, `graph_builder`, `orchestrator`, `registry_sync`, `site_profiler`, `bus.py`, `paddleocr`, legacy 60-agent catalog/skills/prompts, `"Advanced"` UI tab, and removed `duckdb` & `sqlite-vec` from `pyproject.toml`.
- **Network Graph Controls Cleanup (`D-063`)**:
  - Enabled default pair aggregation (`One edge/pair`) with combined evidence panel, added visible `Min strength` slider & `showing X of Y edges` counter, disabled N-hop without node selection + reversible reset, made `PNG` export theme-aware, and removed redundant `Camera`, `Connection Density`, and Filter `Time window` controls.
- **Dark & Light Theme Tokenization & WCAG AA Verification (`D-064`)**:
  - Tokenized CSS, React UI, and live D3 SVG node/edge/label/halo colors for Dark and Light themes (`localStorage` + `prefers-color-scheme`), fixed `trajectory` drawer overflow, and added automated contrast tests ([`tests/unit/test_theme_wcag.py`](tests/unit/test_theme_wcag.py)).
- **CPU/RAM Pipeline Profiling & Optimization (`D-065`)**:
  - Added shared `create_cpu_session()` ([`platform/libs/argus_common/onnx_utils.py`](platform/libs/argus_common/onnx_utils.py)), lazy YOLOX loading (`206.6 MB -> 126.4 MB` startup RSS), subsampled IR checks & anchor prefiltering, `cap.grab()` decode skipping & `max_edge=960` cap, in-place post-agent annotation (`-21%` to `-39%` faster runtime, up to `-55%` peak RSS on `tareno-media.mp4`), and lazy UI chunk splitting ([`docs/performance.md`](docs/performance.md)).

## [0.5.0] - 2026-12-07 (Hierarchical Domain Specialization, Classifier & Honest Domain Agents)

### Added & Changed
- **Declarative 16-Domain Registry & Contributor Guardrails (`D-054`)**:
  - Added [`platform/registry/domains.yaml`](platform/registry/domains.yaml) and [`catalog/schemas/domains.schema.json`](catalog/schemas/domains.schema.json) defining all 15 domain specializations (`sports`, `hospital_healthcare`, `traffic_road`, `manufacturing_industrial`, `warehouse_logistics`, `retail_store`, `office_corporate`, `home_residential`, `construction_site`, `banking_atm`, `education_campus`, `hospitality`, `public_transport`, `parking_lot`, `perimeter_infrastructure`) and sub-types plus `"general"` fallback.
  - Extended `argus_common.contrib_cli` (`validate-contribution`) to validate domain registries and domain agent packs against JSON Schemas, reject race/ethnicity/nationality/religion/health-condition/age/gender/emotion/biometric-identity inference, and prevent non-COCO custom classes from falsely claiming `maturity: real`.
- **Level 1 & Level 2 Domain Classifier (`D-055`)**:
  - Built [`platform/services/inference_worker/domain_classifier.py`](platform/services/inference_worker/domain_classifier.py) combining lazy-load/unload Apache-2.0 `SigLIP Base INT8` ONNX (`<150 MB` delta RSS; `435.4 MB` peak RSS combined benchmark), clip-wide COCO-80 detector/motion statistics, optical-flow camera ego-motion and IR/lighting cues, plus optional real VLM alignment.
  - Falls back conservatively to `"general"` when OOD distractors dominate, top confidence `< 0.35`, or top-2 margin `< 0.04`. Evaluated on a frozen 14-clip manifest ([`evals/domain_eval_manifest.yaml`](evals/domain_eval_manifest.yaml)): `71.4%` (`5/7`) strict / `85.7%` (`6/7`) acceptable on `dev`, `57.1%` (`4/7`) on frozen `held_out`, `64.3%` (`9/14`) strict / `71.4%` (`10/14`) acceptable combined (indicative only due to sample size).
- **101 Declarative Domain Agents & Requirement-Gated Scheduler (`D-056`)**:
  - Added 16 declarative packs under [`platform/registry/domain_agents/`](platform/registry/domain_agents/) (`71 real`, `16 needs_vlm`, `13 needs_custom_model`, `1 planned`).
  - Scheduler (`platform/services/inference_worker/domain_agents.py`) runs only `selected_domain + general` agents whose requirements are met, records `"skipped: needs ..."` for unmet capabilities (forklift/PPE/OCR/VLM/pose) with zero faked output, aggregates repeated `(src, rel_type, dst)` edges with `time_ranges`, and serves real registry counts via `/api/v1/domains` and `/api/v1/catalog/sankey?scope=domains`.
- **UI Domain Header, Override Audit, Agents Report & Dynamic Graph Filters (`D-057`)**:
  - Added domain header card with top-2 signals, reasons, domain/sub-type override + `POST /api/v1/runs/{run_id}/rerun` preserving original classifier output for audit, `"Agents"` report (`ran`, `skipped`, `not_applicable`), dynamic edge-type legend & filters showing only active-run edge types, node flash card domain attributes, and Playwright verification across user + CC0 clips (`docs/argus-v05-*.png`).

## [0.4.1] - 2026-12-07 (P0 Multi-Upload Run Isolation Fix, Clean Server Launcher & Real Sequential VLM)

### Fixed & Changed
- **P0 Multi-Upload Run Isolation & Persistence Fix (`D-051`, `D-052`)**:
  - `POST /api/v1/jobs/analyze` now unconditionally runs the `analysis_runs` pipeline (`force_analysis_only=True`), even if the server was initialized with legacy demo flags, preventing `404 /api/v1/runs/{run_id}/results` errors and `"No video analysis run yet"` states after job completion.
  - Removed automatic fallback querying of un-scoped global `/api/v1/graph/subgraph?limit=400` in default mode (`App.tsx` + `query_service/router.py`), stopping `"Network Graph (400)"` legacy demo node leakage across uploads.
  - Added clean local server launcher [`scripts/serve.py`](scripts/serve.py) (`ARGUS_LEGACY_AGENT_MODE=false`) and updated `scripts/run_demo.py --serve` to drop out of active legacy UI mode after seeding `is_demo` fixtures.
  - Added **Delete Run** (`DELETE /api/v1/runs/{run_id}` + GraphStore `delete_run`), timestamped Run Selector metadata, explicit `DEMO` toggle, incremental detecting progress callbacks, and adaptive FPS budgeting (`<=180` frames) so multi-minute videos complete reliably on CPU.
- **Real Sequential VLM Setup & Pipeline Integration (`D-053`)**:
  - Added **Enable VLM** / **Test VLM** UI workflow (`GET`/`POST /api/v1/vlm/config`, `POST /api/v1/vlm/test`) with persisted encrypted cloud API key storage (`CredentialCipher` + SQLite `app_settings`), RAM headroom gating (`psutil`), local Ollama/llama.cpp diagnostics, and zero mock fallback (`VLM: off` vs `VLM: <model> active`).
  - Added sequential lazy VLM batching inside `InferencePipelineWorker.run_video_analysis` (`describe_scene_keyframe`, `describe_entity_crop`, `unload_model` / `keep_alive=0`), upper-head face blurring on all VLM-bound keyframes and entity crops (`blur_person_heads_jpeg`), observable-only prompt guardrails + `sanitize_vlm_text`, `"VLM-described (<model>)"` summaries/flash cards, and dashed `semantic` graph edges (`basis_type="semantic"`, `stroke-dasharray="5,4"`).
- **Regression & E2E Suites**: Added [`tests/e2e/test_three_upload_isolation.py`](tests/e2e/test_three_upload_isolation.py) (3 sequential real-clip uploads, nav count isolation, run switching, run deletion, server restart persistence) and [`tests/e2e/test_vlm_pipeline_and_ui.py`](tests/e2e/test_vlm_pipeline_and_ui.py) (opt-in VLM UI config, blur/trait guardrails, semantic dashed edges against fake OpenAI server).

## [0.4.0] - 2026-12-07 (Analysis-Only Video Relationship Engine, ByteKalman Tracker & Night-IR Verification)

### Added & Changed
- **Analysis-Only Default Pipeline (`D-047`)**: Replaced multi-agent/alert/mock startup defaults with `video -> continuous frame sampling -> yolox-s-coco ONNX -> ByteKalmanTracker -> deterministic geometric relationships -> annotated H.264 MP4 + data summary + run-isolated D3 graph`. Gated legacy multi-agent alerts, 60-agent catalog, Sankey, site profiler, and mock VLM behind `ARGUS_LEGACY_AGENT_MODE=true` (OFF by default). Default `ARGUS_VLM_PROVIDER=none` (`no VLM active`).
- **Strict `run_id` Isolation**: Added `AnalysisRunRecord`, SQLite `analysis_runs` table, `/api/v1/runs`, `/api/v1/runs/{run_id}/results`, `/api/v1/capabilities`, and `run_id` filtering on `/api/v1/graph/subgraph` so demo or previous videos never leak into an active analysis.
- **ByteTrack + 8-State Kalman Tracker & Privacy Crops (`D-049`)**: Implemented `ByteKalmanTracker` (`platform/services/inference_worker/tracker.py`) with high/low confidence two-stage association, `18`-frame lost track buffer, vehicle class unification (`car`/`truck`/`bus`), motion+appearance tracklet merging, temporal glare filtering, and face-blurred entity thumbnails (`save_privacy_crop`).
- **Night-IR Grayscale & COCO-80 (`D-048`, `D-049`)**: Added 3-channel grayscale IR preprocessing, per-class confidence tiers across all 80 COCO classes, and evaluated open-vocabulary CPU options (`OWL-ViT`/`GroundingDINO` exceed low-RAM CPU budget; `YOLO-World` is `GPL-3.0`).
- **Deterministic Relationship Engine & Data Summary (`D-049`)**: Implemented `build_entity_relationship_graph` (`NEAR`, `STAYS_NEAR`, `MOVES_TOWARD`, `MOVES_AWAY`, `OVERLAPS`, `CROSSES_PATH`, `ENTERS_FRAME`, `LEAVES_FRAME`) merging repeated edges per pair with counts, `time_ranges`, `duration_sec`, `basis`, and chronological summary text without LLM calls or `Event` nodes.
- **UI Synchronized Video-Graph Experience & Entity Flash Cards (`D-050`)**: Removed `Alerts`, `Catalog`, `Sankey`, and `Agents` from main nav; added synchronized video+graph time slider, multi-edge curve separation, entity flash cards (class, first/last seen, duration, motion state, blurred crop, `Play Clip` on connections), and end-to-end Playwright verification on user's night-IR `8MP-4K-Dahua-SnapYT.App.mp4`.

## [0.3.1] - 2026-12-07 (D3 Network Graph Clone, 3-Step Beginner UI & Real-Footage Hardening)

### Changed & Fixed
- **D3 Force-Directed Network Graph (`D-042`, `D-045`)**: Replaced Cytoscape with custom React + D3 (`d3-force`, `d3-zoom`, `d3-drag`) replicating the obsidian dark UI, collapsible `FILTERS`, category/Louvain community/relationship/confidence coloring, Louvain cluster convex hulls, connection density presets (`Core | Standard | Full`), min-connections and time-window sliders, camera selector, ego-network depth (`1-hop | 2-hop | 3-hop`), `Find Path` BFS, annotations, `PNG` export, `+`/`-`/`Fit` controls, hover tooltips, and clickable edge evidence drawer with playable H.264 `<video>`.
- **Beginner 3-Step Video Analysis Flow (`D-045`)**: Redesigned the main landing flow into `1. Upload or Choose Video -> 2. Analysis Progress -> 3. Results (Video + Alerts + Graph)` with annotated H.264 playback, click-to-jump alert synchronization, plain-English `Ask Questions`, honest `VLM: mock` banner, and technical screens moved under `Advanced`.
- **Strict ONNX-Only Detection & Honest Mock Alerts (`D-043`)**: Disabled automatic HSV/contour heuristic mixing whenever `yolox_s.onnx` is present (`allow_heuristic_fallback=False` default), stamped `detector.active_model_id` into `EventProvenance`, mapped COCO vehicle classes (`car`, `motorcycle`, `bus`, `truck`), gated PPE detection on `ppe_vest` emission, and marked all mock-VLM alerts `unverified (mock VLM)` (never confirmed or `critical`).
- **Real-Footage Intake & Verification (`D-044`)**: Added per-clip `evals/real_clips/output/<clip>/` (`annotated.mp4`, `alerts.json`, `graph.json`, `report.md`, `frames/*.jpg`) and verified on Apache-2.0 OpenCV `vtest.avi`, `tree.avi`, and `VID00003-20100701-2204.avi`.

## [0.3.0] - 2026-12-07 (Phase 2.5 + Phase 3 Public Release Baseline)

### Added
- Real OpenAI-compatible local VLM provider (`HttpVLMProvider` + `ResilientVLMProvider`) with hardware RAM/CPU profiler (`scripts/setup_local_vlm.py`), automatic `MockVLMProvider` fallback, `/api/v1/vlm/status`, and visible UI `VLM: mock` / `VLM: real` indicator (`D-031`).
- Mandatory `maturity` field across `catalog/schemas/agent.schema.json` and all 60 agents (`5 real_detector`, `14 vlm_dependent`, `41 experimental` disabled by default) with UI/API visibility (`D-032`).
- Private gitignored real-clip evaluation intake (`evals/real_clips/`, `scripts/eval_real_clips.py`) with interactive HTML+CSV review sheets and per-agent precision/recall scorecard (`evals/agent_scorecard.json`, `D-033`).
- Async bounded H.264 `AsyncClipEncoderPool` moving `ffmpeg` off the detection/alerting hot path (`D-034`).
- Real local password accounts with Argon2id hashing (`argon2-cffi`), interactive first-run admin CLI (`scripts/init_admin.py`), brute-force rate limiting (`429`), access/refresh token rotation, and UI login/bootstrap flow (`D-035`).
- Antigravity & Agent Skills package at `.agents/skills/argus-video-intelligence/` with frontmatter/link/secret validator (`scripts/validate_skill.py`, `D-037`).
- Contributor scaffolding & security validator CLI (`scripts/argus_cli.py`: `new-agent`, `new-industry`, `new-capability-skill`, `new-prompt`, `validate-contribution`) and untrusted YAML/prompt fuzz suite (`D-038`).
- Zero-Docker GitHub Actions CI & PR guardrail workflows, CycloneDX v1.5 SBOM, dependency/model license audit report, SHA-256 + Ed25519 release manifest verifier, governance, security policy, and privacy docs (`D-039`, `D-040`).

## [0.2.0] - 2026-12-07 (Phase 2 Local-Only Embedded Platform)
- Removed Docker/external infra in favor of embedded SQLite WAL (`SQLiteEventBus`, `StateStore`), DuckDB analytics, NetworkX `EmbeddedGraphStore`, and `sqlite-vec`/NumPy (`D-014`–`D-016`).
- Added Apache-2.0 OpenCV Zoo ONNX CPU detectors, H.264 clip streaming, live MJPEG ingestor, 60-agent catalog, 8 capability skills, semantic graph merger, opt-in Re-ID, grounded NL queries, Sankey catalog, hardened CPU scheduler, and scene-shift profiler (`D-017`–`D-030`).

## [0.1.0] - 2026-12-07 (Phase 1 Working Baseline)
- Initial repository skeleton, `argus_common` Event v1 contracts, Site Profiler, Tier 0/1/2 worker pipeline, Alert Engine, Query/Gateway API, and React + Cytoscape UI (`D-001`–`D-012`).
