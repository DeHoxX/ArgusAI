# Changelog

All notable changes to Project Argus are documented in this file (SemVer `MAJOR.MINOR.PATCH`).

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
