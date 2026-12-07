---
name: argus-video-intelligence
description: >-
  Install, operate, evaluate, and extend Project Argus, a local-only multi-agent video intelligence platform (zero Docker, Windows/Linux CPU-only). Use when the user asks to run Argus feeds, inspect alerts or evidence graphs, add a declarative agent, industry profile, capability skill, or prompt, run synthetic or real-clip evaluations, or validate a community contribution.
license: Apache-2.0
compatibility: Local Python 3.11+ (uv), Node.js 20+, CPU-only (optional local Ollama OpenAI endpoint)
metadata:
  author: Project Argus Maintainers
  version: "0.5.0"
---

# Project Argus Control-Plane Skill

Project Argus analyzes local video feeds on CPU (no Docker, no mock output) and produces an annotated H.264 playback video, continuous entity tracks with face-blurred thumbnails, a data-built chronological summary, and a provenance-backed entity-relationship network graph.

## Architecture Split (Skill vs. Platform — D-001 / D-037 / D-047)

- **Default Pipeline (Analysis-Only + Hierarchical Domains — `D-047`, `D-054..D-057`)**: `video -> frame sampling -> ONNX YOLOX-S (COCO-80) -> ByteKalmanTracker -> Level 1/2 Domain Classifier (SigLIP INT8 + detector + scene cues) -> Requirement-Gated Domain + General Agents -> Pair-Aggregated D3 Graph + Annotated H.264 MP4`. Legacy alert/catalog/profiler features stay disabled unless `ARGUS_LEGACY_AGENT_MODE=true`.
- **This Skill** (`.agents/skills/argus-video-intelligence/`): Portable agent instructions, schemas, templates, examples, and validator/scaffolding scripts loaded progressively on demand.
- **Argus Platform** (`platform/`, `catalog/`, `evals/`, `scripts/`): FastAPI/React service, SQLite WAL + DuckDB + NetworkX stores, `AsyncClipEncoderPool`, `ByteKalmanTracker`, and CPU ONNX pipelines.
- **Install / Update Flow**: Workspace clones auto-discover `.agents/skills/argus-video-intelligence/`; standalone copies can also be installed into `~/.gemini/config/` (or `~/.claude/skills/argus-video-intelligence/`) using only relative paths and bundled `schemas/` & `templates/`.

## Honest Capability Status & Hardware Reality

| Component | Status | Notes & Verified Limits |
| :--- | :--- | :--- |
| Object Detection (`yolox-s-coco`) | **Real (`Apache-2.0`)** | OpenCV Zoo YOLOX-S COCO-80 ONNX (CPU, ~`35.8 MB`, ~`256 MB` RAM) with IR 3-channel normalization and per-class confidence tiers. |
| Tracking (`ByteKalmanTracker`) | **Real (`ByteTrack` + Kalman)** | 8-state Kalman predictor, two-stage high (`0.32`) / low (`0.18`) confidence association, `18`-frame buffer, motion + appearance tracklet merger (`D-049`). |
| Relationships & Summary | **Deterministic Geometry** | `NEAR`, `STAYS_NEAR`, `MOVES_TOWARD`, `MOVES_AWAY`, `OVERLAPS`, `CROSSES_PATH`, `ENTERS_FRAME`, `LEAVES_FRAME`, plus timeline summary built strictly from track data. |
| Domain Specialization | **Real (16 Domains, 101 Agents)** | Level 1/2 `SigLIP Base INT8` + detector + optical-flow classifier (`D-055`) selecting domain + general agents (`71 real`, `16 needs_vlm`, `13 needs_custom_model`, `1 planned`) with requirement gating & override audit (`D-056`, `D-057`). |
| Open-Vocabulary / VLM | **Disabled by Default (`no VLM`)** | `OWL-ViT`/`OWLv2` (`1.5–3 GB` RAM) & `GroundingDINO-Tiny` (`2–4 GB`) exceed low-RAM CPUs (`<1 GB` free headroom on host); `YOLO-World` is `GPL-3.0`. Local HTTP VLM optional; zero mock output in real runs. |
| Local Auth | **Real (Argon2id)** | Local users, CLI bootstrap (`scripts/init_admin.py`), rate-limited login, refresh rotation, AES-256-GCM feed URIs. |

## Core Workflows

### 1. Install & Run Locally (Zero Docker)
1. Install Python & UI deps: `uv sync --extra dev; cd platform/ui; npm install; npm run build; cd ../..`
2. Optional Apache-2.0 CPU weights: `uv run python scripts/download_models.py --benchmark`
3. Start Gateway + UI (analysis-only default, zero demo nodes): `uv run python scripts/serve.py` (first-run admin setup via `uv run python scripts/init_admin.py` or UI form). Use `uv run python scripts/run_demo.py --serve` only for synthetic warehouse demo fixtures.
4. Optional real local VLM check (prints commands without silent installs): `uv run python scripts/setup_local_vlm.py --verify`

### 2. Add a Declarative Agent, Industry, Prompt, or Capability Skill
Read [Authoring Guide](./references/authoring-guide.md) and [Architecture & Status](./references/architecture-and-status.md), then scaffold using:
- `uv run python scripts/argus_cli.py new-agent <agent-id>` (template: [agent.template.yaml](./templates/agent.template.yaml), example: [sample-safe-forklift-agent.yaml](./examples/sample-safe-forklift-agent.yaml))
- `uv run python scripts/argus_cli.py new-industry <industry-id>` (template: [industry.template.yaml](./templates/industry.template.yaml))
- `uv run python scripts/argus_cli.py new-capability-skill <skill-id>` (template: [capability-skill.template.yaml](./templates/capability-skill.template.yaml))
- `uv run python scripts/argus_cli.py new-prompt <prompt-id>` (template: [prompt.template.md](./templates/prompt.template.md))

### 3. Validate Contributions & Run Evaluations
1. Validate any new YAML/prompt/eval submission before opening a PR:
   `uv run python scripts/argus_cli.py validate-contribution <path>`
2. Run pipeline correctness checks (synthetic fixtures only, NOT empirical accuracy):
   `uv run python scripts/run_eval.py`
3. Evaluate private real clips in gitignored `evals/real_clips/` -> generate CSV/HTML review sheet -> score verdicts:
   `uv run python scripts/eval_real_clips.py` then `uv run python scripts/eval_real_clips.py --score`
4. Validate this skill bundle itself:
   `uv run python .agents/skills/argus-video-intelligence/scripts/validate_skill.py`
