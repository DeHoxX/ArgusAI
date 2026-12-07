---
name: argus-video-intelligence
description: >-
  Install, operate, evaluate, and extend Project Argus, a local-only multi-agent video intelligence platform (zero Docker, Windows/Linux CPU-only). Use when the user asks to run Argus feeds, inspect alerts or evidence graphs, add a declarative agent, industry profile, capability skill, or prompt, run synthetic or real-clip evaluations, or validate a community contribution.
license: Apache-2.0
compatibility: Local Python 3.11+ (uv), Node.js 20+, CPU-only (optional local Ollama OpenAI endpoint)
metadata:
  author: Project Argus Maintainers
  version: "0.3.0"
---

# Project Argus Control-Plane Skill

Project Argus turns raw video feeds into real-time alerts, grounded natural-language answers, and provenance-backed entity-relationship graphs where every edge carries a system-generated `basis` and H.264 clip link.

## Architecture Split (Skill vs. Platform — D-001 / D-037)

- **This Skill** (`.agents/skills/argus-video-intelligence/`): Portable agent instructions, schemas, templates, examples, and validator/scaffolding scripts loaded progressively on demand.
- **Argus Platform** (`platform/`, `catalog/`, `evals/`, `scripts/`): Long-running FastAPI/React service, SQLite WAL + DuckDB + NetworkX stores, `AsyncClipEncoderPool`, and CPU ONNX inference pipelines.
- **Install / Update Flow**: Workspace clones auto-discover `.agents/skills/argus-video-intelligence/`; standalone copies can also be installed into `~/.gemini/config/` (or `~/.claude/skills/argus-video-intelligence/`) using only relative paths and bundled `schemas/` & `templates/`.

## Honest Capability Status & Hardware Reality

| Component | Status | Notes & Verified Limits |
| :--- | :--- | :--- |
| Core person / vehicle / zone / near-miss / abandoned object (`5` agents) | **Real (`real_detector`)** | Runs Apache-2.0 `yolox-s-coco` ONNX (CPU) + `IoUTracker` + spatial geometry. |
| Fire, smoke, PPE, fall, OCR & Tier 2 review (`14` agents) | **VLM-dependent (`vlm_dependent`)** | Use color/aspect pre-triggers or stub OCR + VLM verification (`VLM: mock` fallback when Ollama/llama.cpp offline). |
| Domain-specialized YAML specs (`41` agents) | **Experimental (`experimental`)** | Prompt/schema specs **disabled by default** until real weights and real-clip evals exist. |
| Local VLM | **Configurable / Auto-Fallback** | Uses `MockVLMProvider` when free RAM < 2.8 GB (`moondream:v2`) or server offline; UI displays `VLM: mock` / `VLM: real`. |
| 42-Feed CPU Throughput | **5.56 aggregate FPS** | `0.132` effective FPS/feed across 42 simultaneous feeds on 4-core/8-thread CPU (capped by sequential YOLOX-S CPU ONNX ~6.3 FPS; H.264 `ffmpeg` is async). |
| Local Auth | **Real (Argon2id)** | Local users, CLI bootstrap (`scripts/init_admin.py`), rate-limited login, refresh rotation, AES-256-GCM feed URIs. |

## Core Workflows

### 1. Install & Run Locally (Zero Docker)
1. Install Python & UI deps: `uv sync --extra dev; cd platform/ui; npm install; npm run build; cd ../..`
2. Optional Apache-2.0 CPU weights: `uv run python scripts/download_models.py --benchmark`
3. Start Gateway + UI: `uv run python scripts/run_demo.py --serve` (first-run admin setup via `uv run python scripts/init_admin.py` or UI form).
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
