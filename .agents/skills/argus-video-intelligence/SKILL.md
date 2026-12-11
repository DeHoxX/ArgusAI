---
name: argus-video-intelligence
description: >-
  Install, operate, evaluate, and extend Project Argus, a local-only video analysis, entity-relationship graph, and Cross-Video Context Map platform (zero Docker, CPU ONNX detection/tracking/domain analysis + hybrid SmolVLM2-500M semantic layer via loopback llama-server). Use when the user asks to run Argus feeds, inspect relationship graphs, add a domain or declarative domain agent, run pipeline sanity checks, or validate a contribution.
license: Apache-2.0
compatibility: Local Python 3.11+ (uv), Node.js 20+, CPU/Vulkan llama-server
metadata:
  author: Project Argus Maintainers
  version: "0.9.2"
---

# Project Argus Control-Plane Skill

Project Argus analyzes local video feeds locally (no Docker, no cloud/API keys, no mock output; hybrid semantic VLM active when local `llama-server` is reachable) and produces an annotated H.264 playback video, continuous entity tracks with face-blurred thumbnails, a data-built chronological summary, a provenance-backed entity-relationship network graph (deterministic geometry edges + dashed amber VLM-proposed relations), and Cross-Video Context Maps across multiple runs.

## Architecture (v0.9.0 — `D-059..D-083`)

- **Default Pipeline**: `video -> decode/sampling (max_edge=960) -> ONNX YOLOX-S (COCO-80) -> ByteKalman + Non-Overlapping Tracklet Merger -> SigLIP INT8 Crop Relabeler -> Level 1/2 Domain Classifier -> Requirement-Gated Domain + General Agents -> Hybrid Local VLM Semantic Layer (SmolVLM2-500M via loopback llama-server, enabled by default when reachable / skipped safely if unreachable) -> Compact Entity & Run Fingerprints + Concept Probes -> Pair-Aggregated D3 Graph + Annotated H.264 MP4`.
- **Cross-Video Context Map**: Vectorized float16 SigLIP + motion + face-excluded HSV + relation + concept similarity connecting `Video`, `Concept`, and `Entity` nodes across runs without identity assertions (`SAME_CLASS`, `SIMILAR_MOTION`, `SIMILAR_APPEARANCE_ATTRIBUTES`, `SHARES_CONCEPT`, `SIMILAR_SCENE`) with side-by-side dual H.264 clip evidence.
- **This Skill** (`.agents/skills/argus-video-intelligence/`): Portable agent instructions, schemas, templates, examples, and validator/scaffolding scripts loaded progressively on demand.
- **Argus Platform** (`platform/`, `catalog/`, `evals/`, `scripts/`): FastAPI/React service, SQLite WAL + NetworkX stores (`EmbeddedGraphStore`), `AsyncClipEncoderPool`, `ByteKalmanTracker`, and CPU ONNX pipelines (`onnxruntime`).
- **Install / Update Flow**: Workspace clones auto-discover `.agents/skills/argus-video-intelligence/`; standalone copies can also be installed into `~/.gemini/config/` (or `~/.claude/skills/argus-video-intelligence/`) using only relative paths and bundled `schemas/` & `templates/`.

## Honest Capability Status & Hardware Reality

| Component | Status | Notes & Verified Limits |
| :--- | :--- | :--- |
| Object Detection (`yolox-s-coco`) | **Real (`Apache-2.0`)** | OpenCV Zoo YOLOX-S COCO-80 ONNX (CPU, `35.8 MB`, lazy-loaded) with subsampled IR grayscale check, per-class confidence tiers (`0.18` / `0.35` / `0.78`), and zero-churn preallocated buffers. |
| Tracking (`ByteKalmanTracker`) | **Real (`ByteTrack` + Kalman)** | 8-state Kalman predictor, two-stage high (`0.32`) / low (`0.18`) confidence association, `18`-frame buffer, motion/appearance + high-IoU non-overlapping tracklet merging (`D-060`). |
| Crop Relabeler (`SigLIP INT8`) | **Real (`Apache-2.0`)** | Conservative SigLIP Base INT8 crop verification (`max 24` crops/run, pre-cached text embeddings, face-blurred crops, `unidentified object` fallback) preserving raw `detector_class` provenance (`D-060`). |
| Relationships & Summary | **Deterministic Geometry** | `NEAR`, `STAYS_NEAR`, `MOVES_TOWARD`, `MOVES_AWAY`, `OVERLAPS`, `CROSSES_PATH`, `ENTERS_FRAME`, `LEAVES_FRAME`, pair-aggregated by default (`One edge/pair`), plus timeline summary built strictly from track data. |
| Domain Specialization | **Real (16 Domains, 85 Agents)** | Level 1/2 `SigLIP Base INT8` + detector + optical-flow classifier selecting domain + general agents (`71 real`, `13 needs_custom_model`, `1 planned`) with requirement gating & override audit (`16 needs_vlm` specs archived in `docs/planned-agents.md`). |
| Context Map & Concepts | **Real (Cross-Run Similarity, Summary & 23 Concepts)** | Compact float16 fingerprints (`~2 KB/entity`), declarative concept probes (`platform/registry/concepts.yaml`), structured `Clustered \| Side by side` layout (`<= 40` default edges), filter-reactive zero-model `Summary` card with clickable Concept/Group focus chips (`GET /api/v1/context-maps/{id}/summary`), and 7-component similarity engine (`platform/registry/context_map_weights.yaml` including toggleable `vlm_activity`). Strict anti-identity invariant; sensitive probes (`person_holding_weapon_like_object`) are zero-shot SigLIP+geometry only (always `"possible, unverified"`, hidden by default). |
| Hybrid Local VLM (`SmolVLM2-500M`) | **Hybrid Semantic Engine (Loopback Only)** | `ggml-org/SmolVLM2-500M-Video-Instruct-GGUF` (Apache-2.0) served locally via `llama-server` (`ARGUS_VLM_ENABLED=true` default, `--with-vlm` managed lifecycle, `180s` time budget). Runs sequential entity (`<=12` crops), keyframe narrative (`<=8`), and closed-vocabulary relation (`<=4`) passes over face-blurred images; VLM edges render dashed amber with rule-verified consistency & system `basis` without altering detector labels or `summary_text` (`D-078..D-083`). |
| Local Access & Auth | **No-Login Loopback Default** | Binds `127.0.0.1:8000` with zero login barrier (`ARGUS_AUTH_ENABLED=false`); non-loopback bind refuses startup unless `ARGUS_AUTH_ENABLED=true` (`D-061`). |

## Core Workflows

### 1. Install & Run Locally (Zero Docker)
1. Install Python & UI deps: `uv sync --extra dev; cd platform/ui; npm install; npm run build; cd ../..`
2. Optional Apache-2.0 CPU weights: `uv run python scripts/download_models.py --benchmark`
3. Start Gateway + UI + managed `llama-server`: `uv run python scripts/serve.py --with-vlm` (or `uv run python scripts/serve.py` without auto-spawning VLM).

### 2. Add a Declarative Domain Agent
Read [Authoring Guide](./references/authoring-guide.md) and [Architecture & Status](./references/architecture-and-status.md), then validate new YAML specs under `platform/registry/domain_agents/` or `platform/registry/domains.yaml` against bundled schemas (`schemas/`).

### 3. Validate Contributions & Run Sanity Evaluations
1. Validate any new domain registry, domain agent pack, concept registry, weights config, or relabel config:
   `uv run python scripts/argus_cli.py validate-contribution <path>`
2. Run indicative pipeline sanity & Context Map pair-set evaluations across `tune`/`held_out` splits:
   `uv run python scripts/eval_pipeline_sanity.py --sensitivity`
   `uv run python scripts/eval_context_map.py`
3. Validate this skill bundle itself:
   `uv run python .agents/skills/argus-video-intelligence/scripts/validate_skill.py`
