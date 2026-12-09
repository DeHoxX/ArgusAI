---
name: argus-video-intelligence
description: >-
  Install, operate, evaluate, and extend Project Argus, a local-only CPU video analysis, entity-relationship graph, and Cross-Video Context Map platform (zero Docker, optional local SmolVLM2-500M off by default, Windows/Linux CPU-only). Use when the user asks to run Argus feeds, inspect relationship graphs, add a domain or declarative domain agent, run pipeline sanity checks, or validate a contribution.
license: Apache-2.0
compatibility: Local Python 3.11+ (uv), Node.js 20+, CPU-only
metadata:
  author: Project Argus Maintainers
  version: "0.8.0"
---

# Project Argus Control-Plane Skill

Project Argus analyzes local video feeds on CPU (no Docker, optional local VLM off by default, no mock output) and produces an annotated H.264 playback video, continuous entity tracks with face-blurred thumbnails, a data-built chronological summary, a provenance-backed entity-relationship network graph, and Cross-Video Context Maps across multiple runs.

## Architecture (v0.8.0 — `D-059..D-077`)

- **Default Pipeline**: `video -> decode/sampling (max_edge=960) -> ONNX YOLOX-S (COCO-80) -> ByteKalman + Non-Overlapping Tracklet Merger -> SigLIP INT8 Crop Relabeler -> Level 1/2 Domain Classifier -> Requirement-Gated Domain + General Agents -> Compact Entity & Run Fingerprints + Concept Probes -> [Optional Local VLM (SmolVLM2-500M via external llama-server, default OFF)] -> Pair-Aggregated D3 Graph + Annotated H.264 MP4`.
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
| Context Map & Concepts | **Real (Cross-Run Similarity + 23 Concepts)** | Compact float16 fingerprints (`~2 KB/entity`), declarative concept probes (`platform/registry/concepts.yaml`), and multi-run similarity engine (`platform/registry/context_map_weights.yaml`). Strict anti-identity invariant; sensitive probes (`person_holding_weapon_like_object`) are zero-shot SigLIP+geometry only (always `"possible, unverified"`, no trained weapon detector). |
| Optional Local VLM (`SmolVLM2-500M`) | **Optional Local Only (`off` by default)** | `ggml-org/SmolVLM2-500M-Video-Instruct-GGUF` (Apache-2.0) served externally via user-started loopback `llama-server` (`ARGUS_VLM_ENABLED=false`, `ARGUS_VLM_URL=http://127.0.0.1:8081`). Bounded to `<=3` head-blurred keyframes (`<=60` tok) and `<=5` face-blurred crops (`<=8` words), never alters detector labels, `summary_text`, edge `basis`, or Context Maps (`D-073..D-075`). |
| Local Access & Auth | **No-Login Loopback Default** | Binds `127.0.0.1:8000` with zero login barrier (`ARGUS_AUTH_ENABLED=false`); non-loopback bind refuses startup unless `ARGUS_AUTH_ENABLED=true` (`D-061`). |

## Core Workflows

### 1. Install & Run Locally (Zero Docker)
1. Install Python & UI deps: `uv sync --extra dev; cd platform/ui; npm install; npm run build; cd ../..`
2. Optional Apache-2.0 CPU weights: `uv run python scripts/download_models.py --benchmark`
3. Start Gateway + UI (opens straight to Step 1 Upload on `127.0.0.1:8000`): `uv run python scripts/serve.py`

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
