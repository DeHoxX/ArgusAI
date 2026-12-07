# Argus: Architecture & Implementation Plan Summary

## 1. Executive Overview

**Argus** is an industry-agnostic, multi-agent video intelligence platform distributed as a public, open-source **Argus Skill** (compatible with Antigravity and portable `SKILL.md` agent ecosystems). A user adds a camera feed once; the **Platform** infers the site's **Industry** and each feed's **Feed Type**, resolves compatible **Agents** (directly via **Categories** or coordinated **Capability Skills**), executes tiered compute-aware inference across CPU and GPU pools, and produces:

1. **Real-time alerts** (fire, smoke, falls, PPE violations, intrusions, near-misses, abandoned objects) with deduplication and evidence clips.
2. **Event summaries & natural-language Q&A** grounded in structured events, graph relationships, and vector embeddings.
3. **An explainable network graph** connecting people (anonymous track IDs by default), objects, vehicles, zones, and events—where every edge records its `observed` vs `inferred` status, deterministic `basis`, confidence, time window, and clickable evidence clip.
4. **A cross-industry reuse catalog (Sankey)** showing how ~200 agents across ~10 categories and reusable capability skills map across industries.

## 2. Scope & Key Architectural Decisions

| Dimension | Decision | Rationale |
| :--- | :--- | :--- |
| **Distribution** | Public **Argus Skill** (`SKILL.md` + scripts + schemas + declarative catalogs) paired with a containerized **Platform** reference implementation. | Keeps AI agent context lean via progressive disclosure while running long-lived video/GPU services in Docker/Kubernetes. |
| **Industry Inference** | Automatic VLM-based `argus-site-profiler` votes across site cameras; low confidence falls back to safe generic agents (`fire-smoke`, `person-tracker`, `intrusion`). | Eliminates brittle manual industry taxonomy setup while preserving an auditable reasoning trail. |
| **Agent Architecture** | Declarative YAML definitions (`model` + `prompt` + `context` + `triggers` + `thresholds` + `evals`) validated by JSON Schema and CI guardrails. | Lets external contributors add agents via PR without touching core Python services. |
| **Compute Tiering** | Tier 0 (CPU motion/scene gate) → Tier 1 (always-on fast detectors/trackers) → Trigger Gate → Tier 2 (VLM/action/OCR on clips + periodic summaries). | Supports 42+ feeds on constrained GPUs by degrading FPS before dropping safety-critical agents. |
| **Graph Provenance** | Every graph edge requires a system-generated `basis` (`spatial`, `temporal`, `interaction`, `agent_output`, `identity`) and clip URI; LLMs never fabricate bases post-hoc. | Guarantees auditability, operator trust, and clear separation of detection vs prediction. |
| **Guardrails & Privacy** | Anonymous track IDs by default; opt-in RBAC-gated Re-ID; zero protected-trait inference; high-risk emotion agents flagged with observable alternatives; sandboxed community contributions. | Enforces ethical AI and supply-chain safety for an open-source surveillance/analytics tool. |

## 3. Core Terminology (Canonical Glossary)

| Term | Definition |
| :--- | :--- |
| **Argus Skill** | The distributable, installable skill package (instructions, schemas, scripts, declarative agent/skill definitions, reference platform pointer) published for Antigravity and compatible agents. |
| **Platform** | The long-running containerized video intelligence system instantiated and operated using the Argus Skill. |
| **Model** | An AI inference engine (detector, pose estimator, tracker, VLM, action model, OCR, speech). |
| **Agent** | A task-specific declarative configuration: model + prompt template + context requirements + processing logic + I/O settings. Multiple agents share one model. |
| **Capability skill** | A named, reusable platform capability exposing one or more agents and an optional multi-agent workflow (e.g., `incident-analysis`). Distinct from the Argus Skill. |
| **Category** | One of 10 high-level groupings (~20 agents each, ~200 total) for browsing and discovery. |
| **Industry** | Operational domain inferred per site by `argus-site-profiler` via VLM voting. |
| **Camera feed** | Visual source (RTSP, webcam, file, web stream) plus spatial/operational metadata. |
| **Orchestrator** | `argus-orchestrator`: resolves feed-to-agent assignments, coordinates capability skill workflows, and runs the compute-aware scheduler. |
| **Data pipeline** | `argus-ingest`, Event Bus (Redis Streams / Kafka), TimescaleDB, MinIO, `argus-graph-builder` (Memgraph/Neo4j), `argus-alert-engine`, and `argus-query-service`. |

## 4. Assumptions

1. Single-node deployment uses Docker Compose; multi-node scale uses Kubernetes with the same container images and abstracted bus/storage interfaces.
2. Phase 1 MVP runs end-to-end even on a CPU-only developer laptop via a swappable CPU-friendly placeholder detector (`cpu-hog-motion` / ONNX `yolo11n`).
3. Community agent contributions are purely declarative (YAML + prompt templates + test fixtures) in Phase 1–6; custom Python post-processors are disallowed in community PRs until sandboxed WASM/container plugins are introduced post-MVP.
4. Video streams are processed near real-time at sampled FPS (typically 1–5 FPS for Tier 1, event-triggered clips for Tier 2), not full 30–60 FPS frame-by-frame VLM inference.

## 5. Open Questions Needing Decision

| # | Question | Options | Recommended Default |
| :--- | :--- | :--- | :--- |
| **OQ-1** | **Target Hardware & Inference Mode** | (A) Local NVIDIA GPU workstation/server; (B) Hosted VLM/CV APIs; (C) CPU-only initially; (D) Hybrid (local Tier 1 + hosted Tier 2 VLM). | **(D) Hybrid / Configurable Profile**: CPU/small-GPU ONNX for Tier 0/1, configurable local vLLM or hosted VLM API for Tier 2. |
| **OQ-2** | **Open-Source License** | (A) Apache 2.0; (B) MIT; (C) AGPL-3.0. | **(A) Apache 2.0** for core platform & skill (patent grant + enterprise adoption), with explicit per-model license metadata enforcement for weights. |
| **OQ-3** | **Primary Graph Database Default** | (A) Memgraph (in-memory, fast streaming Cypher); (B) Neo4j Community (disk-backed, mature ecosystem). | **(A) Memgraph** as Docker Compose default via standard Bolt/openCypher driver, keeping **Neo4j** drop-in compatible for large persistent deployments. |
| **OQ-4** | **Hosted VLM Data Residency Policy** | (A) Strictly local models by default (air-gap safe); (B) Opt-in cloud VLM with frame redaction. | **(A) Local-first default** (no video frames leave the node unless an admin explicitly configures a cloud VLM provider). |
| **OQ-5** | **Cross-Camera Re-ID Scope** | (A) Disabled in Phase 1–3, opt-in per site in Phase 4; (B) Always enabled. | **(A) Disabled by default, opt-in per site** with RBAC, audit logging, and short TTL. |
| **OQ-6** | **Public Evaluation Clips Hosting** | (A) Git LFS / HuggingFace Dataset repo with synthetic + CC0/permissive clips; (B) Strictly synthetic/blurred clips in Git. | **(A) Synthetic + CC0/open-licensed clips on HuggingFace Datasets / Git LFS** with mandatory face/plate blurring for real footage. |

## 6. Document Index

- `01-skill-packaging-and-distribution.md` — Antigravity skill spec, Argus Skill vs Platform split, install/update, portability.
- `02-architecture.md` — Layered architecture, component topology, sync vs async boundaries.
- `03-tech-stack.md` — Stack choices, trade-offs, and migration triggers.
- `04-repo-structure.md` — Public repository layout, boundaries, shared libs, configuration.
- `05-data-model.md` — Registry DDL, normalized event schema, graph node/edge schemas, retention.
- `06-services.md` — Service contracts, APIs, scaling, failure modes.
- `07-capability-skills.md` — Capability skill schema, workflows, resolution, 8 worked skill specs.
- `08-agent-catalog.md` — 10 categories, 200-agent blueprint, MVP 10 + Phase 3 50 detailed.
- `09-agent-definition-spec.md` — Declarative YAML spec, JSON Schema, license tracking, worked example.
- `10-prompt-and-context-framework.md` — Prompt anatomy, dynamic context injection, anti-injection, testing.
- `11-scheduler.md` — Tiered compute scheduler, GPU LRU, batching, degrade modes, metrics.
- `12-graph-builder.md` — Node/edge construction, deterministic bases, merger, Re-ID, evidence links.
- `13-site-profiler.md` — Frame sampling, VLM voting, fallback, re-check triggers, audit.
- `14-ui-ux.md` — Screens, graph explorer, Sankey, NL query, wireframes.
- `15-evaluation-and-testing.md` — Benchmarks, 42+ feed load tests, CI PR test harness, feedback loop.
- `16-security-privacy-ops.md` — RBAC, audit, retention, encryption, OTel/Prometheus, alert deduplication.
- `17-open-source-and-governance.md` — Licensing, contributor workflow, guardrail checks, security review, releases.
- `18-roadmap.md` — Phased execution from Phase 1 thin slice to public release.
- `19-risks.md` — Technical, legal, security, and community risks with mitigations.
