# 18 — Phased Implementation Roadmap

## Phase Overview

```mermaid
flowchart LR
    P1["Phase 1\nThin E2E Slice\n(10 Agents, 5 Files)"] --> P2["Phase 2\nSite Profiler &\nCapability Skills"]
    P2 --> P3["Phase 3\n60 Agents, Tier 2 &\nCompute Scheduler"]
    P3 --> P4["Phase 4\nSemantic Graph,\nOpt-in Re-ID & NL Q&A"]
    P4 --> P5["Phase 5\nSankey Catalog &\n42+ Feeds Scale"]
    P5 --> P6["Phase 6\nPublic Argus Skill &\nOSS Release"]
```

---

## Phase 1: Thin End-to-End Slice (MVP Core)
- **Goals**: Prove the full video → event bus → graph → clickable evidence clip loop on a single Docker Compose node (works CPU-only or single GPU).
- **Task Checklist**:
  - [ ] Initialize repo layout, `argus_common` (`Event v1`, Redis Streams bus, MinIO client, OTel basics), and Postgres/TimescaleDB/Memgraph Compose stack.
  - [ ] Build `argus-registry-sync` + schemas (`agent.schema.json`, `event.schema.json`) and load MVP 10 agents (with CPU-friendly `cpu-hog-motion` / `yolo11n-onnx` fallback).
  - [ ] Build `argus-ingest` for video file input, frame sampling, Tier 0 motion gate, and 15s MP4 ring-buffer flush to MinIO.
  - [ ] Build `argus-inference-worker` (Tier 1 detector + ByteTrack) emitting normalized `Event v1` onto Redis Streams.
  - [ ] Build `argus-graph-builder` (nodes + deterministic `spatial`, `temporal`, `agent_output` edges + edge merger -> Memgraph).
  - [ ] Build minimal `argus-gateway` + `argus-ui` Graph Explorer (time/confidence filter + click edge -> shows `basis`, timestamps, and plays MinIO clip).
- **Dependencies**: None (greenfield).
- **Acceptance Criteria**: 5 sample warehouse video files processed end-to-end; 100% of edges carry a deterministic `basis` and playable `clip_uri`; zero core crashes on CPU-only machine.
- **Demo**: Load 5 warehouse clips → see `Person`, `Forklift`, `Zone`, and `Event` nodes in Cytoscape → click `NEAR` edge → watch the near-miss clip play at the exact timestamp.

## Phase 2: Site Profiler, Live Streams & Capability Skills
- **Goals**: Automate industry/feed-type discovery and introduce coordinated capability skill workflows.
- **Task Checklist**:
  - [ ] Implement `argus-site-profiler` (multi-time sampling, VLM voting, `generic-fallback`, `site_profiling_audit`).
  - [ ] Implement `industry_agent_compatibility` resolution + `Assignment Resolver` in `argus-orchestrator`.
  - [ ] Implement Capability Skill YAML schema, workflow DAG coordinator, and initial 8 capability skills.
  - [ ] Add RTSP, webcam, and web stream support + reconnect backoff to `argus-ingest`.
  - [ ] Implement `argus-alert-engine` (dedup, cooldowns, WebSocket push) and dynamic prompt/context injection (`10-prompt-and-context-framework.md`).
- **Dependencies**: Phase 1.
- **Acceptance Criteria**: Adding an unlabeled RTSP/file site triggers VLM profiling + voting and auto-activates domain agents within 60s (or `generic-fallback` immediately); audit UI shows VLM reasoning.
- **Demo**: Add 3 warehouse RTSP streams → Site Profiler votes `warehousing-logistics` → auto-enables `ppe-compliance` and `loading-dock-operations` → live alert fires on missing helmet.

## Phase 3: 60-Agent Catalog, Tier 2 Workers & Compute-Aware Scheduler
- **Goals**: Scale agent library to 60 agents across all 10 categories and enforce GPU/VRAM-aware scheduling.
- **Task Checklist**:
  - [ ] Author and benchmark agents #11–#60 across all 10 categories + `evals/fixtures/` clips.
  - [ ] Implement full `Compute Scheduler`: VRAM headroom reservation, hot model pinning, LRU eviction with cooldown, cross-feed batching, and L1–L4 degrade ladder.
  - [ ] Stand up Tier 2 inference pool (`qwen2.5-vl-7b` / hosted VLM API + `paddleocr` + pose/action models).
  - [ ] Wire Prometheus metrics + Grafana dashboards (`queue_depth`, `degrade_level`, `vram_used`, `fps`).
- **Dependencies**: Phase 2.
- **Acceptance Criteria**: Under synthetic GPU memory contention, scheduler degrades P3/P4 FPS before touching P0 safety agents; LRU eviction operates without OOM crashes.
- **Demo**: Saturate single 8 GB GPU with 20 streams → Grafana shows Level 2 FPS step-down on analytics while `fire-smoke-detector` and `vlm-scene-incident-verifier` continue uninterrupted.

## Phase 4: Semantic Edges, Opt-in Re-ID & Natural-Language Query
- **Goals**: Deepen graph intelligence and add natural-language Q&A + shift summaries.
- **Task Checklist**:
  - [ ] Add Tier 2 semantic `interaction` edges and multi-agent edge merging in `argus-graph-builder`.
  - [ ] Implement opt-in, RBAC-gated `cross-camera-reid-linker` (`identity` basis, always `inferred`) + `security_audit` logging.
  - [ ] Build `argus-query-service` (NL-to-SQL + Cypher + `pgvector` RAG + shift summarizer) and Query UI screen.
  - [ ] Add operator feedback buttons (`Accurate` / `False Positive`) and calibration export.
- **Dependencies**: Phase 3.
- **Acceptance Criteria**: NL query returns grounded answers citing `event_id`s and playable clips; Re-ID blocked when `reid_opt_in=false` or user lacks `analyst_reid` role.
- **Demo**: Ask *"What happened near loading dock 2 yesterday?"* → receive grounded timeline + clickable graph subgraph + video clips.

## Phase 5: Sankey Reuse Catalog, 42+ Feeds & Distributed Execution
- **Goals**: Validate target 42+ camera scale, ship Sankey visualization, and enable Kubernetes multi-node deployment.
- **Task Checklist**:
  - [ ] Build Sankey Analytics API + `argus-ui` Sankey screen (`Industries ↔ Categories / Skills ↔ Agents`).
  - [ ] Implement Kafka/Redpanda `EventBus` adapter + optional ClickHouse/Qdrant scale-out connectors.
  - [ ] Author Kubernetes Helm chart (`deploy/helm/argus/`) with HPA on inference worker pools.
  - [ ] Run 42+ feed 24-hour soak & load benchmark (`15-evaluation-and-testing.md`).
- **Dependencies**: Phase 4.
- **Acceptance Criteria**: 42 concurrent streams sustain target SLOs (`p95` lag < 2s, zero ingest drops from bus stalls); Helm chart deploys cleanly on kind/k3s.
- **Demo**: Live Sankey showing cross-industry reuse across 7 industries + 42-feed Grafana wall running smoothly.

## Phase 6: Public Release Readiness (Argus Skill & Community Governance)
- **Goals**: Package, verify, and publish the public **Argus Skill** + open-source repository ready for external contributors.
- **Task Checklist**:
  - [ ] Finalize `skill/argus/` (`SKILL.md`, `references/`, `scripts/`, `resources/`, `examples/`) and `plugin/argus/` wrapper; test progressive loading in Antigravity and portable agent tools.
  - [ ] Enable CI gates (`ci-validate-catalog.yml`, guardrail scanner, prompt-injection check, isolated eval clip runner, Cosign catalog signing).
  - [ ] Publish `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue/PR templates, and 10 "Good First Agent" starter issues.
  - [ ] Onboard first 2–3 external community agent PRs end-to-end.
- **Dependencies**: Phase 5.
- **Acceptance Criteria**: An external contributor can install the Argus Skill, scaffold a compliant agent, pass CI gates, and merge a PR without core code edits.
- **Demo**: Fresh Antigravity session loads `Argus Skill` → scaffolds + validates + evaluates a new community agent → deploys to running Platform.
