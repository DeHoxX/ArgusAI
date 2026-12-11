# Project Argus — Architecture & Implementation Decisions Log

This is the append-only decision record for Project Argus. Planning-phase decisions are backfilled (`D-001`–`D-008`), followed by Phase 1 implementation decisions, deviations, assumptions, and blockers.

---

## D-001 — Hybrid Control-Plane Skill vs. Platform Split
- **Date**: 2026-12-07
- **Phase**: Planning (Backfill)
- **Status**: accepted
- **Context**: An AI skill (`SKILL.md`) must stay lean and load on demand, whereas a multi-camera video intelligence platform is a long-running containerized service stack.
- **Decision**: Package instructions, JSON Schemas, validation/scaffolding/ops scripts, and declarative templates in the **Argus Skill** (`skill/argus/`), while running 24/7 video, ML, bus, and database workloads in the **Platform** (`platform/` + `deploy/`).
- **Alternatives considered**: (1) Docs-only skill pointing to external repo (breaks offline validation); (2) Monolithic skill embedding runtime containers/weights (violates skill size hygiene).
- **Reasoning**: Minimizes AI agent context overhead while pinning skill scripts and schemas to platform API versions.
- **Code/files affected**: `docs/plan/01-skill-packaging-and-distribution.md`, `skill/argus/` (Phase 6 packaging).
- **Consequences and risks**: Requires version synchronization between `skill/argus` and `platform/`.
- **Revisit trigger**: If Antigravity introduces native daemonized skill runtimes.
- **Source**: `docs/plan/01-skill-packaging-and-distribution.md`

## D-002 — Tiered Compute Funnel & FPS-First Graceful Degradation
- **Date**: 2026-12-07
- **Phase**: Planning (Backfill)
- **Status**: accepted
- **Context**: Running heavy VLM/action models on 42+ video feeds continuously exceeds single-node GPU/CPU budgets.
- **Decision**: Use a 3-tier funnel: Tier 0 (CPU motion/scene gate) → Tier 1 (fast CPU/GPU detectors + ByteTrack) → Trigger Gate → Tier 2 (VLM/OCR/action on clips + periodic summaries). Under load, degrade FPS before dropping P0 safety agents.
- **Alternatives considered**: Always-on VLM per frame (cost-prohibitive, high latency); hard-dropping cameras on overload (blind spots).
- **Reasoning**: Cuts Tier 1/2 compute by 70–90% on low-activity periods while protecting life-safety coverage.
- **Code/files affected**: `platform/services/ingest/`, `platform/services/orchestrator/`, `platform/services/inference_worker/`.
- **Consequences and risks**: Static scenes rely on periodic heartbeat frames (e.g., 30s) to catch slow-onset hazards.
- **Revisit trigger**: Hardware change to multi-GPU Triton cluster.
- **Source**: `docs/plan/02-architecture.md`, `docs/plan/11-scheduler.md`

## D-003 — Consolidated Postgres 16 Stack + Redis Streams Default
- **Date**: 2026-12-07
- **Phase**: Planning (Backfill)
- **Status**: accepted
- **Context**: Need single-node Docker Compose simplicity with a clean Kubernetes scale-out path.
- **Decision**: Use Python 3.12 (FastAPI/Pydantic v2), PostgreSQL 16 + TimescaleDB (registry + events), Redis 7 Streams (event bus behind `EventBus` interface, Kafka-swappable), and MinIO (S3 object store).
- **Alternatives considered**: Kafka + ClickHouse + Qdrant from Day 1 (excessive RAM/ops overhead for single-node MVP).
- **Reasoning**: Single-node stack runs comfortably on developer hardware while interfaces preserve K8s/Kafka/ClickHouse portability.
- **Code/files affected**: `deploy/docker-compose.yml`, `platform/libs/argus_common/`.
- **Consequences and risks**: Redis Streams has shorter practical retention than Kafka; mitigated by TimescaleDB persistence.
- **Revisit trigger**: >10k events/sec sustained or multi-AZ deployment (Phase 5).
- **Source**: `docs/plan/03-tech-stack.md`

## D-004 — Deterministic System-Generated Graph Edge Basis
- **Date**: 2026-12-07
- **Phase**: Planning (Backfill)
- **Status**: accepted
- **Context**: Operators need explainable, auditable entity relationships rather than LLM-invented connections.
- **Decision**: Every graph edge must record `observed_or_inferred`, `basis_type` (`spatial`, `temporal`, `interaction`, `agent_output`, `identity`), deterministic `basis` string, `source_system`, and clickable `clip_uri` + `frame_offset_ms`. LLMs never write edge bases post-hoc.
- **Alternatives considered**: LLM-generated knowledge graph triples directly from captions (ungrounded, prone to hallucination).
- **Reasoning**: Preserves forensic traceability and clear separation of detection vs. prediction.
- **Code/files affected**: `platform/libs/argus_common/schemas.py`, `platform/services/graph_builder/`.
- **Consequences and risks**: Graph builder schema validation rejects edges lacking `basis` or `clip_uri`.
- **Revisit trigger**: None (core invariant).
- **Source**: `docs/plan/05-data-model.md`, `docs/plan/12-graph-builder.md`

## D-005 — Licensing: Apache-2.0 Core + Per-Model SPDX Tracking
- **Date**: 2026-12-07
- **Phase**: Planning / OQ-2
- **Status**: accepted
- **Context**: Open-source platform must welcome commercial and community contributors while respecting third-party model weight licenses (e.g., AGPL-3.0 vs Apache-2.0).
- **Decision**: License platform code, skill, and declarative catalog under `Apache-2.0`. Track `license_spdx` and `commercial_use_allowed` per model in `catalog/models/models.yaml` and enforce via `ARGUS_LICENSE_POLICY`.
- **Alternatives considered**: AGPL-3.0 for platform (deters enterprise adoption); MIT (no explicit patent grant).
- **Reasoning**: Maximizes ecosystem reuse while preventing accidental copyleft/non-commercial weight contamination.
- **Code/files affected**: `LICENSE`, `catalog/models/models.yaml`, `platform/services/registry_sync/`.
- **Consequences and risks**: Maintainers must verify SPDX tags on every PR adding a model.
- **Revisit trigger**: Contributor legal review prior to Phase 6 public launch.
- **Source**: `docs/plan/17-open-source-and-governance.md`

## D-006 — Privacy & Safety Guardrails (Anonymous Tracks, No Protected Traits)
- **Date**: 2026-12-07
- **Phase**: Planning / OQ-5
- **Status**: accepted
- **Context**: Video analytics carries high ethical, legal (GDPR/BIPA), and misuse risks.
- **Decision**: Default to ephemeral anonymous per-camera track IDs; keep cross-camera Re-ID disabled (`reid_opt_in = false`, unimplemented in Phase 1); hard-reject agents inferring race, ethnicity, protected traits; flag emotion/facial-expression agents as `high_risk_flagged` and require observable posture/PPE/action alternatives.
- **Alternatives considered**: Enabling Re-ID or emotion labels by default (high legal/bias risk).
- **Reasoning**: Baked-in privacy-by-design protects operators and keeps community contributions safe.
- **Code/files affected**: `platform/services/registry_sync/`, `catalog/schemas/agent.schema.json`, `tests/`.
- **Consequences and risks**: Legitimate safety agents using posture/aggression must avoid blocked emotion/trait wording.
- **Revisit trigger**: Phase 4 opt-in RBAC-gated Re-ID implementation.
- **Source**: `docs/plan/16-security-privacy-ops.md`, `docs/plan/17-open-source-and-governance.md`

## D-007 — Declarative Untrusted-Input Model for Agents & Prompts
- **Date**: 2026-12-07
- **Phase**: Planning (Backfill)
- **Status**: accepted
- **Context**: Community contributors submit agent definitions and prompts, which must be treated as untrusted input.
- **Decision**: Community agents are purely declarative YAML + prompt templates validated against JSON Schema and prompt-injection/guardrail scanners; no arbitrary Python code execution from catalog YAML.
- **Alternatives considered**: Loading contributor `.py` plugin files dynamically (RCE risk).
- **Reasoning**: Eliminates arbitrary code execution in `registry_sync` and runtime workers.
- **Code/files affected**: `catalog/schemas/agent.schema.json`, `platform/services/registry_sync/`, `platform/services/inference_worker/prompt_builder.py`.
- **Consequences and risks**: Custom detection math beyond built-in detectors/rules requires core PRs or future sandboxed WASM runners.
- **Revisit trigger**: Post-MVP sandboxed custom operator runtime.
- **Source**: `docs/plan/09-agent-definition-spec.md`, `docs/plan/17-open-source-and-governance.md`

## D-008 — CPU-Only Hybrid Profile & Local-First VLM Interface (OQ-1, OQ-4, OQ-6)
- **Date**: 2026-12-07
- **Phase**: Phase 1 / Approved Open Questions
- **Status**: accepted
- **Context**: Current development hardware is CPU-only (OQ-1); VLM must be local-first without silent cloud egress (OQ-4); evaluation clips must be synthetic/CC0 with faces/plates blurred (OQ-6).
- **Decision**: Configure Tier 0 (OpenCV/NumPy motion gate) and Tier 1 (CPU-friendly OpenCV/ONNX motion+contour/HOG + ByteTrack-style IoU tracker) to run without GPU. Implement a real `VLMProvider` interface with a deterministic `MockVLMProvider` default and an opt-in HTTP/OpenAI-compatible local/cloud provider gated by `ARGUS_ALLOW_CLOUD_VLM=false`.
- **Alternatives considered**: Requiring PyTorch CUDA + 7B VLM weights in Phase 1 (fails on CPU-only machines and blocks offline CI).
- **Reasoning**: Guarantees full Phase 1 end-to-end execution on CPU while keeping GPU/VLM swap purely configuration-driven.
- **Code/files affected**: `platform/services/inference_worker/`, `platform/services/site_profiler/`, `evals/fixtures/`.
- **Consequences and risks**: CPU placeholder detector precision on real CCTV differs from GPU YOLO11; tracked clearly as CPU Phase 1 baseline.
- **Revisit trigger**: Phase 3 GPU hardware provisioning & YOLO11/Qwen2.5-VL weight benchmarking.
- **Source**: Approved OQ-1, OQ-4, OQ-6

## D-009 — Memgraph License Check Against Apache-2.0 Plan (OQ-3)
- **Date**: 2026-12-07
- **Phase**: Phase 1
- **Status**: accepted
- **Context**: OQ-3 requires verifying Memgraph's license against our Apache-2.0 plan before embedding it in `deploy/docker-compose.yml`.
- **Decision**: Keep Memgraph (`memgraph/memgraph:2.20`) in `deploy/docker-compose.yml` for self-hosted/internal evaluation deployments, using standard Bolt/openCypher (`neo4j` Python driver) so Neo4j Community or any Apache-2.0 openCypher engine can be swapped without code changes.
- **Alternatives considered**: Switching Compose default immediately to Neo4j Community (GPL-3.0, heavier JVM RAM footprint) or Apache AGE (lacks native Bolt driver ecosystem).
- **Reasoning**: Online verification confirms Memgraph Community Edition uses **BSL 1.1 (Business Source License 1.1)**, converting to **Apache-2.0** 4 years after release. BSL 1.1 is **not OSI-approved open source**, permits free internal business/self-hosted use, and restricts OEM redistribution or offering Memgraph as a managed DBaaS. Because Argus references Memgraph purely as an external containerized service over Bolt (not linked/redistributed inside our Apache-2.0 Python package), our Apache-2.0 repo remains clean, while commercial SaaS/OEM adopters must either obtain a Memgraph commercial license or swap `ARGUS_GRAPH_BACKEND` to Neo4j/Apache-2.0 alternative.
- **Unverified item**: Exact BSL 1.1 Change Date of pinned `memgraph/memgraph:2.20` tag was not inspected inside the container image because Docker daemon is offline.
- **Code/files affected**: `deploy/docker-compose.yml`, `README.md`, `platform/services/graph_builder/`.
- **Consequences and risks**: Users building a hosted SaaS product on Argus must note Memgraph Community's BSL-1.1 DBaaS restriction.
- **Revisit trigger**: If an OSI-approved Apache-2.0 high-performance openCypher container becomes standard, or if SaaS distribution is targeted.
- **Source**: Web verification + `docs/plan/03-tech-stack.md`

## D-010 — Docker Daemon Offline Blocker & Dual-Backend Adapter Strategy
- **Date**: 2026-12-07
- **Phase**: Phase 1
- **Status**: accepted
- **Context**: Running `docker info` in the workspace returned `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine` (Docker Desktop daemon is not started). Additionally, per autonomy rules, external host services cannot be modified.
- **Decision**:
  1. Write complete, pinned, healthchecked `deploy/docker-compose.yml` targeting PostgreSQL/TimescaleDB, Redis 7, MinIO, and Memgraph, and validate its syntax using `docker compose config` (which works offline without the daemon).
  2. Implement production async drivers (`redis.asyncio`, `psycopg`/`asyncpg`, `boto3`, `neo4j` Bolt) **AND** clean local/in-process fallback adapters (`InMemoryEventBus`, `SQLiteRegistryAndEventStore`, `LocalFileObjectStore`, `InMemoryGraphStore`) behind the exact same `argus_common` interfaces.
- **Alternatives considered**: Blocking Phase 1 completion waiting for Docker daemon; or mocking away service logic in tests.
- **Reasoning**: Allows the entire Phase 1 pipeline (ingest → orchestrator → Tier 0/1/2 → EventBus → Timescale/SQLite → MinIO/local S3 → AlertEngine → GraphBuilder → FastAPI Gateway/Query → React UI → E2E synthetic video demo) to execute real code and pass 100% of tests in CI and offline environments, while seamlessly targeting Docker Compose containers when `ARGUS_USE_INFRA=1` or Docker is running.
- **Code/files affected**: `deploy/docker-compose.yml`, `platform/libs/argus_common/`, `platform/services/*/`, `scripts/run_demo.py`.
- **Consequences and risks**: Live container-to-container networking (`docker compose up`) remains **unverified** in this environment until run on a host with a running Docker daemon.
- **Revisit trigger**: First execution on a host with Docker Desktop / Docker Engine running.
- **Source**: New in implementation (environment blocker)

## D-011 — Consolidate Gateway + Query API & Package Namespace (`argus_common` + `argus_services`)
- **Date**: 2026-12-07
- **Phase**: Phase 1
- **Status**: accepted
- **Context**: In Phase 1 single-node CPU deployment, running 8 separate Python HTTP servers complicates local one-command testing and demo startup, whereas the plan specifies clear service boundaries (`ingest`, `orchestrator`, `inference_worker`, `site_profiler`, `graph_builder`, `alert_engine`, `registry_sync`, `gateway`, `query_service`).
- **Decision**: Implement each service as an isolated module under `platform/services/<service>/` with strict boundary imports (communicating only through `argus_common` schemas, `EventBus`, and store interfaces), and expose both standalone entrypoints (`uvicorn` per service for Docker/K8s) AND a composed `argus-gateway` FastAPI app that mounts `query_service` routes (`/api/v1/query/...`, `/api/v1/graph/...`) and runs background pipeline workers cleanly in single-process demo mode.
- **Alternatives considered**: Spawning 8 OS subprocesses during pytest/demo (flaky port cleanup on Windows).
- **Reasoning**: Preserves clean microservice boundaries per `04-repo-structure.md` and `06-services.md` while making the Phase 1 demo and test suite fast, deterministic, and cross-platform (Windows/Linux).
- **Code/files affected**: `platform/services/gateway/`, `platform/services/query_service/`, `platform/services/*`.
- **Consequences and risks**: Inter-service network serialization bugs only surface in multi-container integration tests; mitigated by testing real JSON serialization across `EventBus` and Pydantic `model_validate_json`.
- **Revisit trigger**: Phase 5 distributed Kubernetes deployment.
- **Source**: Deviation/refinement of `docs/plan/04-repo-structure.md` & `docs/plan/06-services.md`

## D-012 — Phase 1 CPU Detector, Mock VLM/OCR, and MP4 Codec Choices
- **Date**: 2026-12-07
- **Phase**: Phase 1
- **Status**: accepted
- **Context**: Phase 1 requires running on CPU-only hardware (OQ-1) without downloading multi-GB GPU weights or requiring external APIs, while generating playable MP4 evidence clips and realistic pipeline events.
- **Decision**:
  1. Implement `CpuEntityDetector` using OpenCV HSV/contour/aspect-ratio heuristics + `IoUTracker` (ByteTrack-style per-camera IDs) as the Phase 1 CPU placeholder behind the Tier 1 interface.
  2. Implement `MockVLMProvider` behind `VLMProvider` (and a deterministic `paddleocr` crop-read stub) for Tier 2 and Site Profiler, while retaining `HttpVLMProvider` gated by `ARGUS_ALLOW_CLOUD_VLM=false`.
  3. Encode ring-buffer evidence clips with OpenCV `mp4v` codec for cross-platform `opencv-python-headless` compatibility without external FFmpeg binaries.
- **Alternatives considered**: Downloading ONNX YOLO11 + Qwen2.5-VL weights at setup time (fails offline/CPU constraints); shipping raw JPEG frames only (breaks MP4 clip contract).
- **Reasoning**: Exercises every service boundary, schema, trigger gate, alert dedup, and graph edge provenance path end-to-end on CPU in seconds.
- **Code/files affected**: `platform/services/inference_worker/detectors.py`, `platform/services/inference_worker/vlm_client.py`, `platform/services/inference_worker/worker.py`, `platform/services/ingest/pipeline.py`, `evals/fixtures/sample_video.py`.
- **Consequences and risks**: `CpuEntityDetector` uses synthetic color/contour cues rather than real-world COCO/PPE weights, and `mp4v` may not decode in all browser engines without H.264 transcode in Phase 2+.
- **Revisit trigger**: Phase 2/3 real RTSP/YOLO11/VLM integration.
- **Source**: Approved OQ-1, OQ-4, OQ-6

---

## Phase 2 Decisions

## D-013 — Git Initialization and Phase 1 Baseline Push
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 1 Pre-check)
- **Status**: accepted
- **Context**: `e:\ArgusAI` had no `.git` directory and `https://github.com/DeHoxX/ArgusAI` was empty at the start of Phase 2.
- **Decision**: Initialized `git` on branch `main`, added `origin` (`https://github.com/DeHoxX/ArgusAI`), excluded runtime data/videos/weights in `.gitignore`, committed Phase 1 (`1e8dea6`), and pushed to `origin/main`.
- **Alternatives considered**: Creating a separate branch (unnecessary on empty origin).
- **Reasoning**: Establishes clean commit history and verified remote synchronization before Phase 2 edits.
- **Code/files affected**: `.gitignore`, repository root.
- **Consequences and risks**: All subsequent Phase 2 items are committed as small conventional commits and pushed incrementally.
- **Revisit trigger**: None.
- **Source**: Phase 2 Git & Repository rules

## D-014 — Local-Only Embedded Stack (Supersedes D-003 and D-010)
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 1)
- **Status**: accepted (supersedes D-003, D-010)
- **Context**: Phase 2 mandates 100% local execution on Windows CPU with zero Docker containers, zero external services, and deletion of untestable infra adapters.
- **Decision**:
  1. Deleted `deploy/docker-compose.yml`, `deploy/init/postgres_init.sql`, and all Redis/MinIO/Memgraph/Postgres driver code (`RedisStreamsEventBus`, `MinIOObjectStore`, `CypherGraphStore`) and dependencies (`redis`, `boto3`, `neo4j`, `psycopg`).
  2. Implemented `SQLiteEventBus` (SQLite WAL mode with `bus_messages` + `bus_offsets`, consumer groups, `seek_group` replay, and `max_pending` backpressure) behind `EventBus`.
  3. Kept SQLite WAL for `StateStore` (with feed/site/time-range indexes) and added `DuckDB` (MIT license, Windows-native) in-process analytical SQL (`analytical_event_summary`) over SQLite.
- **Alternatives considered**: Keeping `docker-compose.yml` alongside untested infra adapters (violates prompt rule against keeping untested code paths); replacing SQLite entirely with DuckDB for OLTP writes (SQLite WAL handles concurrent multi-thread small row inserts and consumer offsets cleaner than DuckDB's single-writer lock).
- **Reasoning**: SQLite WAL + DuckDB provides zero-setup ACID durability, restart survival, and fast analytical aggregations in ~12 MB of wheels on Windows.
- **Code/files affected**: `pyproject.toml`, `.env.example`, `Makefile`, `README.md`, `platform/libs/argus_common/config.py`, `platform/libs/argus_common/bus.py`, `platform/libs/argus_common/storage.py`, `platform/services/gateway/app.py`.
- **Consequences and risks**: Single-node disk throughput bounds event write rate; re-adding Kafka/Postgres later only requires implementing the existing `EventBus` / `StateStore` interfaces.
- **Revisit trigger**: Future multi-node distributed deployment.
- **Source**: Phase 2 Global Constraint (supersedes `D-003`, `D-010`)

## D-015 — Embedded Graph Store: SQLite WAL + NetworkX (Supersedes D-009 Runtime)
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 1)
- **Status**: accepted (supersedes D-009 Compose runtime)
- **Context**: Needed an embedded graph store with Apache-2.0-compatible licensing, active maintenance, and native Windows Python 3.12 support.
- **Decision**: Evaluated `kuzu` vs `SQLite WAL + NetworkX`. Chose `EmbeddedGraphStore` combining SQLite WAL persistence (`graph_nodes`, `graph_edges` indexed tables) with `networkx.MultiDiGraph` (BSD-3-Clause) for fast k-hop neighborhood/path traversal.
- **Alternatives considered**: `kuzu` (`kuzudb/kuzu`, MIT license, Windows wheels exist for `v0.11.3`), rejected because the upstream repository was archived on 2025-10-10 with no future security/Python-C-API maintenance; community forks (`LadybugDB`, `Bighorn`) are nascent.
- **Reasoning**: `NetworkX` (`BSD-3-Clause`) + SQLite (`Public Domain`) are 100% Apache-2.0 compatible, pure Python/standard-library backed on Windows, actively maintained, and survive process restarts cleanly.
- **Code/files affected**: `platform/libs/argus_common/storage.py`, `platform/services/gateway/app.py`, `tests/unit/test_common_and_registry.py`.
- **Consequences and risks**: In-memory NetworkX copy assumes active graph fits in RAM (sufficient for thousands of nodes/edges per local site; old windows can be pruned by TTL).
- **Revisit trigger**: If an actively maintained Apache-2.0/MIT embedded openCypher C++ engine matures on Windows, or graph size exceeds RAM.
- **Source**: Phase 2 Local-Only Migration + web verification of `kuzudb/kuzu`

## D-016 — Local Vector Store: sqlite-vec with NumPy Fallback
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 1)
- **Status**: accepted
- **Context**: Need an embedded vector index for Phase 2 opt-in Re-ID and NL search without external Qdrant/pgvector servers.
- **Decision**: Added `LocalVectorStore` using `sqlite-vec` (`0.1.6`, dual MIT/Apache-2.0, pure C, Windows-supported) backed by SQLite WAL `vector_records` table and normalized float32 NumPy cosine similarity fallback if SQLite extension loading is restricted in a given Python build.
- **Alternatives considered**: `faiss-cpu` (MIT, larger C++ binary footprint and lacks transactional metadata storage in the same file).
- **Reasoning**: Dual MIT/Apache-2.0 license, tiny footprint, single SQLite file alongside metadata.
- **Code/files affected**: `pyproject.toml`, `platform/libs/argus_common/storage.py`.
- **Consequences and risks**: Exact cosine scan over BLOBs is O(N) when `sqlite-vec` virtual table isn't used directly; fast enough for <100k local entity vectors.
- **Revisit trigger**: >100k vectors per local node (switch search path to `faiss-cpu` IVF/HNSW).
- **Source**: Phase 2 Local-Only Migration + web verification

## D-017 — Permissive Apache-2.0 ONNX CPU Models & HuggingFace CDN DNS Fallback
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 2)
- **Status**: accepted
- **Context**: Need real ONNX Runtime CPU detection models with permissive licenses, checksum verification, and measured CPU FPS, while keeping AGPL-3.0 models disabled by default.
- **Decision**:
  1. Adopted Apache-2.0 OpenCV Zoo ONNX models from `github.com/opencv/opencv_zoo`:
     - `yolox-s-coco` (`yolox_s.onnx`, 35.86 MB, SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`, measured **5.49 FPS** on CPU).
     - `mediapipe-person-det` (`person_det.onnx`, 11.99 MB, SHA-256 `47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f`, measured **120.80 FPS** on CPU).
     - `mediapipe-pose` (`pose_mp.onnx`, 5.56 MB, SHA-256 `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f`, measured **91.02 FPS** on CPU).
  2. Flagged `yolo11n`, `yolo11s-ppe`, and `yolo11n-pose` (`AGPL-3.0`) with `enabled_by_default: false` and enforced rejection in `registry_sync` unless `allow_agpl_opt_in` is configured.
  3. Implemented `HybridCpuDetector` using `OnnxYoloxDetector` (`CPUExecutionProvider`) when `models_cache/yolox_s.onnx` is present, fused with `CpuEntityDetector` for fire/PPE cues and offline fallback.
- **Blocker & Fallback**: Initial attempt to fetch `yolox_nano.onnx` from `huggingface.co/hr16/yolox-onnx` failed at DNS resolution (`socket.gaierror: [Errno 11001]`) on the HuggingFace CDN redirect; switched to `github.com/opencv/opencv_zoo` raw releases which resolved and downloaded reliably.
- **Alternatives considered**: Ultralytics YOLO11 ONNX (AGPL-3.0 copyleft); training custom fire/PPE ONNX weights (out of Phase 2 scope).
- **Reasoning**: Full Apache-2.0 commercial compatibility, verified SHA-256 checksums, zero weights committed to git (`models_cache/` gitignored, fetched via `scripts/download_models.py`).
- **Code/files affected**: `catalog/models/models.yaml`, `scripts/download_models.py`, `catalog/agents/*.yaml`, `platform/services/registry_sync/sync.py`, `platform/services/inference_worker/detectors.py`, `platform/services/inference_worker/worker.py`.
- **Consequences and risks**: YOLOX-S runs at ~5.5 FPS on this CPU, requiring Tier 0 motion gating and scheduler FPS step-down when running many simultaneous feeds. Fire/PPE still rely on `CpuEntityDetector` heuristics until permissive fire/PPE ONNX weights are added.
- **Revisit trigger**: Phase 3 GPU/quantized INT8 fire & PPE ONNX model additions.
- **Source**: Phase 2 Item 2 + OpenCV Zoo verification

## D-018 — H.264 Evidence Transcoding (`imageio-ffmpeg`) & HTTP 206 Range Streaming
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 3)
- **Status**: accepted
- **Context**: Phase 1 `mp4v` (MPEG-4 Part 2) clips do not decode reliably in HTML5 `<video>` across Chromium/Edge browsers, and browsers require HTTP 206 `Range` requests for seeking/playback.
- **Decision**:
  1. Transcode flushed ring-buffer clips in `ClipRingBuffer.flush_mp4` to H.264 (`-c:v libx264 -pix_fmt yuv420p -movflags +faststart`) using the `ffmpeg` binary supplied by `imageio-ffmpeg` (`0.8.2`, `ffmpeg-win-x86_64-v9.0.2.exe`), with automatic fallback to `mp4v` if `ffmpeg` exits non-zero.
  2. Added HTTP 206 `Range` byte-range support on `/api/v1/evidence/clips`.
  3. Added an automated Playwright browser test (`tests/e2e/test_browser_playback.py`) using system Edge (`channel="msedge"`) since standalone Playwright browser binaries were not pre-downloaded.
- **Licensing Note**: `imageio-ffmpeg` Python wrapper is BSD-2-Clause, while its bundled `ffmpeg` build includes `libx264` (GPLv2+). Because Argus invokes `ffmpeg` out-of-process as a subprocess and does not bundle `ffmpeg.exe` inside the git repository, our Apache-2.0 source remains clean; binary distributors packaging Argus should swap in a system LGPL/OpenH264 ffmpeg if GPL subprocess bundling is undesirable.
- **Alternatives considered**: Shipping `ffmpeg` binary in git (violates no-large-binaries rule); Motion-JPEG streaming (breaks MP4 clip download/evidence spec).
- **Reasoning**: Verified H.264 playback directly inside Chromium/Edge `<video>` (`readyState >= 2`, `duration > 0`, `320x240`).
- **Code/files affected**: `platform/services/ingest/pipeline.py`, `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `tests/e2e/test_browser_playback.py`.
- **Consequences and risks**: Adds ~100ms subprocess transcode overhead per flushed evidence clip.
- **Revisit trigger**: Hardware NVENC or GStreamer/PyAV direct H.264 encoding in later phases.
- **Source**: Phase 2 Item 3 + `imageio-ffmpeg` license verification

## D-019 — Live Stream Ingest & Local HTTP MJPEG Test Harness
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 4)
- **Status**: accepted
- **Context**: Need live RTSP, webcam, and web-stream ingestion with exponential reconnect backoff, per-feed health tracking, and bounded frame-drop policy testable locally without Docker RTSP containers.
- **Decision**: Implemented `LiveStreamIngestor` + `BoundedFrameBuffer` + `FeedHealthStatus` supporting `web_stream` (HTTP multipart MJPEG via `httpx.stream`), `rtsp`, and `webcam` (via `cv2.VideoCapture`), exponential backoff (`base * 2**attempt`), and drop-oldest queue backpressure. Tested against a Python `ThreadingHTTPServer` MJPEG stream that injects 503 drops before streaming.
- **Alternatives considered**: Bundling `mediamtx` binary in repo (violates no-large-binaries / zero-external-service goal).
- **Reasoning**: 100% pure-Python test server verifies real TCP HTTP streaming, reconnect backoff sequence, health state transitions, and frame-drop metrics.
- **Code/files affected**: `platform/libs/argus_common/observability.py`, `platform/services/ingest/pipeline.py`, `platform/services/gateway/app.py`, `tests/unit/test_live_ingest.py`.
- **Consequences and risks**: Live RTSP transport is routed through OpenCV FFmpeg backend and verified structurally, while live stream reconnect behavior is verified via HTTP MJPEG in local CI.
- **Revisit trigger**: When testing against physical ONVIF/RTSP IP cameras.
- **Source**: Phase 2 Item 4

## D-020 — Expansion to 60 Guardrail-Validated Declarative Agents
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 5)
- **Status**: accepted
- **Context**: Phase 2 requires expanding the catalog from 10 to 40–60 declarative agents across all 10 categories per `08-agent-catalog.md`.
- **Decision**: Added 50 declarative agent YAMLs (#11–#60) across all 10 categories (`catalog/agents/<category>/<agent>.yaml`), bringing the catalog to 60 agents, each validated against `agent.schema.json`, bound to `Apache-2.0` models, paired with synthetic eval clip references (`evals/fixtures/clips_manifest.yaml`), and checked by `registry_sync` guardrails.
- **Alternatives considered**: Keeping only 10 agents or binding AGPL-3.0 models.
- **Reasoning**: Gives realistic coverage for capability skills, Sankey cross-industry reuse, and 42+ feed scheduling without violating Apache-2.0 licensing or ethical guardrails.
- **Code/files affected**: `catalog/agents/**/*.yaml`, `catalog/models/models.yaml`, `catalog/prompts/general-vlm-check/v1.0.0.md`, `evals/fixtures/clips_manifest.yaml`, `tests/unit/test_common_and_registry.py`, `tests/unit/test_consumers_and_api.py`.
- **Consequences and risks**: Agents #11–#60 beyond the core 10 rely on the shared Tier 1 ONNX/CPU detector, geometry rules, or MockVLM/OCR stubs until specialized per-task ONNX models are trained in future phases.
- **Revisit trigger**: Phase 3 specialized model bindings.
- **Source**: Phase 2 Item 5 & `docs/plan/08-agent-catalog.md`

## D-021 — Declarative Capability Skills, Workflow DAG Coordinator & Catalog Discovery
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 6)
- **Status**: accepted
- **Context**: Operators need high-level capability skills (bundling coordinated agents, workflow DAGs, and alert rules) alongside category browsing, without duplicating model runs.
- **Decision**: Added `capability-skill.schema.json`, all 8 planned capability skills under `catalog/capability-skills/*.yaml`, validation in `registry_sync`, deduplicated skill-vs-category resolution and `CapabilitySkillCoordinator` in `orchestrator/scheduler.py`, `GET /api/v1/catalog/capability-skills`, and a Capability Skills tab in `platform/ui/`.
- **Alternatives considered**: Hard-coding multi-agent pipelines in Python (breaks community extensibility).
- **Reasoning**: Declarative DAG workflows allow community-contributed skills to compose existing agents safely with automatic deduplication.
- **Code/files affected**: `catalog/schemas/capability-skill.schema.json`, `catalog/capability-skills/*.yaml`, `platform/services/registry_sync/sync.py`, `platform/services/orchestrator/scheduler.py`, `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `tests/unit/test_capability_skills.py`.
- **Consequences and risks**: Workflow condition expressions in Phase 2 use deterministic structured evaluator fields rather than arbitrary `eval()`.
- **Revisit trigger**: Complex multi-branch DAG conditions in later phases.
- **Source**: Phase 2 Item 6 & `docs/plan/07-capability-skills.md`

## D-022 — Deterministic Semantic Edges & Window-Coalescing Edge Merger
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 7)
- **Status**: accepted
- **Context**: Frame-level detection streams need semantic relationships (`OPERATING`, `CARRYING`, `HANDOVER`, `LEFT_BEHIND`) without LLM-fabricated bases and without blowing up graph edge count.
- **Decision**: Added deterministic interaction/temporal rules (`rule.interaction.operating.v1`, `rule.interaction.carrying.v1`, `rule.temporal.v1`) and a time-window coalescing edge merger (`merge_gap_sec=15.0`) in `GraphBuilder`, so consecutive detections within 15s merge into a single `[t_start, t_end]` edge.
- **Alternatives considered**: Emitting an edge per frame (causes N*FPS graph explosion); asking an LLM to summarize edges (violates deterministic basis rule `D-004`).
- **Reasoning**: Keeps graph concise at 42+ feed scale while preserving 100% deterministic `basis`, `source_system`, and `clip_uri`.
- **Code/files affected**: `platform/services/graph_builder/builder.py`, `tests/unit/test_semantic_graph.py`.
- **Consequences and risks**: Coalescing threshold assumes continuous interactions don't pause >15s; configurable per deployment.
- **Revisit trigger**: Multi-object tracking ID switches across long occlusions.
- **Source**: Phase 2 Item 7 & `docs/plan/12-graph-builder.md`

## D-023 — Opt-In Cross-Camera Re-ID (Disabled by Default, RBAC & Audit Gated)
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 8)
- **Status**: accepted
- **Context**: Cross-camera entity re-identification introduces heightened privacy risk and must stay off by default, opt-in per site, strictly marked `inferred` (`identity` basis), RBAC-gated, and audit-logged.
- **Decision**:
  1. Appearance embeddings (`compute_appearance_embedding`, 64-dim normalized HSV histogram behind `osnet-reid-local`) are extracted ONLY when `site.reid_opt_in == True` (default `False`).
  2. `GraphBuilder._link_reid_candidates` queries `LocalVectorStore` (`sqlite-vec`/NumPy) across other cameras at the same site and creates `:SAME_ENTITY_AS` edges always tagged `observed_or_inferred="inferred"` and `basis_type="identity"`.
  3. `/api/v1/graph/subgraph` strips `identity` edges unless `include_reid=true` AND caller holds `analyst_reid` or `admin` role, and logs `reid_edges_queried` + `reid_opt_in_changed` in `audit_log`.
- **Alternatives considered**: Running OSNet ONNX weights unconditionally on all feeds (violates privacy guardrail and wastes CPU).
- **Reasoning**: Zero biometric/appearance vector extraction occurs unless an admin explicitly opts a site in.
- **Code/files affected**: `platform/services/inference_worker/detectors.py`, `platform/services/inference_worker/worker.py`, `platform/services/graph_builder/builder.py`, `platform/services/query_service/router.py`, `platform/services/gateway/app.py`, `tests/unit/test_reid_opt_in.py`.
- **Consequences and risks**: Color-histogram embedding is lighting-sensitive compared to deep OSNet weights; acceptable for local opt-in placeholder.
- **Revisit trigger**: Adding Apache-2.0 deep Re-ID ONNX model weights in Phase 3.
- **Source**: Phase 2 Item 8 & Approved OQ-5

## D-024 — Grounded NL Query Over Events & Graph With Prediction Separation
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 9)
- **Status**: accepted
- **Context**: Operators ask natural-language questions over events and graph relationships and need clickable citations without hallucinated answers or conflated predictions.
- **Decision**: Upgraded `/api/v1/query/nl` to query both SQLite events and `EmbeddedGraphStore` edges, synthesize prose via the configurable `VLMProvider.answer_nl_query` interface, separate `detections` from `predictions` (`[PREDICTION — Unverified Forecast]`), and return direct `/api/v1/evidence/clips?uri=...` links + graph bases. Added NL Query tab in `platform/ui/`.
- **Alternatives considered**: Letting an LLM write raw SQL/Cypher unchecked (injection/empty-result fragility in Phase 2).
- **Reasoning**: Deterministic event + graph retrieval paired with configurable VLM phrasing ensures zero fabricated citations.
- **Code/files affected**: `platform/services/inference_worker/vlm_client.py`, `platform/services/query_service/router.py`, `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `tests/unit/test_nl_query.py`.
- **Consequences and risks**: Keyword token retrieval relies on matching event types, feeds, zones, or graph labels; embedding-based retrieval via `LocalVectorStore` can augment it later.
- **Revisit trigger**: Phase 3 semantic vector retrieval over shift summaries.
- **Source**: Phase 2 Item 9

## D-025 — Cross-Industry Reuse Sankey API & Pure-SVG UI Flow
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 10)
- **Status**: accepted
- **Context**: Users need to see how the 60 declarative agents across 10 categories are reused across industries.
- **Decision**: Added `GET /api/v1/catalog/sankey` computing `Industries -> Categories -> Agents` nodes, weighted links, and `reuse_summary[]` directly from `compatibility.supported_industries`, paired with a zero-dependency responsive SVG Sankey flow + table in `platform/ui/`.
- **Alternatives considered**: Adding `d3-sankey` + `@types/d3-sankey` (extra bundle weight for a straightforward 3-column flow).
- **Reasoning**: Zero new JS dependencies, builds cleanly in TypeScript strict mode, and stays driven 100% by the declarative catalog.
- **Code/files affected**: `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `tests/unit/test_sankey_catalog.py`.
- **Consequences and risks**: Column 3 displays top 18 reused agents in the SVG to keep height legible while the table lists full reuse counts.
- **Revisit trigger**: If interactive pan/zoom across all 200 agents inside the Sankey diagram is requested later.
- **Source**: Phase 2 Item 10 & `docs/plan/14-ui-ux.md`

## D-026 — Hardened Scheduler: RAM Budgets, LRU Eviction, Batching & Hysteresis
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 11)
- **Status**: accepted
- **Context**: Running multiple ONNX models across 42+ feeds on CPU requires strict RAM budgeting, P0 pinning, cross-feed batching, and hysteresis against oscillation.
- **Decision**: Added `ModelResidencyManager` (enforces `cpu_ram_budget_mb`, pins `priority <= 10` safety models, evicts LRU unpinned models), `build_cross_feed_batches` (`max_batch_size` grouping by `(model_id, tier)`), hysteresis recovery (1 degrade level per check), and Prometheus metrics (`argus_scheduler_ram_used_mb`, `argus_scheduler_queue_depth`, `argus_model_evictions_total`, `argus_inference_batch_size`).
- **Alternatives considered**: Stateless per-frame scheduling (causes thrashing and unbounded RAM growth).
- **Reasoning**: Bounds peak RSS on CPU machines while guaranteeing life-safety models remain resident and never blocking `SQLiteEventBus`.
- **Code/files affected**: `platform/libs/argus_common/observability.py`, `platform/services/orchestrator/scheduler.py`, `tests/unit/test_scheduler_hardening.py`.
- **Consequences and risks**: Batching across feeds assumes uniform input resolution per `model_id` (satisfied by 640x640 letterbox in YOLOX).
- **Revisit trigger**: Adding GPU VRAM tracking when CUDA workers are enabled.
- **Source**: Phase 2 Item 11 & `docs/plan/11-scheduler.md`

## D-027 — JWT RBAC, AES-256-GCM Credential Encryption, and Signed Catalog Loading
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 12)
- **Status**: accepted
- **Context**: Gateway routes, stored RTSP credentials, and community catalog files require authentication, least-privilege RBAC, encryption at rest, audit logging, and tamper verification.
- **Decision**:
  1. Enabled `ARGUS_AUTH_ENABLED=true` by default; `AuthManager` issues/verifies HS256 JWTs for roles `viewer`, `operator`, `analyst`, `analyst_reid`, `admin`, enforcing RBAC across all `/api/v1/*` routes and supporting `?token=` for HTML5 `<video>` streaming.
  2. `CredentialCipher` encrypts `feeds.source_uri` using AES-256-GCM before SQLite persistence (key sourced from `ARGUS_ENCRYPTION_KEY` or local 0600 keyfile under `.argus_data/`, never committed) and redacts embedded credentials on API responses.
  3. Added HMAC-SHA256 catalog manifest signing/verification (`sign_catalog_manifest` / `verify_catalog_manifest`) in `registry_sync`.
  4. Logged token issuance, rejected auth, RBAC denials, Re-ID config/queries, feed creations, and catalog signature rejections in `audit_log`.
- **Alternatives considered**: OS keyring (`keyring` package) exclusively (can fail headless on CI/Windows sessions without interactive credential manager; keyfile + env var fallback is deterministic and testable everywhere, while `ARGUS_ENCRYPTION_KEY` can still be fed from any keyring/secret manager).
- **Reasoning**: Zero unauthenticated API access, encrypted RTSP secrets at rest, and verifiable catalog integrity.
- **Code/files affected**: `platform/libs/argus_common/security.py`, `platform/libs/argus_common/config.py`, `platform/services/gateway/app.py`, `platform/services/query_service/router.py`, `platform/services/registry_sync/sync.py`, `platform/ui/src/App.tsx`, `tests/unit/test_security.py`.
- **Consequences and risks**: `/api/v1/auth/login` uses local role selection for demo usability; production deployment should integrate OIDC/password verification in front of `AuthManager.issue_token`.
- **Revisit trigger**: Multi-user OIDC / enterprise SSO integration.
- **Source**: Phase 2 Item 12 & `docs/plan/16-security-privacy-ops.md`



## D-028 — Site Profiler Multi-Sample Windows and Scene-Shift Re-Check
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 13)
- **Status**: accepted
- **Context**: Single-shot profiling at onboarding misses temporal variations and camera repositioning/scene repurposing.
- **Decision**: Added `SceneShiftDetector` (HSV histogram Bhattacharyya distance against per-feed baseline) and `sample_multi_window_frames` in `SiteProfilerService` (6 evenly spaced timestamps recorded in `vote_summary["sample_timestamps_sec"]`, automatic `check_scene_shift_and_reprofile` appending `trigger="scene_shift"` audits while maintaining per-feed latest-vote aggregation), plus `POST /api/v1/feeds/{feed_id}/reprofile`.
- **Alternatives considered**: Fixed periodic full-VLM polling every minute regardless of scene change (wasteful compute and redundant audits).
- **Reasoning**: Zero-cost CPU histogram drift check triggers VLM re-evaluation only when lighting/camera view meaningfully changes, preserving auditability.
- **Code/files affected**: `platform/services/ingest/pipeline.py`, `platform/services/site_profiler/profiler.py`, `platform/services/gateway/app.py`, `tests/unit/test_site_profiler_upgrade.py`.
- **Consequences and risks**: Extreme sudden day/night exposure shifts may cross `0.35` threshold and trigger a benign re-profile audit; acceptable and debounced via baseline refresh.
- **Revisit trigger**: Night-mode IR camera profiles if false re-profiling spikes during dusk/dawn.
- **Source**: Phase 2 Item 13 & `docs/plan/13-site-profiler.md`

## D-029 — Local 42-Feed Soak & Load Benchmark
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 14)
- **Status**: accepted
- **Context**: Need verified local CPU-only resource, throughput, backlog, and query latency measurements across 42 simultaneous feeds without Docker.
- **Decision**: Added `evals/benchmarks/soak_42_feeds.py` and `tests/unit/test_soak_smoke.py` running 42 multi-site feeds across 2 cycles through `SiteProfilerService`, `AgentResolver`, `ComputeScheduler` (1536 MB RAM budget, batch size 8, simulated lag pulse `[0 -> 3 -> 2]` hysteresis test), `Tier0MotionGate`, `InferencePipelineWorker` (ONNX YOLOX-s CPU + IoUTracker + MockVLM + H.264 clip transcode), `SQLiteEventBus`, `EventStoreWriter`, `AlertEngine`, `GraphBuilder`, and authenticated Gateway `/api/v1/graph/subgraph` + `/api/v1/query/nl`.
- **Measured 42-Feed Run Results** (`uv run python evals/benchmarks/soak_42_feeds.py --feeds 42 --cycles 2 --frames 20`):
  - Duration: `153.56 s` | Frames processed: `840` (`5.47` aggregate FPS, `0.13` effective FPS/feed including H.264 clip encoding)
  - Events emitted: `1827` (`11.9` events/s) | Alerts: `280` | End-to-alert wave latency: p50 `1802.70 ms`, p95 `2160.55 ms`
  - Bus lag after drain (`cg-event-store`, `cg-alert-engine`, `cg-graph-builder`): `0` pending across `1736` raw messages
  - Graph: `567` nodes, `539` edges | Subgraph query: p50 `6.76 ms`, p95 `9.13 ms` | NL query: `25.32 ms`
  - Compute (8 logical CPUs): normalized CPU avg `46.3%`, peak `49.4%` (`370.3%`/`395.5%` process-total); RAM RSS start `165.32 MB`, end `300.68 MB` (bounded within `1536 MB` budget)
- **Alternatives considered**: Benchmarking synthetic event injection without real OpenCV/ONNX/H.264 decode+encode (would overstate FPS and hide real ffmpeg/ONNX overhead).
- **Reasoning**: Single-process SQLite WAL + NetworkX + ONNX CPU stays under 305 MB RSS and ~49% CPU across 42 feeds with sub-10ms graph queries and zero bus backlog; main CPU bottleneck is per-clip synchronous `ffmpeg` H.264 transcoding.
- **Code/files affected**: `evals/benchmarks/soak_42_feeds.py`, `tests/unit/test_soak_smoke.py`.
- **Consequences and risks**: Scaling 42+ feeds to continuous >=2 FPS realtime will benefit from async clip encoding worker pool or multi-process worker sharding in Phase 3.
- **Revisit trigger**: Phase 3 distributed/multi-worker ONNX execution or hardware video encoding.
- **Source**: Phase 2 Item 14

## D-030 — Synthetic Evaluation Harness and Clean-Clone Documentation
- **Date**: 2026-12-07
- **Phase**: Phase 2 (Item 15)
- **Status**: accepted
- **Context**: Need an automated one-command evaluation harness measuring per-agent accuracy, false-alarm rate, and 100% graph edge provenance coverage alongside clean-clone local documentation.
- **Decision**: Added tailored synthetic clip generation (`generate_eval_clip` in `evals/fixtures/sample_video.py`), `scripts/run_eval.py` (executable via `uv run python scripts/run_eval.py` or `make eval`), `tests/unit/test_eval_harness.py`, and fixed missing `retail-aisle` compatibility in `catalog/agents/crowd-behavior-public/abandoned-object-detector.yaml` discovered by the harness.
- **Measured Eval Run Results** (`uv run python scripts/run_eval.py` over all 6 `clips_manifest.yaml` synthetic clips with `MockVLMProvider`):
  - Precision: `1.0` | Recall: `1.0` | F1: `1.0` (`12 TP`, `0 FP`, `0 FN`)
  - False Alarm Rate (`eval-synth-safe-01` + absent hazard classes): `0.0`
  - Graph Provenance Coverage: `1.0` (`17/17` edges verified with non-empty `basis`, valid `basis_type`, `source_system`, and HTTP 200 playable evidence clip)
- **Alternatives considered**: Curating non-synthetic copyrighted CCTV clips in git (prohibited by OQ-6 privacy/copyright rules and bloated repo size).
- **Reasoning**: Deterministic synthetic fixtures verify pipeline precision/recall, false-alarm suppression, agent resolution rules, and graph provenance cleanly without committing binary media assets.
- **Code/files affected**: `evals/fixtures/sample_video.py`, `catalog/agents/crowd-behavior-public/abandoned-object-detector.yaml`, `scripts/run_eval.py`, `tests/unit/test_eval_harness.py`, `README.md`, `Makefile`.
- **Consequences and risks**: Synthetic colors/shapes do not replace domain-real CCTV generalization testing; live RTSP/MJPEG validation against real optical footage remains deferred to Phase 3 field evaluations.
- **Revisit trigger**: Phase 3 privacy-redacted real optical evaluation clip contribution.
- **Source**: Phase 2 Item 15 & `docs/plan/15-evals-testing.md`

## D-031 — Local VLM Hardware Profiling, Resilient Fallback & Status Visibility (Stage A1)
- **Date**: 2026-12-07
- **Phase**: Phase 2.5 (Stage A1)
- **Status**: accepted
- **Context**: Needed a local OpenAI-compatible VLM integration (`HttpVLMProvider`) tuned to host RAM/CPU headroom, explicit manual setup instructions without silent installs, automatic health-check fallback to `MockVLMProvider`, and visible `VLM: mock` vs `VLM: real` indicator in API and UI.
- **Hardware & License Assessment (Observed via `scripts/setup_local_vlm.py --verify`)**:
  - Host CPU: `Intel64 Family 6 Model 165 Stepping 2, GenuineIntel` (4 physical / 8 logical cores).
  - Host RAM: `7.84 GB` total, `1.05–1.20 GB` free during session.
  - Binary check: `ollama` `0.40.18` installed (`C:\Users\chief\AppData\Local\Programs\Ollama\ollama.EXE`), `llama-server` not installed. Probing `http://127.0.0.1:11434/v1/models` returned `Endpoint unavailable: timed out` in `2277.91 ms` (local Ollama daemon not running / failed to start instance).
  - Model license & sizing verified:
    - `moondream:v2` (Apache-2.0; Ollama download ~1.7 GB, requires ~2.8 GB free RAM with headroom).
    - `qwen2.5vl:3b` (Apache-2.0; Ollama download ~3.2 GB Q4_K_M, requires ~6.0 GB free RAM with headroom).
    - `smolvlm2` (Apache-2.0; HuggingFace SmolVLM community Ollama builds ~1.1 GB, ~2.4 GB RAM).
  - Decision for this host: Because `1.05–1.20 GB` free RAM leaves insufficient headroom (`< 2.8 GB`) and no VLM daemon is running, `ARGUS_VLM_PROVIDER=mock` remains the default, while `ResilientVLMProvider` provides instant auto-fallback to `MockVLMProvider` whenever `local_http` is enabled but unreachable.
- **Decision**: Upgraded `HttpVLMProvider` to send base64 image frames over OpenAI-compatible `/v1/chat/completions` for `classify_site_feed`, `verify_incident` (Tier 2 triggered clips only with cooldown), and `answer_nl_query`; wrapped providers in `ResilientVLMProvider` exposing `/api/v1/vlm/status`, `/status`, `/readyz`, and header pill `VLM: mock | real` in `App.tsx`; added `scripts/setup_local_vlm.py` (no silent installs).
- **Alternatives considered**: Pulling or starting Ollama silently inside Argus startup (violates explicit consent and would exhaust free RAM on 8 GB hosts).
- **Reasoning**: Zero risk of host OOM/hangs, works out of the box with `MockVLMProvider`, and transitions seamlessly to `moondream:v2` or `qwen2.5vl:3b` when a user runs `ollama serve`.
- **Code/files affected**: `platform/libs/argus_common/config.py`, `catalog/models/models.yaml`, `platform/services/inference_worker/vlm_client.py`, `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `scripts/setup_local_vlm.py`, `tests/unit/test_vlm_integration.py`.
- **Consequences and risks**: Live quantized VLM latency on this host's Intel 4-core CPU could not be measured directly because free RAM (`1.05 GB`) could not host Ollama inference; verified HTTP round-trip, image serialization, JSON extraction, and outage fallback via local `ThreadingHTTPServer` OpenAI mock.
- **Revisit trigger**: Running on a host with >= 12 GB RAM or starting `ollama serve` with `moondream:v2`.
- **Source**: Phase 2.5 Stage A1

## D-032 — Honest Agent Maturity Classification and Specialized-Weight Audit (Stage A2)
- **Date**: 2026-12-07
- **Phase**: Phase 2.5 (Stage A2)
- **Status**: accepted
- **Context**: All 60 catalog agents previously looked uniformly runnable even though only core Tier 1 ONNX/geometry detectors are actually implemented and Apache-2.0 dedicated fire/smoke, PPE, and fall ONNX weights are not bundled.
- **Weight & License Audit Findings**:
  - Verified OpenCV Zoo (`github.com/opencv/opencv_zoo`) offers Apache-2.0 general object (`yolox-s-coco`), person (`mediapipe-person-det`), and pose (`mediapipe-pose`) ONNX weights, but does NOT publish domain-specific fire/smoke, industrial PPE, or fall-classification ONNX weights.
  - Community MIT/Apache-2.0 ONNX exports discovered via search (`fiacecson20/cctv-ai-fire-smoke`, `prithivMLmods/Fire-Detection-Engine-ONNX`) are hosted on `huggingface.co`, whose CDN redirect DNS fails to resolve in this offline/restricted network environment (`D-017`), preventing binary verification or download; YOLOv11 PPE/fire alternatives remain AGPL-3.0 (`yolo11n-fire-smoke` marked `enabled_by_default: false`).
  - Therefore, fire, smoke, PPE, fall, and OCR agents are classified `vlm_dependent` (and rebound off `yolo11n-fire-smoke` to `moondream-v2` / `cpu-hog-motion`), while unimplemented specs are `experimental` and disabled by default.
- **Decision**: Added required `maturity` (`real_detector`, `vlm_dependent`, `experimental`) to `catalog/schemas/agent.schema.json` and `execution.enabled_by_default`; audited and tagged all 60 YAMLs (`5 real_detector`, `14 vlm_dependent`, `41 experimental` disabled by default); enforced skipping `experimental` in `AgentResolver.resolve_for_feed` unless `include_experimental=True`; exposed `maturity` & `maturity_counts` across `/api/v1/catalog/agents`, `/api/v1/catalog/capability-skills`, `/api/v1/catalog/sankey`, and the UI Sankey/Catalog views.
- **Alternatives considered**: Labeling color-threshold fallbacks as `real_detector` (misleading for real CCTV accuracy).
- **Reasoning**: Gives users and contributors exact transparency on what runs real ONNX/geometry detectors today versus what depends on VLM verification or remains prompt-only experimental.
- **Code/files affected**: `catalog/schemas/agent.schema.json`, `catalog/models/models.yaml`, `catalog/agents/**/*.yaml`, `platform/services/orchestrator/scheduler.py`, `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `tests/unit/test_agent_maturity.py`.
- **Consequences and risks**: `AgentResolver` schedules only the 19 enabled (`real_detector` + `vlm_dependent`) agents by default; contributors wanting to test experimental specs must pass `include_experimental=True` or graduate them with permissive weights and evals.
- **Revisit trigger**: When verified Apache-2.0/MIT fire, PPE, or fall ONNX weights are cached and evaluated on real optical clips.
- **Source**: Phase 2.5 Stage A2

## D-033 — Private Real-Clip Intake Workflow and Local Scorecard (Stage A3)
- **Date**: 2026-12-07
- **Phase**: Phase 2.5 (Stage A3)
- **Status**: accepted
- **Context**: Needed a workflow for evaluating user-supplied real optical clips safely without ever committing private footage or fabricated metrics, while clearly separating synthetic pipeline checks from empirical accuracy.
- **Decision**: Added gitignored `evals/real_clips/` and `evals/agent_scorecard.json`; implemented `scripts/eval_real_clips.py` (processes clips -> emits CSV + interactive self-contained HTML review sheet with CSV download; `--score` computes per-agent precision/recall into `evals/agent_scorecard.json`). Updated `README.md` to document exact usage and clarify that `scripts/run_eval.py` synthetic `precision=1.0` metrics verify pipeline wiring rather than real CCTV accuracy.
- **Empty-Folder Observation**: Executing `uv run python scripts/eval_real_clips.py` on this repository returned `{"status": "empty", "clips_found": 0}` as expected; zero real-clip scores were fabricated.
- **Alternatives considered**: Bundling sample public webcams/CCTV frames inside git (risks PII/copyright exposure and confuses synthetic benchmarks with empirical calibration).
- **Reasoning**: Keeps real customer footage, verdicts, and calibration scorecards strictly local and privacy-preserving while offering one-command review tooling.
- **Code/files affected**: `.gitignore`, `evals/real_clips/.gitkeep`, `scripts/eval_real_clips.py`, `tests/unit/test_real_clip_intake.py`, `README.md`.
- **Consequences and risks**: Real-world per-agent accuracy awaits operator feedback on `evals/real_clips/`.
- **Revisit trigger**: Adding pre-blurred CC0 optical benchmarks or VLM calibration datasets.
- **Source**: Phase 2.5 Stage A3

## D-034 — Async Bounded H.264 Clip Encoder Pool & Before/After 42-Feed Soak (Stage A4)
- **Date**: 2026-12-07
- **Phase**: Phase 2.5 (Stage A4)
- **Status**: accepted
- **Context**: Synchronous `subprocess.run(ffmpeg ...)` inside `InferencePipelineWorker` coupled clip transcoding directly to detection and alerting latency.
- **Decision**: Added `AsyncClipEncoderPool(max_workers=4, max_queue=64)` in `platform/services/ingest/pipeline.py` (snapshots frames, writes JPEG keyframe in ~1 ms, enforces bounded backpressure via `BoundedSemaphore`, drops gracefully with `argus_clip_encode_dropped_total`, isolates `ffmpeg` failures with `argus_clip_encode_failed_total`, exposes `wait_for_uri` for on-demand playback); wired into `InferencePipelineWorker`, `ArgusRuntime`, and Gateway `/api/v1/evidence/clips` + `/status`.
- **Before vs After 42-Feed Soak Comparison** (`42 feeds × 2 cycles × 20 frames`):
  - **Before (`D-029`)**: `duration=153.56s`, `aggregate_fps=5.47`, `effective_fps_per_feed=0.13`, `event_rate=11.9/s`, `alert_latency_p50=1802.70 ms`, `p95=2160.55 ms`, `query_p95=9.13 ms`, `cpu_norm_avg=46.3%`, `rss_end=300.68 MB`, `bus_pending=0`.
  - **After (`D-034`)**: `duration=151.04s`, `aggregate_fps=5.56`, `effective_fps_per_feed=0.132`, `event_rate=12.1/s`, `alert_latency_p50=1754.16 ms`, `p95=1930.85 ms` (`-229.7 ms`), `query_p95=7.49 ms`, `cpu_norm_avg=48.7%` (peak `50.9%`), `rss_end=301.96 MB`, `bus_pending=0`, `clip_encoder_metrics={submitted: 84, completed: 84, dropped: 0, failed: 0}`, `clip_encoder_drain_sec=0.0`.
- **Honest CPU Limit Observed**: Removing synchronous `ffmpeg` from the hot path reduced tail wave alert latency (`-230 ms`) and eliminated clip-encode failures from blocking events, while revealing the dominant CPU bottleneck: sequential `yolox-s-coco` (640×640 ONNX Runtime CPU inference at ~6.3 FPS = ~160 ms/frame) caps 42 simultaneous feeds at `5.56` aggregate FPS (`0.132` effective FPS/feed) on this 4-core/8-thread host.
- **Alternatives considered**: Multiprocessing with pickled raw NumPy frame IPC per clip (high serialization copy overhead on Windows spawn compared to `ThreadPoolExecutor` launching parallel external `ffmpeg` OS processes without GIL contention).
- **Reasoning**: Decouples I/O/transcode crashes and queue stalls from detection/alerts cleanly while quantifying the true ONNX CPU compute bound.
- **Code/files affected**: `platform/libs/argus_common/observability.py`, `platform/libs/argus_common/storage.py`, `platform/services/ingest/pipeline.py`, `platform/services/inference_worker/worker.py`, `platform/services/gateway/app.py`, `evals/benchmarks/soak_42_feeds.py`, `tests/unit/test_async_clip_encoder.py`.
- **Consequences and risks**: If a clip is dropped under extreme encode queue saturation (`max_queue=64`), alerts and JPEG keyframes still emit while `/api/v1/evidence/clips` returns 404 for the dropped MP4.
- **Revisit trigger**: Adding true cross-feed ONNX batch tensor execution (`N×3×640×640`) or lightweight `mediapipe-person-det` (`123 FPS`) cascade before YOLOX.
- **Source**: Phase 2.5 Stage A4

## D-035 — Real Local Password Accounts (Argon2id), Rate Limiting & Refresh Rotation (Stage A5)
- **Date**: 2026-12-07
- **Phase**: Phase 2.5 (Stage A5)
- **Status**: accepted
- **Context**: Role-pick `/api/v1/auth/login` allowed unauthenticated callers to mint any RBAC role without credentials.
- **Decision**:
  1. Added `argon2-cffi` (MIT license, Argon2id) password hashing (`hash_password` requiring >=8 chars, `verify_password`) persisted in SQLite `users` table alongside `refresh_tokens` revocation tracking.
  2. Replaced role-pick login with `LoginRequest(username, password)`; added first-run CLI `scripts/init_admin.py` (interactive `getpass` prompt, zero default passwords in repo) and single-use `POST /api/v1/auth/bootstrap-admin` (locked with `409 Conflict` once `count_users() > 0`).
  3. Added sliding-window `LoginRateLimiter` (`429 Too Many Requests` + `Retry-After` after 5 failed attempts in 60s), short-lived access JWTs (`900s`) + rotating `POST /api/v1/auth/refresh` (`86400s`, old JTI revoked), `POST /api/v1/auth/logout`, and admin-only `POST /api/v1/auth/users`.
  4. Replaced UI role selector with real First-Run Admin Setup / Sign In form + Sign Out control; updated Playwright E2E to test interactive UI auth before clip playback.
- **Alternatives considered**: `bcrypt` (72-byte input truncation limit vs Argon2id memory-hard resistance).
- **Reasoning**: Eliminates privilege-escalation role spoofing while keeping setup one-command for solo local operators.
- **Code/files affected**: `pyproject.toml`, `platform/libs/argus_common/security.py`, `platform/libs/argus_common/storage.py`, `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `scripts/init_admin.py`, `README.md`, `tests/unit/test_security.py`, `tests/e2e/test_browser_playback.py`, API test helpers.
- **Consequences and risks**: Login rate-limit state is in-memory per Gateway process; acceptable for single-node local deployment.
- **Revisit trigger**: Multi-worker deployment or external OIDC/SSO enterprise IdP integration.
- **Source**: Phase 2.5 Stage A5

## D-036 — Stage A Clean-Clone Verification and README Gap Fix (Stage A6 / Gate)
- **Date**: 2026-12-07
- **Phase**: Phase 2.5 (Stage A6 Gate)
- **Status**: accepted
- **Context**: Required end-to-end clean-clone verification from `origin` following `README.md` strictly before entering Stage B (Phase 3 public release).
- **Clean-Clone Observations** (fresh clone into `%TEMP%\argus_clean_clone_20261207124958`):
  - `uv sync --extra dev`: 56 packages installed cleanly in `1.82s`.
  - `cd platform/ui && npm install && npm run build`: 69 packages installed in `5s`, UI compiled cleanly in `2.35s`.
  - `uv run ruff check platform tests scripts evals`: `All checks passed!`.
  - `uv run pytest -v`: **`47 passed, 1 skipped` in 83.66s**. The 1 skipped case (`test_onnx_yolox_cpu_detector_and_checksum`) skipped because `models_cache/yolox_s.onnx` is gitignored and `README.md` omitted the optional `uv run python scripts/download_models.py --benchmark` step.
  - `uv run python scripts/run_demo.py`: succeeded (`site-wh-demo`, `warehousing-logistics`, `5` feeds, `60` agents, `157` events, `25` alerts, `47` graph nodes, `52` edges).
- **Decision**: Added optional `scripts/download_models.py --benchmark` documentation directly to `README.md` Quick Start and noted clean fallback when `models_cache/` is absent.
- **Alternatives considered**: Bundling 40 MB+ binary `.onnx` files in git (prohibited by weight/repo hygiene policy).
- **Reasoning**: Makes the clean-clone experience completely transparent and matches actual clean-clone test behavior.
- **Code/files affected**: `README.md`, `docs/decisions.md`.
- **Consequences and risks**: Re-validated clean clone works end-to-end zero-Docker on Windows CPU.
- **Revisit trigger**: Stage B final clean-clone verification (B5).
- **Source**: Phase 2.5 Stage A6 Gate

## D-037 — Antigravity & Agent Skills Packaging (Stage B1)
- **Date**: 2026-12-07
- **Phase**: Phase 3 (Stage B1)
- **Status**: accepted
- **Context**: Needed to package Argus as an open-source, progressively disclosed `SKILL.md` bundle portable across Antigravity workspace discovery and Claude Agent Skills, while keeping the long-running Python/React video platform decoupled from agent context (`D-001`).
- **Format Verification & Unverified Limits**:
  - Verified Antigravity workspace discovery (`.agents/skills/<name>/SKILL.md`, `SKILL.md` frontmatter `name`+`description`, `references/`, `scripts/`, `examples/`) from installed `agy-customizations/SKILL.md` and `docs/skills.md`.
  - Verified Claude/Anthropic Agent Skills conventions (`name` <= 64 lowercase hyphenated matching folder name, `description` <= 1024 without XML tags, `<= 500` lines / `<= 5000` tokens progressive disclosure) via documentation lookup.
  - **Unverified item**: Live Antigravity host IDE re-indexing of `.agents/skills/argus-video-intelligence/` cannot be triggered directly from inside this sandboxed agent turn; workspace structure and standalone skill directory copying are verified locally by `validate_skill.py` and unit tests.
- **Decision**: Packaged the skill at `.agents/skills/argus-video-intelligence/` with concise `SKILL.md`, honest capability/throughput tables, `references/`, `scripts/validate_skill.py`, `scripts/argus_skill_cli.py`, `templates/`, bundled `schemas/`, and `examples/sample-safe-forklift-agent.yaml`; added automated validation tests in `tests/unit/test_skill_package.py`.
- **Alternatives considered**: Putting all documentation and catalog schemas inline inside root `SKILL.md` (violates progressive disclosure and bloats context tokens).
- **Reasoning**: Workspace path `.agents/skills/` is auto-discovered by Antigravity on clone, and bundled relative schemas/templates allow copying directly into `~/.gemini/config/` or `~/.claude/skills/`.
- **Code/files affected**: `.agents/skills/argus-video-intelligence/**`, `tests/unit/test_skill_package.py`, `docs/decisions.md`.
- **Consequences and risks**: Copied schemas under `schemas/` must stay synced if root `catalog/schemas/` evolves (validated by contributor CLI / CI).
- **Revisit trigger**: Packaging as an Antigravity Marketplace Plugin bundle (`plugin.json`) once community marketplace distribution opens.
- **Source**: Phase 3 Stage B1

## D-038 — Contributor Scaffolding CLI, Contribution Validator & Security Fuzzing (Stage B2)
- **Date**: 2026-12-07
- **Phase**: Phase 3 (Stage B2)
- **Status**: accepted
- **Context**: Strangers contributing YAML agents, capability skills, industries, prompts, or eval references require deterministic scaffolding and strict pre-parse security/guardrail gates.
- **Decision**: Added `platform/libs/argus_common/contrib_cli.py` + `scripts/argus_cli.py` implementing `new-agent`, `new-industry`, `new-capability-skill`, `new-prompt`, and `validate-contribution <path>` (pre-parse <=128 KB byte cap, UTF-8 check, YAML anchor/alias bomb & custom-tag blocking, secret/RTSP leak scan, JSON Schema validation, protected-trait/emotion rejection, SPDX license check, `maturity` vs `enabled_by_default` check, `clips_manifest.yaml` privacy check, and graph `basis_type`/`identity` rule enforcement) plus security fuzz suite `tests/unit/test_contribution_security_fuzz.py`.
- **Alternatives considered**: Validating only after full `yaml.safe_load` parsing without raw pre-checks (vulnerable to huge-payload DoS or alias expansion).
- **Reasoning**: Enforces untrusted-input isolation cleanly before YAML parsing with clear JSON pass/fail diagnostics usable both locally and in PR CI.
- **Code/files affected**: `platform/libs/argus_common/contrib_cli.py`, `scripts/argus_cli.py`, `tests/unit/test_contribution_security_fuzz.py`, `docs/decisions.md`.
- **Consequences and risks**: Contributors proposing a brand-new eval clip ID must add its `synthetic_no_pii`/`cc0_blurred` entry to `evals/fixtures/clips_manifest.yaml` in the same PR.
- **Revisit trigger**: Expanding `contrib_cli` into an installable PyPI wheel if Argus publishes separate Python CLI packages.
- **Source**: Phase 3 Stage B2


## D-039 — Zero-Docker CI, CycloneDX SBOM, License Audit & Signed Release Manifest (Stage B3)
- **Date**: 2026-12-07
- **Phase**: Phase 3 (Stage B3)
- **Status**: accepted
- **Context**: Public release requires reproducible dependency/model license auditing, CycloneDX SBOM output, secret scanning, hardened zero-Docker GitHub Actions workflows, CHANGELOG, and verifiable release checksums/signatures.
- **Decision**:
  - Added `.github/workflows/ci.yml` and `.github/workflows/pr-contribution-check.yml` using `permissions: contents: read`, no `pull_request_target`, SHA-pinned GitHub Actions (`actions/checkout`, `astral-sh/setup-uv`, `actions/setup-node`), and local-only `uv` + `npm` + `ruff` + `pytest` + contribution/license checks.
  - Added `scripts/audit_licenses_and_sbom.py` producing CycloneDX 1.5 SBOM (`docs/sbom-0.3.0.cdx.json`) and markdown report (`docs/license-audit.md`), scanning Python (`56`), npm (`116`), and model (`15`) metadata plus secret regexes. Subprocess use of `imageio-ffmpeg`'s bundled `ffmpeg` executable keeps core Python dependencies permissive (`MIT`/`BSD`/`Apache-2.0`/`MPL-2.0`).
  - Added `scripts/release_manifest.py` generating SHA-256 file inventories + Ed25519 signatures via `cryptography` (already installed) with ephemeral signing keys so zero private keys live in the repo; chose `cryptography` Ed25519 + SHA-256 over Cosign/GPG to preserve zero external binary requirements.
  - Bumped `pyproject.toml` to `0.3.0` and added `CHANGELOG.md`.
- **Alternatives considered**: Shipping GPG/Cosign workflows requiring host CLI installation or GitHub signing secrets before community launch.
- **Reasoning**: Gives contributors deterministic local verification with existing Python tooling while supporting external CI key signing later.
- **Code/files affected**: `.github/workflows/*.yml`, `scripts/audit_licenses_and_sbom.py`, `scripts/release_manifest.py`, `docs/sbom-0.3.0.cdx.json`, `docs/license-audit.md`, `CHANGELOG.md`, `pyproject.toml`, `tests/unit/test_release_and_hygiene.py`, `docs/decisions.md`.
- **Consequences and risks**: Release manifest (`releases/v0.3.0-manifest.json`) must be signed after final documentation edits so inventory hashes match `HEAD`.
- **Revisit trigger**: Adding automated tagged GitHub Releases with OIDC provenance once maintainers enable GitHub Releases.
- **Source**: Phase 3 Stage B3


## D-040 — Governance, Privacy Rules, Community Templates, Honest Status & Trademark Note (Stage B4)
- **Date**: 2026-12-07
- **Phase**: Phase 3 (Stage B4)
- **Status**: accepted
- **Context**: Public release requires clear open-source governance, third-party notice/attribution, security reporting policy, privacy rules for evaluation clips, issue/PR templates enforcing guardrail checks, an honest capability/limit matrix in `README.md`, and a trademark verification reminder for the name "Argus".
- **Decision**:
  - Added `NOTICE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `GOVERNANCE.md`, `docs/clip-privacy-rules.md`, `.github/ISSUE_TEMPLATE/{agent,prompt,industry,eval_clip,bug_report}.md`, and `.github/PULL_REQUEST_TEMPLATE.md`.
  - Updated `README.md` with the Honest Status & Known Limits table (`5 real_detector`, `14 vlm_dependent`, `41 experimental` = 60 agents, `5.56` aggregate FPS / `0.132` FPS/feed on 42-feed CPU soak, automatic VLM mock fallback when free RAM `< 2.6 GB`), governance links, and explicit advisory recommending independent trademark/domain verification for "Argus" before commercial branding (no trademark search was executed).
- **Alternatives considered**: Putting all governance prose inside `README.md`.
- **Reasoning**: Dedicated standard root files (`NOTICE`, `SECURITY.md`, `CONTRIBUTING.md`, `GOVERNANCE.md`, `CODE_OF_CONDUCT.md`) and `.github/` templates integrate directly with GitHub community health profiles and PR guardrails.
- **Code/files affected**: `NOTICE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `GOVERNANCE.md`, `docs/clip-privacy-rules.md`, `.github/ISSUE_TEMPLATE/*.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `README.md`, `docs/decisions.md`, `releases/v0.3.0-manifest.json`.
- **Consequences and risks**: Contributors modifying `catalog/`, `.agents/`, or `README.md` prior to tagging `v0.3.0` must re-run `scripts/release_manifest.py sign` so checksums stay synchronized.
- **Revisit trigger**: Performing a formal USPTO/EUIPO trademark check if Project Argus adopts branded hosted cloud offerings or Foundation stewardship.
- **Source**: Phase 3 Stage B4


## D-041 — Stage B5 End-to-End Public Release Verification & Clean-Clone Sign-Off (Stage B5)
- **Date**: 2026-12-07
- **Phase**: Phase 3 (Stage B5)
- **Status**: accepted
- **Context**: Final release gate verifying the entire local-only Argus v0.3.0 platform, Antigravity skill package, contributor security validator, SBOM/license audit, signed release manifest, and clean-clone reproducibility from `origin/main`.
- **Decision**: Executed full local Stage B5 checks (`platform/ui` production Vite build in `2.82s`, `ruff check` passing cleanly, `uv run pytest -v` passing `55 passed` in `194.61s`, `validate_skill.py` passing `valid: true` both in-repo and in simulated standalone `.agents/skills` install, `argus_cli.py validate-contribution` passing safe forklift sample and rejecting injected protected-trait YAML with exit code `1`, `audit_licenses_and_sbom.py --check` passing `56` Python + `116` npm + `15` models with `0` secret hits, `setup_local_vlm.py --verify` reporting hardware fit honestly, `run_eval.py` passing `6` synthetic fixtures, `eval_real_clips.py` cleanly reporting `empty`, `run_demo.py` processing `5` feeds/`500` events/`100` alerts/`101` graph nodes/`156` edges). The initial clean-clone manifest check on `origin/main` detected CRLF line-ending hash drift under Windows Git `core.autocrlf=true`; updated `scripts/release_manifest.py` (`_sha256_canonical`) to normalize CRLF->LF on text files, added CRLF verification to `tests/unit/test_release_and_hygiene.py`, re-signed `releases/v0.3.0-manifest.json`, committed `uv.lock` (`0.3.0`), and re-verified clean clone from `origin/main`.
- **Unverified / Known Limits**:
  - Live local quantized VLM inference timing via Ollama/llama.cpp on this 7.84 GB RAM host remains unmeasured (`~0.96 GB` free RAM, server offline -> `MockVLMProvider` fallback active).
  - Real CCTV precision/recall remains unmeasured until a user places private clips in `evals/real_clips/`.
  - Live Antigravity host IDE UI skill auto-discovery reload could not be triggered from the agent subprocess; checked directory structure and standalone copy validation instead.
- **Code/files affected**: `docs/decisions.md`, `releases/v0.3.0-manifest.json`.
- **Source**: Phase 3 Stage B5


## D-042 — Live Inspection of epsteinexposed.com/network & D3 Graph Clone Spec
- **Date**: 2026-12-07
- **Phase**: Post-Release Redesign (Item 1)
- **Status**: accepted
- **Context**: Needed an exact inventory of every visible control, layout pattern, color scheme, and interactive behavior on `https://epsteinexposed.com/network` before building Argus's D3 network graph clone. Initial `chrome_devtools` subagent attempt failed because local user Chrome did not have remote debugging (`DevToolsActivePort`) enabled.
- **Decision**:
  - Inspected `https://epsteinexposed.com/network` using Playwright Chromium (`1440×900`, desktop Chrome User-Agent). The page returned HTTP `200` with `is_blocked: false` (no CAPTCHA or Cloudflare Turnstile challenge).
  - Captured live screenshots (`docs/reference-network-clean.png`, `docs/reference-network-filters.png`, `docs/reference-network-findpath.png`, `docs/reference-network-node-click.png`) and recorded the complete 21-item feature inventory (`G-01`–`G-21`) in `docs/graph-clone-spec.md`, mapping every control directly to Argus entity/edge/clip/camera/time-window data.
  - **Explicitly Unverified Live Sub-Behaviors**: Because the live site draws its 652-node graph inside an HTML `<canvas>` element, exact visual styling of a single `<canvas>` edge-click evidence popup and hover tooltip could not be captured cleanly by automated DOM coordinate clicking; `G-18` (edge click evidence + clip playback), `G-19` (hover tooltips), and `G-20` (annotations overlay) are specified using Item 1 #5 requirements and the documented dark obsidian visual system without guessing unverified reference copy.
- **Alternatives considered**: Asking the user to configure Chrome remote debugging (disallowed by AUTONOMY rule) or guessing controls purely from memory.
- **Reasoning**: Playwright desktop inspection yielded direct visual screenshots of layout, filters, color modes, Path Finding, ego-network selection, and zoom controls with zero gate bypass.
- **Code/files affected**: `docs/graph-clone-spec.md`, `docs/reference-network-*.png`, `docs/decisions.md`.
- **Consequences and risks**: Edge popup & canvas tooltip styles mirror the verified obsidian/gold palette rather than pixel-diffing canvas tooltips.
- **Revisit trigger**: If future `epsteinexposed.com/network` updates expose DOM edge modals, compare screenshot diffs against `docs/`.
- **Source**: Item 1 live inspection


## D-043 — Strict ONNX-Only Detection, Active Model Provenance, Unverified Mock Alerts & Annotated MP4s (Item 3 Fixes)
- **Date**: 2026-12-07
- **Phase**: Post-Release Redesign (Item 3)
- **Status**: accepted
- **Context**: Running Argus on real outdoor pedestrian CCTV (`vtest.avi`) surfaced four defects: `HybridCpuDetector` merged HSV/contour heuristic blobs (`forklift`, `fire`) even when `yolox-s-coco` ONNX was loaded, `worker.py` wrote YAML default `cpu-hog-motion` instead of `detector.active_model_id` into `EventProvenance`, `ppe-helmet-vest-detector` flagged pedestrians missing `ppe_vest` attributes, and `MockVLMProvider` emitted `"incident_verified"` and `"critical"` alerts without real vision confirmation.
- **Decision**:
  - Updated `HybridCpuDetector` (`platform/services/inference_worker/detectors.py`) to run `OnnxYoloxDetector` exclusively whenever `yolox_s.onnx` is loaded (`allow_heuristic_fallback=False` default; heuristic fallback only when ONNX unavailable AND explicitly opted in). Mapped COCO vehicle classes (`car`, `motorcycle`, `bus`, `truck`) honestly instead of aliasing every street vehicle as `"forklift"`.
  - Updated `InferencePipelineWorker` (`platform/services/inference_worker/worker.py`) to stamp `self.detector.active_model_id` into `EventProvenance.model_id`, gate PPE checks strictly on detectors that emit `ppe_vest`, calculate exact millisecond offsets per frame, and generate annotated H.264 MP4s (`draw_frame_annotations` + `submit_frames` in `pipeline.py`).
  - Updated `MockVLMProvider`, `worker.py`, `AlertRecord` (`schemas.py` + `storage.py`), and `AlertEngine` (`engine.py`) so mock VLM emits `"incident_unverified"` (never `"incident_verified"`), enforces `verification_status="unverified (mock VLM)"`, and never escalates mock alerts to `"critical"`.
  - Added Louvain modularity communities (`nx.community.louvain_communities`) in `query_service/router.py` and video upload/job-progress/results endpoints in `gateway/app.py`.
- **Alternatives considered**: Deleting `CpuEntityDetector` altogether (breaks fast offline CI tests using procedural color fixtures when `yolox_s.onnx` is absent).
- **Reasoning**: Separates synthetic test fixtures cleanly via explicit opt-in flags (`ARGUS_ALLOW_HEURISTIC_FALLBACK`, `ARGUS_DISABLE_ONNX_FOR_TESTS`) while making real-footage execution 100% pure ONNX with honest provenance and unverified mock badges.
- **Code/files affected**: `platform/libs/argus_common/{config,schemas,storage}.py`, `platform/services/inference_worker/{detectors,vlm_client,worker}.py`, `platform/services/ingest/pipeline.py`, `platform/services/alert_engine/engine.py`, `platform/services/query_service/router.py`, `platform/services/gateway/app.py`, `scripts/run_eval.py`, `tests/**`.
- **Consequences and risks**: Synthetic-rectangle fixtures (`run_eval.py`, `test_phase1_pipeline.py`) explicitly opt into heuristic fallback; real footage never runs HSV heuristics when ONNX weights exist.
- **Revisit trigger**: Adding Apache-2.0 dedicated fire/smoke, PPE, and fall ONNX weights.
- **Source**: Item 3 backend remediation


## D-044 — Real-Clip Output Pipeline & Empirical Findings on OpenCV Apache-2.0 Footage (Item 3)
- **Date**: 2026-12-07
- **Phase**: Post-Release Redesign (Item 3)
- **Status**: accepted
- **Context**: Needed real non-synthetic video testing producing annotated H.264 MP4s (boxes, track IDs, labels), alerts, graph outputs, and honest visual false-positive inspection without committing video binaries to git.
- **Decision**:
  - Updated `scripts/eval_real_clips.py` to export per-clip folders under gitignored `evals/real_clips/output/<clip_stem>/` containing `annotated.mp4`, `alerts.json`, `graph.json`, `report.md`, and `frames/*.jpg` keyframes.
  - Downloaded and evaluated three Apache-2.0 OpenCV videos locally in gitignored `evals/real_clips/`: `vtest.avi` (795 frames outdoor pedestrian CCTV), `tree.avi` (68 frames swaying outdoor foliage negative control), and `VID00003-20100701-2204.avi` (1,179 frames nighttime fireworks).
  - **Recorded Real-Clip Observations (pure `yolox-s-coco` ONNX, `MockVLMProvider`)**:
    - `tree.avi`: `10` sampled frames -> `0` detections, `0` false alerts.
    - `VID00003-20100701-2204.avi`: `78` sampled frames -> `0` detections, `0` false alerts.
    - `vtest.avi`: `158` sampled frames -> `200` events (`models_in_events=["yolox-s-coco"]`), `550` `person` mentions, `101` `car` mentions, `100` `truck` mentions (`unique_tracks: person=190, car=2, truck=1`), `193` graph nodes, `424` graph edges, `0` false forklifts/fires/PPE alarms.
    - **Visual Review of `vtest/frames/*.jpg`**: Parked white delivery van (`truck #trk-t-5`) and parked blue `car` top-right plus walking pedestrians (`0.72–0.88` confidence) are tightly boxed; at `2 FPS` sampling (`0.5s` step), `IoUTracker` (`iou_thresh=0.25`) splits moving pedestrians into `190` unique track IDs across `158` frames (`person=190` vs ~10 actual distinct people), which is reported honestly without claiming real-world precision/recall (no ground-truth dataset).
- **Alternatives considered**: Bundling external MP4s inside git (violates repo cleanliness and `clip-privacy-rules.md`).
- **Reasoning**: Proves strict ONNX-only detection eliminates synthetic heuristic false positives on real outdoor footage while surfacing real tracker ID fragmentation honestly.
- **Code/files affected**: `scripts/eval_real_clips.py`, `tests/unit/test_real_clip_intake.py`, `docs/decisions.md`.
- **Consequences and risks**: Ground-truth precision/recall on real CCTV remains unmeasured until labeled real annotations are added locally.
- **Revisit trigger**: Adding Kalman/SORT velocity prediction or higher sample FPS (>= 5 FPS) for crowded outdoor pedestrian tracking.
- **Source**: Item 3 real-footage verification


## D-045 — D3 Network Graph Clone, 3-Step Beginner UI Redesign & Real-Clip Browser Verification (Items 1 & 2)
- **Date**: 2026-12-07
- **Phase**: Post-Release Redesign (Items 1 & 2)
- **Status**: accepted
- **Context**: Needed exact layout, palette, and interaction parity with `https://epsteinexposed.com/network` using D3 (`G-01`–`G-21`) and a beginner-friendly 3-step landing workflow (`1. Upload or Choose Video` -> `2. Analysis Progress` -> `3. Results (Video + Alerts + Graph)`), hiding technical labels (`D-numbers`, tiers, maturity) under `Advanced ▾`.
- **Decision**:
  - Replaced Cytoscape in `platform/ui/` with `d3` and `@types/d3` and built `platform/ui/src/components/NetworkGraphClone.tsx` + obsidian dark CSS (`platform/ui/src/styles.css`, `#0a0908` canvas, `#d4a64a` gold accents, optional Light Mode toggle).
  - Implemented SVG D3 force layout (`forceLink`, `forceManyBody`, `forceCenter`, `forceCollide`), transparent 14px SVG stroke hit paths (`ng-link-hit`) over curved links (`ng-link-vis`) so thin curved arcs are reliably clickable, Louvain community hulls/colors, collapsible `FILTERS` drawer (search, category pills, `Color by`, camera dropdown, `Core | Standard | Full` density preset, min connections slider, dual time-window slider, ego-network depth slider), left inspector drawer with `Find Path` BFS and pin notes, `PNG` export, bottom-right `+`/`-`/`Fit`, hover tooltips, and clickable edge evidence drawer with playable H.264 `<video>` playback.
  - Rewrote `platform/ui/src/App.tsx` around the 3-step workflow, synced annotated MP4 video playback + clickable alert rows (`unverified (mock VLM)` when VLM is mock), side-by-side D3 graph, and plain-language `Ask Questions`, moving `Agents`, `Catalog`, `Scheduler`, and `Routing Tree` into `Advanced ▾`.
  - Verified end-to-end in headless Chromium (`1440×900`) on real Apache-2.0 OpenCV `vtest.avi` (`yolox-s-coco` ONNX, zero heuristic fallback, `MockVLMProvider`) and `test_browser_playback.py` (`1 passed`), saving visual comparison screenshots `docs/argus-results-view.png`, `docs/argus-network-clone.png`, and `docs/argus-network-filters.png`.
- **Alternatives considered**: Keeping Cytoscape and adapting its stylesheet; rejected because prompt explicitly mandated D3 and literal control/layout replication.
- **Reasoning**: Gives both operators and technical maintainers faithful graph exploration plus immediate plain-English video verification (`Video + Boxes + Synced Alerts + Graph`).
- **Code/files affected**: `platform/ui/package.json`, `platform/ui/package-lock.json`, `platform/ui/src/{styles.css,App.tsx}`, `platform/ui/src/components/NetworkGraphClone.tsx`, `docs/graph-clone-spec.md`, `docs/argus-*.png`, `tests/e2e/test_browser_playback.py`, `docs/decisions.md`.
- **Consequences and risks**: Live `epsteinexposed.com` `<canvas>` edge popover & hover tooltip styling could not be DOM-captured during inspection (`D-042`); Argus's implementations align with the obsidian dark theme and prompt specification.
- **Revisit trigger**: Adding WebGL/Canvas rendering if graph sizes exceed ~2,500 visible nodes cleanly in browser SVG.
- **Source**: Items 1 & 2 implementation and Playwright browser verification


## D-046 — v0.3.1 Release Bump, Updated CycloneDX SBOM & Signed Manifest
- **Date**: 2026-12-07
- **Phase**: Post-Release Redesign (Release 0.3.1)
- **Status**: accepted
- **Context**: Replacing `cytoscape` with `d3` and `@types/d3` plus shipping the Item 1–3 fixes changed npm lockfile dependencies, UI bundle, documentation, and verified behavior, requiring an updated `0.3.1` version bump, regenerated CycloneDX SBOM, and signed release manifest.
- **Decision**:
  - Bumped project version `0.3.0` -> `0.3.1` across `pyproject.toml`, `scripts/audit_licenses_and_sbom.py`, `scripts/release_manifest.py`, `.agents/skills/argus-video-intelligence/SKILL.md`, `README.md`, `NOTICE`, `CHANGELOG.md`, and `tests/unit/test_release_and_hygiene.py`.
  - Regenerated `docs/sbom-0.3.1.cdx.json` and `docs/license-audit.md` (removing superseded `docs/sbom-0.3.0.cdx.json`), rebuilt UI bundle, validated skill package, passed full test suite + `ruff`, and signed `releases/v0.3.1-manifest.json`.
- **Alternatives considered**: Re-signing `0.3.0` in place; rejected to preserve immutable SemVer release history (`0.3.0` -> `0.3.1`).
- **Reasoning**: Keeps SBOM, NOTICE attributions, CHANGELOG, skill version, and release signature 100% consistent with shipped code.
- **Code/files affected**: `pyproject.toml`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `.agents/skills/argus-video-intelligence/SKILL.md`, `README.md`, `NOTICE`, `CHANGELOG.md`, `tests/unit/test_release_and_hygiene.py`, `docs/sbom-0.3.1.cdx.json`, `docs/license-audit.md`, `releases/v0.3.1-manifest.json`, `docs/decisions.md`.
- **Consequences and risks**: None.
- **Revisit trigger**: Next minor/patch release.
- **Source**: Final v0.3.1 release checklist


## D-047 — Analysis-Only Default Pipeline, Strict Run Isolation & Removal of Legacy Theater from Default UI
- **Date**: 2026-12-07
- **Phase**: v0.4.0 Architecture Pivot
- **Status**: accepted
- **Context**: User rejected fake agent theater (`near_miss`, `trailer_id_read`, `ppe_violation`, `zone_intrusion`, `incident_verified`, ~30 Event nodes, mock VLM output) on real footage (`8MP-4K-Dahua-SnapYT.App.mp4`). Argus must run as a clean local video analysis and entity-relationship graph tool with zero mock output or unrequested alert noise.
- **Decision**:
  - Set `ArgusSettings.legacy_agent_mode = False` (`ARGUS_LEGACY_AGENT_MODE`) and `ArgusSettings.vlm_provider = "none"` (`ARGUS_VLM_PROVIDER`) by default (`DisabledVLMProvider`, reporting `"no VLM"` cleanly).
  - Kept legacy modules (`alert_engine`, `site_profiler`, `orchestrator`, `catalog`) in the codebase gated strictly behind `ARGUS_LEGACY_AGENT_MODE=true` so existing unit tests can opt in explicitly while default runs bypass them completely.
  - Added `AnalysisRunRecord` and strict `run_id` isolation across `StateStore.analysis_runs`, `GraphStore.query_subgraph(run_id=...)`, `/api/v1/runs`, `/api/v1/runs/{run_id}/results`, and `/api/v1/capabilities`. Demo runs (`is_demo=True`) never appear in default run listings.
  - Removed `Alerts`, `Catalog`, `Sankey`, and `Agents` from default UI navigation (`platform/ui/src/App.tsx`).
- **Alternatives considered**: Deleting `alert_engine`, `catalog`, `site_profiler`, and `orchestrator` files completely (would discard tested modules and break opt-in unit tests).
- **Reasoning**: Gives users a zero-noise, zero-mock default tool while keeping modular legacy capabilities safely quarantined behind an explicit env flag.
- **Code/files affected**: `platform/libs/argus_common/{config,schemas,storage}.py`, `platform/services/inference_worker/vlm_client.py`, `platform/services/gateway/app.py`, `platform/services/query_service/router.py`, `platform/ui/src/App.tsx`, `docs/decisions.md`.
- **Consequences and risks**: Legacy tests explicitly set `ARGUS_LEGACY_AGENT_MODE=True`.
- **Revisit trigger**: Adding user-requested alert rule builders on top of verified geometric tracks.
- **Source**: User v0.4.0 pivot requirements (Item 1)


## D-048 — Evaluation of CPU Open-Vocabulary Detectors & COCO-80 Class Expansion
- **Date**: 2026-12-07
- **Phase**: v0.4.0 Architecture Pivot
- **Status**: accepted
- **Context**: User asked to evaluate Apache-2.0 CPU-only open-vocabulary / segmentation options within local RAM budget so scene graphs can represent more than person/car, or stay with COCO and document the limitation plainly.
- **Decision**:
  - Audited host resources (`7.84 GB` total RAM, `0.63 GB` free available RAM at test baseline, `cpu_ram_budget_mb=2048`) and candidate models:
    - **YOLO-World**: **GPL-3.0** license (disallowed as default under Apache-2.0 commercial policy).
    - **GroundingDINO-Tiny (Apache-2.0)**: ~`205–720 MB` ONNX + **2–4 GB** CPU runtime RAM (exceeds free RAM and `2048 MB` CPU budget, multi-second CPU frame latency).
    - **OWLv2 / OWL-ViT (Apache-2.0)**: ~`300–850 MB` ONNX + **1.5–3 GB** CPU runtime RAM (exceeds free headroom on `8 GB` CPU machines).
  - Retained Apache-2.0 **`yolox-s-coco`** (`35.8 MB` ONNX, ~`256 MB` RAM) and expanded `OnnxYoloxDetector.COCO_MAP` to all 80 COCO classes (`COCO_CLASSES`) with principled per-class confidence tiers: `0.18` candidate floor for core actors/vehicles (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`), `0.35` for scene objects (`backpack`, `handbag`, `suitcase`, `dog`, `cat`, `bench`, `chair`, `laptop`, etc.), and `0.78` for cluttered tabletop/foliage classes (`vase`, `potted plant`, `sports ball`, `tennis racket`, `boat`) that commonly false-trigger on tree trunks and car reflections.
- **Alternatives considered**: Bundling quantized GroundingDINO-Tiny ONNX cleanly; rejected because `2–4 GB` runtime RAM exceeds the target host's available headroom (`0.63 GB` free).
- **Reasoning**: Maximizes real-world object coverage within Apache-2.0 licensing and strict `< 512 MB` model RAM footprint while plainly documenting the closed-set COCO-80 boundary.
- **Code/files affected**: `platform/services/inference_worker/detectors.py`, `README.md`, `docs/decisions.md`.
- **Consequences and risks**: Unseen non-COCO classes (e.g., forklift, package box, cone) cannot be detected by closed-set COCO weights without future opt-in open-vocabulary weights on higher-RAM hardware.
- **Revisit trigger**: Availability of `< 400 MB` RAM Apache-2.0 open-vocabulary ONNX weights or >=16 GB host baseline.
- **Source**: Item 2 open-vocabulary CPU evaluation


## D-049 — ByteKalmanTracker, Grayscale Night-IR Tuning & Deterministic Relationship Engine
- **Date**: 2026-12-07
- **Phase**: v0.4.0 Architecture Pivot
- **Status**: accepted
- **Context**: Empirical testing on user's real night-IR grayscale driveway clip (`evals/real_clips/8MP-4K-Dahua-SnapYT.App.mp4`, `640x360`, `15 fps`, `178 frames`, `11.87s`) showed `yolox_s` at fixed `0.35` threshold completely missed the parked white car (`0.20–0.32`), split SUV frames across `truck` and `car`, and allowed 2-frame windshield reflection glare (`0.36–0.51`, `0.33s`) to mimic a second person.
- **Decision**:
  - Created `ByteKalmanTracker` (`platform/services/inference_worker/tracker.py`) with 8-state `[cx, cy, w, h, vx, vy, vw, vh]` Kalman prediction, ByteTrack two-stage (`high=0.32`, `low=0.18`) association, `18`-frame lost track buffer, higher default sampling (`10–15 fps`, `use_motion_gate=False`), coarse vehicle unification (`car`/`truck`/`bus` resolved by confidence-weighted vote), tentative duration/confidence promotion (`person` requires `>= 0.45s` or `>= 8` dense frames and peak `>= 0.55`; stationary vehicles confirmed once persistent `>= 4` frames at `>= 0.24`), motion+appearance histogram tracklet merging, and privacy-safe `save_privacy_crop` (upper head Gaussian blur).
  - Created `build_entity_relationship_graph` (`platform/services/inference_worker/relationships.py`) emitting `Entity` nodes, user-drawn `Zone` nodes only if provided, optional `Camera Frame` anchor for `ENTERS_FRAME`/`LEAVES_FRAME`, zero `Event` nodes, merged edges (`NEAR`, `STAYS_NEAR`, `MOVES_TOWARD`, `MOVES_AWAY`, `OVERLAPS`, `CROSSES_PATH`) with `duration_sec`, `observation_count`, `time_ranges`, `min_distance`, and exact geometric `basis`, plus a chronological data-built summary string.
  - Added 2D grayscale -> 3-channel BGR conversion and dynamic-range IR contrast normalization in `prepare_ir_or_lowres_bgr` (`detectors.py`).
- **Alternatives considered**: Enabling aggressive CLAHE+2x upscaling unconditionally on 360p grayscale IR; empirical check on Dahua frames showed raw 3-channel 640x360 + low-stage `0.18` ByteTrack scored `person` cleanly (`0.73–0.92`) and `car` (`0.20–0.38`) without synthetic blur false positives, so CLAHE triggers only on crushed low-contrast frames (`p95 - p5 < 55`).
- **Reasoning**: Solves night-IR static vehicle recall, eliminates track fragmentation (`1` continuous `Person-1` and `1` static `Car-1`), and builds grounded non-hallucinated relationship graphs.
- **Code/files affected**: `platform/services/inference_worker/{detectors,tracker,relationships,worker}.py`, `platform/services/ingest/pipeline.py`, `docs/decisions.md`.
- **Consequences and risks**: Low-res distant pedestrians (`< 24px` tall) still face standard 640x640 YOLOX-S resolution limits.
- **Revisit trigger**: Testing multi-person crowded night-IR intersections or multi-camera tracking benchmarks.
- **Source**: Items 2, 3 & 4 implementation and Dahua IR clip tuning


## D-050 — Synchronized Video-Graph UI, Dahua IR Browser Acceptance & v0.4.0 Release
- **Date**: 2026-12-07
- **Phase**: v0.4.0 Release
- **Status**: accepted
- **Context**: Needed synchronized video+graph timeline scrubbing, multi-edge Bezier separation, rich entity flash cards (class, first/last seen, duration, motion state, blurred crop, `Play Clip` connection buttons), full acceptance verification on the user's night-IR clip, and clean `0.4.0` release packaging.
- **Decision**:
  - Updated `NetworkGraphClone.tsx` and `App.tsx` with `sync-time-slider`, lightweight non-restarting D3 opacity highlighting on video playback (`activeTimeSec`), quadratic Bezier pair fanning (`pairCurveOffset`), neighbor highlight preservation on node click, privacy thumbnail display, and run-isolated navigation (`Analyze Video`, `Network Graph`, `Ask Questions`).
  - Added `tests/e2e/test_dahua_ir_real_clip.py` and updated `tests/e2e/test_browser_playback.py`, verifying `Person-1` (moving, `1` track), `Car-1` (static, `1` track), `3` total graph nodes (`<= 6`), `0` `Event` nodes, `0` forbidden strings (`forklift`/`trailer`/`ppe_violation`/`fire_detected`/`zone_intrusion`/`incident_verified`/`mock`), H.264 `640x360` browser playback, and flash card inspection (`docs/argus-v04-dahua-results.png`, `docs/argus-v04-dahua-graph.png`).
  - Bumped project version to `0.4.0`, regenerated `docs/sbom-0.4.0.cdx.json` and `docs/license-audit.md`, updated `README.md`, `CHANGELOG.md`, `NOTICE`, and `.agents/skills/argus-video-intelligence/SKILL.md`, and signed `releases/v0.4.0-manifest.json`.
- **Alternatives considered**: Keeping `0.3.x` patch version; rejected because pivoting the default product pipeline and UI architecture is a semantic minor bump (`0.4.0`).
- **Reasoning**: Accurately communicates the shift to an honest, analysis-only local video relationship tool.
- **Code/files affected**: `platform/ui/src/{App.tsx,components/NetworkGraphClone.tsx}`, `tests/e2e/{test_browser_playback,test_dahua_ir_real_clip}.py`, `pyproject.toml`, `CHANGELOG.md`, `README.md`, `NOTICE`, `.agents/skills/argus-video-intelligence/SKILL.md`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/test_release_and_hygiene.py`, `docs/{sbom-0.4.0.cdx.json,license-audit.md,decisions.md,argus-v04-*.png}`, `releases/v0.4.0-manifest.json`.
- **Consequences and risks**: None.
- **Revisit trigger**: Next minor release.
- **Source**: Item 5 & Acceptance release checklist


## D-051 — P0 Root-Cause Reproduction of 3-Upload UI Bugs (Before Fixes)
- **Date**: 2026-12-07
- **Phase**: v0.4.1 Hotfix / Investigation
- **Status**: observed (reproduced prior to code fixes)
- **Context**: User uploaded 3 videos sequentially in the live browser UI and observed: (1) `"Analyze Video"` reaches `"done"`, yet Results & Graph display `"No video analysis run yet"`, (2) Nav shows `"Network Graph (400)"` with an accumulating legacy sample graph, and (3) Status banner displays `"VLM: no VLM active"` without an interactive VLM setup/execution flow. Reproduced via Playwright (`repro_3_uploads.py`, task `task-2316`) uploading `8MP-4K-Dahua-SnapYT.App.mp4`, `tareno-media.mp4`, and `vidssave.com ... 1080P.mp4` sequentially, plus inspection of active port `8000` (`PID 3120`).
- **Decision**: Recorded verified root causes before modifying code:
  1. **(a) Legacy branch inside `POST /api/v1/jobs/analyze` (`platform/services/gateway/app.py`) + `scripts/run_demo.py --serve`**: Active port `8000` (`PID 3120`) was started via `"C:\Python312\python.exe" scripts/run_demo.py --serve` (which `README.md` documented as the single-command server launch). `run_demo.py` sets `ARGUS_LEGACY_AGENT_MODE=True`, `ARGUS_VLM_PROVIDER="mock"`, and seeds 5 synthetic warehouse feeds into the global graph. Inside `run_feed_pipeline()`, the `analysis_runs` code path was gated behind `if not rt.settings.legacy_agent_mode:`. Consequently, uploading via `POST /api/v1/jobs/analyze` ran the legacy pipeline instead, emitted un-scoped nodes/edges to the global graph store (no `run_id`), created zero rows in `analysis_runs`, and still returned `status="done"`.
  2. **(b) UI 404 fallback & global graph accumulation (`platform/ui/src/App.tsx`)**: After `jobState.status === "done"`, `App.tsx` called `loadAll(data.run_id)` -> `GET /api/v1/runs/{run_id}/results` returned `404 Not Found` (3 console `404` errors in `run_demo_mode` repro), leaving `runResults = null` (`"No video analysis run yet"`). `loadAll` then hit `else if (isLegacy)` and fetched `/api/v1/graph/subgraph?limit=400`, growing `"Network Graph (25) -> (136) -> (400)"` across uploads.
  3. **(c) Missing run management & UI selectors**: No `"Delete run"` action existed in UI/API; run selector lacked formatted timestamps + counts; `NetworkGraphClone` `<g>` nodes lacked `data-testid`/`data-node-id` attributes; and `/api/v1/graph/subgraph` still allowed un-scoped global queries when `legacy_agent_mode=False`.
  4. **(d) Long-clip CPU stall during `detecting` stage**: Clip 2 (`tareno-media.mp4`, `59.2s` -> `740` sampled frames) stalled at `55% detecting` for `>75s` because `worker.run_video_analysis()` emitted no per-frame progress updates and lacked an adaptive frame budget ceiling for long clips on CPU.
  5. **(e) Real VLM environment check**: `ollama.exe` (`v0.40.18`) exists at `C:\Users\chief\AppData\Local\Programs\Ollama\ollama.exe`, `C:\Users\chief\.ollama\models` contains only partial `smolvlm-256m` manifest blobs (`0` pulled weights), GUI auto-start timed out (`Unable to init instance`), and host free RAM was measured at `0.63–1.96 GB` / `8.42 GB` total.
- **Alternatives considered**: Fixing only UI defaults without hardening `POST /api/v1/jobs/analyze` and server entrypoint; rejected because any launch with demo/legacy flags or pre-existing `data/` would immediately re-trigger the P0 failure.
- **Reasoning**: Pinpointing every exact failure path via Playwright before editing guarantees targeted regression tests (that fail before the fix and pass after) and eliminates both global-store leakage and false `"done"` states.
- **Code/files affected**: `docs/decisions.md` (this log entry; subsequent fixes tracked in `D-052+`).
- **Consequences and risks**: Requires a clean non-demo local serve entrypoint (keep `run_demo.py` legacy-only if needed or add explicit `scripts/serve.py` / `make run` that runs analysis-only default with zero seeded demo nodes), strict `analysis_only` execution for `/api/v1/jobs/analyze`, explicit DEMO toggle only, and sequential lazy real VLM support.
- **Revisit trigger**: After implementing `D-052` fixes and passing the 3-upload E2E regression tests.
- **Source**: User P0 bug report + Playwright repro (`task-2316`) + `PID 3120` inspection


## D-052 — Enforce Run-Scoped Jobs/Graphs, Delete Run, Adaptive Sampling & Clean Server Launcher
- **Date**: 2026-12-07
- **Phase**: v0.4.1 Hotfix
- **Status**: accepted
- **Context**: Root-cause findings documented in `D-051` showed UI uploads failed when `legacy_agent_mode=True` (such as `scripts/run_demo.py --serve`), `/api/v1/graph/subgraph` leaked un-scoped legacy nodes into the default graph (`Network Graph (400)`), long clips stalled at `55% detecting`, and users lacked a Run Delete action and a clean non-demo server entrypoint.
- **Decision**:
  - Updated `run_feed_pipeline(..., force_analysis_only=True)` in `platform/services/gateway/app.py` so `POST /api/v1/jobs/analyze` unconditionally creates an isolated `AnalysisRunRecord` and run-scoped graph nodes/edges regardless of server legacy flags.
  - Gated `GET /api/v1/graph/subgraph` (`platform/services/query_service/router.py`) so non-legacy calls without `run_id` or `include_demo=true` return empty `{nodes:[], edges:[], communities:[]}`, and removed the legacy `isLegacy` global `limit=400` graph fetch from `platform/ui/src/App.tsx`.
  - Added `DELETE /api/v1/runs/{run_id}` + `StateStore.delete_analysis_run` + `GraphStore.delete_run` across in-memory and SQLite+NetworkX stores (`platform/libs/argus_common/storage.py`), rich run selector labels, explicit `DEMO` toggle, per-frame progress updates, and adaptive FPS cap (`max_frames_budget=180` for long clips while short clips keep `>= 10 fps`).
  - Added `scripts/serve.py` as the primary clean local launcher (`ARGUS_LEGACY_AGENT_MODE=False`), updated `scripts/run_demo.py --serve` to drop `legacy_agent_mode=False` after seeding synthetic fixtures, and updated `README.md` / `SKILL.md`.
- **Alternatives considered**: Deleting SQLite `graph.db` rows automatically on startup when legacy mode is off; rejected because keeping `is_demo` / legacy data isolated behind `run_id` and `include_demo=true` preserves clean opt-in inspection without destructive migration.
- **Reasoning**: Eliminates P0 regression completely and ensures restart durability, zero cross-run leakage, and responsive CPU completion on arbitrary-length user uploads.
- **Code/files affected**: `platform/libs/argus_common/storage.py`, `platform/services/gateway/app.py`, `platform/services/query_service/router.py`, `platform/services/inference_worker/worker.py`, `platform/ui/src/{App.tsx,components/NetworkGraphClone.tsx}`, `scripts/{serve.py,run_demo.py}`, `tests/e2e/test_three_upload_isolation.py`, `README.md`, `SKILL.md`.
- **Consequences and risks**: Long clips (`> 18s`) sample fewer frames per second (`<= 180` frames total) by default to protect CPU responsiveness; users wanting higher temporal density on long clips can later adjust a max-frame knob.
- **Revisit trigger**: When hardware-accelerated decode/inference or configurable max-frame override is added.
- **Source**: P0 Item 1 & Item 2 fixes and Playwright verification


## D-053 — Real Sequential VLM Integration, Privacy Blurring, Cloud Opt-In & CPU Action Model Evaluation
- **Date**: 2026-12-07
- **Phase**: v0.4.1 Real VLM & Evaluation
- **Status**: accepted
- **Context**: User needs honest real VLM understanding (`local Ollama/llama.cpp -> opt-in cloud -> off`, never mock), visual distinction between system geometry edges and VLM-derived semantic edges, privacy guardrails, UI configuration + diagnostics (`Enable VLM`, `Test VLM`), and evaluation of Apache-2.0 CPU action-recognition ONNX models on the target `8.42 GB` (`7.84 GiB`) host (`0.63–2.48 GB` typically free).
- **Decision**:
  - **Local VLM & Host Readiness Audit**: `ollama.exe` (`v0.40.18`) is present at `C:\Users\chief\AppData\Local\Programs\Ollama\ollama.exe`, but `C:\Users\chief\.ollama\models` has `0` pulled weight blobs (only `smolvlm-256m` manifest metadata), GUI tray init timed out (`Unable to init instance`), and available host RAM (`0.63–2.48 GB`) is below safe headroom for `moondream:v2` (`Apache-2.0`, ~`1.7 GB` weight, `>= 2.8 GB` free recommended) and `qwen2.5vl:3b` (`Apache-2.0`, ~`3.2 GB`, `>= 6 GB` free recommended). Local VLM stays guarded by live RAM checks (`1.5–2.6 GB` floor) and explicit setup guidance rather than silently failing or falling back to mock.
  - **Sequential Lazy VLM Execution**: Added `GET`/`POST /api/v1/vlm/config` (encrypted cloud API key persisted via `CredentialCipher` in SQLite `app_settings`) and `POST /api/v1/vlm/test`, UI `Enable VLM` modal + status pill (`VLM: <model> active` or `VLM: off`), sequential batch jobs inside `InferencePipelineWorker.run_video_analysis` (`describe_scene_keyframe` on `<=3` keyframes, `describe_entity_crop` on up to `5` tracks, `unload_model` / `keep_alive=0` after batch), `blur_person_heads_jpeg` + `sanitize_vlm_text` privacy/safety guardrails on ALL local and cloud calls, `"VLM-described (<model>)"` labels, and dashed `semantic` `GraphEdge`s (`basis_type="semantic"`, `stroke-dasharray="5,4"`).
  - **Apache-2.0 CPU Action-Recognition ONNX Evaluation**: Audited CPU action classifiers (`MobileNetV3+LSTM` / `MC3-18` Kinetics exports: `~15–45 MB` FP32 / `150–400 MB` runtime RAM). No standard pre-packaged official Apache-2.0 temporal action ONNX weight exists cleanly in the ONNX Model Zoo with calibrated surveillance labels, whereas Argus already has Apache-2.0 `pose_mp.onnx` (`5.5 MB`), `ByteKalmanTracker` motion state (`moving`/`static` + kinematic edges), and sequential VLM track action labels (`describe_entity_crop`). Rejected adding an unverified custom 3D-CNN ONNX binary; adopted trajectory kinematics + VLM track action descriptions cleanly.
- **Alternatives considered**: Auto-downloading `1.7 GB` Ollama blobs without RAM check or falling back silently to `MockVLMProvider`; rejected because both violate resource limits and user no-mock rules.
- **Reasoning**: Ships full verified local & opt-in cloud VLM support (verified end-to-end against a fake OpenAI-compatible server in `tests/e2e/test_vlm_pipeline_and_ui.py`) while reporting host constraints transparently.
- **Code/files affected**: `platform/libs/argus_common/{schemas,storage}.py`, `platform/services/inference_worker/{vlm_client,worker}.py`, `platform/services/gateway/app.py`, `platform/ui/src/{App.tsx,components/NetworkGraphClone.tsx}`, `tests/e2e/test_vlm_pipeline_and_ui.py`, `docs/decisions.md`.
- **Consequences and risks**: Live Ollama/llama.cpp inference on this host awaits either freeing >= 2.8 GB RAM + pulling `moondream:v2` or configuring an opt-in cloud API key in the UI.
- **Revisit trigger**: If `>= 16 GB` RAM hosts or an official lightweight Apache-2.0 Kinetics/AVA ONNX model becomes available.
- **Source**: Item 3 implementation, Ollama/RAM inspection & action model evaluation


## D-054 — Hierarchical Domain Registry (`domains.yaml`), JSON Schema & Contributor Ethics Guardrails
- **Date**: 2026-12-07
- **Phase**: v0.5.0 Hierarchical Domain Specialization (Item 1)
- **Status**: accepted
- **Context**: User requested a declarative, community-extensible hierarchy over the analysis-only pipeline (`Level 1` domain across 15 named specializations + `"general"` fallback, `Level 2` sub-type inside each domain) plus schema validation and strict privacy/ethics enforcement through `argus_common.contrib_cli`.
- **Decision**:
  - Created `platform/registry/domains.yaml` (`schema_version: "1.0"`) defining all 15 specializations (`sports`, `hospital_healthcare`, `traffic_road`, `manufacturing_industrial`, `warehouse_logistics`, `retail_store`, `office_corporate`, `home_residential`, `construction_site`, `banking_atm`, `education_campus`, `hospitality`, `public_transport`, `parking_lot`, `perimeter_infrastructure`) with every specified sub-type plus `general` (`is_fallback: true`).
  - Added `catalog/schemas/domains.schema.json` requiring `id`, `name`, `sub_types` (`id`, `name`, `scene_cues`), `description`, `typical_object_classes` (`coco`, `extended_non_coco`), `typical_scene_cues`, `planned_agents`, and `licensing_and_ethics_notes`.
  - Extended `platform/libs/argus_common/contrib_cli.py` (`validate-contribution`) to validate `domains.yaml` against `domains.schema.json`, enforce uniqueness of domain and sub-type IDs and presence of `"general"`, and expanded `PROHIBITED_TRAIT_RE` / `EMOTION_RE` to block protected traits plus `age`, `gender`, `health_condition` / `medical_diagnosis`, and emotion/pain inference.
- **Alternatives considered**: Replacing `catalog/industries/industries.yaml` directly; rejected because keeping the 8 legacy industry IDs intact prevents breaking existing Phase 1–3 tests while separating the new 16-domain analysis hierarchy cleanly under `platform/registry/`.
- **Reasoning**: Gives contributors a clean declarative schema checked offline without code execution and enforces strict non-negotiable ethics rules at contribution time.
- **Code/files affected**: `platform/registry/domains.yaml`, `catalog/schemas/domains.schema.json`, `platform/libs/argus_common/contrib_cli.py`, `tests/unit/test_domain_registry.py`, `docs/decisions.md`.
- **Consequences and risks**: Non-fallback domain additions in community forks only need a PR editing `domains.yaml` + matching agent YAML passes.
- **Revisit trigger**: When community contributions expand beyond 16 specializations or add regional sub-types.
- **Source**: User Hierarchical Domain Specialization spec (Item 1)


## D-055 — Level 1 & Level 2 Domain Classifier (Apache-2.0 SigLIP Base INT8 + Detector Stats + Scene Cues)
- **Date**: 2026-12-07
- **Phase**: v0.5.0 Hierarchical Domain Specialization (Item 2)
- **Status**: accepted
- **Context**: Needed a light CPU-only domain & sub-type classifier (`< ~500 MB` RAM) combining evenly spaced clip-wide visual matching, detector class/motion statistics, scene cues, and optional active VLM corroboration, with honest `"general"` fallback and zero threshold overfitting against held-out clips.
- **Decision**:
  - **Zero-Shot Model Evaluation (`models_cache/`)**: Evaluated `Xenova/siglip-base-patch16-224` INT8 ONNX (`Apache-2.0`; `siglip_vision_int8.onnx` `94.9 MiB` + `siglip_text_int8.onnx` `106.3 MiB` + `siglip_tokenizer.json` `2.3 MiB`, using `Apache-2.0` `tokenizers==0.23.3`) vs `Xenova/clip-vit-base-patch32` INT8 (`MIT`, `85.0 MiB` vision + `61.5 MiB` text). Selected **Apache-2.0 `SigLIP Base INT8`** with lazy load-infer-unload (`del session; gc.collect()`) and SHA-256 cached prompt embeddings (`siglip_domain_text_embs.npz`). Standalone RSS delta measured `~122–130 MB` (`50.0 MB` baseline -> `173.6 MB` text load -> `58.6 MB` unload -> `180.9 MB` peak vision load/infer -> `71.3 MB` unload); combined YOLOX-S + ByteKalmanTracker + SigLIP benchmark peak RSS across 14 clips measured **`435.4 MB`** (`< 500 MB`).
  - **Transparent Scoring Rule (`platform/services/inference_worker/domain_classifier.py`)**: Combines (a) visual SigLIP similarity blended across up to `6` evenly spaced frames spanning the entire clip (`0.75 * mean_emb + 0.25 * max_frame_emb`, weight `<= 0.60`), (b) COCO-80 + moving/static vehicle/person affinities (`weight <= 0.32`), (c) optical-flow camera ego-motion (`static_camera` vs `moving_camera`), lighting/IR saturation (`day_color` / `low_light_night` / `night_ir_grayscale`), and indoor/outdoor cues (`<= 0.10`), plus (d) optional real VLM caption alignment (`+0.06`, never mock). Automatically falls back to `"general"` when OOD distractors exceed top domain cosine by `> 0.02` without strong objects, top score `< 0.35`, or top-2 margin `< 0.04`.
  - **Indicative Benchmark & Frozen Split (`evals/domain_eval_manifest.yaml`)**: Frozen `7` `dev` clips vs `7` `held_out` clips (`14` total real clips across `9` domains; additional public domain `nfl/nba` match clips were not bundled — Wikimedia Public Domain `nsf-basketball-game.webm` and `highway-traffic.webm` plus Intel `CC-BY-4.0` and OpenCV `Apache-2.0` clips are recorded with licenses in `evals/domain_eval_manifest.yaml`). Held-out clips were untouched during threshold calibration. Post-edit indicative accuracy (`evals/domain_classifier_benchmark.json`): `dev` **`5/7` (`71.4%`) strict / `6/7` (`85.7%`) acceptable**, `held_out` **`4/7` (`57.1%`) strict & acceptable**, overall **`9/14` (`64.3%`) strict / `10/14` (`71.4%`) acceptable**, with `3/3` (`100%`) true General negatives (`VID00003-20100701-2204.avi` fireworks, `bottle-detection.mp4`, `tree.avi`) correctly falling back to `general`.
- **Alternatives considered**: Bundling MIT `CLIP ViT-B/32` or training a supervised video classifier; CLIP has slightly smaller quantized weights (`~146 MiB` total) and stays a drop-in swap option if needed, while supervised training requires large multi-domain labeled video corpora.
- **Reasoning**: Provides interpretable, data-grounded domain attribution and conservative General fallback on CPU-only `8 GB` machines without risking false specialization on ambiguous clips (`classroom.mp4`, `worker-zone-detection.mp4`, `car-detection.mp4` fell back honestly when top-2 tied within `0.04`).
- **Code/files affected**: `pyproject.toml`, `uv.lock`, `platform/services/inference_worker/domain_classifier.py`, `evals/domain_eval_manifest.yaml`, `evals/eval_domain_classifier.py`, `evals/domain_classifier_benchmark.json`, `tests/unit/test_domain_classifier.py`, `docs/decisions.md`.
- **Consequences and risks**: 14-clip evaluation is indicative only; fine-grained distinction between close indoor settings (`office_corporate` vs `education_campus`, or `warehouse_logistics` vs `manufacturing_industrial`) relies on user UI override when visual+COCO cues tie.
- **Revisit trigger**: Expansion of the licensed multi-domain eval benchmark (`>= 3` clips per domain across all 15 specializations).
- **Source**: User Hierarchical Domain Specialization spec (Item 2)


## D-056 — Hierarchical Domain Agent Framework, Honest Requirement Gating, Real Agent Suite & Sankey Registry Sync
- **Date**: 2026-12-07
- **Phase**: v0.5.0 Hierarchical Domain Specialization (Item 3)
- **Status**: accepted
- **Context**: Needed a declarative, non-alert domain-agent framework running on top of detected tracks, geometry, `pose_mp.onnx`, and HSV torso clothing histograms—strictly selecting `selected_domain + general` agents, skipping unmet dependencies cleanly without fake outputs, enforcing strict privacy/ethics guardrails, and serving real registry counts in Sankey.
- **Decision**:
  - **Declarative Domain Agent Packs (`platform/registry/domain_agents/*.yaml`, `catalog/schemas/domain-agent.schema.json`)**: Declared **`101`** total domain/general agents across all 16 packs: **`71 real`** (`7 general` + `4–5 real` per each of the 15 domains), **`16 needs_vlm`**, **`13 needs_custom_model`** (for forklift, hardhat/vest PPE, shopping cart, parcel box, hand hygiene, scoreboard/ANPR OCR, unattended bag, badge reader, food gloves, thermal anomaly), and **`1 planned`** (`banking-door-sensor-planned`). Zero agents emit alerts.
  - **Requirement-Gated Scheduler & Executors (`platform/services/inference_worker/domain_agents.py`)**:
    - Evaluates `detector_classes` against active COCO-80 classes, `pose` against `models_cache/pose_mp.onnx`, `vlm` against live VLM availability (never mock), and `custom_model` against loaded custom weights; skips missing capabilities cleanly with `"skipped: needs ..."`.
    - Agents from unselected domains/sub-types stay in `not_applicable`.
    - Implemented real deterministic executors across all `71` `real` specs (`general` counts/dwell/flow/density/co-movement/lighting; `sports` player-ball proximity, `PASSES_TO`, torso clothing HSV `SAME_TEAM` grouping, speed/thirds; `traffic_road` directional counts, `FOLLOWS`, stopped dwell, counter-flow check, VRU proximity; `hospital_healthcare` `AT_BED`, `SEATED_AT`, `ATTENDS_BEDSIDE`, lazy `pose_mp.onnx` horizontal/upright geometry; plus real spatial/kinematic agents across all remaining 12 domains) plus pair-level edge aggregation (`aggregate_pair_edges`).
  - **Strict Ethics Guardrails & Sankey Sync**: Updated `argus_common.contrib_cli` (`validate-contribution`) so domain agent packs validate against `domain-agent.schema.json`, reject race/ethnicity/nationality/religion/health-condition/age/gender/emotion/biometric-identity inference, and reject marking non-COCO custom classes as `maturity: real`. Updated `/api/v1/catalog/sankey` (`?scope=domains` + `domain_sankey` key) and added `/api/v1/domains` serving real registry counts (off main navigation, under Advanced).
- **Alternatives considered**: Putting all 101 new YAML files into legacy `catalog/agents/`; rejected because legacy Phase 1–3 tests explicitly assert `len(agents) == 60` and schema `"1.0"` maturity names (`real_detector`, `vlm_dependent`, `experimental`), so separating `platform/registry/domain_agents/` preserves zero regression while allowing rich domain taxonomy.
- **Reasoning**: Makes agent maturity, skipped capabilities, and privacy compliance machine-verified rather than documentation promises.
- **Code/files affected**: `catalog/schemas/domain-agent.schema.json`, `platform/registry/domain_agents/*.yaml` (16 packs), `platform/services/inference_worker/domain_agents.py`, `platform/libs/argus_common/contrib_cli.py`, `platform/services/gateway/app.py`, `tests/unit/test_domain_agents.py`, `docs/decisions.md`.
- **Consequences and risks**: Domains without bundled real clips (`hospital_healthcare`, `banking_atm`, `construction_site`, `hospitality`, `public_transport`, `perimeter_infrastructure`) were verified via deterministic synthetic track fixtures + real `pose_mp.onnx` rather than domain-specific raw camera feeds, and are clearly reported as synthetic-fixture verified.
- **Revisit trigger**: Addition of real open-licensed footage for the remaining 6 domains or Apache-2.0 custom weights for PPE/forklift/OCR.
- **Source**: User Hierarchical Domain Specialization spec (Item 3)


## D-057 — Pipeline, Audit Storage, Re-Run Override API, and Dynamic Graph/UI Integration
- **Date**: 2026-12-07
- **Phase**: v0.5.0 Hierarchical Domain Specialization (Item 4)
- **Status**: accepted
- **Context**: Needed full pipeline integration connecting Level 1/Level 2 domain classification and Level 3 agent execution to `AnalysisRunRecord` persistence, manual UI override + re-run audit, `"Agents"` transparency reporting, pair-level edge aggregation, and dynamic edge-type filtering/legends in `NetworkGraphClone`.
- **Decision**:
  - **Run Schema & Worker Pipeline (`platform/libs/argus_common/schemas.py`, `platform/services/inference_worker/worker.py`)**: Extended `AnalysisRunRecord` with `domain_id`, `domain_name`, `sub_type`, `sub_type_name`, `domain_confidence`, `domain_classification`, `domain_override`, `agent_report`, and encrypted internal `source_uri_enc` (excluded from public JSON run payloads). `run_video_analysis()` executes domain classification + `select_and_run_domain_agents()` + `aggregate_pair_edges()` cleanly inside the analysis-only pipeline with zero mock outputs and zero alerts.
  - **Override Re-Run & Audit (`platform/services/gateway/app.py`)**: Added `POST /api/v1/runs/{run_id}/rerun` accepting `{domain_id, sub_type}`, deleting stale graph records for that `run_id` only, re-running agents against the resolved source clip, preserving original `domain_classification` alongside `domain_override` in `AnalysisRunRecord`, and recording `AuditLogRecord(action="domain_override_rerun")`.
  - **UI & D3 Graph (`platform/ui/src/App.tsx`, `platform/ui/src/components/NetworkGraphClone.tsx`)**: Added Results header `domain-header-card` (showing `domain > sub-type`, confidence, top-2 signals, reasons, General fallback / override badges, override dropdowns, and `"Re-run with this domain"`), `"Agents"` report (`ran` with outputs count, `skipped` with exact missing requirement, `not_applicable`), dynamic edge-type legend & filter showing only edge types present in the active run, formatted aggregated `time_ranges` + `basis` + `clip_uri`, Node Flash Card domain attributes box, and `"Advanced"` registry view kept off `header.topbar`.
- **Alternatives considered**: Creating a brand-new `run_id` on domain override; rejected so re-runs keep run history clean and preserve both original classifier output and override side-by-side inside the selected run's audit record.
- **Reasoning**: Lets users inspect every reason, verify why any unequipped agent was skipped cleanly, override misclassifications in one click, and explore dense graphs cleanly without unrequested UI tabs.
- **Code/files affected**: `platform/libs/argus_common/schemas.py`, `platform/services/inference_worker/worker.py`, `platform/services/gateway/app.py`, `platform/ui/src/{App.tsx,components/NetworkGraphClone.tsx}`, `tests/unit/test_domain_agents.py`, `docs/decisions.md`.
- **Consequences and risks**: None.
- **Revisit trigger**: Adding user-customizable per-domain zone presets on top of the Results override header.
- **Source**: User Hierarchical Domain Specialization spec (Item 4)


## D-058 — Release v0.5.0 Bump, SBOM/License/Manifest Sync, and Full E2E Verification
- **Date**: 2026-12-07
- **Phase**: v0.5.0 Hierarchical Domain Specialization (Item 5)
- **Status**: accepted
- **Context**: Finalized Item 5 release readiness for Hierarchical Domain Specialization (`v0.5.0`), including end-to-end Playwright UI verification across 5 real clips, documentation & SBOM alignment, Ed25519 manifest signing, and resolving two integration regressions caught during full-suite testing.
- **Decision**:
  - **Playwright 5-Clip E2E & UI Verification (`tests/e2e/test_hierarchical_domains_e2e.py`)**: Verified full browser workflow across 5 real clips (`8MP-4K-Dahua-SnapYT.App.mp4`, factory floor + manual override to `manufacturing_industrial > packaging`, `tareno-media.mp4`, `highway-traffic.webm`, `nsf-basketball-game.webm`), asserting Domain Header Card outputs/reasons/override audit, `"Agents"` transparency (`ran`, `skipped: needs ...`), absence of mock strings, clean `header.topbar`, run-isolated graph node counts, off-nav `Advanced` registry view, and saving 5 screenshots (`docs/argus-v05-{driveway,factory-override,office,traffic,sports}.png`). Added `GET /favicon.ico -> 204` in `platform/services/gateway/app.py` for 0 console errors.
  - **Full-Suite Regression & Guardrail Fixes**: Fixed `argus_common.contrib_cli.validate_contribution()` so capability skills declaring an `agents:` ID list validate against `capability-skill.schema.json` instead of `domain-agent.schema.json`; summarized `agent_report` in `run_feed_pipeline()` return dict (keeping `ran`, `skipped`, and `not_applicable_count` without leaking unrelated domain IDs into run outputs); cleaned ruff lint checks across Item 2–5 modules/tests (`B023` lambda loop bindings in `domain_agents.py`, test assertions/imports); and raised Playwright E2E wait timeouts (`300_000ms` / `180_000ms`) to accommodate CPU execution of 180-frame clips such as `nsf-basketball-game.webm` (`~144s` backend runtime).
  - **Release `v0.5.0` Bump, SBOM & Manifest**: Added `siglip-base-patch16-224` (`Apache-2.0`, `int8`, `models == 16`) to `catalog/models/models.yaml`; bumped `0.4.1 -> 0.5.0` across `pyproject.toml`, `uv.lock`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/test_release_and_hygiene.py`, `NOTICE`, `CHANGELOG.md`, `README.md`, and `.agents/skills/argus-video-intelligence/SKILL.md`; generated `docs/sbom-0.5.0.cdx.json` (`65` Python packages, `185` npm packages, `16` models, `0` secret/license issues), removed superseded `docs/sbom-0.4.1.cdx.json`, updated `docs/license-audit.md`, and signed `releases/v0.5.0-manifest.json`.
- **Alternatives considered**: Lowering `target_fps` on real clips in E2E tests just to keep shorter Playwright waits; rejected so tests continue exercising real 10 fps ingestion behavior faithfully.
- **Reasoning**: Full 77-test execution caught real capability-skill schema precedence and `run_feed_pipeline` payload leakage bugs before release.
- **Code/files affected**: `platform/services/gateway/app.py`, `platform/libs/argus_common/contrib_cli.py`, `platform/services/inference_worker/{domain_agents,domain_classifier}.py`, `tests/e2e/{test_hierarchical_domains_e2e,test_three_upload_isolation}.py`, `tests/unit/test_domain_agents.py`, `catalog/models/models.yaml`, `pyproject.toml`, `uv.lock`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/test_release_and_hygiene.py`, `NOTICE`, `CHANGELOG.md`, `README.md`, `.agents/skills/argus-video-intelligence/SKILL.md`, `docs/{sbom-0.5.0.cdx.json,license-audit.md,decisions.md,argus-v05-*.png}`, `releases/v0.5.0-manifest.json`.
- **Consequences and risks**: 6 of the 15 specialized domains (`hospital_healthcare`, `banking_atm`, `construction_site`, `hospitality`, `public_transport`, `perimeter_infrastructure`) remain verified by synthetic track fixtures + real `pose_mp.onnx` only, without raw open-licensed test clips; `14`-clip SigLIP classifier benchmark accuracy (`9/14` strict `64.3%`, `10/14` acceptable `71.4%`) is indicative only on a small convenience set.
- **Revisit trigger**: Addition of raw open-licensed videos for the remaining 6 domains or Apache-2.0 custom ONNX weights for `needs_custom_model` agents.
- **Source**: User Hierarchical Domain Specialization spec (Item 5)


## D-059 — Overfitting Audit, Tune/Held-Out Split Freeze, and Sanity/Sensitivity Baseline
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 1)
- **Status**: accepted
- **Context**: Needed an honest audit of clip-tuned magic thresholds, prompt leakage, and exact-count test assertions before optimizing or fixing labels, plus a strict frozen `tune` / `held_out` split across all real clips.
- **Decision**:
  - **Codebase Audit (`docs/overfitting-audit.md`)**: Documented every threshold/heuristic in `detectors.py`, `tracker.py`, `relationships.py`, `domain_classifier.py`, `domain_agents.py`, and tests with `file:line`, risk, and action taken. Parameterized `scene_object_floor`, `foliage_floor`, `person_glare_conf_floor`, and `raw_tracks_created()` without changing defaults. Replaced literal clip-describing strings in `OOD_DISTRACTOR_PROMPTS` (`domain_classifier.py:21-26`) with generic non-facility categories.
  - **Frozen Clip Split (`evals/real_clips_split.yaml`)**: Froze 14 clips into `tune` (`7`) and `held_out` (`7`), enforcing `default_split_for_unlisted: held_out` for any newly added files and banning `held_out` threshold tuning.
  - **Property-Based Tests (`tests/e2e/test_dahua_ir_real_clip.py`)**: Replaced exact locks (`len(cars) == 1`, `len(nodes) <= 6`, `videoWidth == 640`, `videoHeight == 360`, fixed index `cars[0]`) with range/property and connected-component assertions.
  - **Sanity & +/-20% Sensitivity Harness (`scripts/eval_pipeline_sanity.py`)**: Measured indicative baseline fragmentation ratios (`1.11–3.00`, zero entities on `tree.avi`) and `+/-20%` sensitivity (`foliage_longtail_floor -20%` unstable at `50.0%` shift on Dahua IR; `scene_object_floor +20%` unstable at `50.0%` shift on `VID00003`).
- **Alternatives considered**: Retuning `0.78` and `0.55` thresholds immediately on the 14-clip results; rejected to strictly preserve held-out separation and fix mislabeling semantically via SigLIP crops in Item 2 instead of brittle score floors.
- **Reasoning**: Makes hidden single-clip assumptions explicit, detects threshold instability objectively, and gives an uncontaminated fragmentation baseline for Item 2 tracklet merging.
- **Code/files affected**: `docs/overfitting-audit.md`, `evals/real_clips_split.yaml`, `evals/pipeline_sanity_report.json`, `scripts/eval_pipeline_sanity.py`, `platform/services/inference_worker/{detectors,tracker,domain_classifier}.py`, `tests/e2e/test_dahua_ir_real_clip.py`, `docs/decisions.md`.
- **Consequences and risks**: Generalizing `OOD_DISTRACTOR_PROMPTS` shifted `vidssave.com` factory clip classification from `manufacturing_industrial` to `general` (`indoor_mixed`) and `classroom.mp4` to `general` (`indoor_mixed`); reported transparently as indicative baseline without tuning on `held_out`.
- **Revisit trigger**: Addition of human-annotated MOT ground truth boxes or new held-out clips.
- **Source**: User v0.6.0 Hardening Spec (Item 1)


## D-060 — VLM-Free SigLIP Crop Relabeling, Declarative Groups Schema, Provenance & Tracklet Merge
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 2)
- **Status**: accepted
- **Context**: Closed-set `yolox-s-coco` frequently mislabeled indoor factory boxes/pallets/pallet-jacks as `truck`/`suitcase`/`car` (`vidssave.com` CCTVDOC clip: `9 truck`, `2 suitcase`, `1 car`) and low-conf office/road clutter (`tareno-media`: `1 car`, ambiguous `chair`s). Needed a deterministic VLM-free crop-level relabeler with declarative candidate groups, strict confidence/margin rules, node/UI provenance, and high-IoU non-overlapping tracklet merging.
- **Decision**:
  - **Declarative Candidate Groups (`platform/registry/relabel_groups.yaml`, `catalog/schemas/relabel-groups.schema.json`)**: Defined per-class candidate sets (`truck`, `suitcase`, `chair`, `car`, `cell phone`, `umbrella`, `bird`, `bowl`) each containing an `"unidentified object"` (`Object-N`) fallback and display prefixes (`Box`, `Forklift`, `Pallet_jack`, `Pallet`, `Package`, `Crate`, `Object`). Validated via `argus_common.contrib_cli.validate_contribution()` against JSON Schema + protected-trait/emotion guardrails.
  - **Shared Lazy SigLIP INT8 Session (`SiglipVisionSession`, `platform/services/inference_worker/crop_relabeler.py`)**: Context-managed ONNX Runtime session shared across both `relabel_entity_tracks()` (max `24` face-blurred best crops per run, one batched vision forward pass, cached text embeddings) and `classify_clip_domain()` before unloading + `gc.collect()` (`179.9 MB` RSS post-eval across all 14 clips, staying well under `500 MB`).
  - **Conservative Decision Rule**: Relabels only when top SigLIP cosine beats both `confidence_floor=0.085` and original class by `margin >= 0.032` (`0.048` if detector conf `>= 0.70`); otherwise keeps trustworthy detector label (`>= 0.40`) or falls back to `Object (unidentified)` (`unidentified object`).
  - **Provenance & UI (`tracker.py`, `relationships.py`, `worker.py`, `NetworkGraphClone.tsx`)**: Added `detector_class`, `label_provenance` (`detector: yolox-s-coco` / `crop relabel: siglip-base-patch16-224, score 0.xx`), and `relabel_score` to `EntityTrackSummary` and `GraphNode.properties`, displayed in hover tooltips and the left node flash card/inspector panel. Track IDs (`Box-1`, `Pallet-1`, `Object-1`, ...) are reassigned cleanly AFTER relabeling so no tracker unification overrides relabels.
  - **High-IoU Tracklet Merging & Review Sheet (`tracker.py`, `scripts/eval_relabel_review.py`)**: Merged non-overlapping same-class segments (`IoU >= 0.45` stationary `<= 8s`, `IoU >= 0.48` moving `<= 3s`) plus extrapolated Kalman/IoU recovery; added HTML visual review sheet with face-blurred crops (`evals/real_clips/relabel_review_sheet.html`, marked indicative only).
- **Alternatives considered**: Running crop relabeling inside a separate second ONNX session or per-frame; rejected to keep peak memory under 500 MB and CPU overhead minimal.
- **Reasoning**: Eliminates factory `truck`/`suitcase` hallucinations (`9` factory items relabeled to `stack of boxes`/`pallet` + `2` unidentified; `tareno-media` fake `car` and `7` low-detail `chair` clutter boxes moved to `Object (unidentified)` while keeping `9` verified `Chair`s) without any VLM.
- **Code/files affected**: `catalog/schemas/relabel-groups.schema.json`, `platform/registry/relabel_groups.yaml`, `platform/libs/argus_common/contrib_cli.py`, `platform/services/inference_worker/{crop_relabeler,domain_classifier,relationships,tracker,worker}.py`, `platform/services/gateway/app.py`, `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/dist/*`, `scripts/{eval_pipeline_sanity,eval_relabel_review}.py`, `tests/unit/test_crop_relabeler.py`, `docs/decisions.md`.
- **Consequences and risks**: High-IoU post-merge slightly reduced `final_entities` (`vidssave 19->18`, `classroom 22->21`, `vtest 28->27`); because `raw_tracks_created` counts transient pre-confirmation spawns (`ByteKalmanTracker._seq`), raw-to-final fragmentation ratios remain `1.11–3.00`. All relabel counts are indicative visual refinement only, not ground-truth accuracy.
- **Revisit trigger**: Addition of human-verified bounding-box labels or Apache-2.0 open-vocabulary detector weights.
- **Source**: User v0.6.0 Hardening Spec (Item 2)


## D-061 — Remove Login UI, Default to Loopback No-Auth, Fail Fast on Non-Loopback Without Auth
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 3)
- **Status**: accepted
- **Context**: Requiring local username/password account creation and sign-in friction on `127.0.0.1` hurt single-user local workflow. Needed a zero-login local default on `127.0.0.1` with a strict safety guard preventing accidental unauthenticated non-loopback network exposure.
- **Decision**:
  - **Loopback-Only No-Auth Default (`platform/libs/argus_common/config.py`, `scripts/serve.py`, `platform/services/gateway/app.py`)**: Changed `ArgusSettings.auth_enabled` default to `False`. Added `validate_bind_host_and_auth(host, settings)` so binding any non-loopback host (`host not in {"127.0.0.1", "localhost", "::1"}`) raises `ValueError` and fails fast unless `ARGUS_AUTH_ENABLED=true` is explicitly set (minimal optional Bearer JWT path preserved for that case; documented in `README.md`).
  - **Remove Login / Admin Bootstrap / Logout UI & `scripts/init_admin.py` (`platform/ui/src/App.tsx`, `NetworkGraphClone.tsx`)**: Removed all login, first-run create-admin, logout buttons, user/role badges, `&token=` URL query params, and deleted `scripts/init_admin.py`. App opens directly to Step 1 (Upload).
  - **Anonymous Local Audit Trail (`platform/services/gateway/app.py`)**: Retained audit logging for `run_created`, `run_deleted`, and `domain_override_rerun` under `actor_id="local"` without recording user identity.
  - **Tests (`tests/unit/test_security.py`, E2E suites)**: Added `test_no_login_default_fresh_start_upload_and_anonymous_audit` and `test_non_loopback_bind_refuses_without_auth_enabled`; updated Playwright E2E and API tests for no-login default.
- **Alternatives considered**: Deleting `AuthManager` and all JWT checks completely; rejected so non-loopback opt-in (`ARGUS_AUTH_ENABLED=true`) still has real authentication rather than exposing an unauthenticated LAN socket.
- **Reasoning**: Gives instant local-first usability on `127.0.0.1` while eliminating accidental unauthenticated network exposure and user-identity tracking in local logs.
- **Code/files affected**: `platform/libs/argus_common/config.py`, `scripts/serve.py`, `scripts/init_admin.py` (deleted), `platform/services/gateway/app.py`, `platform/ui/src/{App.tsx,components/NetworkGraphClone.tsx}`, `platform/ui/dist/*`, `README.md`, `tests/unit/{test_security,test_reid_opt_in,test_domain_agents}.py`, `tests/e2e/{test_browser_playback,test_dahua_ir_real_clip,test_hierarchical_domains_e2e,test_three_upload_isolation,test_vlm_pipeline_and_ui}.py`, `docs/decisions.md`.
- **Consequences and risks**: When `ARGUS_AUTH_ENABLED=true` is enabled for non-loopback binding, callers use the HTTP API endpoints directly (`/api/v1/auth/bootstrap-admin`, `/api/v1/auth/login`) since no browser login form remains in the local desktop UI.
- **Revisit trigger**: Addition of multi-tenant remote server deployment requirements.
- **Source**: User v0.6.0 Hardening Spec (Item 3)










## D-062 — Remove Unused Features (VLM, Legacy Mode, Alerts, Old Catalog/Skills/Sankey/Scheduler/Profiler/OCR, Demo, Advanced Tab) & Prune Dead Dependencies
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 4)
- **Status**: accepted
- **Context**: Argus accumulated disabled legacy subsystems (`ARGUS_LEGACY_AGENT_MODE`, alert engine, 60-agent catalog, capability skills, old Sankey, compute scheduler views, site profiler, event writer/bus, OCR stub, VLM client/UI/prompts, demo scripts/toggle, and the `"Advanced"` UI tab) that added cold-start overhead, maintenance surface, and extra dependencies (`duckdb`, `sqlite-vec`).
- **Decision**:
  - **Move `needs_vlm` Domain Agents to Documentation (`docs/planned-agents.md`)**: Extracted all `16` `maturity: needs_vlm` specs out of `platform/registry/domain_agents/*.yaml` into `docs/planned-agents.md`, stripped `vlm` requirement from active YAML specs and `catalog/schemas/domain-agent.schema.json`, leaving `85` active specs (`71 real`, `13 needs_custom_model`, `1 planned`).
  - **Delete Legacy, Alert, VLM, OCR, Demo & Profiling Subsystems**: Deleted `platform/services/{alert_engine,event_writer,graph_builder,orchestrator,registry_sync,site_profiler}/`, `platform/services/inference_worker/{vlm_client,prompt_builder}.py`, `platform/libs/argus_common/bus.py`, `catalog/{agents,capability-skills,industries,prompts}/`, `catalog/schemas/{agent,capability-skill,event}.schema.json`, `catalog/models/models.yaml` VLM + `paddleocr` entries (`16 -> 12` models), `scripts/{setup_local_vlm,run_demo,run_eval,eval_real_clips}.py`, `evals/benchmarks/`, and 16 legacy/VLM test files.
  - **Simplify Runtime, Gateway API, Storage, CLI & React UI**: Removed `legacy_agent_mode`/`vlm_*` config fields, `/api/v1/vlm/*`, `/api/v1/alerts*`, `/api/v1/catalog/*`, `/api/v1/feeds/*/reprofile|profiling-audit`, `/api/v1/events`, VLM modal/status pill/summary box, `DEMO` checkbox, and `"Advanced"` tab (`adv-registry`, `adv-legacy`). Added backward-compatible `WHERE node_kind != 'Event'` guard in `EmbeddedGraphStore._load_into_memory()` for pre-existing local SQLite databases.
  - **Dead-Code Sweep & Dependency Pruning (`vulture`, `pyproject.toml`, SBOM)**: Removed `_extract_padded_crop_bgr`, `IoUTracker`, `compute_appearance_embedding`, `SceneShiftDetector`, `LocalVectorStore`, `analytical_event_summary`, `sign_catalog_manifest`/`verify_catalog_manifest`, and unused `duckdb` + `sqlite-vec` from `pyproject.toml` and `uv.lock`; regenerated `docs/sbom-0.5.0.cdx.json` and `docs/license-audit.md` (`63` Python packages, `185` npm packages, `12` models, `0` secret hits, `0` copyleft violations).
- **Alternatives considered**: Keeping legacy subsystems behind environment flags; rejected to simplify architecture, shrink dependencies, eliminate dead tests, and improve maintainability.
- **Reasoning**: Single streamlined ONNX + ByteTrack + SigLIP + Geometric Relationship + Domain Agents architecture with zero VLM dependencies and zero mock/legacy fallback paths.
- **Code/files affected**: `pyproject.toml`, `uv.lock`, `.github/workflows/{ci.yml,pr-contribution-check.yml}`, `catalog/{models/models.yaml,schemas/domain-agent.schema.json}`, `platform/registry/domain_agents/*.yaml`, `platform/libs/argus_common/{config,contrib_cli,observability,schemas,security,storage}.py`, `platform/services/{gateway/app.py,ingest/pipeline.py,inference_worker/{crop_relabeler,detectors,domain_agents,domain_classifier,worker}.py,query_service/router.py}`, `platform/ui/src/{App.tsx,components/NetworkGraphClone.tsx,styles.css}`, `platform/ui/dist/*`, `scripts/serve.py`, `docs/{planned-agents,license-audit,decisions}.md`, `docs/sbom-0.5.0.cdx.json`, `tests/{unit,e2e}/*.py`.
- **Consequences and risks**: Legacy `/api/v1/alerts*`, `/api/v1/vlm/*`, and `/api/v1/catalog/*` routes return `404`; existing `.argus_data/graph.db` files skip old `Event` nodes on load.
- **Revisit trigger**: Future decision to add an Apache-2.0 CPU-viable VLM or alert workflow on top of run-isolated graphs.
- **Source**: User v0.6.0 Hardening Spec (Item 4)


## D-063 — Network Graph Controls Cleanup, Pair Aggregation Default, Strength Slider & N-Hop Fix
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 5)
- **Status**: accepted
- **Context**: Empirical Playwright testing on busy real clip `tareno-media.mp4` (`25` nodes, `307` raw edges) exposed overlapping/redundant or misleading controls in `NetworkGraphClone.tsx`: clicking `1-hop`/`2-hop`/`3-hop` without selecting a node visually toggled active state with zero graph effect; a `Camera` dropdown existed despite runs being single-camera; `Connection Density` (`Core`/`Standard`/`Full`) overlapped a `Min connections` slider and a static dual `%` time slider that duplicated the synchronized video timeline scrubber; and parallel edges rendered all `307` lines at once.
- **Decision**:
  - **Default Pair Aggregation (`One edge/pair`) + Combined Evidence Popover**: Added `aggregateByPair` (`true` by default) collapsing parallel edges between the same unordered node pair into one representative curved link weighted by max confidence while listing all combined relationship types and basis strings inside `[data-testid="edge-detail-panel"]`, with a reversible `"One edge/pair"` / `"All edges"` toggle.
  - **Visible Edge Strength Slider & Live Counter**: Added an always-visible `Min strength` slider (`0–95%`, defaulting to `55%` on clips with `>100` raw edges and `0%` otherwise) alongside `[data-testid="edge-count-counter"]` (`showing X of Y edges (P pairs)`). Tested on `tareno-media.mp4`: `25` nodes cleanly reduced from `307` raw lines to `46` readable pair links (`showing 129 of 307 edges`) with `0` console errors.
  - **Kept & Fixed Controls**:
    - `1-hop / 2-hop / 3-hop` + `Show Full Network`: Disabled with helpful tooltip when no node is selected; once a node is clicked, N-hop BFS filters cleanly (`[5, 10]` at 1-hop -> `[15, 46]` at 2-hop) and clicking the active hop or `Show Full Network` restores `[25, 46]`. State resets cleanly when switching runs.
    - `Annotations`: Kept (renders Louvain `Cluster #N` labels + hulls + pinned node notes; verified `3` rendered labels).
    - `PNG`: Kept and updated `exportPng()` to resolve active `--bg` CSS variable for dark/light theme parity (verified `130,317` byte download).
    - **Present Categories & Edge Types Only**: Category filter pills and dynamic edge-type filter/legend now show only types actually observed in the active run (`Event` category removed).
  - **Removed Redundant Controls**: Removed `Camera:` selector (single-camera run), `Connection Density` (`Core/Standard/Full` + `?`) presets (superseded by continuous visible Strength slider), and Filter-drawer dual `%` `Time window` slider (superseded by the synchronized Results timeline scrubber).
- **Alternatives considered**: Removing `1-hop/2-hop/3-hop` and `Annotations` completely; rejected because empirical Playwright testing showed N-hop works cleanly once gated on node selection and reversible, and `Annotations` cleanly renders Louvain cluster summaries and pinned notes.
- **Reasoning**: Eliminates 307-edge hairball clutter on multi-person scenes while keeping every remaining control honest, discoverable, reversible, and verified without console errors.
- **Code/files affected**: `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/dist/*`, `tests/e2e/test_browser_playback.py`, `docs/decisions.md`.
- **Consequences and risks**: Users switching between `One edge/pair` and `All edges` expand/collapse parallel relationship lines deterministically without losing evidence details.
- **Revisit trigger**: Multi-camera cross-view graphs where a camera selector becomes meaningful again.
- **Source**: User v0.6.0 Hardening Spec (Item 5)


## D-064 — Light & Dark Theme Tokenization, WCAG AA Contrast Audit, and OS/Storage Persistence
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 6)
- **Status**: accepted
- **Context**: Light theme left hardcoded dark-mode colors in `styles.css` (`.step-pill.done` `#4ade80`, `button.primary` dark text on `#a16207`, `.badge.sev-*` pastels, `.ng-leg-line`), `App.tsx` initialized `"dark"` unconditionally without reading `localStorage` or `prefers-color-scheme`, and `NetworkGraphClone.tsx` hardcoded dark SVG node labels (`#ede8df`), halos/strokes (`#0a0908`), and bright yellow/pastel palettes (`#eab308`, `#facc15`, `#d4a64a`) with poor contrast on `#f6f4ef` light canvas. Additionally, visual inspection of `argus-v06-graph-light.png` revealed `trajectory` array JSON overflowing the node drawer and flex-shrink squishing `DOMAIN ATTRIBUTES`.
- **Decision**:
  - **Full CSS Tokenization & WCAG AA Enforcement (`styles.css`)**: Tokenized all surfaces, borders, buttons, badges, step pills, legends, and graph canvas tokens across `:root` (dark) and `[data-theme="light"]` (`#8a5205` bronze primary with `#ffffff` `--primary-fg` = 6.2:1, `#575048` muted text, `#15803d` step-done, `#475569`/`#64748b` edge stroke tokens).
  - **Theme Persistence & OS Default (`App.tsx`)**: Added `readInitialTheme()` reading `localStorage.getItem("argus-theme")` with fallback to `window.matchMedia("(prefers-color-scheme: light)")`, and synced changes to both `data-theme` attribute and `localStorage`.
  - **Live Theme-Reactive D3 SVG Graph (`NetworkGraphClone.tsx`)**: Added dual light/dark color maps (`CATEGORY_META_LIGHT/DARK`, `CLUSTER_COLORS_LIGHT/DARK`, `REL_COLORS_LIGHT/DARK`, `FALLBACK_REL_PALETTE_LIGHT/DARK`, `getThemeGraphColors`), `MutationObserver` watching `data-theme` on `document.documentElement`, in-place SVG fill/stroke/halo repaint (`paint-order: stroke fill`) without restarting D3 force layout, and excluded internal `trajectory` array from the node drawer while adding `flex-shrink: 0` on `.ng-drawer > *`.
  - **Automated WCAG AA + Browser Verification + Screenshots**: Added `tests/unit/test_theme_wcag.py` validating CSS token and D3 palette WCAG AA ratios (`>= 4.5:1` text, `>= 3.0:1` UI/SVG graphics), extended `tests/e2e/test_browser_playback.py` to test computed SVG contrast in Light Mode, `localStorage` reload persistence, and `prefers-color-scheme: light`, and captured `docs/argus-v06-{upload,results,graph,query}-{dark,light}.png` and `docs/argus-v06-progress-dark.png` with `0` console errors.
- **Alternatives considered**: Remounting or restarting the entire D3 simulation on theme change; rejected because in-place attribute updates preserve node coordinates and prevent visual jitter.
- **Reasoning**: Guarantees legible, accessible contrast across every page, SVG node/edge/label, and state transition in both dark and light modes.
- **Code/files affected**: `platform/ui/src/styles.css`, `platform/ui/src/App.tsx`, `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/dist/*`, `tests/unit/test_theme_wcag.py`, `tests/e2e/test_browser_playback.py`, `docs/argus-v06-*.png`, `docs/decisions.md`.
- **Consequences and risks**: Any new visual token added to CSS or `NetworkGraphClone.tsx` is automatically checked by `test_theme_wcag.py`.
- **Revisit trigger**: Addition of custom high-contrast or user-selectable themes.
- **Source**: User v0.6.0 Hardening Spec (Item 6)


## D-065 — Pipeline CPU/RAM Profiling and Lossless Performance Optimization
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 7)
- **Status**: accepted
- **Context**: Profiling real `tune` clips (`profile_pipeline.py`) showed `tareno-media.mp4` (`1280x720`, 59.2s) consuming `59.87s` and `1,964.6 MB` peak RSS due to decoding all `1,479` frames via `cap.read()`, copying 600 frames into `ClipRingBuffer` + concurrent raw `ffmpeg` encoding during YOLOX, copying frames again during annotation and `submit_frames`, running per-frame `int16` IR detection and full-8400 anchor `np.exp()` in `detectors.py`, and loading `yolox_s.onnx` eagerly at gateway boot (`206.6 MB` startup RSS). Testing a lower `(5 fps, 100 frames)` frame budget across all 7 `tune` clips caused track drops (`VID00003`: `1 -> 0`, `tareno`: `25 -> 20`, `basketball`: `34 -> 29`), so frame budget reduction was rejected.
- **Decision**:
  - **Shared ONNX Runtime Session Factory (`platform/libs/argus_common/onnx_utils.py`)**: Standardized `create_cpu_session()` (`ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `intra_op_num_threads=0` physical-core auto affinity) across `yolox_s`, `siglip_vision_int8`, `siglip_text_int8`, and `pose_mp`, and lazy-loaded `OnnxYoloxDetector.session` on first `.detect()` (`startup_rss_mb: 206.6 MB -> 126.4 MB`, `-38.8%`).
  - **Zero-Churn Detector Preprocessing & Anchor Prefilter (`detectors.py`)**: Subsampled `is_ir_grayscale` `[::16, ::16]`, cached `_CLAHE`, preallocated `_padded` and `_blob` buffers, and prefiltered `raw_preds[:, 4] >= 0.9 * conf_thresh` before `np.exp()` and coordinate decoding.
  - **Decode-Skip (`cap.grab()`) & Zero-Extra-Copy Video Pipeline (`ingest/pipeline.py`, `worker.py`, `gateway/app.py`)**: Added `sampled_only_ring` + `max_edge=960` to `read_video_samples()`, removed redundant 600-frame `ClipRingBuffer` flush during `run_feed_pipeline()`, passed `ir_hint` once per clip, moved `draw_frame_annotations(..., in_place=True)` + `submit_frames(..., copy_frames=False)` after domain agents with explicit `frames_bgr`/`best_image_bgr` cleanup, and switched progress updates to every 4 frames.
  - **SigLIP & Frontend Splitting (`domain_classifier.py`, `App.tsx`)**: Switched SigLIP batch resize to `INTER_LINEAR` into preallocated tensor and lazy-loaded `NetworkGraphClone` via `React.lazy()` + `Suspense` (`index.js: 165.87 KB` + `NetworkGraphClone.js: 100.27 KB`).
- **Alternatives considered**: Lowering `default_analysis_fps` / `max_frames_budget` to `(5 fps, 100 frames)`; rejected because empirical 7-clip evaluation proved it degrades track recall on `tareno-media`, `VID00003`, and `nsf-basketball-game`.
- **Reasoning**: Achieves `-15.3%` to `-38.8%` faster end-to-end execution, `2.6x–5.2x` faster video decode, and `-26.7%` to `-55.2%` lower peak RAM across all benchmarked clips with zero entity/track or domain regression.
- **Code/files affected**: `platform/libs/argus_common/onnx_utils.py`, `platform/services/inference_worker/{detectors,crop_relabeler,domain_classifier,domain_agents,worker}.py`, `platform/services/ingest/pipeline.py`, `platform/services/gateway/app.py`, `platform/ui/src/App.tsx`, `platform/ui/dist/*`, `docs/performance.md`, `docs/decisions.md`.
- **Consequences and risks**: Preserves `(10 fps, 180 frames)` accuracy guarantees while staying within ~428–880 MB peak RSS on an 8 GB CPU laptop.
- **Revisit trigger**: Switching to an INT8 YOLOX or NanoDet model or GPU ExecutionProvider in a future release.
- **Source**: User v0.6.0 Hardening Spec (Item 7)


## D-066 — Release v0.6.0 Versioning, SBOM/Documentation Sync, End-to-End Verification & Signed Manifest
- **Date**: 2026-12-08
- **Phase**: v0.6.0 Hardening, Cleanup & Optimization (Item 8)
- **Status**: accepted
- **Context**: Completed Items 1–7 of the v0.6.0 release (`D-059..D-065`): overfitting audit & held-out split (`tune` vs frozen `held_out`), VLM-free SigLIP crop relabeling & tracklet merge, loopback no-login default & non-loopback auth guard, removal of VLM/alerts/legacy/demo/duckdb/sqlite-vec, network graph controls cleanup, light/dark WCAG AA tokenization & contrast audit, and lossless CPU/RAM pipeline optimization. Documentation, version metadata, SBOM, skill references, full-suite verification, and signed release manifest remained to finalize v0.6.0.
- **Decision**:
  - **Version Bump & Metadata Sync**: Bumped version to `0.6.0` in `pyproject.toml`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `scripts/audit_licenses_and_sbom.py`, `scripts/release_manifest.py`, and `.agents/skills/argus-video-intelligence/SKILL.md`.
  - **Documentation & Skill Accuracy**: Updated `README.md`, `CHANGELOG.md`, and `.agents/skills/argus-video-intelligence/{SKILL.md,references/architecture-and-status.md,references/authoring-guide.md}` to remove retired VLM/legacy/DuckDB/sqlite-vec/`run_demo.py` references and align commands with `scripts/serve.py` and `scripts/eval_pipeline_sanity.py`; regenerated `docs/sbom-0.6.0.cdx.json` and `docs/license-audit.md` (`63` Python packages, `185` npm packages, `12` models, `0` secret hits, `0` license violations).
  - **Release Verification & Ed25519 Manifest**: Verified all `44` pytest tests (`tests/unit` + Playwright real-clip E2Es covering multi-upload isolation, restart persistence, Dahua IR, hierarchical domains including frozen `held_out` clip `highway-traffic.webm`, graph controls, Light/Dark WCAG SVG contrast, and H.264 clip playback), `ruff check .`, `vulture --min-confidence 80`, `npm run build`, `validate_skill.py`, and `validate-contribution`; generated and verified signed `releases/v0.6.0-manifest.json`.
- **Alternatives considered**: Keeping `0.5.0` version numbers until a later release; rejected because removing VLM/legacy subsystems and delivering hardening/theme/performance milestones defines v0.6.0 cleanly under SemVer.
- **Reasoning**: Single traceable, reproducible, and cryptographically signed release artifact set aligned with actual codebase state.
- **Code/files affected**: `pyproject.toml`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/test_release_and_hygiene.py`, `README.md`, `CHANGELOG.md`, `docs/{sbom-0.6.0.cdx.json,license-audit.md,decisions.md}`, `.agents/skills/argus-video-intelligence/{SKILL.md,references/*}`, `releases/v0.6.0-manifest.json`.
- **Consequences and risks**: Release v0.6.0 is self-contained, verified locally with zero Docker and zero VLM, and ready for tag/distribution.
- **Revisit trigger**: Next minor feature release (`v0.7.0`).
- **Source**: User v0.6.0 Hardening Spec (Item 8)


## D-067 — Compact Per-Entity & Run-Level Context Fingerprints with Lazy Migration
- **Date**: 2026-12-08
- **Phase**: v0.7.0 Cross-Video Context Map (Item 1)
- **Status**: accepted
- **Context**: Cross-video similarity and shared-concept linking require compact, reusable per-entity and run-level descriptors without re-decoding videos or slowing default single-clip runs (`<= 5%` budget).
- **Decision**:
  - **Versioned Schemas (`argus_common/schemas.py`)**: Added `EntityFingerprint` (`schema_version="1.0"`, motion descriptor `[mean_speed, max_speed, dir_hist_8bin, stationary_ratio, straightness, enter_side, leave_side, dwell_sec, size_change_ratio, dominant_dir]`, relation patterns, observable torso/lower HSV clothing histograms avoiding head region, posture geometry, base64 float16 SigLIP crop embedding, concept probe scores) and `RunFingerprint` (domain/sub-type, camera motion, environment, lighting, class counts, base64 float16 SigLIP scene embedding, scene concepts).
  - **SQLite WAL Persistence & Invalidation (`argus_common/storage.py`)**: Added `entity_fingerprints`, `run_fingerprints`, and `context_maps` tables; `delete_analysis_run(run_id)` deletes that run's fingerprints and automatically marks referencing `context_maps` as `status="outdated"`, while `delete_context_map()` never touches `analysis_runs`.
  - **Zero-Redundant-Decode Extraction & Lazy Backfill (`worker.py`, `domain_classifier.py`, `crop_relabeler.py`, `fingerprints.py`)**: Reused the open `SiglipVisionSession`, crop embeddings, and keyframe mean embedding already computed during v0.6.0 relabeling and domain classification (`<0.5s` overhead, no second video decode), and added `ensure_run_fingerprints()` for lazy backfill of pre-v0.7.0 runs using persisted graphs and thumbnails.
- **Alternatives considered**: Running separate full-frame encoding per track during Context Map build or adding `sqlite-vec`; rejected to keep RAM under ~500–880 MB and eliminate duplicate video decoding.
- **Reasoning**: Base64 float16 stores 768-dim vectors in ~2 KB per entity while keeping Upload->Results latency virtually unchanged.
- **Code/files affected**: `platform/libs/argus_common/{schemas,storage}.py`, `platform/services/inference_worker/{fingerprints,worker,domain_classifier,crop_relabeler}.py`, `platform/services/gateway/app.py`, `tests/unit/test_fingerprints_and_concepts.py`.
- **Consequences and risks**: Recomputed lazy fingerprints on pre-v0.7.0 runs without stored crops omit crop visual embeddings and rely on motion/class/relation signals.
- **Revisit trigger**: Addition of a new embedding backbone or schema version `"2.0"`.
- **Source**: User v0.7.0 Cross-Video Context Map Spec (Item 1)


## D-068 — Declarative Concept Registry, Rule+SigLIP Probe Scoring & Sensitive Probe Guardrails
- **Date**: 2026-12-08
- **Phase**: v0.7.0 Cross-Video Context Map (Item 2)
- **Status**: accepted
- **Context**: Context Map links rely on shared concepts (`object`, `held_or_carried_object`, `activity`, `relation_pattern`, `scene`) built declaratively with strict privacy/ethics validation and safe handling of sensitive zero-shot probes (`person_holding_weapon_like_object`).
- **Decision**:
  - **Declarative Concept Registry & Schema (`platform/registry/concepts.yaml`, `catalog/schemas/concepts.schema.json`)**: Defined 23 concepts with positive/negative prompts, monotonic linear calibration mapping (`confidence_calibration`), YAML-controlled confidence floors & negative margins, and optional deterministic geometry/motion rules so activity, object, relation-pattern, and scene concepts run even when SigLIP is absent.
  - **Contributor CLI Validation (`argus_common/contrib_cli.py`)**: Enforced schema compliance, 128 KB size cap, YAML anchor/tag/secret rejection, protected-trait and emotion inference bans, SPDX checks, and mandatory `min_confidence_floor >= 0.50` + `badge_text: "possible, unverified"` on any `sensitivity: sensitive` concept.
  - **Dual-Agreement Sensitive Probe Gate (`platform/services/inference_worker/concepts.py`)**: `sensitivity: sensitive` concepts require BOTH SigLIP margin pass (`>= min_confidence_floor` and `margin_vs_negative`) AND geometric partner/overlap agreement on the person track, are always labeled `"possible, unverified"`, and never claim weapon detection models exist.
- **Alternatives considered**: Hardcoding concept thresholds in Python or surfacing single-signal SigLIP matches on sensitive concepts; rejected because YAML-driven floors plus dual SigLIP+geometry gating are required to prevent ungrounded false positives.
- **Reasoning**: Keeps concept definitions contributor-extensible, inspectable, and completely free of protected-trait inference or LLM text generation.
- **Code/files affected**: `platform/registry/concepts.yaml`, `catalog/schemas/concepts.schema.json`, `platform/libs/argus_common/contrib_cli.py`, `platform/services/inference_worker/concepts.py`, `tests/unit/test_fingerprints_and_concepts.py`.
- **Consequences and risks**: Sensitivity probes depend on zero-shot SigLIP alignment and are NOT equivalent to a trained weapon detector; documented explicitly as `"possible, unverified"`.
- **Revisit trigger**: Integration of an Apache-2.0 CPU-viable handheld-object specialist model.
- **Source**: User v0.7.0 Cross-Video Context Map Spec (Item 2)


## D-069 — Cross-Run Similarity Engine, YAML Fusion Weights & Context Map API Endpoints
- **Date**: 2026-12-08
- **Phase**: v0.7.0 Cross-Video Context Map (Item 3)
- **Status**: accepted
- **Context**: Users need to compare 2+ completed video runs in a unified graph showing shared concepts, similar entity attributes/motion, and scene similarity with zero cross-video identity assertions, sub-10s build performance, non-destructive map deletion, and dual-clip evidence retrieval.
- **Decision**:
  - **YAML Fusion Weights & Thresholds (`platform/registry/context_map_weights.yaml`, `catalog/schemas/context-map-weights.schema.json`)**: Externalized all similarity weights (`class_match: 0.15`, `visual_cosine: 0.35`, `motion_sim: 0.20`, `relation_sim: 0.10`, `attribute_sim: 0.10`, `shared_concept: 0.10`), scene similarity weights, `default_min_confidence: 0.58`, `build_min_confidence: 0.42`, `top_k_per_entity: 3`, `max_cross_edges: 400`, and `max_runs_full_pair: 8` cap, validated by `argus_common.contrib_cli`.
  - **Vectorized Cross-Run Similarity Builder (`platform/services/inference_worker/context_map.py`)**: Computes NumPy cosine similarity across float16 entity/scene embeddings, motion histograms, HSV appearance attributes (excluding heads), relation graphs, and concept scores strictly across distinct `run_id` pairs (`run_i != run_j`). Emits `Video`, `Entity`, and `Concept` nodes plus `APPEARED_IN`, `SHARES_CONCEPT`, `SIMILAR_SCENE`, `SAME_CLASS`, `SIMILAR_MOTION`, and `SIMILAR_APPEARANCE_ATTRIBUTES` edges guarded by `_assert_safe_relation()` so identity claims (`SAME_PERSON`/`SAME_VEHICLE`) are impossible.
  - **Gateway REST Endpoints (`platform/services/gateway/app.py`)**: Added `/api/v1/concepts`, `POST /api/v1/context-maps` (rejects `< 2` runs with HTTP 400, backfills pre-v0.7.0 runs lazily), `GET /api/v1/context-maps`, `GET /api/v1/context-maps/{id}/graph` (Louvain + slider/sensitivity/type/run filtering), `GET /api/v1/context-maps/{id}/edges/{edge_id}/evidence` (dual clip URIs, frame offsets, crops, and 6-component table), and `DELETE /api/v1/context-maps/{id}` (preserves runs).
- **Alternatives considered**: Thresholding pairwise O(N^2) edges solely inside the browser without top-k degree bounds or run-pair caps; rejected because large multi-video maps would saturate D3 force layout and DOM nodes.
- **Reasoning**: Keeps similarity math transparent, linear-algebra fast, tunable in YAML, and strictly free of cross-camera re-identification.
- **Code/files affected**: `catalog/schemas/context-map-weights.schema.json`, `platform/registry/context_map_weights.yaml`, `platform/libs/argus_common/contrib_cli.py`, `platform/services/inference_worker/context_map.py`, `platform/services/gateway/app.py`, `tests/unit/test_context_map.py`, `docs/decisions.md`.
- **Consequences and risks**: When visual embeddings are unavailable on legacy runs or tiny crops, active similarity renormalizes over remaining non-visual components (`visual_renormalized: true` shown transparently in evidence).
- **Revisit trigger**: Scaling Context Maps beyond ~1,000 entities on CPU (approximate NN index or worker batching).
- **Source**: User v0.7.0 Cross-Video Context Map Spec (Item 3)


## D-070 — Context Map UI Tab, Reused D3 Graph Renderer, Side-by-Side Dual Video Evidence & WCAG Contrast Compliance
- **Date**: 2026-12-08
- **Phase**: v0.7.0 Cross-Video Context Map (Item 4)
- **Status**: accepted
- **Context**: Needed a dedicated top-bar Context Map tab integrated into the existing React/D3 UI without breaking existing single-run Network Graph controls/selectors, showing distinct `Video` (square), `Concept` (diamond), and `Entity` (circle) node shapes, run multi-select + build, confidence threshold slider, concept-type/run filters, sensitive `"possible, unverified"` opt-in toggle (off by default), and side-by-side H.264 dual video evidence + 6-component table on cross-run edges.
- **Decision**:
  - **Reused `NetworkGraphClone.tsx`**: Extended `NetworkGraphClone` via `mode="run" | "context_map"` so physics, zoom, drag, search, N-hop ego focus, `Find Path`, pair aggregation, annotations, PNG export, and Dark/Light WCAG themes are shared cleanly. Rendered nodes inside `<g class="ng-node">` with `<rect>` (`Video`), `<polygon>` (`Concept`), and `<circle>` (`Entity`/`Zone`/`Scene`, preserving backward compatibility with existing selectors).
  - **Concept & Dual-Clip Evidence Inspectors (`NetworkGraphClone.tsx`, `styles.css`)**: Added Concept node member inspector (confidence + `"Why"` basis + `"possible, unverified"` badge when sensitive), cross-run Edge Evidence popover showing Fused Confidence, anti-identity clarification, transparent 6-component table (`weight`, `score`, `contribution`), and side-by-side `evidence-video-a` / `evidence-video-b` `<video>` players synced to each entity's `offset_ms`.
  - **Context Map Top-Bar Tab (`platform/ui/src/App.tsx`)**: Added `Context Map` tab with multi-select run cards, `"Build Context Map"` action (disabled cleanly if `< 2` runs selected), saved maps switcher with non-destructive `"Delete Map (Keep Videos)"`, and `"outdated"` invalidation banner naming any deleted source run.
- **Alternatives considered**: Building a separate D3 component exclusively for Context Map; rejected so interaction fixes, Dark/Light contrast tokens, and Playwright-tested zoom/filter mechanics remain single-sourced.
- **Reasoning**: Maximizes code reuse, guarantees WCAG AA contrast parity across Dark and Light themes (`test_theme_wcag.py`), and keeps the UI strictly analysis-only with zero alert/threat/incident language.
- **Code/files affected**: `platform/ui/src/App.tsx`, `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/src/styles.css`, `docs/decisions.md`.
- **Consequences and risks**: Dense multi-run maps with >150 edges start cleanly filtered by the `58%` default `Min strength` slider; users can lower the slider down to `42%` interactively without re-running backend computation.
- **Revisit trigger**: Adding timeline playback synchronization across two evidence clips simultaneously.
- **Source**: User v0.7.0 Cross-Video Context Map Spec (Item 4)


## D-071 — Pair-Set Evaluation, ±20% Sensitivity Sweep, Sensitive Probe Audit & Scale Benchmark
- **Date**: 2026-12-08
- **Phase**: v0.7.0 Cross-Video Context Map (Item 5)
- **Status**: accepted
- **Context**: Needed an indicative multi-clip evaluation comparing Context Map cross-run linking on frozen `tune` vs `held_out` pairs, checking ±20% weight/threshold sensitivity, auditing sensitive probe false positives across all `14` public clips, and measuring max entity count under 10s build latency.
- **Decision**:
  - **Pair Suite (`evals/context_map_pairs.yaml`, `scripts/eval_context_map.py`)**: Created `4` `tune` pairs and `6` frozen `held_out` pairs using exact `evals/real_clips_split.yaml` split rules (zero video/thumbnail assets committed; `held_out` untouched by any threshold adjustment).
  - **Measured Indicative Results (`evals/context_map_eval_report.json`)**:
    - `tune` (`4` pairs at default `0.58` threshold): Precision **`1.00`**, Recall **`1.00`** (`2 TP, 0 FP, 2 TN, 0 FN`), identical across ±20% perturbations of fusion threshold (`0.464 / 0.58 / 0.696`), `visual_cosine` weight (`0.28 / 0.35 / 0.42`), and concept confidence floors (`11` rule matches at `-20% / baseline / +20%`).
    - Frozen `held_out` (`6` pairs at `0.58` threshold): Precision **`0.667` (`2/3`)**, Recall **`0.667` (`2/3`)** (`2 TP, 1 FP, 2 TN, 1 FN`); the single negative pair flagging (`bottle-detection.mp4` vs `vtest.avi`, `0.586`) genuinely contained a human presenter in the foreground matching `Person (Anonymous Track)`, while `person-bicycle-car-detection.mp4` had `1` tracked entity under the 72-frame eval cap.
    - **Sensitive Probe Audit (`person_holding_weapon_like_object`)**: **`0 / 98`** entities (`0` false positives across all `14` clips in `evals/real_clips/`). Explicitly notes that **no real weapon footage is present**, so audit verifies benign false-positive suppression only, not weapon recall.
    - **10-Second Scale Ceiling (`benchmark_context_map_scale`)**: **`240`** entities across `8` runs built in **`9.97 s`** (`9,966.28 ms`, `5.92 MB` traced Python allocation); `360` entities (`12` runs) took `24.81 s`.
- **Alternatives considered**: Raising similarity thresholds after observing the single `held_out` FP (`0.586`); rejected to uphold strict `held_out` hygiene and because a person was genuinely present in both clips.
- **Reasoning**: Establishes transparent, non-overfitted empirical baselines and clearly documents limitations and score-vs-accuracy distinction.
- **Code/files affected**: `evals/context_map_pairs.yaml`, `scripts/eval_context_map.py`, `evals/context_map_eval_report.json`, `docs/decisions.md`.
- **Consequences and risks**: Pair evaluation metrics remain indicative only (`10` total clip pairs); vectorizing per-pair attribute/motion lookups before future scale targets (>500 entities) will raise the 10-second entity cap significantly.
- **Revisit trigger**: Expanding the pair evaluation set with dedicated multi-camera public benchmarks or vectorizing Python pair loops for >500 entities under 10s.
- **Source**: User v0.7.0 Cross-Video Context Map Spec (Item 5)


## D-072 — Release v0.7.0 Playwright E2E Verification, Performance Benchmarks, SBOM & Ed25519 Manifest
- **Date**: 2026-12-08
- **Phase**: v0.7.0 Cross-Video Context Map (Item 6)
- **Status**: accepted
- **Context**: Finalized Item 6 validation for Release `0.7.0`: real-UI 4-clip Playwright Context Map E2E, incremental Upload->Results & DB footprint measurements, full-suite unit/integration/security/WCAG verification, skill/contribution validation, CycloneDX SBOM generation, and Ed25519 manifest signing.
- **Decision**:
  - **Playwright 4-Clip Context Map E2E (`tests/e2e/test_context_map_e2e.py`)**: Verified fresh-DB sequential UI upload of 2 roadway/vehicle clips (`car-detection.mp4`, `highway-traffic.webm`) and 2 person/other clips (`8MP-4K-Dahua-SnapYT.App.mp4`, `store-aisle-detection.mp4`), Context Map build, `Video`/`Concept`/`Entity` rendering, concept member inspector, `Min strength` slider updates, cross-run edge popover with transparent 6-component table and side-by-side `evidence-video-a`/`evidence-video-b` `<video>` streams, Dark & Light theme switching, gateway restart persistence, non-destructive map deletion preserving all 4 runs, and run deletion invalidating referencing maps (`status="outdated"`, banner rendered), with zero JS console errors (`182.04s`).
  - **Performance & DB Footprint (`docs/performance.md`)**: Measured `build_run_and_entity_fingerprints()` + `score_entity_and_run_concepts()` overhead at **`+0.030s`–`0.039s`** (`+0.10%` to `+0.17%`), average SQLite WAL record size **`4,259.6 B`** per `entity_fingerprint` and **`2,693.0 B`** per `run_fingerprint`, and 2-clip Context Map build in **`27.87 ms`** (`0.42 MB` traced RAM).
  - **Release `v0.7.0` Bump & Signing**: Bumped version to `0.7.0` across `pyproject.toml`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/test_release_and_hygiene.py`, `README.md`, `CHANGELOG.md`, `docs/context-map-spec.md`, and `.agents/skills/argus-video-intelligence/{SKILL.md,references/*}`; regenerated `docs/sbom-0.7.0.cdx.json` and `docs/license-audit.md` (removing superseded `docs/sbom-0.6.0.cdx.json`); and signed `releases/v0.7.0-manifest.json`.
- **Alternatives considered**: Keeping `0.6.x` patch version; rejected because Cross-Video Context Maps, Concept Registry, and new REST/UI workflows introduce substantial backwards-compatible functionality (`0.7.0`).
- **Reasoning**: Provides full empirical, reproducible, cryptographically verifiable release evidence across unit, static hygiene, security/ethics, WCAG contrast, and live browser E2E checks.
- **Code/files affected**: `tests/e2e/test_context_map_e2e.py`, `pyproject.toml`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/test_release_and_hygiene.py`, `README.md`, `CHANGELOG.md`, `docs/{context-map-spec.md,performance.md,sbom-0.7.0.cdx.json,license-audit.md,decisions.md}`, `.agents/skills/argus-video-intelligence/{SKILL.md,references/*}`, `releases/v0.7.0-manifest.json`.
- **Consequences and risks**: Release v0.7.0 is ready on `main`; sensitive weapon-like probes remain benign-clip FP audited only (`0/98`) pending future public test clips.
- **Revisit trigger**: Next minor feature release (`v0.8.0`).
- **Source**: User v0.7.0 Cross-Video Context Map Spec (Item 6)


## D-073 — Reintroduce Optional Local VLM via Separate `llama-server` Process (Partially Supersedes D-062)
- **Date**: 2026-12-09
- **Phase**: v0.8.0 Optional Local VLM (Item 1)
- **Status**: accepted
- **Context**: `D-062` (v0.6.0) removed all built-in VLM providers, prompts, cloud clients, and UI controls by user order. For v0.8.0, the user explicitly requested bringing back an **optional, default-OFF local-only VLM** powered by `ggml-org/SmolVLM2-500M-Video-Instruct-GGUF` (`Apache-2.0`, `Q8_0` + `mmproj`) running as a separate manual `llama-server.exe` process — with zero `torch`/`transformers` dependencies, zero mock/cloud providers, zero Ollama paths, and verified Vulkan GPU evidence on Windows (`NVIDIA GeForce GTX 1650`, `4149 MiB`). This decision partially supersedes `D-062` solely regarding the absence of optional local VLM integration (keeping legacy cloud/mock/Ollama/alert/agent theater permanently deleted).
- **Decision**:
  - **Manual Server Launch Helper (`scripts/start_vlm_server.py`)**: Locates `llama-server` cleanly (`ARGUS_LLAMA_SERVER_EXE` -> `PATH` -> WinGet `ggml.llamacpp*` packages scan), prints the exact launch command (`-hf ggml-org/SmolVLM2-500M-Video-Instruct-GGUF --host 127.0.0.1 --port 8081 -ngl 99 --ctx-size 2048`), and runs only when invoked manually by the user (never auto-spawned by Argus).
  - **Loopback Configuration & Minimal HTTP Client (`argus_common/config.py`, `platform/services/inference_worker/vlm_client.py`)**: Added `ARGUS_VLM_ENABLED` (default `false`) and `ARGUS_VLM_URL` (default `http://127.0.0.1:8081`) guarded by `validate_loopback_vlm_url()` (`127.0.0.1`, `localhost`, `::1` only; rejects non-loopback hosts, userinfo, and non-HTTP schemes). Implemented sequential `LocalLlamaVlmClient` over `httpx` with strict timeouts, `temperature=0.0`, no retries, explicit error classes (`VlmUnreachableError`, `VlmTimeoutError`, `VlmResponseError`), `probe_health()`, and strict output guards/sanitizer.
  - **Empirical Vulkan GPU Offload Verification (`llama-server` `b13059`)**: `--list-devices` reported `Vulkan0: Intel(R) UHD Graphics` (`4014 MiB`) and `Vulkan1: NVIDIA GeForce GTX 1650` (`4149 MiB`, `3556 MiB` free). Verbose startup logs loaded `ggml-vulkan.dll`; testing cached `SmolVLM2-500M-Video-Instruct-Q8_0.gguf` (`436.8 MB`) + `mmproj` (`108.8 MB`) measured:
    - Default (no GPU flags): `prompt eval = 560.69 ms / 218 tokens` (`388.81 tok/s`), `eval = 219.60 ms / 32 tokens` (`141.17 tok/s`), warm `0.444s–0.458s`, RAM `550.8 MB`.
    - Explicit `--device Vulkan1 -ngl 99` (GTX 1650): `prompt eval = 550.06 ms` (`396.32 tok/s`), `eval = 217.19 ms` (`142.73 tok/s`), warm `0.459s–0.466s`, RAM `550.8 MB`.
    - Forced CPU-only (`--device none -ngl 0 --no-mmproj-offload`): `prompt eval = 6,493.30 ms` (`33.57 tok/s`, **11.8× slower**), `eval = 493.69 ms / 19 tokens` (`36.46 tok/s`, **3.9× slower**), RAM `634.7 MB` (`+84 MB`).
    - Forced Intel iGPU (`--device Vulkan0 -ngl 99`): emitted `ggml_vulkan: Vulkan0: host memory import failed, using staging`. Default offload already targets GPU on this host; `--device Vulkan1 -ngl 99` explicitly pins the GTX 1650 cleanly on dual-GPU laptops.
- **Alternatives considered**: Reintroducing the legacy multi-provider `vlm_client.py` (cloud + Ollama + mock) or `transformers` Python inference; rejected to keep zero heavy ML dependencies, zero mock/cloud complexity, and strict user control.
- **Reasoning**: Out-of-process `llama-server` uses GTX 1650 Vulkan acceleration seamlessly at ~551 MB system RAM without slowing default CPU ONNX runs (`ARGUS_VLM_ENABLED=false`).
- **Code/files affected**: `platform/libs/argus_common/config.py`, `scripts/start_vlm_server.py`, `platform/services/inference_worker/vlm_client.py`, `docs/decisions.md`.
- **Consequences and risks**: When `ARGUS_VLM_ENABLED=true` and `llama-server` is stopped, health status honestly reports `VLM: server unreachable`.
- **Revisit trigger**: Adding another local OpenAI-compatible runtime or upgrading default HuggingFace quant.
- **Source**: User v0.8.0 Optional Local VLM Spec (Item 1) & empirical `llama-server` `b13059` benchmarks


## D-074 — Constrained Local VLM Prompt Registry, Output Guards, Face-Blurred Stage & Run Storage
- **Date**: 2026-12-09
- **Phase**: v0.8.0 Optional Local VLM (Item 2)
- **Status**: accepted
- **Context**: Small 500M VLMs hallucinate or emit generic filler on long prompts, and VLM outputs must remain strictly isolated from detector/tracker/SigLIP labels, geometric relationship basis, `summary_text` facts, and Context Map similarity.
- **Decision**:
  - **Declarative Prompt Registry (`platform/registry/vlm_prompts.yaml`, `catalog/schemas/vlm-prompts.schema.json`, `argus_common/contrib_cli.py`)**: Externalized constrained `keyframe_scene_caption` (`max_tokens=60`, `<=2` sentences) and `entity_crop_brief` (`max_tokens=16`, `<=8` words) prompts validated by `argus_cli validate-contribution` (JSON Schema + prompt-injection + protected-trait/emotion bans).
  - **Guards & Sanitizer (`platform/services/inference_worker/vlm_client.py`)**: Rejects empty outputs, n-gram repetition loops (`>=3` consecutive identical words or `>=45%` bigram repetition), over-length output, and non-ASCII gibberish; scrubs protected-trait/emotion terms via word-boundary regex; truncates safely; and stores `{raw_text, sanitized_text, reject_reason, sanitized_terms, prompt_id, model_name, latency_ms}` cleanly.
  - **Isolated Face-Blurred Pipeline Stage (`worker.py`, `schemas.py`, `gateway/app.py`)**: Executes sequentially at stage `90–91%` ONLY when `ARGUS_VLM_ENABLED=true` and server `/health` is reachable (at most `3` evenly spaced keyframes with person upper-head Gaussian blur, plus at most `5` top-ranked face-blurred entity crops via `_blur_faces_in_crop`). Stores `vlm_report` on `AnalysisRunRecord` (auto-deleted with the run; default `{}` supports seamless lazy migration), attaches non-authoritative `vlm_description` / `vlm_badge_label` / `vlm_latency_ms` strictly for display on `Entity` nodes, never alters `summary_text`, `label`, `detector_class`, `label_provenance`, `basis`, or `EntityFingerprint`, and never fails the parent run if `llama-server` errors or times out. Added `/api/v1/vlm/status` and `/api/v1/vlm/config` (loopback-validated, persisted in `StateStore` `app_settings`).
- **Alternatives considered**: Passing unblurred full frames or writing VLM text into `GraphEdge` / `EntityFingerprint`; rejected because privacy and non-contamination invariants forbid sending unblurred faces or mixing VLM guesses with geometry/SigLIP facts.
- **Reasoning**: Strict prompt & word caps eliminate long-form drift, sequential face-blurred requests cap latency, and separate `vlm_report` storage guarantees identical default-OFF behavior.
- **Code/files affected**: `catalog/schemas/vlm-prompts.schema.json`, `platform/registry/vlm_prompts.yaml`, `platform/libs/argus_common/{contrib_cli,schemas}.py`, `platform/services/inference_worker/{vlm_client,worker}.py`, `platform/services/gateway/app.py`, `docs/decisions.md`.
- **Consequences and risks**: When `vlm_enabled=true` and server is down, pipeline adds zero HTTP latency beyond a 2s `/health` check and records `"server_unreachable"` cleanly.
- **Revisit trigger**: Expanding prompt variants (e.g. scene anomaly confirmation) or per-run VLM re-query actions.
- **Source**: User v0.8.0 Optional Local VLM Spec (Item 2)


## D-075 — Optional Local VLM UI Status Pill, Manual Start Helper & Side-by-Side Badges
- **Date**: 2026-12-09
- **Phase**: v0.8.0 Optional Local VLM (Item 3)
- **Status**: accepted
- **Context**: Users must see truthful VLM state (`off`, `ready (SmolVLM2-500M)`, `server unreachable`), toggle VLM persistence without restarting, see the exact manual launch command when unreachable, and view VLM text separately side-by-side with detector/SigLIP labels with per-item latency and full dark/light WCAG AA contrast.
- **Decision**:
  - **CSS Tokens & WCAG AA (`platform/ui/src/styles.css`, `tests/unit/test_theme_wcag.py`)**: Added `--vlm-fg`, `--vlm-bg`, `--vlm-border` in both `:root` (dark `#c4b5fd`) and `[data-theme="light"]` (`#5b21b6`) and extended `test_styles_css_tokens_meet_wcag_aa` so `--vlm-fg` is enforced at `>= 4.5:1` across all dark and light surface tokens.
  - **Top Bar & Unreachable Helper (`platform/ui/src/App.tsx`)**: Added `data-testid="vlm-status-pill"`, `data-testid="vlm-toggle-btn"` (`POST /api/v1/vlm/config`), and `data-testid="vlm-start-helper"` displaying exact `uv run python scripts/start_vlm_server.py --port 8081` + `Check VLM Server` when unreachable.
  - **Side-by-Side Results & Graph Inspector (`App.tsx`, `NetworkGraphClone.tsx`)**: Added `data-testid="results-vlm-panel"` and `data-testid="flashcard-vlm-box"` showing `VLM-described (SmolVLM2-500M)` badges next to system labels and latency ms on hover/display while leaving `detector_class`, `label`, `label_provenance`, `summary_text`, and edge `basis` unchanged.
- **Alternatives considered**: Inline editing of detector labels with VLM descriptions or auto-spawning `llama-server` from UI click; rejected per strict non-overwrite and manual-server-start rules.
- **Reasoning**: Clear visual separation prevents users from confusing small-VLM captions with deterministic tracker/SigLIP labels, and persisted server-side toggle ensures consistency across page reloads.
- **Code/files affected**: `platform/ui/src/styles.css`, `platform/ui/src/App.tsx`, `platform/ui/src/components/NetworkGraphClone.tsx`, `tests/unit/test_theme_wcag.py`, `docs/decisions.md`.
- **Consequences and risks**: Adds negligible CSS/TSX overhead (~3 KB bundle delta); light-mode purple token verified by WCAG test suite.
- **Revisit trigger**: Adding additional VLM server presets or multi-crop carousel preview.
- **Source**: User v0.8.0 Optional Local VLM Spec (Item 3)


## D-076 — Honest VLM Control & 14-Clip Indicative Evaluation Findings
- **Date**: 2026-12-09
- **Phase**: v0.8.0 Optional Local VLM (Item 4)
- **Status**: accepted
- **Context**: Small 500M VLMs carry hallucination risk on ambiguous or blank images; we required empirical latency, memory, control behavior, and indicative agreement across `tune` (`7` clips) and frozen `held_out` (`7` clips) before release.
- **Decision**:
  - **Control Results (`scripts/eval_vlm.py`)**: On uniform gray `320x240` (`Control (a)`), the scene prompt honestly answered `"The scene is devoid of any discernible objects, vehicles, people, or surroundings."`, whereas the constrained crop prompt **hallucinated `"The object is a black and white cat."`**, and on the `sigma=25` blurred real Dahua crop (`Control (b)`), **hallucinated `"The object is a black and white dog."`**. This confirms small VLM crop descriptions must remain clearly badged as optional guesses and never drive labels, geometry, or alerts.
  - **Indicative Crop Agreement (`58` crops across `14` real clips, Vulkan1 GTX 1650)**:
    - `tune` (`7` clips, `28` crops): `17/28` (`60.7%` indicative agreement; `person` `13/17`, `car` `4/4`; including `tareno-media.mp4` `3/5` & CCTVDOC 1080P `3/5`). Disagreements exposed both VLM context misses (`Chair-3 -> sitting`, `Pallet-1 -> cardboard box`) and genuine VLM insight on COCO false alarms (`car-detection.mp4` `Cell_phone-1 -> white sedan`, `VID00003` `Umbrella-1 -> fireworks`).
    - Frozen `held_out` (`7` clips, `30` crops, untouched by any tuning): `27/30` (`90.0%` indicative agreement; `person` `13/16`, `car` `6/6`, `bottle` `5/5`, `chair` `1/1`, `bicycle` `1/1`, `truck` `1/1`).
  - **Latency & Peak Memory**: Cold first request `777.3 ms`; warm keyframe mean `966.5 ms`; warm crop mean `720.7 ms`; mean added VLM stage time `+5.902 s/clip`. Peak RSS: `llama-server` `654.5 MB`, Argus worker `2,184.0 MB`.
  - **Pipe Deadlock & Sanitizer Fix**: Redirected `llama-server` subprocess stdio away from an unbuffered `PIPE` in `scripts/eval_vlm.py` (preventing 64 KB pipe stall after ~9 clips), and scoped `black|white` inside `_SENSITIVE_TERM_RE` to contextual person phrases so object colors like `"white sedan"` and `"black tires"` are preserved cleanly.
- **Alternatives considered**: Raising VLM prompt complexity or dropping entity crops on low resolution; rejected because `<=8`-word factual bounds + separate `VLM-described` UI presentation preserves safety without hiding limits.
- **Reasoning**: Transparent documentation of real hallucinations (`cat`/`dog` on blank/blurred controls, vehicle-interior guess on `tree.avi`) and pipe/sanitizer fixes builds real trust.
- **Code/files affected**: `scripts/eval_vlm.py`, `platform/services/inference_worker/vlm_client.py`, `tests/unit/test_vlm_client_and_pipeline.py`, `.gitignore`, `docs/decisions.md`.
- **Consequences and risks**: Agreement percentages are strictly indicative lexical matches over a 14-clip convenience set without ground truth.
- **Revisit trigger**: Expanding `evals/` with ground-truth attribute labels or swapping in a stronger local VLM model.
- **Source**: `evals/vlm_eval_report.json` (`14` real clips + `3` control checks) & User v0.8.0 Spec (Item 4)


## D-077 — v0.8.0 Release Verification, VLM-OFF Regression Parity & SBOM/Manifest Sign-Off
- **Date**: 2026-12-09
- **Phase**: v0.8.0 Optional Local VLM (Item 5)
- **Status**: accepted
- **Context**: Final release readiness required full unit and E2E test coverage (including all 5 existing VLM-OFF regression tests and optional live VLM UI flow), paired `<= 5%` VLM-OFF runtime verification vs `v0.7.0`, accurate documentation removing stale `"no VLM"` wording, updated SBOM/catalog entries (`smolvlm2-500m-instruct` Apache-2.0 + external `llama.cpp` MIT), and signed `releases/v0.8.0-manifest.json`.
- **Decision**:
  - **Test Suite & Live Integration (`tests/unit/test_vlm_client_and_pipeline.py`, `tests/e2e/test_vlm_optional_e2e.py`)**: Added loopback URL validation, output guards, failure isolation (`fake` stdlib `ThreadingHTTPServer`), `test_real_llama_server_vlm_smoke` (executes against real `llama-server` if running on `127.0.0.1:8081`, otherwise explicitly `pytest.skip`s), and Playwright VLM E2E verifying status pill transitions, start helper, side-by-side Results + Flash Card badges, non-overwrite of `summary_text` and system labels, Dark/Light contrast, zero console errors, and server-stop handling.
  - **VLM-OFF Performance Parity (`docs/performance.md`)**: Measured `run_constrained_vlm_stage(vlm_enabled=False)` overhead at `0.007 ms` and confirmed same-day paired timings on `8MP-4K-Dahua-SnapYT.App.mp4`, `store-aisle-detection.mp4`, and `tareno-media.mp4` show `-6.3%` to `-13.6%` (`<= 5%` regression ceiling cleanly satisfied) vs `v0.7.0` (`285dace`).
  - **SBOM, Release Manifest & Docs**: Bumped `0.8.0` across `pyproject.toml`, `platform/ui/package.json`, `gateway/app.py`, `audit_licenses_and_sbom.py`, `SKILL.md`, `README.md`, and `CHANGELOG.md`; registered external optional `smolvlm2-500m-instruct` (`Apache-2.0`, `enabled_by_default: false`); excluded gitignored `evals/*.html` and `vlm_eval_report.json` in `release_manifest.py`; generated `docs/sbom-0.8.0.cdx.json` and signed `releases/v0.8.0-manifest.json`.
- **Alternatives considered**: Leaving `llama-server` auto-managed or bundling `ggml` binaries inside Python wheels; rejected to preserve Apache-2.0 clean packaging and user control.
- **Reasoning**: All v0.8.0 invariants (default OFF parity, loopback isolation, strict non-overwrite, honest UI/docs, zero console errors) are backed by automated tests and reproducible artifacts.
- **Code/files affected**: `pyproject.toml`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `catalog/models/models.yaml`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/{test_vlm_client_and_pipeline,test_release_and_hygiene}.py`, `tests/e2e/test_vlm_optional_e2e.py`, `.agents/skills/argus-video-intelligence/**`, `README.md`, `CHANGELOG.md`, `docs/{vlm-spec,performance,license-audit,decisions}.md`, `docs/sbom-0.8.0.cdx.json`, `releases/v0.8.0-manifest.json`.
- **Consequences and risks**: Live VLM behavior depends on user starting `llama-server` separately; small-VLM crop hallucination documented transparently in `docs/vlm-spec.md`.
- **Revisit trigger**: Next minor release (`v0.9.0`) or swapping VLM GGUF defaults.
- **Source**: User v0.8.0 Optional Local VLM Spec (Item 5)


## D-078 — Hybrid VLM Default ON When Reachable, `--with-vlm` Lifecycle & GTX 1650 `Vulkan1` Proof (Partially Supersedes D-073)
- **Date**: 2026-12-10
- **Phase**: v0.9.0 VLM Semantic Engine — Hybrid (Item 1)
- **Status**: accepted
- **Context**: In v0.8.0 (`D-073`), local `SmolVLM2-500M` defaulted to `off` and required separate manual startup. The user promoted `SmolVLM2-500M` (via loopback `llama-server` only) into the hybrid semantic layer alongside YOLOX/ByteKalman/SigLIP, requiring one-command lifecycle management (`--with-vlm`), `ARGUS_VLM_ENABLED=true` by default with graceful unreachable skip, and hard GPU log proof.
- **Decision**:
  - **Default Config & Budget Knobs (`platform/libs/argus_common/config.py`)**: Set `ARGUS_VLM_ENABLED=true` by default (`vlm_enabled=True`) alongside `ARGUS_VLM_TIME_BUDGET_S=180.0`, `ARGUS_VLM_ENTITY_CAP=12`, and `ARGUS_VLM_KEYFRAME_CAP=8`. When `llama-server` `/health` is unreachable, analysis completes normally with `"VLM unreachable, semantic layer skipped"` (zero fake/mock output).
  - **One-Command Launcher & Clean Shutdown (`scripts/start_vlm_server.py`, `scripts/serve.py`)**: Added `--with-vlm`, `--vlm-port`, and `--vlm-device` to `serve.py`, spawning `llama-server` on `127.0.0.1` via `start_vlm_subprocess()`, waiting for `/health`, and stopping it cleanly on `atexit`, `SIGINT`/`SIGTERM`, or `uvicorn` exit. Without `--with-vlm`, behavior matches v0.8.0 (user may start `llama-server` manually). Added `select_preferred_vulkan_device()` preferring discrete GPUs over Intel UHD, and `find_cached_smolvlm_files()` to boot instantly from local HF cache when present.
  - **Verified GPU Evidence (`llama-server b13059 --verbose --list-devices`)**: `--list-devices` reports `Vulkan0: Intel(R) UHD Graphics` and `Vulkan1: NVIDIA GeForce GTX 1650 (4149 MiB, 3558 MiB free)`. With `-ngl 99 --device Vulkan1`, `llama-server` logs `llama_prepare_model_devices: using device Vulkan1 (NVIDIA GeForce GTX 1650) (0000:01:00.0)`, `load_tensors: offloaded 33/33 layers to GPU` (`366.93 MiB`), `llama_kv_cache: Vulkan1 KV buffer size = 320.00 MiB`, and `mtmd_backends: using Vulkan1 backend`, executing warm inference in `564.6 ms` (`424.90 tok/s` prompt eval, `137.44 tok/s` eval; cold `614.5 ms`) versus CPU-only (`--device none -ngl 0 --no-mmproj-offload`) at `4,524.7 ms` warm (`35.32 tok/s` prompt eval) — **`8.0x` faster wall-clock and `12.0x` faster prompt eval**. Leaving `--device` unset suffered a `4,875.1 ms` cold penalty (`32.19 tok/s`).
- **Alternatives considered**: Bundling Python torch/transformers or auto-spawning `llama-server` without `--with-vlm`; rejected to preserve clean subprocess boundaries and Apache-2.0 lightness.
- **Reasoning**: Making hybrid VLM active whenever reachable while failing safely when absent gives instant out-of-the-box utility for `--with-vlm` users without breaking lightweight CPU-only workflows.
- **Code/files affected**: `platform/libs/argus_common/config.py`, `scripts/start_vlm_server.py`, `scripts/serve.py`, `platform/services/inference_worker/{vlm_client,worker}.py`, `platform/services/gateway/app.py`, `docs/decisions.md`.
- **Consequences and risks**: Standalone unit tests creating `ArgusSettings()` without explicit `vlm_enabled=False` will default to probing `127.0.0.1:8081` for `/health` (`<= 1.5s` fail-fast).
- **Revisit trigger**: Switching VLM server runtime or adding multi-GPU scheduling.
- **Source**: User v0.9.0 Hybrid VLM Spec (Item 1) & local `llama-server b13059` verbose GPU probe


## D-079 — Hybrid Sequential VLM Semantic Passes (Entity, Keyframe, Closed-Vocab Relations) & Budget Guard (Partially Supersedes D-073)
- **Date**: 2026-12-10
- **Phase**: v0.9.0 VLM Semantic Engine — Hybrid (Item 2)
- **Status**: accepted
- **Context**: In v0.8.0 (`D-073`), VLM outputs were short free-text captions limited to `<= 3` keyframes and `<= 5` crops, and never generated graph edges. For v0.9.0 Item 2, the hybrid semantic layer runs three sequential budgeted passes over face-blurred images (`entity` structured JSON, `keyframe` scene narrative, and closed-vocabulary `relation_frame` JSON between tracked IDs) while still preserving deterministic labels, system-written `basis`, protected-trait/emotion sanitization, and a hard per-run time budget (`ARGUS_VLM_TIME_BUDGET_S`, default `180 s`).
- **Decision**:
  - **Prompt Registry (`platform/registry/vlm_prompts.yaml`, `catalog/schemas/vlm-prompts.schema.json`)**: Bumped registry schema to `2.0` (`keyframe_scene_caption`, `entity_crop_brief`, and `relation_frame_json`), adding schema validation for `target: "relation_frame"`, `closed_actions` (`standing`, `walking`, `sitting`, `carrying`, `holding`, `pushing`, `driving`, `stationary`, `other`), and closed `closed_relations` (`HOLDING`, `CARRYING`, `SITTING_ON`, `STANDING_NEAR`, `WALKING_WITH`, `FOLLOWING`, `LOADING`, `OPERATING`, `FACING`, `OTHER_NONE`).
  - **Sequential Budgeted Passes & Guards (`platform/services/inference_worker/vlm_client.py`)**:
    - Entity pass processes up to `vlm_entity_cap=12` tracks sorted by `frame_count * bbox_area`, extracts JSON `{object, action, held_object (<=3 words), clothing_color}`, detects disagreement with `detector_class`/`label`, and attaches VLM properties side-by-side (`vlm_action`, `vlm_held_object`, `vlm_clothing_color`, `vlm_disagrees`) without overwriting YOLOX/SigLIP labels.
    - Keyframe pass selects up to `vlm_keyframe_cap=8` frames combining evenly spaced samples and L1 scene-change peaks (`select_keyframes_and_scene_changes()`).
    - Relation pass annotates up to `4` multi-entity keyframes (`>= 2` tracked boxes with track IDs drawn), parses strict JSON via `parse_relation_json_response()` (rejecting unparseable JSON, unknown IDs, unknown relations, and self-edges), and verifies each edge against normalized box geometry (`verify_vlm_edge_geometry`: `edge_gap <= 0.14` or `center_dist <= 0.28` or `iou > 0`).
    - Edge provenance & rule confidence: VLM edges are stored with `edge_source="vlm_proposed"`, system-written `basis="vlm:<model>:<prompt_id>:frame@<mm:ss>"`, VLM phrase in `claim`, rule-derived confidence (`0.48` if geometry-consistent else `0.18`, `+ 0.08` per additional consistent frame, capped at `0.85`), and distinct aggregation grouping by `(src_id, rel_type, dst_id, edge_source)` in `domain_agents.aggregate_pair_edges`.
    - Hard time budget (`time_budget_s=180.0`): stops cleanly when exhausted and explicitly marks unvisited entities/keyframes `"not_processed"` while reporting `"VLM step: i of n"` progress.
  - **Worker Integration (`platform/services/inference_worker/worker.py`)**: Executes `run_constrained_vlm_stage` prior to fingerprinting/clip-annotation and folds `proposed_edges` into `all_edges`.
- **Alternatives considered**: Running VLM asynchronously in parallel threads or trusting raw free-form relation sentences; rejected to respect single-GPU VRAM/thermal limits (`GTX 1650`) and eliminate ungrounded or identity-inventing edges.
- **Reasoning**: Closed vocabularies, strict JSON/ID checks, box-geometry verification, and system-generated `basis` keep the semantic layer inspectable and non-destructive.
- **Code/files affected**: `catalog/schemas/vlm-prompts.schema.json`, `platform/registry/vlm_prompts.yaml`, `platform/libs/argus_common/schemas.py`, `platform/services/inference_worker/{vlm_client,domain_agents,worker}.py`, `docs/decisions.md`.
- **Consequences and risks**: VLM-proposed edges must be filtered in UI by `edge_source` and default-hidden when `geometry_consistent=False` (implemented in Item 3). Legacy v0.8.0 unit assertions checking `len(keyframes) == 3` or `"VLM: server unreachable"` need updating to v0.9.0 caps/status strings.
- **Revisit trigger**: Adding multi-GPU batching or changing the closed relation vocabulary.
- **Source**: User v0.9.0 Hybrid VLM Spec (Item 2)


## D-080 — VLM-Proposed Dashed Edges, Model Claim Separation, Verification Toggles & Scene Narrative Block
- **Date**: 2026-12-10
- **Phase**: v0.9.0 VLM Semantic Engine — Hybrid (Item 3)
- **Status**: accepted
- **Context**: With VLM passes producing structured entity attributes and closed-vocabulary relation proposals, the UI and graph must surface VLM edges, claims, disagreements, and narrative captions transparently without ever letting model output alter geometry edges, `summary_text`, or authoritative entity labels.
- **Decision**:
  - **VLM Edge Rendering & Distinct Pair Aggregation (`platform/ui/src/components/NetworkGraphClone.tsx`)**: Rendered `edge_source="vlm_proposed"` edges as dashed amber strokes (`var(--warn)` via `tc.warn`, `stroke-dasharray="6,4"`, WCAG AA verified in `test_theme_wcag.py`), and separated `"vlm"` vs `"sys"` buckets in `aggregateByPair` so VLM edges never replace or merge with deterministic geometry edges.
  - **Verification Filter & Edge Source Chips**: Added `Show VLM-inconsistent` checkbox (default `false`, hiding `geometry_consistent === false` VLM proposals by default) and `All` / `Geometry` / `Agents` / `VLM-proposed` filter chips (`edge-source-filter-pills`).
  - **Inspector & Flash Card Provenance**:
    - Edge inspector & connection list show `VLM-proposed (SmolVLM2-500M)` badge, `geometry-consistent` / `geometry-inconsistent` badge, separate `Model claim:` (`edge.claim`), system-written `basis` (`vlm:<model>:<prompt_id>:frame@<mm:ss>`), rule check distances, and an explicit note that confidence comes from rule verification and multi-frame agreement (not accuracy).
    - Entity inspector (`entity-flash-card`) and hover tooltips display `Object`, `Action`, `Held`, `Clothing` color side-by-side next to the system `detector/SigLIP` label with a `disagrees` badge (`flashcard-vlm-disagrees`) when VLM and detector/SigLIP disagree.
  - **Scene Narrative Separation (`platform/ui/src/App.tsx`)**: Renamed the Results VLM section to `"VLM Scene Narrative"` with a permanent `"model-written, may contain errors"` disclaimer badge placed below the deterministic `timeline-summary-card`, plus budget exhaustion and proposed/inconsistent counts.
  - **Deterministic Layout Settled Signal**: Exposed `data-layout-settled="false|true"` on `<svg>` (transitions on D3 `alpha < 0.06` or `simulation.on("end")`) so automated UI tests can issue real mouse clicks without timing sleeps.
- **Alternatives considered**: Merging VLM claims directly into existing edge `basis` or showing `geometry-inconsistent` edges by default; rejected to keep system geometry verifiable and prevent graph clutter.
- **Reasoning**: Clear visual separation (`dashed amber`, `model claim` vs system `basis`, `model-written, may contain errors`) lets users benefit from semantic VLM context without mistaking model proposals for deterministic measurements.
- **Code/files affected**: `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/src/App.tsx`, `platform/services/gateway/app.py`, `tests/unit/test_theme_wcag.py`, `docs/decisions.md`.
- **Consequences and risks**: Built bundle size checked at `NetworkGraphClone-pBtk9h88.js` (`115.62 kB`), `index-BY29Qofw.js` (`178.56 kB`); requires E2E Playwright verification in Item 6.
- **Revisit trigger**: Introducing additional edge providers or confidence calibration changes.
- **Source**: User v0.9.0 Hybrid VLM Spec (Item 3)


## D-081 — Context Map `vlm_activity` Similarity Signal & Verification of `possible/unverified` Default OFF
- **Date**: 2026-12-10
- **Phase**: v0.9.0 VLM Semantic Engine — Hybrid (Item 4)
- **Status**: accepted
- **Context**: Cross-Video Context Maps previously compared entities using only `class_match`, `visual_cosine`, `motion_sim`, `relation_sim`, `attribute_sim`, and `shared_concept`. For v0.9.0 Item 4, VLM `action` and `held_object` tags needed to join similarity scoring as a separate, toggleable component (`vlm_activity`) while preserving the anti-identity rule, without penalizing VLM-absent runs, and resolving whether `Show possible/unverified concepts` should default ON or OFF.
- **Decision**:
  - **Registry Weight Config (`platform/registry/context_map_weights.yaml`, `catalog/schemas/context-map-weights.schema.json`)**: Updated `weights_version` to `"1.1"`, adding optional schema field `vlm_activity: 0.08` alongside rebalanced weights (`class_match: 0.14`, `visual_cosine: 0.32`, `motion_sim: 0.18`, `relation_sim: 0.10`, `attribute_sim: 0.09`, `shared_concept: 0.09`, sum `1.00`). Keeping `vlm_activity` optional in schema `required` preserves backwards compatibility with `1.0` test YAMLs.
  - **Fingerprint & Similarity Component (`fingerprints.py`, `worker.py`, `context_map.py`)**: Extracted observable `vlm_action` and `vlm_held_object` into `EntityFingerprint.vlm_attributes` in both `build_run_and_entity_fingerprints` and `ensure_run_fingerprints`. Implemented `_vlm_activity_similarity()` in `context_map.py` (comparing ONLY action group/exact match + held_object overlap, never biometric or clothing re-ID). When either entity lacks VLM tags or `include_vlm_signal=False`, `vlm_activity` is marked inactive and `active_w` renormalizes over remaining signals. Any cross-run edge where `vlm_activity > 0` receives `"includes_vlm_signal": true`, badge `"includes VLM-derived signal"`, and dynamic query-time recomputation when toggled off via `GET /api/v1/context-maps/{id}/graph?include_vlm_signal=false`.
  - **UI Toggle (`App.tsx`, `NetworkGraphClone.tsx`)**: Added `"Include VLM-derived signal"` checkbox (`toggle-cm-vlm-signal`, default `true`) in Context Map toolbar and distinct `"includes VLM-derived signal"` badges on connection rows and edge popovers.
  - **`Show possible/unverified concepts` Default Toggle Decision**: Verified both `D-070` ("sensitive `possible, unverified` opt-in toggle (off by default)") and `docs/context-map-spec.md` §1.4 ("hidden by default in the UI (`Show possible/unverified concepts = false`)") intentionally keep `cmShowSensitive = false` by default to prevent misleading false-positive weapon probes on benign handheld items while preserving instant opt-in reveal on saved maps.
- **Alternatives considered**: Switching `cmShowSensitive` to `true` by default or folding VLM clothing color into `vlm_activity`; rejected to respect `docs/context-map-spec.md` §1.4 (`D-070`), prevent appearance re-ID drift, and preserve zero-shot safety.
- **Reasoning**: Making `vlm_activity` transparent, weight-isolated, and dynamically toggleable lets users inspect exactly how VLM semantic tags affect cross-video affinity while keeping runs without VLM completely unpenalized.
- **Code/files affected**: `platform/registry/context_map_weights.yaml`, `catalog/schemas/context-map-weights.schema.json`, `platform/services/inference_worker/{fingerprints,worker,context_map}.py`, `platform/services/gateway/app.py`, `platform/ui/src/{App,components/NetworkGraphClone}.tsx`, `docs/decisions.md`.
- **Consequences and risks**: Previously saved v0.7/v0.8 runs without `vlm_attributes` compute `vlm_activity` dynamically if `vlm_report` existed on lazy recomputation, otherwise renormalize cleanly over deterministic weights.
- **Revisit trigger**: Expanding Context Map similarity signals or recalibrating component weights across a larger multi-camera benchmark.
- **Source**: User v0.9.0 Hybrid VLM Spec (Item 4) & `docs/context-map-spec.md` §1.4


## D-082 — Honest v0.9.0 Hybrid VLM Control, 14-Clip Entity & Relation Evaluation & `tune`-Only Prompt Refinement
- **Date**: 2026-12-10
- **Phase**: v0.9.0 VLM Semantic Engine — Hybrid (Item 5)
- **Status**: accepted
- **Context**: Promoting `SmolVLM2-500M` into a multi-pass semantic layer requires measuring hallucination behavior on empty/blurred/no-object controls, entity agreement on `tune` vs frozen `held_out` splits without leakage, relation JSON parse vs rejection counts across multi-entity frames, concrete factory/office examples, and added latency/RAM on this host.
- **Decision**:
  - **`tune`-Only Entity Prompt & Parser Refinement (`platform/registry/vlm_prompts.yaml`, `vlm_client.py`)**: During initial `tune`-only checks (`Dahua` & `tareno-media`), the verbose JSON-formatted `entity_crop_brief` prompt caused `SmolVLM2-500M` to output `~35`-word English descriptions rejected by `max_words=10` (`1/2` Dahua, `1/12` `tareno-media`). Switching `entity_crop_brief` to concise natural-language phrasing (`max_tokens=22`, `max_words=14`) paired with deterministic phrase parsing in `parse_entity_structured_response()` raised `tune` acceptance (`2/2` Dahua, `8/12` lexical matches on `tareno-media`) without touching `held_out` or tuning any detection/tracker threshold.
  - **Relation Prompt & Honest Unparseable Rejection**: Ablations on `tune` (`CCTVDOC Factory` & `Dahua`) confirmed `SmolVLM2-500M` ignores raw JSON array instructions cleanly (`48/48` free-text prose rejected as `unparseable_json` across `12` multi-entity clips), while unconstrained GBNF `json_schema` decoding caused invented URLs/metadata or self-edges unless biased example IDs were inserted. Keeping unbiased prompts and strictly rejecting non-JSON responses (`total_proposed=0`, `rejected=48`) preserves graph trustworthiness over artificial pass rates.
  - **Indicative Metrics Recorded (`evals/vlm_eval_report.json`, `evals/vlm_relation_review.html`, `docs/vlm-spec.md`)**:
    - Controls (`5`): Uniform gray keyframe (`"no visible objects..."` honest refusal), uniform gray crop (`repeated_token_loop` guard rejection), blurred crop (`sigma=25`, hallucinated `"book"`), empty light wall (`"no objects..."` honest refusal), and `tree.avi` natural foliage (`hallucinated held item`).
    - Indicative entity lexical match (no ground truth): `tune` `27/54` (`50.0%`), frozen `held_out` `44/62` (`71.0%`), with concrete factory & office disagreements and sanitizer gender-scrubbing (`"A man..." -> "subject..."`) documented verbatim.
    - Latency & RAM (`Vulkan1`): cold `716.6 ms`, warm keyframe mean `845.1 ms`, warm crop mean `737.9 ms`, mean added runtime `+17.403 s/clip`, peak RSS `llama-server 984.1 MB` / `argus_worker 2,077.4 MB`.
- **Alternatives considered**: Injecting few-shot ID examples or permissive regex extraction from free-text relation paragraphs; rejected to avoid biasing model outputs toward prompt examples or fabricating structured edges from ambiguous prose.
- **Reasoning**: Measuring exact failure modes (`500M` JSON relation compliance, blurred crop guessing) and leaving zero precision claims gives maintainers clear boundaries on where deterministic geometry/ONNX ends and probabilistic VLM semantics begin.
- **Code/files affected**: `platform/registry/vlm_prompts.yaml`, `platform/services/inference_worker/vlm_client.py`, `scripts/eval_vlm.py`, `docs/{vlm-spec,overfitting-audit,decisions}.md`.
- **Consequences and risks**: Zero VLM relation edges will appear on runs with `SmolVLM2-500M` unless a stronger JSON-instruction-following local VLM model is swapped in behind `llama-server`; UI/unit/E2E tests cover dashed amber relation edges both via strict parser tests and controlled loopback servers.
- **Revisit trigger**: Evaluating an upgraded local VLM GGUF (e.g., `Qwen2.5-VL-3B` when RAM budget permits) or native JSON-tuned lightweight VLM.
- **Source**: User v0.9.0 Hybrid VLM Spec (Item 5) & `evals/vlm_eval_report.json` (`14` real clips + `5` control checks)


## D-083 — Bounded D3 Layout Settlement for Real Mouse Clicks & `v0.9.0` Release Packaging
- **Date**: 2026-12-10
- **Phase**: v0.9.0 VLM Semantic Engine — Hybrid (Item 6)
- **Status**: accepted
- **Context**: Replacing `dispatch_event("click")` / `force=True` workarounds in Playwright E2E with real `page.mouse.click(...)` exposed two subtle D3 layout interaction issues on multi-clip graphs (`test_context_map_e2e.py`): (1) `data-layout-settled="true"` emitted at `alpha < 0.06` while nodes were still moving and `drag.on("start")` restarted `simulation.alphaTarget(0.25)` on plain mousedown without drag displacement, and (2) without centering X/Y forces or canvas bounds, peripheral nodes could drift past `.ng-canvas-wrap { overflow: hidden }` margins so `bounding_box()` fell outside clickable viewport bounds. Additionally, `v0.9.0` required consistent version bumps, CycloneDX SBOM regeneration, signed release manifest, and documentation/skill alignment across all files.
- **Decision**:
  - **Bounded Force Settlement (`platform/ui/src/components/NetworkGraphClone.tsx`, `tests/e2e/test_context_map_e2e.py`)**: Tightened `data-layout-settled="true"` emission to `simulation.alpha() < 0.015` (plus `simulation.on("end")`), gated `simulation.alphaTarget(0.25).restart()` inside `d3.drag` behind actual pointer drag motion (`draggingMoved`), added soft `d3.forceX(width/2)` / `d3.forceY(height/2)` centering + viewport padding clamping `[28, width-28] x [28, height-38]` for unpinned nodes, and updated `test_context_map_e2e.py` to `scroll_into_view_if_needed()` the settled `.ng-node-shape` before calling real `page.mouse.click(...)`.
  - **Version, SBOM & Documentation Sync (`v0.9.0`)**: Updated version `0.8.0 -> 0.9.0` across `pyproject.toml`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `scripts/audit_licenses_and_sbom.py`, `scripts/release_manifest.py`, `tests/unit/test_release_and_hygiene.py`, `catalog/models/models.yaml` (`smolvlm2-500m-instruct` `enabled_by_default: true`), regenerated `docs/sbom-0.9.0.cdx.json` + `docs/license-audit.md`, updated `README.md`, `CHANGELOG.md`, `docs/{vlm-spec,context-map-spec,overfitting-audit}.md`, `.agents/skills/argus-video-intelligence/{SKILL.md,references/*.md}`, and prepared signed `releases/v0.9.0-manifest.json`.
- **Alternatives considered**: Disabling `d3.drag` completely or keeping `dispatch_event` click helpers in Playwright; rejected because real users drag nodes and the spec explicitly forbids synthetic click workarounds.
- **Reasoning**: Fixes root causes affecting both real users (nodes disappearing off clipped SVG canvas or jittering on single click) and browser test determinism while bringing all release artifacts cleanly to `v0.9.0`.
- **Code/files affected**: `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/dist/*`, `tests/e2e/*.py`, `tests/unit/{test_vlm_client_and_pipeline,test_release_and_hygiene}.py`, `catalog/models/models.yaml`, `platform/services/gateway/app.py`, `platform/ui/package.json`, `pyproject.toml`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `docs/{sbom-0.9.0.cdx.json,license-audit.md,context-map-spec.md,vlm-spec.md,overfitting-audit.md,decisions.md}`, `README.md`, `CHANGELOG.md`, `.agents/skills/argus-video-intelligence/**`, `releases/v0.9.0-manifest.json`.
- **Consequences and risks**: Release manifest hash verification (`release_manifest.py verify`) must run cleanly on the finalized working tree right after signing.
- **Revisit trigger**: Next minor/major release or multi-canvas responsive resizing refactor.
- **Source**: User v0.9.0 Hybrid VLM Spec (Item 6)


## D-084 — Structured Readability Redesign for Cross-Video Context Map (UI/Layout Only)
- **Date**: 2026-12-11
- **Phase**: v0.9.1 Context Map Readability Redesign (Items 1–5)
- **Status**: accepted
- **Context**: Real Context Map screenshots (`highway-traffic.webm` + `tareno-media.mp4`: `55` nodes, `34` visible label collisions, `4` node overlaps, `138` edges drawn) showed the shared free-force layout piling entities onto Video anchors, cluttering canvas with `APPEARED_IN` membership lines and `SHARES_CONCEPT` star-bursts, truncating long entity names (`"Car-3 (highway-traf..."`), and lacking a run-color legend.
- **Decision**:
  - **Strict `mode === "context_map"` Isolation (`platform/ui/src/components/contextMapLayout.ts`, `NetworkGraphClone.tsx`)**: Scoped all grouping, aggregation, layout, label, and legend changes strictly to `mode === "context_map"`; left the single-run epsteinexposed.com clone (`mode === "run"`) unchanged.
  - **Deterministic Seeded Structured Layout & Class-Group Hubs (`computeStructuredContextMapLayout`)**: Fixed deterministic Video anchor positions (`Clustered`: left/right for 2 runs, ellipse for 3+; `Side by side`: alternating outer video columns framing central shared concepts). Collapsed entities per `(run_id, class)` into clickable/double-clickable class-group nodes (`"Car x12"`, `"Person x6"`) displaying a centered class glyph (`C`, `P`, `T`, etc.) ringed around their Video anchor, expandable individually or via `"Expand all entities"`. Shared `2+`-run concepts sit in the central bridge zone; single-run concepts sit near their owning video dimmed (`0.5`). Used `d3.forceSimulation` with `d3.randomLcg(0.4242)`, label-aware `forceCollide`, synchronous 240-tick settle + hard overlap projection, soft per-run membership hulls (`ng-cm-hull`), auto `fitToView`, and instant `data-layout-settled="true"`.
  - **Edge Aggregation & `<= 40` Default Budget (`aggregateSharesConceptEdges`, `computeDefaultMinStrength`)**: Suppressed permanent `APPEARED_IN` edges (replaced by soft per-run hulls + hover/selection `cm-appeared-in-tether` dashed lines). Aggregated collapsed entity `SHARES_CONCEPT` edges into `Video <-> Concept` links weighted by underlying count, mapped collapsed cross-run entity similarities onto `Group <-> Group` links preserving dual-video evidence popovers, and auto-computed default `minStrength` (`>= 58%`) keeping initial drawn edges `<= 40` while preserving interactive slider control.
  - **Short Labels, Collision Avoidance, Color-Blind-Safe Palette & Legend**: Stripped run suffixes from entity labels (`"Car-3"`), kept default labels on Videos, Concepts, Class-Groups, and selected/hovered nodes (individual entity labels appear on hover, selection, or zoom `>= 1.65`), scaled SVG label font sizes cleanly across zoom, and added greedy screen-space rectangle collision avoidance (`resolveVisibleLabels`). Unified node/hull fills on WCAG-AA-verified Okabe-Ito-inspired per-run palettes (`RUN_PALETTE_DARK` / `RUN_PALETTE_LIGHT`) + neutral concept accent (`#cbd5e1` / `#475569`) with a collapsible `[data-testid="cm-legend-panel"]`. Moved selection/hover highlighting to an in-place effect so clicking a node dims non-neighbors to `0.15` without restarting D3 physics.
- **Alternatives considered**: Modifying backend `/context-maps` graph generation to drop `Entity` nodes or change weights/JSON schema; rejected to keep backend similarity scores, anti-identity rules, and stored Context Maps untouched.
- **Reasoning**: Solves visual hairball clutter entirely in UI projection while preserving drill-down inspection and dual-video evidence on every edge.
- **Code/files affected**: `platform/ui/src/components/contextMapLayout.ts`, `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/dist/*`, `scripts/measure_context_map_layout.py`, `tests/unit/test_theme_wcag.py`, `docs/decisions.md`.
- **Consequences and risks**: E2E tests expecting loose `Entity` nodes at initial load (`test_context_map_e2e.py`) will be updated cleanly to verify collapsed `Group` nodes first and expand groups / click `"Expand all entities"` for individual entity inspection.
- **Revisit trigger**: Adding user-customizable group templates or supporting `8+` simultaneous runs in Side-by-Side mode.
- **Source**: User v0.9.1 Context Map Readability Spec (Items 1–5)


## D-085 — Objective Before/After Layout Verification, Unit/E2E Gates & `v0.9.1` Release Packaging
- **Date**: 2026-12-11
- **Phase**: v0.9.1 Context Map Readability Redesign (Item 6)
- **Status**: accepted
- **Context**: Objective DOM verification (`scripts/measure_context_map_layout.py` across `2runs`, `3runs`, and `4runs` real-clip maps), TypeScript logic verification (`tests/unit/test_context_map_layout.py`), expanded WCAG AA palette checks (`tests/unit/test_theme_wcag.py`), updated Playwright E2E coverage (`tests/e2e/test_context_map_e2e.py`), and `v0.9.1` release artifacts (`pyproject.toml`, `platform/ui/package.json`, `sbom-0.9.1.cdx.json`, `releases/v0.9.1-manifest.json`) are needed with final E2E/unit verification run AFTER all version and metadata edits.
- **Decision**:
  - **UI-Level Unit & WCAG Coverage**: Added [`tests/unit/test_context_map_layout.py`](tests/unit/test_context_map_layout.py) bundling `contextMapLayout.ts` via `esbuild` under Node to assert exact `SHARES_CONCEPT` count conservation (`18 -> 18` collapsed and partially expanded), `APPEARED_IN` omission, `<= 40` default edge capping (`computeDefaultMinStrength` & `enforceDefaultCap`), short labels, and deterministic coordinates; extended [`tests/unit/test_theme_wcag.py`](tests/unit/test_theme_wcag.py) to enforce `>= 3.0:1` UI contrast for `RUN_PALETTE_DARK`/`RUN_PALETTE_LIGHT` and `>= 4.5:1` text contrast for inner group glyphs and Concept neutral accents.
  - **Before/After Screenshots & Metrics (`docs/argus-v091-contextmap-*.png`, `docs/context-map-spec.md`)**: Recorded `node_overlaps: 4 -> 0`, `visible_label_overlaps: 34/35/24 -> 0`, `edges_drawn: 138/177/127 -> 14/18/19`, and `nodes_outside_viewport: 0` across `2runs`, `3runs`, and `4runs` (`Clustered` and `Side by side`, Dark and Light themes) with zero console errors.
  - **Real-Mouse E2E & Release Metadata Sync**: Updated `tests/e2e/test_context_map_e2e.py` to verify collapsed `Group` nodes, `<= 40` edges, `0` `APPEARED_IN` edges, collapsible legend, `Clustered | Side by side` switching, real `page.mouse.click` group expand/collapse with `~15%` neighbor dimming, `"Expand all entities"`, dual-video cross-run evidence, and Dark/Light themes; bumped versions `0.9.0 -> 0.9.1`, regenerated `docs/sbom-0.9.1.cdx.json` + `docs/license-audit.md`, updated `README.md` / `CHANGELOG.md` / `docs/context-map-spec.md`, and prepared `releases/v0.9.1-manifest.json`.
- **Alternatives considered**: Running DOM layout assertions against synthetic mock graphs only; rejected so metrics reflect the real multi-clip hairball reported by the user (`highway-traffic.webm` + `tareno-media.mp4`).
- **Reasoning**: Provides reproducible quantitative before/after proof and ensures release gates run strictly after final metadata edits.
- **Code/files affected**: `pyproject.toml`, `uv.lock`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `platform/ui/dist/*`, `scripts/{audit_licenses_and_sbom,release_manifest,measure_context_map_layout}.py`, `tests/unit/{test_context_map_layout,test_theme_wcag,test_release_and_hygiene}.py`, `tests/e2e/test_context_map_e2e.py`, `docs/{context-map-spec,license-audit,decisions}.md`, `docs/sbom-0.9.1.cdx.json`, `docs/argus-v091-contextmap-*.png`, `README.md`, `CHANGELOG.md`, `releases/v0.9.1-manifest.json`.
- **Consequences and risks**: Any future change to `contextMapLayout.ts` palette hex values or edge caps is immediately gated by `pytest`.
- **Revisit trigger**: Next Context Map feature or UI release.
- **Source**: User v0.9.1 Context Map Readability Spec (Item 6)




## D-086 — Deterministic Template Summary Builder & Filtered Endpoint for Context Map (`v0.9.2` Item 1)
- **Date**: 2026-12-11
- **Phase**: v0.9.2 Context Map Summary (Item 1)
- **Status**: accepted
- **Context**: Users viewing multi-run Context Maps need a readable, data-grounded summary of what entities, concepts, cross-video similarities, and single-video differences appear under active graph filters (`min_strength`, `include_possible`, `include_vlm`, `concept_filter`, `run_filter`), matching the deterministic zero-model pattern of single-run `summary_text` (`D-064`) while preserving every v0.7.0–v0.9.1 anti-identity, provenance, and confidence rule.
- **Decision**:
  - **Standalone Pure Builder (`platform/services/inference_worker/context_map_summary.py`)**: Implemented `build_context_map_summary(map_record, edges, nodes, filters)` using fixed templates and deterministic sorting (`(-confidence, -video_count, -entity_count, name, id)`) across 5 ordered sections (`Overview`, `Shared concepts`, `Strongest cross-video links`, `Only in one video`, `Notes`), omitting empty sections (except showing `"No shared concepts above the current threshold."` when `0` shared concepts pass). Stripped directory prefixes and upload hex suffixes (`_[0-9a-f]{6,12}`) via `clean_video_name()`, preserved `"crop relabel:"` -> `(relabelled)` and `"Object (unidentified)"` provenance markers, copied cross-run `basis` strings verbatim, capped `5+`-run lists with `"+N more"`, refused `<2` runs (`ValueError -> HTTP 400`), stripped VLM weight contribution identically to `filter_context_map_graph` when `include_vlm=False`, dropped sensitive/unverified concepts everywhere when `include_possible=False`, and enforced `_assert_no_banned_phrases()` against `("same person", "same vehicle", "match of individuals", "identity")`.
  - **New Read-Only REST Endpoint & Strict Schema (`argus_common/schemas.py`, `gateway/app.py`)**: Added `ContextMapSummaryResponse` + nested schemas and `GET /api/v1/context-maps/{context_map_id}/summary` without modifying `context_map.py`, weights, concepts, similarity math, or any existing endpoint/response fields.
- **Alternatives considered**: Injecting summary text into `GET /api/v1/context-maps/{id}/graph` or summarizing via `SmolVLM2-500M`; rejected to keep existing graph API contracts untouched, prevent any VLM hallucination or latency, and maintain 100% determinism under filter changes.
- **Reasoning**: Separating the summary into a pure function and a dedicated validated endpoint keeps the existing similarity pipeline completely unchanged (`0` regressions) and guarantees that identical maps and filter parameters always yield identical summary text and `"Based on: <N> edges ..."` lines.
- **Code/files affected**: `platform/services/inference_worker/context_map_summary.py`, `platform/libs/argus_common/schemas.py`, `platform/services/gateway/app.py`, `docs/decisions.md`.
- **Consequences and risks**: Summary `"Based on"` edge count excludes structural `APPEARED_IN` / `GROUP_MEMBER` edges and respects `min_strength` on both `SHARES_CONCEPT` and cross-run similarity edges so raising the slider dynamically updates both `Shared concepts` and `Strongest cross-video links`.
- **Revisit trigger**: Adding exportable Markdown/JSON summary reports or multi-language localization in a future release.
- **Source**: User v0.9.2 Context Map Summary Spec (Item 1)

## D-087 — Collapsible Data-Built Context Map Summary UI Card & Theme Tokens (`v0.9.2` Item 2)
- **Date**: 2026-12-11
- **Phase**: v0.9.2 Context Map Summary (Item 2)
- **Status**: accepted
- **Context**: The Context Map tab needed a collapsible `"Summary"` card mirroring active graph filters without covering the collapsible Legend, filter drawers, or D3 SVG canvas, showing `"Built from map data, no model"`, `"Confidence is similarity, not accuracy"`, the `"Based on: ..."` metadata line, clickable concept/class-group focus chips, copy-to-clipboard, honest empty/error/outdated states, and WCAG AA compliance across both Obsidian Dark and Parchment Light themes.
- **Decision**:
  - **`ContextMapSummaryCard` Component (`platform/ui/src/components/ContextMapSummaryCard.tsx`, `NetworkGraphClone.tsx`, `App.tsx`)**: Created a dedicated collapsible summary card mounted inside `NetworkGraphClone` solely when `mode === "context_map" && contextMapId` between the filter/legend bars and `.ng-workspace` (normal document flow, zero overlay over controls/legend/canvas). Persists collapse state under `localStorage["argus.cm.summaryOpen"]` (`try/catch`, default expanded), issues a debounced `120ms` abort-safe fetch to `GET /api/v1/context-maps/{id}/summary` synchronized to `minStrength`, `showSensitiveConcepts`, `includeVlmSignal`, `concept_filter`, and `run_filter`, and routes concept (`◆`) and class-group (`●`) chips directly to `setSelectedNodeId(chip.node_id)` so clicking a chip selects/highlights the node cleanly inside the existing D3 graph.
  - **CSS Tokens & WCAG Verification (`platform/ui/src/styles.css`, `tests/unit/test_theme_wcag.py`)**: Styled `.cm-summary-*` purely with existing `--panel`, `--panel-elev`, `--border`, `--border-strong`, `--text`, `--muted`, `--gold`, `--gold-soft`, `--unverified-*`, and `--danger` tokens with `overflow-wrap: anywhere` and `overflow-x: hidden` (no horizontal overflow), and added explicit Dark/Light WCAG AA contrast checks in `test_theme_wcag.py`.
- **Alternatives considered**: Floating an overlay drawer above the SVG canvas; rejected because overlays risk occluding the collapsible Legend (`[data-testid="cm-legend-panel"]`) or `.ng-zoom-stack` controls.
- **Reasoning**: Placing the card in flow above `.ng-workspace` with bounded `max-height: 280px` scrolling keeps graph physics and legend interactions completely unobstructed while exposing full filter reactivity and node-focusing chips.
- **Code/files affected**: `platform/ui/src/components/ContextMapSummaryCard.tsx`, `platform/ui/src/components/NetworkGraphClone.tsx`, `platform/ui/src/App.tsx`, `platform/ui/src/styles.css`, `tests/unit/test_theme_wcag.py`, `docs/decisions.md`.
- **Consequences and risks**: When `defaultMinStrength` auto-raises cleanly (`<= 40` edges rule), the debounced fetch automatically syncs the card's initial `"Based on"` edge count to the exact threshold shown on the slider.
- **Revisit trigger**: Side-panel split layout option if users request tall multi-paragraph summaries alongside full-height canvases.
- **Source**: User v0.9.2 Context Map Summary Spec (Item 2)

## D-088 — Context Map Summary Unit/E2E Verification & Real Multi-Clip Output Review (`v0.9.2` Item 3)
- **Date**: 2026-12-11
- **Phase**: v0.9.2 Context Map Summary (Item 3)
- **Status**: accepted
- **Context**: Verified deterministic Context Map Summary behavior across synthetic unit cases (`tests/unit/test_context_map_summary.py`), real browser interactions (`tests/e2e/test_context_map_summary_e2e.py`), and three real multi-clip Context Maps (`highway-traffic + tareno`, `highway-traffic + car-detection`, and the `4-run` map). Visual and text inspection of initial real runs revealed fragmented `Object (unidentified)` Overview buckets when unidentified tracks originated from distinct COCO detector classes (`car` vs `truck` vs `chair`) and confirmed non-deterministic `canonical_class` tie-breaking when entity inputs were reversed.
- **Decision**:
  - **Unified Unidentified Class Grouping & Deterministic Tie-Breaks (`context_map_summary.py`)**: Merged all unidentified tracks inside each video under a single `("__unidentified__", "Object (unidentified)")` group bucket and sorted `entity_info_by_id` entries deterministically by `(canonical_class, node_id)` before computing group chips, reducing e.g. `"Object (unidentified) x4, Object (unidentified)"` to `"Object (unidentified) x5"` and passing reversed-input invariance tests (`test_determinism_under_shuffled_inputs`).
  - **Comprehensive Unit & Real-Mouse Playwright Tests (`test_context_map_summary.py`, `test_context_map_summary_e2e.py`)**: Covered shuffled determinism, `include_possible` / `min_strength` / `include_vlm` filter fidelity, relabelled/unidentified provenance markings, verbatim `basis` preservation, banned anti-identity phrase scan, edge cases (`0` shared concepts, `<2` runs HTTP 400, `5+` runs `+N more` capping, `outdated` maps, `0` entities), real mouse click chip focusing onto Concept inspector, Dark/Light screenshots (`docs/argus-v092-contextmap-summary-{dark,light}.png`), non-overlap bounds, and gateway restart persistence.
- **Alternatives considered**: Keeping separate `Object (unidentified)` buckets per raw COCO class; rejected because multiple identical `"Object (unidentified)"` badges confuse users in Overview lists.
- **Reasoning**: Real multi-clip output inspection immediately caught both UX clutter and upstream false-positive surfacing (e.g., `Vehicle` linking `tareno-media.mp4` via a demoted `car -> Object (unidentified)` track), which we document transparently without mutating v0.7.0–v0.9.1 similarity logic.
- **Code/files affected**: `platform/services/inference_worker/context_map_summary.py`, `platform/ui/src/styles.css`, `tests/unit/test_context_map_summary.py`, `tests/e2e/test_context_map_summary_e2e.py`, `docs/argus-v092-contextmap-summary-{dark,light}.png`, `docs/decisions.md`.
- **Consequences and risks**: Real-clip summaries surface upstream detector/relabel imperfections verbatim (e.g. `Cell Phone x3` in `car-detection.mp4`, noisy `Vehicle` concept link on `tareno-media.mp4`); this is intentional honesty per no-fabrication rules.
- **Revisit trigger**: Upstream `concepts.py` refinement to gate `class_match` concepts on post-relabel `refined_label` rather than pre-relabel `entity_class`.
- **Source**: User v0.9.2 Context Map Summary Spec (Item 3)

## D-089 — Version `0.9.2` Bump, Documentation Sync, Full Quality/E2E Gates & Signed Release Manifest (`v0.9.2` Item 4)
- **Date**: 2026-12-11
- **Phase**: v0.9.2 Context Map Summary (Item 4)
- **Status**: accepted
- **Context**: Finalized `v0.9.2` release packaging after all code and UI changes: consistent version bump across Python/UI/Gateway/SBOM/manifest tooling, documentation and skill updates, superseded `docs/sbom-0.9.1.cdx.json` removal, and re-running all unit, static (`ruff`, `vulture`), UI build, license/SBOM, skill validation, full Playwright E2E, and Ed25519 signing/verification gates strictly AFTER the final version/metadata edits.
- **Decision**:
  - **Version & Docs Synchronization**: Bumped version `0.9.1 -> 0.9.2` across `pyproject.toml`, `uv.lock`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, and `tests/unit/test_release_and_hygiene.py`; updated `README.md`, `CHANGELOG.md`, `docs/context-map-spec.md`, and `.agents/skills/argus-video-intelligence/SKILL.md`; replaced `docs/sbom-0.9.1.cdx.json` with regenerated `docs/sbom-0.9.2.cdx.json` + `docs/license-audit.md`; signed and verified `releases/v0.9.2-manifest.json`.
  - **Post-Metadata Full Verification Gates & Diff Boundary Audit**: Rebuilt UI (`platform/ui`), executed full `pytest` unit + Playwright E2E suites, `ruff check .`, `vulture platform scripts --min-confidence 80`, `audit_licenses_and_sbom.py --check`, `validate_skill.py`, and confirmed via `git diff c066b5a..HEAD --stat` (commit `c066b5a` being `v0.9.1`) that backend/data similarity engine, weights, fingerprints, concepts, per-run graph, v0.9.1 layout, and VLM passes remain completely untouched.
- **Alternatives considered**: Signing the release manifest before updating documentation; rejected because manifest SHA-256 verification must bind the final release metadata and rebuilt UI assets.
- **Reasoning**: Guarantees cryptographic integrity and clean post-edit test provenance on the release commit.
- **Code/files affected**: `pyproject.toml`, `uv.lock`, `platform/ui/package.json`, `platform/services/gateway/app.py`, `scripts/{audit_licenses_and_sbom,release_manifest}.py`, `tests/unit/test_release_and_hygiene.py`, `README.md`, `CHANGELOG.md`, `docs/{context-map-spec,license-audit,decisions}.md`, `docs/sbom-0.9.2.cdx.json`, `.agents/skills/argus-video-intelligence/SKILL.md`, `releases/v0.9.2-manifest.json`.
- **Consequences and risks**: Release `v0.9.2` is complete and pushed on `main`; existing v0.9.1 manifest (`releases/v0.9.1-manifest.json`) remains archived cleanly in `releases/`.
- **Revisit trigger**: Next minor/patch release (`v0.9.3` or `v0.10.0`).
- **Source**: User v0.9.2 Context Map Summary Spec (Item 4)
