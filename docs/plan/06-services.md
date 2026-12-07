# 06 — Services Specification

Each service runs as an independent container in Docker Compose and Kubernetes Deployment/Job, communicating via FastAPI REST/WebSocket or the `EventBus`.

## 1. Service Inventory & Contracts

### 1.1 `argus-gateway`
- **Responsibility**: External API entrypoint, JWT/RBAC authentication, feed/site CRUD, capability skill & category discovery API, WebSocket live alert stream, and authenticated HTTP Range video clip proxy to MinIO.
- **Inputs**: HTTPS REST & WebSocket from `argus-ui` / CLI (`scripts/platform_status.py`) / optional MCP server.
- **Outputs**: Queries Postgres registry, proxies to `argus-query-service`, streams clips from MinIO, notifies `argus-orchestrator` on config changes.
- **Key APIs**:
  - `POST /api/v1/feeds`, `GET /api/v1/feeds/{id}`, `PATCH /api/v1/feeds/{id}/zones`
  - `GET /api/v1/catalog/agents`, `GET /api/v1/catalog/capability-skills`, `GET /api/v1/catalog/sankey`
  - `POST /api/v1/query/nl`, `GET /api/v1/graph/subgraph`
  - `GET /api/v1/evidence/clips/{clip_id}` (Range-supported MP4 stream, RBAC + audit-logged)
  - `WS /api/v1/ws/alerts`
- **Scaling**: Stateless, horizontal replicas behind reverse proxy (Traefik/Nginx/Ingress).
- **Failure Modes & Recovery**: MinIO timeout → return `503` with retry-after; Postgres transient drop → connection pool retry + readiness probe failure.

### 1.2 `argus-ingest`
- **Responsibility**: Connects to RTSP/IP cameras, webcams, video files, and web streams; decodes frames; maintains a 15-second circular encoded clip buffer per feed; runs Tier 0 CPU motion/scene-change gating; flushes evidence clips to MinIO on trigger.
- **Inputs**: Raw video streams + control commands (`argus.commands.ingest` for FPS changes, clip flush requests, feed pause/resume).
- **Outputs**: Sampled frames (JPEG/raw tensor bytes over shared memory or Redis frame cache with short 10s TTL) to Tier 1 queue; MP4 clips & keyframes to MinIO.
- **APIs/Contracts**: `IngestCommand { feed_id, action: 'set_fps' | 'flush_clip', t_start, t_end, clip_id }`.
- **Scaling**: Partitioned by `feed_id` hash (each `argus-ingest` pod handles ~15–25 RTSP streams depending on CPU cores).
- **Failure Modes & Recovery**:
  - RTSP disconnect → exponential backoff reconnect (1s..30s) + emit `FeedHealthEvent(status='error')`.
  - Downstream backpressure → drop oldest unsampled frame in local ring queue, never block decoder socket.

### 1.3 `argus-orchestrator`
- **Responsibility**: Resolves which agents run on each feed (`Assignment Resolver`), coordinates multi-agent `Capability Skill` workflows (`Workflow Coordinator`), and schedules Tier 1/Tier 2 inference jobs across workers respecting VRAM, model residency, priorities, and degrade modes (`Compute Scheduler`).
- **Inputs**: Feed/site/catalog changes from Postgres, Tier 0 active-frame notifications, Tier 1 trigger events (`argus.events.raw`), worker heartbeats/VRAM telemetry.
- **Outputs**: Dispatches batched inference jobs (`argus.commands.inference.t1`, `argus.commands.inference.t2`) and dynamic FPS commands (`argus.commands.ingest`).
- **APIs/Contracts**: `POST /internal/reconcile/{site_id}`, `GET /internal/scheduler/metrics`.
- **Scaling**: Active-passive leader election (Redis lease) for global scheduler state in multi-node setups; stateless assignment resolver workers.
- **Failure Modes & Recovery**: Worker heartbeat lost (10s) → re-queue unacked jobs to healthy workers and recalculate available VRAM pool.

### 1.4 `argus-inference-worker`
- **Responsibility**: Loads and caches AI models (`Model Residency Manager`), runs batched Tier 1 detection/pose/tracking (ByteTrack) and Tier 2 VLM/OCR/action inference, renders dynamic context prompts, and emits normalized `Event v1` payloads.
- **Inputs**: Inference job batches (`feed_id`, `frame_ref`/`clip_ref`, `agent_ids[]`, `rendered_context`).
- **Outputs**: Normalized `Event v1` messages to `argus.events.raw` (Tier 1) or `argus.events.enriched` (Tier 2).
- **Scaling**: Separate horizontal worker pools for `cpu`, `gpu-tier1` (detectors), and `gpu-tier2` (VLM/action), auto-scaled by queue depth.
- **Failure Modes & Recovery**:
  - CUDA OOM → catch, evict LRU non-pinned model, retry once at batch size 1, report VRAM pressure to `argus-orchestrator`.
  - Hosted VLM API rate-limit/timeout → exponential jitter backoff + circuit breaker; Tier 1 continues uninterrupted.

### 1.5 `argus-site-profiler`
- **Responsibility**: Samples frames across the day (or video duration) when feeds are added or scenes shift significantly; invokes VLM to infer `industry` and `feed_type`; runs site-level weighted voting; maintains `site_profiling_audit`.
- **Inputs**: Feed added event, periodic re-check timer (default 7 days), or Tier 0 large scene-shift trigger.
- **Outputs**: Updates `sites.inferred_industry_id`, `feeds.feed_type`, triggers `argus-orchestrator` reconciliation.
- **Scaling**: Low-throughput async job worker (1–2 replicas).
- **Failure Modes & Recovery**: VLM unavailable or confidence < threshold → assign `generic-fallback` industry immediately so safety agents still run; retry profiling later.

### 1.6 `argus-graph-builder`
- **Responsibility**: Consumes `argus.events.raw` and `argus.events.enriched`, builds/updates nodes, applies deterministic geometry/temporal/interaction/agent-output rules, merges overlapping edge windows, runs opt-in Re-ID linking, and persists to Memgraph/Neo4j.
- **Inputs**: Event Bus consumer group `cg-graph-builder`.
- **Outputs**: Upserts nodes & provenance-rich edges into Memgraph/Neo4j.
- **Scaling**: Partitioned by `site_id` (required so cross-camera edges at the same site serialize cleanly).
- **Failure Modes & Recovery**: Memgraph transient disconnect → pause bus commit (`XACK`), retry with backoff; idempotent `MERGE` guarantees zero duplicate edges on replay.

### 1.7 `argus-alert-engine`
- **Responsibility**: Consumes normalized events, evaluates capability-skill and agent alert rules, deduplicates/coalesces bursts using cooldown windows, enforces severity escalation (`info`, `low`, `medium`, `high`, `critical`), dispatches notifications (WebSocket, Webhook, Slack/Email), and records audit trails.
- **Inputs**: Event Bus consumer group `cg-alert-engine`.
- **Outputs**: Persisted alerts in Postgres, pushed payloads on `argus.alerts` (Redis PubSub/WS), external webhooks.
- **Scaling**: Partitioned by `feed_id` (except site-wide escalation rules).
- **Failure Modes & Recovery**: Webhook endpoint down → dead-letter retry queue; UI WebSocket alerts still delivered independently.

### 1.8 `argus-query-service`
- **Responsibility**: Powers natural-language Q&A over events + graph + embeddings, generates periodic/on-demand shift summaries, and computes Sankey cross-industry reuse aggregations.
- **Inputs**: Queries from `argus-gateway`, periodic summary scheduler, event embeddings from `pgvector`.
- **Outputs**: Grounded answers citing `event_id`s, graph paths, and `clip_uri`s; Sankey JSON; subgraph JSON.
- **Scaling**: Stateless replicas.
- **Failure Modes & Recovery**: LLM synthesis unavailable → return structured SQL/Cypher event timeline results without natural-language prose (graceful degradation).

### 1.9 `argus-registry-sync`
- **Responsibility**: Validates `catalog/` declarative YAMLs against `catalog/schemas/*.json`, checks model licenses and guardrail rules (prohibited traits, prompt injection signatures), verifies signed/approved provenance, and syncs definitions into Postgres.
- **Inputs**: Startup hook, CLI invocation (`argus-ctl sync-catalog`), or Git webhook.
- **Outputs**: Upserts `categories`, `models`, `agents`, `prompt_templates`, `capability_skills`, `industries` in Postgres.
- **Failure Modes & Recovery**: Any validation/guardrail error aborts sync for the offending file (`guardrail_status = 'quarantined'`) while keeping previously active catalog intact.
