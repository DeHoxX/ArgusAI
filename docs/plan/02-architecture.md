# 02 — System Architecture

## 1. Architectural Principles

1. **Non-Blocking Event-Driven Core**: Video decode and inference never wait on database writes, graph merges, or alert webhooks. All emitted events flow through an asynchronous Event Bus.
2. **Tiered Compute Funnel**: Cheaper gates filter out static/empty frames before heavier GPU models execute, keeping 42+ feeds viable on modest hardware.
3. **Declarative Control, Deterministic Execution**: Agents and capability skills are data (YAML + prompts), not hard-coded Python branches. Graph edge bases are strictly deterministic/system-assigned.
4. **Local-First & Portable**: Runs on a single Docker Compose node (CPU-only or single GPU) and scales out horizontally via Kubernetes without changing service boundaries.

---

## 2. Layered System Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1: Video Sources & Ingest"]
        CAM["RTSP / IP Cams / Webcams / Video Files / Web Streams"]
        ING["argus-ingest\n(Decode + Tier 0 Motion/Scene Gate + Ring Buffer)"]
        CAM --> ING
    end

    subgraph L2["Layer 2: Discovery & Orchestration Control Plane"]
        PROF["argus-site-profiler\n(Frame Sampler + VLM Voting + Audit)"]
        REG[("Postgres 16\nRegistry & Compatibility")]
        ORC["argus-orchestrator\n(Assignment Resolver + Skill Coordinator + Compute Scheduler)"]
        PROF <--> REG
        REG <--> ORC
    end

    subgraph L3["Layer 3: Tiered Inference Plane"]
        T1["Tier 1 Workers\n(Fast Detectors, Pose, Trackers)"]
        TGATE{"Trigger Gate\n& Cooldown"}
        T2["Tier 2 Workers\n(VLM, Action, OCR, Speech)"]
        ORC -->|Schedule / Batch / Model Residency| T1
        ORC -->|Schedule Triggered Clips + Summaries| T2
        ING -->|Sampled Frames| T1
        T1 -->|Detections & Triggers| TGATE
        TGATE -->|Clip Window Request| T2
    end

    subgraph L4["Layer 4: Event Bus & Data Pipeline"]
        BUS(("Event Bus\nRedis Streams / Kafka"))
        TS[("TimescaleDB\nTime-Series Events")]
        MIN[("MinIO / S3\nFrames & Evidence Clips")]
        VEC[("pgvector / Qdrant\nClip & Entity Embeddings")]
        GB["argus-graph-builder\n(Nodes, Rules, Merger, Opt-in Re-ID)"]
        MEM[("Memgraph / Neo4j\nNetwork Graph")]
        ALT["argus-alert-engine\n(Dedup, Severity, Routing)"]

        T1 -->|Normalized Events| BUS
        T2 -->|Normalized Events| BUS
        ING -->|Clips & Keyframes| MIN
        BUS --> TS
        BUS --> GB
        BUS --> ALT
        BUS --> VEC
        GB --> MEM
    end

    subgraph L5["Layer 5: Query, API & Presentation"]
        QRY["argus-query-service\n(NL RAG: SQL + Cypher + Vector + Sankey)"]
        GW["argus-gateway\n(REST, WebSocket, RBAC, Clip Proxy)"]
        UI["argus-ui\n(React + Cytoscape Graph + Sankey + Alerts)"]
        TS --> QRY
        MEM --> QRY
        VEC --> QRY
        ALT --> GW
        QRY --> GW
        MIN --> GW
        GW <--> UI
    end
```

---

## 3. Low-Level Component Architecture (Control & Data Plane)

```mermaid
flowchart LR
    subgraph IngestNode["argus-ingest"]
        DEC["PyAV / FFmpeg Decoder"]
        RING["15s Pre/Post Ring Buffer"]
        T0["Tier 0 Gate\n(Frame Diff / SSIM / Scene Change)"]
        DEC --> RING
        DEC --> T0
        RING -->|On Trigger| MINIO[("MinIO Object Store")]
    end

    subgraph Orchestrator["argus-orchestrator"]
        RES["Assignment Resolver\n(Industry + FeedType + Category/Skill)"]
        WF["Capability Skill Coordinator\n(DAG / Merge / Trigger Rules)"]
        SCH["Compute Scheduler\n(VRAM Budget, LRU Residency, Priority Queue, Batching, FPS Degrade)"]
        RES --> WF --> SCH
    end

    subgraph WorkerPool["argus-inference-worker"]
        MGR["Model Residency Manager\n(ONNX / TensorRT / PyTorch / vLLM)"]
        TRK["ByteTrack / BoT-SORT Tracker"]
        EMIT["Event Normalizer\n(Common Event Schema v1)"]
        MGR --> TRK --> EMIT
    end

    T0 -->|Active Frames| SCH
    SCH -->|Inference Job| MGR
    EMIT -->|Non-blocking Publish| BUS(("Event Bus"))
```

---

## 4. End-to-End Data Flow (Single Frame to Clickable Graph Edge)

1. **Feed Registration**: User submits an RTSP URL or video file to `argus-gateway` → saved in `feeds` table (`status = profiling`).
2. **Site Profiling (`argus-site-profiler`)**: Samples N frames across time (or video duration for files), calls VLM to classify `industry` and `feed_type`, records reasoning + confidence in Postgres, and runs site-level weighted voting. Low confidence triggers `generic-fallback`.
3. **Agent & Skill Resolution (`argus-orchestrator`)**: Resolves compatible agents from `(site.industry, feed.feed_type, enabled_capability_skills, enabled_categories)` and builds an execution plan respecting Tier 0/1/2 dependencies and capability skill workflows.
4. **Tier 0 Ingest Gate (`argus-ingest`)**: Decodes frames at configured base rate (e.g., 5 FPS), retains a rolling 15-second raw/encoded clip ring buffer in memory/local SSD, and drops static frames unless periodic heartbeat interval (e.g., every 30s) expires.
5. **Tier 1 Inference (`argus-inference-worker`)**: Scheduler batches frames across feeds sharing the same hot model (e.g., `yolo11n`). Worker runs detection + per-camera ByteTrack tracking, emits normalized `DetectionEvent`s onto the Event Bus, and evaluates Tier 1 trigger predicates.
6. **Evidence Materialization**: On trigger (or alert), `argus-ingest` flushes the ring-buffer `[t - pre, t + post]` MP4 clip + annotated keyframes to MinIO and attaches immutable `s3://` URIs (served via signed/proxied `argus-gateway` URLs).
7. **Tier 2 Inference (Triggered + Periodic)**: When a Tier 1 trigger or capability skill workflow step fires, the Scheduler queues a Tier 2 job (e.g., `qwen2.5-vl-7b` or `paddleocr`) with the clipped frames + dynamic context prompt. Tier 2 emits enriched `VerificationEvent` / `SemanticEvent` onto the Bus.
8. **Downstream Consumption (Parallel, Async)**:
   - `TimescaleDB consumer` persists all raw normalized events + bounding boxes.
   - `argus-graph-builder` upserts nodes (`Person`, `Object`, `Vehicle`, `Zone`, `Event`), evaluates deterministic geometry/temporal/interaction/agent-output edge rules, merges duplicate windows, and writes to Memgraph/Neo4j with `basis` + `clip_uri`.
   - `argus-alert-engine` applies capability-skill alert policies, cooldown deduplication, severity escalation, and pushes real-time notifications over WebSocket/webhooks.
   - `Vector indexer` stores periodic VLM scene summaries and cropped entity embeddings (only when enabled) in `pgvector`.
9. **Operator Exploration**: User opens `argus-ui`, filters the Cytoscape.js graph by time window/camera/confidence, clicks an edge, inspects `basis: "spatial:ttc<1.5s"` + `observed: true`, and plays the exact MinIO clip slice.

---

## 5. Synchronous vs. Asynchronous Boundaries

| Boundary | Mode | Protocol / Mechanism | Why |
| :--- | :--- | :--- | :--- |
| **UI ↔ `argus-gateway`** | Sync (REST) + Async Push (WS) | HTTPS JSON + WebSocket | Instant operator feedback for config/queries; low-latency live alert push. |
| **`argus-gateway` ↔ `argus-query-service`** | Sync | HTTP / gRPC (timeout 10s) | Interactive NL Q&A and graph neighborhood queries expect direct responses. |
| **`argus-ingest` → `argus-inference-worker`** | Async (Bounded Ring Queue) | Redis/Local Queue with backpressure drop-oldest | Ingest must never stall RTSP sockets if GPU inference falls behind; scheduler degrades FPS instead. |
| **`argus-inference-worker` → Event Bus** | Async (Fire-and-Ack) | Redis Streams `XADD` / Kafka Producer | Decouples inference throughput from DB, Graph, and Alert latencies. |
| **Event Bus → Storage / Graph / Alerts** | Async (Consumer Groups) | Redis Consumer Groups / Kafka Consumers | Independent horizontal scaling, replayability, and fault isolation per consumer. |
| **Trigger → MinIO Clip Flush** | Async with Correlation ID | Ingest Command / Stream | Inference workers shouldn't block on MP4 transcoding/upload; clip URI is backfilled or pre-reserved by `clip_id`. |
| **`argus-site-profiler` ↔ VLM** | Async Background Job | Task Queue (periodic / on-feed-add) | Site profiling samples across hours/clips; must not block feed activation (fallback runs immediately). |
