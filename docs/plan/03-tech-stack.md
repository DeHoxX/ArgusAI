# 03 — Technology Stack & Trade-offs

Every component uses a **Single-Node Default** (Docker Compose) and a clear **Scale-Out Target** (Kubernetes) behind clean internal interfaces so nothing locks Argus into premature complexity or vendor lock-in.

## 1. Component Stack Summary

| Component | Default Choice (Docker Compose) | Alternative(s) | Scale-Out Target (K8s / >100 Feeds) | When to Switch |
| :--- | :--- | :--- | :--- | :--- |
| **Backend Services** | **Python 3.12 + FastAPI + Pydantic v2 + `uv`** | Go, Rust | Same (Python + C++/TensorRT inference runtimes) | Move `argus-ingest` hot decode loop to Rust/DeepStream/GStreamer C++ only if single-node CPU decode saturates (>30 HD streams/core). |
| **Video Decode & Frame Ops** | **PyAV (FFmpeg bindings) + OpenCV** | NVIDIA DeepStream, GStreamer | **GStreamer / DeepStream** | Switch to DeepStream when running purely on NVIDIA GPUs with >40 high-bitrate 1080p/4K streams per GPU (NVDEC offload). |
| **Registry DB** | **PostgreSQL 16** | SQLite, MySQL | **PostgreSQL 16 (HA / Patroni / RDS)** | Never needed for SQLite; Postgres is already required for TimescaleDB/pgvector and supports JSONB + strict FKs. |
| **Event Bus** | **Redis 7 Streams** | NATS JetStream, RabbitMQ, Kafka | **Apache Kafka / Redpanda** | Switch from Redis Streams to Redpanda/Kafka when sustained bus throughput >10k msgs/s, multi-day event replay is required, or multi-AZ brokers are needed. |
| **Event Store (Time-Series)** | **TimescaleDB** (Postgres 16 ext) | ClickHouse, DuckDB | **ClickHouse** | Switch to ClickHouse when raw event rows exceed ~500M–1B or analytical aggregations across 90+ days slow down. |
| **Object Store (Clips/Frames)** | **MinIO** (S3 API) | Local POSIX FS, AWS S3 / GCS | **AWS S3 / GCS / Distributed MinIO** | Swap endpoint/credentials via S3 config; zero code changes. |
| **Graph Database** | **Memgraph** (openCypher / Bolt) | Neo4j Community, NebulaGraph | **Neo4j Enterprise / Memgraph Enterprise** | Switch to Neo4j when graph history exceeds available RAM (billions of historical edges) or when Neo4j GDS/APOC algorithms are needed. Both use the `neo4j` Python Bolt driver + openCypher. |
| **Vector Store** | **pgvector** (inside Postgres 16) | Qdrant, Milvus | **Qdrant** | Switch to Qdrant when embedding count >5M vectors or vector search CPU competes with transactional registry queries. |
| **Inference Runtimes** | **ONNX Runtime (CPU/CUDA) + PyTorch/Ultralytics + vLLM (or OpenAI-compat API)** | Triton Inference Server | **NVIDIA Triton + vLLM** | Switch from in-process ONNX/PyTorch worker to Triton when sharing 1 GPU across >10 concurrent model binaries or needing dynamic Triton batching. |
| **Frontend UI** | **React 19 + TypeScript + Vite + Tailwind + Cytoscape.js + D3 (Sankey)** | Sigma.js (WebGL), Next.js | Same (CDN-served static bundle) | Swap Cytoscape.js canvas renderer to **Sigma.js / Cosmograph** if a single graph view must render >10,000 simultaneous nodes smoothly. |
| **Observability** | **OpenTelemetry + Prometheus + Grafana** | Datadog, Jaeger | **OTel Collector + Prometheus/Thanos + Grafana + Tempo** | Standard OTLP export works across both. |

---

## 2. Detailed Trade-off Analysis for Key Choices

### 2.1 Event Bus: Redis Streams vs. Kafka / Redpanda
- **Redis Streams (Default)**: Single tiny container (<50 MB RAM idle), consumer groups (`XREADGROUP`), dead-letter handling (`XPENDING`/`XCLAIM`), sub-millisecond local latency, zero ZooKeeper/KRaft overhead. Ideal for 5–50 feeds on a single server.
- **Kafka / Redpanda (Scale-out)**: Partitioned log retention (days/weeks), high-throughput disk-backed streaming, native multi-node replication.
- **Abstraction**: `argus_common.bus.EventBus` exposes `publish(topic, key, event)` and `consume(topic, group, handler)`. Keying by `feed_id` preserves per-camera temporal ordering in both Redis Streams and Kafka.

### 2.2 Graph Database: Memgraph vs. Neo4j
- **Memgraph (Default)**: Written in C++, in-memory storage, fast concurrent writes for real-time edge merging (every detection window updates `last_seen` / `confidence`), lightweight Docker footprint (~200–400 MB base), speaks Bolt + openCypher.
- **Neo4j (Alternative/Enterprise)**: Disk-backed with page cache, mature backup/clustering tooling, huge community familiarity.
- **Portability Rule**: `argus-graph-builder` and `argus-query-service` restrict queries to **standard openCypher** (avoiding Memgraph-only `MAGE` or Neo4j-only `APOC` procedures in core queries) and connect via the official `neo4j` Bolt async driver.

### 2.3 Time-Series + Registry + Vector: Consolidated Postgres 16 Stack
Running **PostgreSQL 16 + TimescaleDB + pgvector** inside a single Docker container (`timescale/timescaledb-ha:pg16`) for Phase 1–4 drastically lowers operational friction:
- One database backup, one connection pool, ACID joins between `events` (hypertable) and `agents`/`feeds`/`sites`.
- Vector similarity (`pgvector` HNSW index) lives beside structured metadata filters (`WHERE feed_id = ... AND timestamp > ...`), avoiding dual-write drift in MVP.
- At scale, `EventStore` and `VectorStore` traits allow splitting `events` to ClickHouse and embeddings to Qdrant without altering business logic.

### 2.4 Placeholder CPU-Friendly Detector (Hardware Constraint Mitigation)
Because target deployment hardware ranges from **no GPU yet** to **multi-GPU clusters**:
- **CPU Baseline (`cpu-hog-motion` / `yolo11n-onnx-int8`)**:
  - Tier 0 uses OpenCV MOG2 / frame-differencing (0.5 ms/frame on CPU).
  - Tier 1 supports `yolo11n` exported to quantized ONNX (INT8/FP32) running on CPU at 1–3 FPS for 5 feeds (Phase 1 demo), or a lightweight `opencv-haar-hog` placeholder when zero model download is desired in offline CI tests.
- Switching to CUDA/TensorRT requires changing only the `runtime.device` profile (`cpu` → `cuda:0`) and model artifact variant in `models.yaml`.

### 2.5 Frontend Graph Visualization: Cytoscape.js
- **Pros**: Native support for compound nodes (zones containing entities), rich edge styling (dashed = `inferred`, solid = `observed`, color/width = confidence), built-in force-directed layouts (`fcose` / `cola`), mature React integration, easy click handlers on edges to open the evidence clip drawer.
- **Cons**: DOM/Canvas performance degrades above ~3,000–5,000 visible elements.
- **Mitigation**: `argus-graph-builder` aggregates repeated observations into windowed edges (`[t_start, t_end]`), and `argus-ui` enforces default time-window + confidence filters plus server-side k-hop pagination.
