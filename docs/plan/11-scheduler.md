# 11 — Compute-Aware Scheduler (`argus-orchestrator`)

## 1. Resource Model & Tiered Funnel

The scheduler treats compute as a pool of heterogeneous workers (`cpu`, `gpu:<index>`, `vlm_api`), each advertising:
- `vram_total_mb`, `vram_free_mb`, `vram_headroom_mb` (reserved 15% buffer against fragmentation OOM)
- `cpu_cores`, `ram_free_mb`
- `loaded_models[]` (`model_id`, `vram_mb`, `last_used_at`, `pinned: bool`)
- `queue_depth`, `ema_latency_ms`

```mermaid
flowchart LR
    T0["Tier 0: CPU Motion/Scene Gate\n(Always cheap, <1 ms/frame)"] -->|Motion or Heartbeat| Q1["Tier 1 Priority Queue\n(Fast Detectors / Trackers)"]
    Q1 -->|Batch by model_id| W1["Tier 1 Workers"]
    W1 -->|Trigger Gate + Cooldown| Q2["Tier 2 Priority Queue\n(VLM / Action / OCR)"]
    Q2 -->|Clip Window + Context| W2["Tier 2 Workers / API"]
    W1 -->|Non-blocking XADD| BUS(("Event Bus"))
    W2 -->|Non-blocking XADD| BUS
```

---

## 2. Scheduling Policies

### 2.1 Priority Bands (0 = Highest, 100 = Lowest)
| Band | Priority Range | Examples | Preemption / Protection |
| :--- | :-: | :--- | :--- |
| **P0 — Life & Fire Safety** | `0–10` | `fire-smoke-detector`, `person-fall-posture`, `forklift-person-near-miss` | Models **pinned** in VRAM; never dropped during overload |
| **P1 — Active Security & PPE** | `11–30` | `person-tracker-core`, `intrusion-zone-breach`, `ppe-helmet-vest-detector` | FPS degraded down to `min_degraded_fps` before shedding |
| **P2 — Tier 2 Incident Verification** | `31–50` | `vlm-scene-incident-verifier`, `ocr-plate-badge-reader` | Bounded queue; oldest non-critical items shed if lag > TTL |
| **P3 — Operations & Analytics** | `51–80` | `dock-bay-occupancy`, `queue-length-wait-timer`, `package-count-throughput` | First to degrade FPS (e.g., 5 FPS → 0.5 FPS) or pause |
| **P4 — Periodic Summaries & Profiling** | `81–100` | `periodic-shift-summarizer`, `shelf-stockout-detector`, `argus-site-profiler` | Runs strictly in idle GPU slots or low-priority cron windows |

### 2.2 Model Residency & LRU Eviction
- **Pinned (Hot) Models**: Tier 1 models with active P0/P1 feeds (`yolo11n`, `yolo11n-fire-smoke`, `yolo11n-pose`) stay resident in VRAM permanently.
- **On-Demand Models (LRU Cache)**: Tier 2 models (`qwen2.5-vl-7b`, `paddleocr`, `videomae`) load into remaining VRAM (`vram_free_mb - vram_headroom_mb`). When loading model $M$ requires freeing memory, the worker evicts the least-recently-used **unpinned** model with zero active jobs.
- **Anti-Thrashing Hysteresis**: An evicted model cannot be immediately reloaded within `model_cooldown_sec` (default `20s`) unless a `P0` verification job requires it; scheduler batches queued jobs for the currently loaded Tier 2 model first.

### 2.3 Cross-Feed Dynamic Batching
- Frames from different feeds sharing the same `(model_id, input_resolution)` are grouped up to `max_batch_size` (e.g., `16` for `yolo11n` on 8 GB VRAM) or `max_batch_wait_ms` (`25 ms`), whichever comes first.
- Tracking state (`ByteTrack`) remains strictly **per-feed** in worker memory after unbatching detections.

---

## 3. Graceful Degradation Ladder (42+ Feeds on Constrained Hardware)

When queue wait time exceeds `target_latency_ms` or VRAM/CPU utilization crosses thresholds, the scheduler steps down **gradually**—degrading frame rate before dropping agents:

| Load Level | Trigger Condition | Action Taken |
| :--- | :--- | :--- |
| **Level 0 (Nominal)** | GPU util < 75%, queue lag < 150 ms | Run all assigned agents at configured `target_fps` (e.g., 5 FPS). |
| **Level 1 (Mild FPS Step-Down)** | Queue lag 150–400 ms for >5s | Halve `effective_fps` on **P3/P4** agents (e.g., 5 → 2.5 FPS) via `IngestCommand`. |
| **Level 2 (Broad FPS Step-Down)** | Queue lag 400–900 ms or GPU > 90% | Lower **P1/P2/P3** agents to `min_degraded_fps` (1–2 FPS); keep **P0** at `>= 2 FPS`. |
| **Level 3 (Tier 2 Shedding)** | Tier 2 queue > `max_t2_queue` (100 clips) | Shed **P3/P4** Tier 2 jobs (summaries, stockout); keep P0/P1 Tier 2 verification. |
| **Level 4 (Selective Agent Pause)** | Sustained >1.5s queue lag at min FPS | Pause **P3/P4** Tier 1 agents; **P0** safety agents remain active (`>= 1 FPS`). Emit `SchedulerDegradedAlert`. |

**Recovery**: After 30s below `target_latency_ms * 0.6`, the scheduler steps back up one level at a time (hysteresis prevents oscillation).

**Bus Non-Blocking Guarantee**: Ingest drops stale unsampled frames in its local bounded buffer rather than blocking RTSP reads, and Inference Workers publish events asynchronously (`XADD`) with a local spool fallback so Event Bus latency never stalls GPU batching.

---

## 4. Configuration Knobs & Metrics

### Key Configuration (`ARGUS_SCHEDULER_*`)
`GPU_VRAM_HEADROOM_PCT=15`, `MAX_BATCH_SIZE_T1=16`, `MAX_BATCH_WAIT_MS=25`, `MODEL_LRU_COOLDOWN_SEC=20`, `DEGRADE_LAG_L1_MS=150`, `DEGRADE_LAG_L2_MS=400`, `T2_QUEUE_MAX=100`, `MIN_SAFETY_FPS=2.0`.

### Prometheus Metrics
- `argus_scheduler_queue_depth{tier, priority}`
- `argus_scheduler_degrade_level{worker_pool}`
- `argus_worker_vram_used_bytes{device}` & `argus_model_evictions_total{model_id}`
- `argus_inference_batch_size{model_id}` & `argus_inference_latency_ms_bucket{model_id, tier}`
- `argus_feed_effective_fps{feed_id}` & `argus_frames_dropped_total{feed_id, reason}`
