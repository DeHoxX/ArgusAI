# Architecture & Honest Component Status

## Embedded Local Data Stack (No Docker)
- **Event Bus**: `SQLiteEventBus` (`argus_common.bus`, SQLite WAL consumer groups, replay, `max_pending` backpressure).
- **Registry, Users, Events & Analytics**: SQLite WAL (`argus_common.storage.StateStore`) + in-process DuckDB analytical aggregation.
- **Object Store**: `LocalObjectStore` (`s3://argus-evidence/...` mapped with traversal protection).
- **Network Graph**: `EmbeddedGraphStore` (SQLite WAL persistence + NetworkX `MultiDiGraph`, k-hop & time/confidence queries).
- **Vector Store**: `LocalVectorStore` (`sqlite-vec` cosine search with NumPy fallback).

## Privacy, Licensing, and Safety Guardrails
- Core repository license: **Apache-2.0**. Permissive weights (`yolox-s-coco`, `mediapipe-person-det`, `mediapipe-pose`, `moondream:v2`) carry explicit SPDX tags in `catalog/models/models.yaml`.
- Copyleft/non-commercial weights (e.g. `yolo11n` AGPL-3.0, `yolo11n-fire-smoke` unbundled) remain **disabled by default** (`enabled_by_default: false`).
- People are tracked only with anonymous per-camera track IDs (`reid_opt_in = false` default).
- Agents inferring protected traits or human emotions/facial expressions are rejected/quarantined at sync and contribution-validation time.
- Shared eval fixtures must be CC0 or synthetic only, with faces and license plates blurred or absent.

## Observed Benchmark Baselines (4-Core / 8-Thread Intel CPU, 7.84 GB RAM)
- **42-Feed Soak** (`evals/benchmarks/soak_42_feeds.py --feeds 42 --cycles 2 --frames 20`):
  - `duration_sec`: `151.04 s` | `aggregate_fps`: `5.56` | `effective_fps_per_feed`: `0.132`
  - `events_emitted_total`: `1827` (`12.1 events/s`) | `alerts_total`: `280` | `alert_latency_p95_ms`: `1930.85 ms`
  - `graph_nodes`: `567` | `graph_edges`: `539` | `query_subgraph_p95_ms`: `7.49 ms`
  - `rss_mb_end`: `301.96 MB` | `bus_pending`: `0` | `clip_encoder_metrics`: `84 submitted, 84 completed, 0 dropped, 0 failed`
