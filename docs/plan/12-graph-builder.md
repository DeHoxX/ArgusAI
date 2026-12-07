# 12 — Network Graph Builder (`argus-graph-builder`)

## 1. Core Principles

1. **Deterministic, Auditable Bases Only**: Every edge's `basis` and `basis_type` MUST be produced by a deterministic geometry rule, tracker, named model, or capability-skill rule (`source_system`). **An LLM never writes or backfills an edge basis after the fact.**
2. **Observed vs. Inferred Separation**: Direct same-frame spatial/zone observations are `observed`; temporal associations, semantic action inferences, predictions, and cross-camera Re-ID links are strictly `inferred`.
3. **Click-to-Verify Evidence**: Every edge carries `clip_uri` and `frame_offset_ms` so clicking any edge in the UI plays the exact clip window that generated it.

---

## 2. Processing Pipeline

```mermaid
flowchart LR
    BUS(("Event Bus\nraw + enriched")) --> NB["1. Node Builder\n(Person, Vehicle, Object, Zone, Event)"]
    NB --> GEOM["2. Geometry & Temporal Rules\n(Spatial IoU, Proximity, TTC, Zone Enter/Exit)"]
    NB --> SEM["3. Semantic & Agent-Output Rules\n(Operating, Carrying, Involved_In)"]
    NB --> REID["4. Opt-in Re-ID Linker\n(Disabled by default; RBAC + site opt-in)"]
    GEOM --> MRG["5. Edge Merger\n(Coalesce overlapping windows)"]
    SEM --> MRG
    REID --> MRG
    MRG --> MEM[("Memgraph / Neo4j")]
```

---

## 3. Node Builder

Consumes `Event v1` messages and upserts nodes idempotently:
- **`:Entity` (`Person`, `Vehicle`, `Object`)**: Keyed by `entity_key` (`<feed_id>:<label>:<track_id>`). Updates `last_seen`, rolling max/avg `confidence`, and `source_agent`.
- **`:Zone`**: Synced from `feeds.zones_geojson` (`<feed_id>:zone:<zone_id>`).
- **`:Event`**: Keyed by `event_id`; stores `event_type`, `claim_kind` (`detection` vs `prediction`), `severity`, `clip_uri`.

---

## 4. Edge Generation Rules & Basis Types

| `basis_type` | `observed_or_inferred` | Generator (`source_system`) | Rule / Condition | Example `basis` String |
| :--- | :--- | :--- | :--- | :--- |
| **`spatial`** | `observed` | `rule.geometry.v1` | BBox distance `< d_max`, IoU `> 0.05`, TTC `< 1.5s`, or centroid inside Zone polygon | `spatial:zone_containment(zone=dock-bay-2,iou=0.82)` |
| **`temporal`** | `inferred` | `rule.temporal.v1` | Sequential events/entities in same zone within `Δt <= 10s` (e.g., bag left after person exits) | `temporal:co_occurrence(dt_sec=4.2,zone=lobby)` |
| **`interaction`** | `observed` or `inferred` | Named model / workflow (`pose-interact`, `qwen2.5-vl-7b`) | Person–forklift operation, object handover, or VLM-verified interaction on clip | `interaction:vlm-scene-incident-verifier@1.0.0` |
| **`agent_output`** | `observed` (detection) / `inferred` (prediction) | Named agent (`forklift-person-near-miss@1.2.0`) | Connects participating `:Entity` nodes to emitted `:Event` node (`:INVOLVED_IN`) | `agent_output:forklift-person-near-miss@1.2.0` |
| **`identity`** | **Always `inferred`** | `osnet-x0-25` Re-ID linker | Cross-camera cosine similarity `>= 0.82` within physical transit time window (opt-in ONLY) | `identity:osnet-x0-25(cos=0.87,dt=18s)` |

---

## 5. Edge Merger & Scale Handling

Without merging, 5 FPS tracking across 42 feeds would generate millions of redundant `NEAR` or `ENTERED` edges per hour.
- **Window Coalescing**: `edge_id = sha256(src_id, rel_type, dst_id, basis_type, time_bucket)` where `time_bucket` starts a new edge only if the gap since `r.t_end` exceeds `merge_gap_sec` (default `10s`). Continuous co-presence over 3 minutes produces **1 edge** with `[t_start, t_end]` spanning 3 minutes.
- **Confidence Aggregation**: Merged edges store `max_confidence` and running `observation_count`.
- **Evidence Clip Stitching**: Retains the `clip_uri` + `frame_offset_ms` of the **peak confidence / minimum distance** moment within `[t_start, t_end]`, plus optional array of additional sample offsets.
- **Graph Scale Control**:
  - Low-significance transient tracks (`duration < 1.0s` with zero events/interactions) are buffered in Redis for 5s and discarded unless they participate in a zone entry or event.
  - Retention sweep prunes nodes/edges older than `retention_policies['graph_memgraph'].ttl_days` (default 30 days) while summary aggregates remain in TimescaleDB.

---

## 6. Opt-In Cross-Camera Re-Identification (`identity` Basis)

- **Default State**: **OFF** (`sites.reid_opt_in = FALSE`, `cross-camera-reid-linker` disabled).
- **When Enabled by Admin**:
  1. Only creates `:SAME_ENTITY_AS` edges between `:Person` or `:Vehicle` track nodes from different cameras at the same site.
  2. Requires both visual embedding similarity (`>= 0.82` cosine on `osnet-x0-25` or vehicle Re-ID) AND spatiotemporal plausibility (`t_cam2 - t_cam1` within site camera adjacency bounds).
  3. Edge is **always** tagged `observed_or_inferred = 'inferred'`, `basis_type = 'identity'`.
  4. Never attaches real names or PII; links remain anonymous track clusters gated by `reid:read` RBAC permission.
