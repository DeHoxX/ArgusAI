# 05 — Data Model (Registry, Events, Graph, Retention)

## 1. Registry Entity-Relationship Overview

```mermaid
erDiagram
    SITES ||--o{ FEEDS : contains
    INDUSTRIES ||--o{ SITES : inferred_for
    CATEGORIES ||--o{ AGENTS : classifies
    AGENTS ||--o{ AGENT_MODEL_BINDINGS : uses
    MODELS ||--o{ AGENT_MODEL_BINDINGS : serves
    AGENTS ||--o{ PROMPT_TEMPLATES : references
    INDUSTRIES ||--o{ INDUSTRY_AGENT_COMPAT : maps_to
    AGENTS ||--o{ INDUSTRY_AGENT_COMPAT : compatible_with
    CAPABILITY_SKILLS ||--o{ CAPABILITY_SKILL_AGENTS : exposes
    AGENTS ||--o{ CAPABILITY_SKILL_AGENTS : belongs_to
    FEEDS ||--o{ AGENT_ASSIGNMENTS : runs
    AGENTS ||--o{ AGENT_ASSIGNMENTS : assigned_to
    SITES ||--o{ RETENTION_POLICIES : governed_by
```

---

## 2. PostgreSQL 16 Registry Tables

### 2.1 Core Topology & Industry Inference
- **`industries`**
  - `industry_id` (`TEXT PK`, kebab-case, e.g., `warehousing-logistics`, `generic-fallback`)
  - `display_name` (`TEXT NOT NULL`)
  - `description` (`TEXT NOT NULL`)
  - `origin` (`TEXT CHECK (origin IN ('curated', 'llm_created'))`)
  - `parent_industry_id` (`TEXT NULL FK -> industries`)
  - `created_at` (`TIMESTAMPTZ`)
- **`sites`**
  - `site_id` (`UUID PK`)
  - `name` (`TEXT NOT NULL`)
  - `inferred_industry_id` (`TEXT FK -> industries`, default `'generic-fallback'`)
  - `industry_confidence` (`REAL`)
  - `industry_locked` (`BOOLEAN DEFAULT FALSE`, admin override/lock if needed)
  - `reid_opt_in` (`BOOLEAN DEFAULT FALSE`, explicit privacy opt-in)
  - `timezone` (`TEXT DEFAULT 'UTC'`)
  - `created_at`, `updated_at` (`TIMESTAMPTZ`)
- **`feeds`**
  - `feed_id` (`UUID PK`)
  - `site_id` (`UUID FK -> sites`)
  - `name` (`TEXT NOT NULL`)
  - `source_type` (`TEXT CHECK (source_type IN ('rtsp', 'webcam', 'file', 'web_stream'))`)
  - `source_uri_encrypted` (`BYTEA NOT NULL`, encrypted credentials in RTSP URLs)
  - `feed_type` (`TEXT`, e.g., `loading-dock`, `gate`, `production-line`, `aisle`, `meter`, `unknown`)
  - `feed_type_confidence` (`REAL`)
  - `zones_geojson` (`JSONB`, named polygons: `entry_zone`, `exclusion_zone`, `walkway`)
  - `homography_matrix` (`JSONB NULL`, optional pixel-to-meter calibration)
  - `target_fps` (`REAL DEFAULT 5.0`)
  - `status` (`TEXT CHECK (status IN ('profiling', 'active', 'degraded', 'paused', 'error'))`)
  - `last_frame_at` (`TIMESTAMPTZ`)
- **`site_profiling_audit`**
  - `audit_id` (`UUID PK`), `site_id` (`UUID`), `feed_id` (`UUID NULL`), `sampled_clip_uris` (`TEXT[]`), `vlm_model_id` (`TEXT`), `prompt_version` (`TEXT`), `proposed_industry_id` (`TEXT`), `proposed_feed_type` (`TEXT`), `confidence` (`REAL`), `reasoning` (`TEXT`), `vote_summary` (`JSONB`), `created_at` (`TIMESTAMPTZ`).

### 2.2 Catalog: Categories, Models, Agents, Prompts, Compatibility
- **`categories`**
  - `category_id` (`TEXT PK`), `display_name` (`TEXT`), `description` (`TEXT`), `sort_order` (`INT`).
- **`models`**
  - `model_id` (`TEXT PK`, e.g., `yolo11n`, `qwen2.5-vl-7b`, `cpu-hog-motion`)
  - `model_type` (`TEXT CHECK (model_type IN ('detector', 'pose', 'tracker', 'classifier', 'vlm', 'action', 'ocr', 'speech', 'reid', 'rule'))`)
  - `runtime` (`TEXT CHECK (runtime IN ('onnx', 'pytorch', 'tensorrt', 'vllm', 'api', 'cpu_rule'))`)
  - `artifact_uri` (`TEXT`), `sha256` (`TEXT`), `vram_mb` (`INT`), `ram_mb` (`INT`), `avg_latency_ms` (`REAL`)
  - `license_spdx` (`TEXT NOT NULL`), `license_terms_url` (`TEXT`), `commercial_use_allowed` (`BOOLEAN NOT NULL`)
  - `version` (`TEXT NOT NULL`).
- **`prompt_templates`**
  - `prompt_id` (`TEXT`), `version` (`TEXT`), `PRIMARY KEY (prompt_id, version)`
  - `template_body` (`TEXT NOT NULL`), `context_variables` (`TEXT[]`), `output_schema_ref` (`TEXT`), `sha256` (`TEXT`), `created_at` (`TIMESTAMPTZ`).
- **`agents`**
  - `agent_id` (`TEXT PK`), `version` (`TEXT NOT NULL`), `category_id` (`TEXT FK -> categories`)
  - `display_name` (`TEXT`), `description` (`TEXT`), `tier` (`SMALLINT CHECK (tier IN (0, 1, 2))`)
  - `priority` (`SMALLINT DEFAULT 50`, 0=safety-critical highest, 100=low)
  - `risk_level` (`TEXT CHECK (risk_level IN ('standard', 'high_risk_flagged'))`)
  - `guardrail_status` (`TEXT CHECK (guardrail_status IN ('approved', 'quarantined', 'rejected'))`)
  - `spec_yaml` (`JSONB NOT NULL`), `provenance_sha256` (`TEXT`), `author` (`TEXT`), `updated_at` (`TIMESTAMPTZ`).
- **`agent_model_bindings`**
  - `binding_id` (`UUID PK`), `agent_id` (`TEXT FK -> agents`), `model_id` (`TEXT FK -> models`), `role` (`TEXT CHECK (role IN ('primary', 'tracker', 'fallback_cpu', 'verifier'))`), `prompt_id` (`TEXT`), `prompt_version` (`TEXT`), `thresholds` (`JSONB`), `UNIQUE (agent_id, role)`.
- **`industry_agent_compatibility`**
  - `industry_id` (`TEXT FK -> industries`), `agent_id` (`TEXT FK -> agents`), `feed_types` (`TEXT[]`), `relevance_score` (`REAL`), `context_overrides` (`JSONB`), `threshold_overrides` (`JSONB`), `PRIMARY KEY (industry_id, agent_id)`.

### 2.3 Capability Skills & Assignments
- **`capability_skills`**
  - `skill_id` (`TEXT PK`, e.g., `incident-analysis`), `version` (`TEXT`), `display_name` (`TEXT`), `description` (`TEXT`), `workflow_spec` (`JSONB`), `alert_policy` (`JSONB`), `supported_industries` (`TEXT[]`).
- **`capability_skill_agents`**
  - `skill_id` (`TEXT FK -> capability_skills`), `agent_id` (`TEXT FK -> agents`), `step_order` (`INT`), `required` (`BOOLEAN`), `PRIMARY KEY (skill_id, agent_id)`.
- **`agent_assignments`**
  - `assignment_id` (`UUID PK`), `feed_id` (`UUID FK -> feeds`), `agent_id` (`TEXT FK -> agents`), `source_type` (`TEXT CHECK (source_type IN ('auto_industry', 'capability_skill', 'category', 'manual'))`), `source_id` (`TEXT`), `effective_fps` (`REAL`), `enabled` (`BOOLEAN DEFAULT TRUE`), `UNIQUE (feed_id, agent_id)`.

### 2.4 Retention Policies & Audit
- **`retention_policies`**
  - `policy_id` (`UUID PK`), `site_id` (`UUID NULL FK -> sites`, NULL=global default)
  - `store_name` (`TEXT CHECK (store_name IN ('events_ts', 'clips_minio', 'keyframes_minio', 'graph_memgraph', 'embeddings_vec', 'profiling_audit', 'security_audit'))`)
  - `ttl_days` (`INT NOT NULL`, e.g., `events_ts=90`, `clips_minio=30`, `keyframes_minio=14`, `graph_memgraph=30`, `embeddings_vec=14`, `security_audit=365`)
  - `purge_mode` (`TEXT CHECK (purge_mode IN ('hard_delete', 'anonymize_aggregate'))`).

---

## 3. Common Normalized Event Schema (`Event v1`)

Every Tier 1 and Tier 2 agent emits JSON conforming to `catalog/schemas/event.schema.json`:

```json
{
  "schema_version": "1.0",
  "event_id": "0193f1a4-7b2c-7d10-9c31-0a8b4e2f1109",
  "site_id": "site-wh-01",
  "feed_id": "feed-dock-03",
  "agent_id": "forklift-person-near-miss",
  "capability_skill_id": "forklift-vehicle-safety",
  "event_type": "near_miss",
  "claim_kind": "detection",
  "severity": "high",
  "timestamp_start": "2026-12-07T05:14:22.100Z",
  "timestamp_end": "2026-12-07T05:14:24.400Z",
  "confidence": 0.89,
  "entities": [
    {
      "entity_key": "feed-dock-03:person:42",
      "track_id": "trk-p-42",
      "label": "person",
      "bbox_norm": [0.41, 0.52, 0.49, 0.78],
      "confidence": 0.93,
      "attributes": {"ppe_vest": false}
    },
    {
      "entity_key": "feed-dock-03:forklift:7",
      "track_id": "trk-v-7",
      "label": "forklift",
      "bbox_norm": [0.35, 0.48, 0.56, 0.81],
      "confidence": 0.91,
      "attributes": {"speed_est_mps": 2.4}
    }
  ],
  "zone_ids": ["dock-bay-2"],
  "evidence": {
    "clip_id": "clip-20261207-051420-dock03",
    "clip_uri": "s3://argus-evidence/site-wh-01/feed-dock-03/2026-12-07/clip-051420.mp4",
    "keyframe_uris": ["s3://argus-evidence/.../kf-051422.jpg"],
    "frame_indices": [110, 115, 122]
  },
  "provenance": {
    "model_id": "yolo11n",
    "model_version": "11.0.2",
    "prompt_id": "none",
    "prompt_version": "0",
    "rule_id": "spatial.ttc_lt_1_5s"
  }
}
```
- **`claim_kind`**: Strictly `"detection"` (observed directly in frame/clip) or `"prediction"` (projected risk/trajectory, e.g., predicted collision/stockout, always separated in UI and alerts).

### TimescaleDB Hypertable & Indexing
- `events` hypertable partitioned by `timestamp_start` (chunk interval: `1 day`), compressed after 7 days (`timescaledb.compress_segmentby = 'feed_id, agent_id'`).
- Indexes: `(feed_id, timestamp_start DESC)`, `(site_id, event_type, timestamp_start DESC)`, GIN index on `entities` and `zone_ids`.

---

## 4. Network Graph Schema (Memgraph / Neo4j openCypher)

### 4.1 Node Labels & Properties
All visible entities and events share common provenance fields:
- Labels: `:Entity:Person`, `:Entity:Vehicle`, `:Entity:Object`, `:Zone`, `:Event`
- Properties on `:Entity`:
  - `node_id` (`STRING PK`, e.g. `feed-dock-03:person:42`)
  - `entity_type` (`person | vehicle | object`)
  - `track_id` (`STRING`, anonymous per-camera track; never real identity unless opt-in Re-ID creates a `:GlobalIdentity` bridge)
  - `feed_id`, `site_id`, `zone_id`
  - `first_seen`, `last_seen` (`DATETIME`)
  - `confidence` (`FLOAT`), `source_agent` (`STRING`)
- Properties on `:Zone`: `node_id`, `name`, `zone_type`, `feed_id`, `site_id`.
- Properties on `:Event`: `node_id` (`event_id`), `event_type`, `claim_kind`, `severity`, `timestamp_start`, `timestamp_end`, `confidence`, `source_agent`, `clip_uri`.

### 4.2 Relationship Types & Mandatory Provenance Properties
Relationships: `:NEAR`, `:ENTERED`, `:EXITED`, `:INVOLVED_IN`, `:CARRIED_OR_OPERATED`, `:OCCURRED_IN`, `:SAME_ENTITY_AS` (opt-in Re-ID only).

Every edge MUST include:
| Property | Type | Description |
| :--- | :--- | :--- |
| `edge_id` | `STRING` | Deterministic hash `(src_id, rel_type, dst_id, basis_code, window_bucket)` |
| `relation` | `STRING` | Human-readable relation (`near`, `operating`, `entered_zone`, `same_entity_as`) |
| `t_start`, `t_end` | `DATETIME` | Active time window |
| `confidence` | `FLOAT` | Aggregated confidence `[0.0, 1.0]` |
| `observed_or_inferred` | `STRING` | `'observed'` or `'inferred'` (`identity` and `prediction` edges are ALWAYS `'inferred'`) |
| `basis_type` | `STRING` | `'spatial' \| 'temporal' \| 'interaction' \| 'agent_output' \| 'identity'` |
| `basis` | `STRING` | Machine-generated justification (e.g., `spatial:iou_proximity(dist_px=38,ttc=1.2s)`, `agent_output:forklift-person-near-miss@1.0`) |
| `source_system` | `STRING` | Rule ID, tracker ID, or model ID that generated the basis (never free-text LLM post-hoc) |
| `clip_uri` | `STRING` | MinIO URI of the evidence clip |
| `frame_offset_ms` | `INTEGER` | Seek offset inside `clip_uri` for instant playback |

### 4.3 Example openCypher Queries

**1. Fetch 2-hop neighborhood around a dock zone in the last hour (`confidence >= 0.7`)**:
```cypher
MATCH (z:Zone {node_id: $zone_id})<-[r]-(n)
WHERE r.t_end >= datetime($window_start)
  AND r.t_start <= datetime($window_end)
  AND r.confidence >= $min_conf
OPTIONAL MATCH (n)-[r2]-(m)
WHERE r2.t_end >= datetime($window_start)
  AND r2.confidence >= $min_conf
RETURN z, r, n, r2, m
LIMIT 250;
```

**2. Trace all incidents involving a specific forklift track and their clip evidence**:
```cypher
MATCH (v:Vehicle {node_id: $vehicle_node_id})-[r:INVOLVED_IN]->(e:Event)
RETURN e.event_type, e.claim_kind, r.basis_type, r.basis, r.observed_or_inferred,
       r.confidence, r.t_start, r.t_end, r.clip_uri, r.frame_offset_ms
ORDER BY r.t_start DESC;
```

**3. Upsert & merge overlapping spatial edge window (Graph Builder)**:
```cypher
MERGE (a:Entity {node_id: $src_id})
MERGE (b:Entity {node_id: $dst_id})
MERGE (a)-[r:NEAR {edge_id: $edge_id}]->(b)
ON CREATE SET
  r.relation = 'near', r.t_start = datetime($t), r.t_end = datetime($t),
  r.confidence = $conf, r.observed_or_inferred = 'observed',
  r.basis_type = 'spatial', r.basis = $basis, r.source_system = $rule_id,
  r.clip_uri = $clip_uri, r.frame_offset_ms = $offset_ms
ON MATCH SET
  r.t_end = CASE WHEN datetime($t) > r.t_end THEN datetime($t) ELSE r.t_end END,
  r.confidence = CASE WHEN $conf > r.confidence THEN $conf ELSE r.confidence END;
```

### 4.4 Graph Indexing & Retention
- Unique indexes on `:Entity(node_id)`, `:Zone(node_id)`, `:Event(node_id)`.
- Range indexes on `last_seen`, `feed_id`, `site_id`.
- Scheduled retention job deletes `:Event` and transient `:Entity` nodes/edges older than `retention_policies['graph_memgraph'].ttl_days` (default 30 days) in batched Cypher deletes (`LIMIT 5000`) to avoid write stalls.
