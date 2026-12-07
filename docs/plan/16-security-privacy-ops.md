# 16 — Security, Privacy, Observability & Alert Operations

## 1. Access Control (RBAC) & Authentication

`argus-gateway` enforces JWT/OIDC authentication with least-privilege RBAC roles:

| Role | Feeds & Zones | Alerts & Graph | Evidence Clips | Cross-Cam Re-ID | Catalog / System Config |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`viewer`** | Read | Read (anonymized tracks) | Read (if permitted) | Denied | Read |
| **`operator`** | Read | Read + Ack / Feedback | Read + Play | Denied | Read |
| **`analyst_reid`** | Read | Read + `:SAME_ENTITY_AS` | Read + Play | **Read (Audited)** | Read |
| **`site_admin`** | Create / Edit / Pause | Full | Full | Toggle `reid_opt_in` | Enable Skills/Agents |
| **`catalog_maintainer`** | Read | Read | Read | Denied | Sync / Approve Catalog |

---

## 2. Privacy & Guardrail Enforcement

1. **Anonymous Track IDs by Default**: Track IDs (`trk-p-42`) are ephemeral per-camera counters. No biometric face recognition or identity database exists.
2. **Opt-In Re-ID**: Cross-camera Re-ID (`cross-camera-reid-linker`) is disabled globally unless `site.reid_opt_in = true`, logged in `security_audit`, and restricted to `analyst_reid`.
3. **Prohibited Trait & Emotion Guardrails**:
   - Hard-blocked in `catalog/schemas/` and `validate_agent.py`: race, ethnicity, nationality, religion, sexual orientation, disability guessing, or biometric face ID.
   - Emotion / facial-expression agents are flagged (`risk_level: high_risk_flagged`) and rejected in favor of **observable physical alternatives** (e.g., `slumped_posture`, `rapid_arm_motion`, `ppe_missing`, `vehicle_type`).
4. **Per-Store Retention Policies**: Automated daily purge cron enforces `retention_policies` per store (`events_ts: 90d`, `clips_minio: 30d`, `keyframes_minio: 14d`, `graph_memgraph: 30d`, `embeddings_vec: 14d`, `security_audit: 365d`).

---

## 3. Encryption & Audit Logging

- **In Transit**: TLS 1.3 via reverse proxy for UI/API; `rediss://` / SASL+TLS for bus in multi-node deployments; RTSPS where cameras support it.
- **At Rest**:
  - Camera RTSP credentials encrypted before storage in `feeds.source_uri_encrypted` using AES-256-GCM (envelope key via `ARGUS_ENCRYPTION_KEY` / KMS).
  - MinIO Server-Side Encryption (SSE-S3) for clips/frames; Postgres volume encryption at host/cloud layer.
- **Immutable Security Audit Log (`security_audit`)**: Records every login, RBAC denial, evidence clip view/download, `reid_opt_in` toggle, Re-ID edge query, site profiler override, and catalog sync (`actor_id`, `action`, `resource_id`, `ip`, `timestamp`, `outcome`).

---

## 4. Observability Stack

- **Tracing (`OpenTelemetry`)**: Trace context propagated from `argus-ingest` frame sample → `argus-orchestrator` batch → `argus-inference-worker` → Event Bus header → `argus-graph-builder` / `argus-alert-engine`.
- **Metrics (`Prometheus` + `Grafana`)**:
  - *Ingest*: active streams, RTSP reconnects, Tier 0 pass-through %.
  - *Scheduler/GPU*: VRAM utilization, model cache hit rate, degrade level, queue lag p50/p95/p99.
  - *Pipeline*: events/sec by agent, graph merge ratio, MinIO write latency, alert dedup drop rate.
- **Health Checks**: `/healthz` (liveness) and `/readyz` (DB/Bus/Memgraph connectivity) on every service.

---

## 5. Alert Routing, Deduplication & Severity Levels

| Severity | Meaning | Default Routing | Cooldown Window |
| :--- | :--- | :--- | :---: |
| **`critical`** | Life safety / verified fire / fall / after-hours breach | WebSocket + Webhook + PagerDuty/Slack + SMS | 15–30s |
| **`high`** | Near-miss / unverified high-conf intrusion / machine breach | WebSocket + Webhook + Slack | 30–60s |
| **`medium`** | Sustained PPE violation / loitering / high crowd density | WebSocket + Webhook | 120–300s |
| **`low`** | Dock SLA / queue wait / shelf low stock | UI Alert Feed + Daily Digest | 300–900s |
| **`info`** | Periodic summaries / throughput counts / profiler updates | Timeline Log only (no push page) | N/A |

- **Deduplication**: `argus-alert-engine` hashes `(feed_id, agent_id, capability_skill_id, primary_zone_id, event_type)`. Repeated triggers inside `cooldown_sec` update the active alert's `last_seen_at`, `event_count`, and peak `confidence` rather than spamming operators.
- **Prediction Guard**: Events with `claim_kind = "prediction"` are capped at `medium` severity unless corroborated by an observed Tier 1/2 detection, and always carry a `[PREDICTION]` prefix in external webhooks.
