# 09 — Declarative Agent Definition Specification

External contributors add or tune agents purely through declarative YAML files under `catalog/agents/<category_id>/<agent_id>.yaml`, validated automatically by `catalog/schemas/agent.schema.json` and `scripts/validate_agent.py`.

---

## 1. JSON Schema Constraints (`catalog/schemas/agent.schema.json`)

| Section | Required Fields | Validation Rules |
| :--- | :--- | :--- |
| **`metadata`** | `agent_id`, `version`, `display_name`, `category_id`, `description`, `author` | `agent_id` matches filename & `^[a-z0-9-]+$`; SemVer `version` |
| **`execution`** | `tier` (`0\|1\|2`), `priority` (`0..100`), `runtime_mode` | `priority <= 10` reserved for safety/fire/fall agents |
| **`model_binding`** | `primary_model_id`, `fallback_cpu_model_id` (Tier 0/1), `license_spdx`, `commercial_use_allowed` | `primary_model_id` must exist in `catalog/models/models.yaml`; license must match |
| **`prompt`** | `prompt_id`, `prompt_version`, `required_context_vars` | Optional for pure geometry/detector Tier 1 agents (`prompt_id: null`) |
| **`io`** | `inputs`, `outputs`, `claim_kind` (`detection\|prediction`), `emitted_event_types` | `claim_kind` mandatory; predictions cannot emit `critical` alerts without Tier 2/evidence |
| **`triggers`** | `mode` (`always_on\|motion_gated\|upstream_event\|periodic`), `cooldown_sec`, `min_confidence` | Upstream `agent_id` dependencies must be acyclic |
| **`compatibility`** | `supported_industries`, `feed_types`, `default_thresholds` | Must list explicit industries or `["*"]` |
| **`guardrails`** | `privacy_mode` (`anonymous_track\|aggregate_only\|opt_in_reid`), `prohibited_trait_attestation` | Automated linter fails on blocked terms (`race`, `ethnicity`, `emotion`, `facial_expression`, `gender_guess`, etc.) |
| **`evaluation`** | `eval_clips` (array of `{clip_id, expected_events, min_precision, min_recall}`) | At least 1 eval fixture required for PR acceptance |

---

## 2. Worked Example 1 — Tier 1 Spatial/Detector Agent (`forklift-person-near-miss.yaml`)

```yaml
schema_version: "1.0"
metadata:
  agent_id: forklift-person-near-miss
  version: "1.2.0"
  display_name: "Forklift–Person Near-Miss Detector"
  category_id: vehicle-fleet-traffic
  description: "Detects unsafe proximity or <1.5s time-to-collision between pedestrians and forklifts."
  author: "argus-core"

execution:
  tier: 1
  priority: 5                        # Safety-critical
  target_fps: 5.0
  min_degraded_fps: 2.0

model_binding:
  primary_model_id: rule-ttc-proximity
  depends_on_agents:
    - person-tracker-core
    - vehicle-tracker-core
  fallback_cpu_model_id: rule-ttc-proximity
  license_spdx: Apache-2.0
  commercial_use_allowed: true

prompt:
  prompt_id: null
  prompt_version: null
  required_context_vars: []

io:
  inputs:
    - stream: upstream_tracks
      labels: [person, forklift]
    - stream: feed_metadata
      fields: [zones_geojson, homography_matrix]
  claim_kind: detection
  emitted_event_types: [near_miss]
  graph_edge_rule:
    relation: NEAR
    basis_type: spatial
    observed_or_inferred: observed

triggers:
  mode: upstream_event
  upstream_labels: [person, forklift]
  cooldown_sec: 10
  min_confidence: 0.65

compatibility:
  supported_industries:
    - warehousing-logistics
    - manufacturing
    - construction
  feed_types:
    - loading-dock
    - warehouse-aisle
    - yard
  default_thresholds:
    ttc_seconds_max: 1.5
    norm_bbox_distance_max: 0.08
    min_forklift_speed_px_s: 12.0

guardrails:
  privacy_mode: anonymous_track
  prohibited_trait_attestation: true
  risk_level: standard

evaluation:
  eval_clips:
    - clip_id: eval-wh-nearmiss-01
      expected_event_type: near_miss
      min_precision: 0.85
      min_recall: 0.85
    - clip_id: eval-wh-safe-walkway-02
      expected_event_type: none
      max_false_positives: 0
```

---

## 3. Worked Example 2 — Tier 2 VLM Verifier Agent (`vlm-scene-incident-verifier.yaml`)

```yaml
schema_version: "1.0"
metadata:
  agent_id: vlm-scene-incident-verifier
  version: "1.0.0"
  display_name: "VLM Incident Verifier"
  category_id: fire-hazard-emergency
  description: "Verifies high-severity Tier 1 incident clips using site, feed, and capability-skill context."
  author: "argus-core"

execution:
  tier: 2
  priority: 10
  max_clip_frames: 6
  timeout_ms: 8000

model_binding:
  primary_model_id: qwen2.5-vl-7b
  fallback_cpu_model_id: none        # Tier 2 degrades gracefully or routes to configured API VLM
  license_spdx: Apache-2.0
  commercial_use_allowed: true

prompt:
  prompt_id: incident-verifier-vlm
  prompt_version: "1.0.0"
  required_context_vars:
    - industry_display_name
    - feed_type
    - site_timezone
    - capability_skill_name
    - trigger_event_summary

io:
  inputs:
    - stream: evidence_clip_frames
      max_frames: 6
    - stream: trigger_event
  claim_kind: detection
  emitted_event_types: [incident_verified, incident_dismissed]

triggers:
  mode: upstream_event
  upstream_severities: [high, critical]
  min_confidence: 0.45
  cooldown_sec: 30

compatibility:
  supported_industries: ["*"]
  feed_types: ["*"]
  default_thresholds:
    confirm_confidence_min: 0.70

guardrails:
  privacy_mode: anonymous_track
  prohibited_trait_attestation: true
  risk_level: standard

evaluation:
  eval_clips:
    - clip_id: eval-fire-forklift-01
      expected_event_type: incident_verified
      min_precision: 0.90
      min_recall: 0.85
```

---

## 4. Model License Tracking Policy (`catalog/models/models.yaml`)

Every `model_id` referenced by an agent MUST declare:
- `license_spdx` (e.g., `Apache-2.0`, `MIT`, `AGPL-3.0`, `CC-BY-NC-4.0`, `Custom-Research-Only`)
- `commercial_use_allowed` (`true` / `false`)
- `weights_source_url` and `sha256`
- Operators can set `ARGUS_LICENSE_POLICY=commercial_only` (blocks `AGPL-3.0` / `NC` models at `argus-registry-sync` startup) or `permissive_or_copyleft` (warns on non-commercial weights).
