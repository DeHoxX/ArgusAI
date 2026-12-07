# 07 — Capability Skills Layer

> **Terminology Note**: A **Capability skill** is a named, reusable platform capability that bundles one or more **Agents** (optionally with an execution workflow and alert policy) inside the running **Platform**. Do not confuse this with the **Argus Skill** (the external AI-agent package).

---

## 1. Capability Skill Model & Schema

Capability skills sit between user intent ("I want Incident Analysis" or "Monitor Loading Dock Safety") and low-level agents (`fire-smoke-detector`, `person-fall-posture`, `vlm-scene-incident-verifier`).

### Declarative YAML Schema (`catalog/schemas/capability-skill.schema.json`)
```yaml
skill_id: incident-analysis            # kebab-case unique ID
version: "1.0.0"
display_name: "Incident & Emergency Analysis"
description: "Detects fire, smoke, falls, collisions, and verifies high-severity emergencies via VLM."
supported_industries:
  - "*"                                # "*" = universal, or explicit industry list
default_feed_types:
  - "*"
agents:
  - agent_id: fire-smoke-detector
    required: true
    role: primary_detector
  - agent_id: person-fall-posture
    required: true
    role: primary_detector
  - agent_id: forklift-person-near-miss
    required: false
    role: domain_detector              # Enabled only if compatible with feed's industry/feed_type
  - agent_id: vlm-scene-incident-verifier
    required: true
    role: verifier
workflow:
  mode: dag                            # single | parallel | dag
  steps:
    - id: detect
      run_parallel: [fire-smoke-detector, person-fall-posture, forklift-person-near-miss]
    - id: verify
      depends_on: [detect]
      trigger_condition: "any.severity in ['high', 'critical'] and any.confidence >= 0.45"
      agent_id: vlm-scene-incident-verifier
      merge_strategy: corroborate_or_downgrade   # Combines Tier 1 + Tier 2 confidence
alert_rules:
  - name: verified_emergency
    condition: "verify.confirmed == true or detect.confidence >= 0.85"
    severity: critical
    cooldown_sec: 30
```

---

## 2. Category vs. Capability Skill Resolution

Users can browse and enable agents from **either** entry point. Both resolve through the same `Assignment Resolver` in `argus-orchestrator`:

```mermaid
flowchart TD
    User["Operator / Auto-Profiler"] --> Choice{"Entry Point"}
    Choice -->|Pick Category| Cat["Category\ne.g. worker-safety-ppe"]
    Choice -->|Pick Capability Skill| Skill["Capability Skill\ne.g. ppe-compliance"]
    Cat --> Filter["Filter by Site Industry + Feed Type\n(industry_agent_compatibility)"]
    Skill --> Filter
    Filter --> Resolve["Resolved Feed Agents +\nSkill Workflow DAG"]
    Resolve --> Sched["Compute Scheduler\n(Apply Tiers, Priorities, VRAM Budget)"]
```

- **Starting from a Category**: Selects all compatible agents in that category for the feed's `(industry, feed_type)` and runs them independently using their own triggers.
- **Starting from a Capability Skill**: Selects the skill's bundled agents (skipping `required: false` agents incompatible with the feed's industry/feed_type), activates the skill's **coordinated workflow DAG** (ordering, output merging, and unified alert rules), and tags emitted events with `capability_skill_id`.
- **Multi-Skill Membership & Deduplication**: One agent (e.g., `person-tracker-core`) can belong to 5+ capability skills. The `Assignment Resolver` **deduplicates** `(feed_id, agent_id)` so the underlying model runs **once** per frame and fans out results to every subscribed workflow.

---

## 3. Discovery Catalog API

`GET /api/v1/catalog/capability-skills?industry=warehousing-logistics&category=...`

Returns for each capability skill:
- `skill_id`, `display_name`, `description`, `version`
- `agents[]`: list of member `agent_id`s, roles, tiers, and categories
- `supported_industries[]` and `compatible_feed_types[]`
- `active_feed_count` and `active_feeds[]` (which feeds currently have it enabled)
- `workflow_summary`: visual DAG nodes/edges for UI rendering

---

## 4. Eight Fully Specified Example Capability Skills

| # | `skill_id` | Supported Industries | Member Agents | Workflow & Merge Logic | Alert Rule Summary |
| :- | :--- | :--- | :--- | :--- | :--- |
| **1** | `incident-analysis` | Universal (`*`) | `fire-smoke-detector`, `person-fall-posture`, `forklift-person-near-miss`, `vehicle-collision-detector`, `vlm-scene-incident-verifier` | Parallel Tier 1 detectors → Tier 2 VLM verifier on `confidence >= 0.45` → `corroborate_or_downgrade` | `critical` if VLM confirms or Tier 1 `>= 0.85`; 30s cooldown |
| **2** | `ppe-compliance` | `manufacturing`, `warehousing-logistics`, `construction` | `person-tracker-core`, `ppe-helmet-vest-detector`, `ppe-gloves-goggles-detector`, `vlm-ppe-exception-reviewer` | `person-tracker-core` crops active persons in PPE zones → `ppe-*` detectors check gear → VLM checks edge cases (e.g., visitor escort) | `medium` on sustained >5s missing helmet/vest inside required zone; 120s cooldown |
| **3** | `perimeter-security` | Universal (`*`) | `person-tracker-core`, `vehicle-tracker-core`, `intrusion-zone-breach`, `loitering-dwell-detector`, `tailgating-gate-detector`, `vlm-perimeter-context` | Trackers feed zone polygons + dwell timers → breach/tailgating triggers Tier 2 VLM for authorization context (uniform/badge/time-of-day) | `high` after-hours zone breach; `medium` loitering >180s |
| **4** | `loading-dock-operations` | `warehousing-logistics`, `manufacturing`, `transportation` | `vehicle-tracker-core`, `person-tracker-core`, `dock-bay-occupancy`, `forklift-person-near-miss`, `ocr-plate-badge-reader`, `loading-verification-vlm` | Vehicle enters dock zone → `ocr-plate-badge-reader` reads trailer/plate → `dock-bay-occupancy` tracks turnaround time; `loading-verification-vlm` checks trailer load on close; parallel `forklift-person-near-miss` | `high` on forklift near-miss; `low`/`info` on dock turnaround SLA >45 min |
| **5** | `crowd-flow-safety` | `retail`, `transportation`, `healthcare`, `banking-finance` | `person-tracker-core`, `crowd-density-estimator`, `abandoned-object-detector`, `aggression-fight-posture`, `slip-fall-hazard` | Continuous density + static-object owner tracking → fight/abandoned-object triggers VLM confirmation | `high` on confirmed unattended bag >120s or physical altercation; `medium` on overcrowding >85% |
| **6** | `patient-fall-care` | `healthcare` | `person-tracker-core`, `person-fall-posture`, `bed-exit-monitor`, `wheelchair-assist-needed`, `vlm-care-context-verifier` | Privacy-masked pose keypoints track bed/chair transitions → fall or unassisted exit triggers nurse alert + VLM posture confirmation | `critical` on fall (`cooldown 15s`); `high` on high-risk bed exit |
| **7** | `gauge-meter-inspection` | `manufacturing`, `warehousing-logistics`, `construction` | `ocr-digital-meter-reader`, `analog-gauge-needle-reader`, `fluid-leak-spill-detector`, `vlm-equipment-anomaly` | Periodic (every 60s) or motion-triggered OCR/needle readout → threshold check against min/max range → VLM verifies reading & checks surrounding leaks | `high` when gauge out of nominal range for 2 consecutive reads or leak detected |
| **8** | `retail-loss-and-queue` | `retail`, `banking-finance` | `person-tracker-core`, `queue-length-wait-timer`, `shelf-stockout-detector`, `after-hours-presence`, `pos-cash-drawer-anomaly` | Queue timer + shelf scan run at low periodic FPS (0.2–1 FPS); after-hours triggers strict intrusion workflow | `low` on queue wait >5 min or shelf stockout; `critical` on after-hours entry |
