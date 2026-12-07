# 14 — UI & UX Design (`argus-ui`)

Built with React 19, TypeScript, Tailwind CSS, **Cytoscape.js** (network graph), and **D3/Recharts** (Sankey diagram).

## 1. Core Screens & Navigation

| Screen | Primary Purpose | Key Users |
| :--- | :--- | :--- |
| **1. Live Operations & Alerts** | Real-time severity-sorted alert feed, detection vs prediction badges, acknowledge/false-positive feedback, clip playback. | Security / Safety Operators |
| **2. Network Graph Explorer** | Interactive Cytoscape.js force-directed graph of entities, zones, events, and evidence-backed edges. | Investigators, Supervisors |
| **3. Natural-Language Query & Summaries** | Chat-style Q&A ("what happened near the loading dock yesterday?") + shift digest viewer with clickable citations. | Ops Managers |
| **4. Feed & Site Management** | Add RTSP/file/webcam feeds, draw zone polygons, inspect Site Profiler reasoning & votes, view live FPS / degrade state. | Site Admins |
| **5. Agent & Capability Skill Catalog** | Browse 10 categories, ~200 agents, and capability skills; inspect workflow DAGs and enable per feed/site. | Admins, Solution Engineers |
| **6. Cross-Industry Reuse (Sankey)** | Interactive Sankey flow: `Industries ↔ Categories / Capability Skills ↔ Agents`, showing reuse counts and active feeds. | Architects, Open-Source Users |

---

## 2. Key Wireframes & Interactions

### 2.1 Network Graph Explorer + Evidence Drawer (Core Screen)
```text
+-----------------------------------------------------------------------------+
| ARGUS | [Live Alerts] [Graph Explorer*] [NL Query] [Feeds] [Catalog/Sankey] |
+-----------------------------------------------------------------------------+
| Filters: [Last 1h v] [Site: WH-01 v] [Feed: All v] [Min Conf: 0.65 ====]    |
|          [x] Observed  [x] Inferred  [ ] Predictions  [Basis: All v]        |
+-----------------------------------------+-----------------------------------+
|                                         | EDGE EVIDENCE INSPECTOR           |
|   Cytoscape.js Force-Directed Graph     | --------------------------------- |
|                                         | Edge: trk-p-42 --[NEAR]-->        |
|     (Zone: Dock-2)                      |       trk-v-7 (Forklift)          |
|        /       \                        | Status: [OBSERVED]                |
|   [trk-p-42] === [trk-v-7]              | Basis Type: spatial               |
|        \       /                        | Basis: spatial:ttc_lt_1_5s        |
|     (Event: near_miss)                  | Source: forklift-person-near-miss |
|                                         | Window: 05:14:22 - 05:14:24 UTC   |
|  Legend:                                | Confidence: 0.89                  |
|   Solid edge = Observed                 | +-------------------------------+ |
|   Dashed edge = Inferred                | |   [> Play Clip 05:14:20-28]   | |
|   Blue=Person Orange=Vehicle Red=Event  | |   (Synced BBox Overlay Toggle)  | |
|                                         | +-------------------------------+ |
|                                         | [Mark Accurate] [False Positive]  |
+-----------------------------------------+-----------------------------------+
```
- **Clicking any edge** opens the right-hand **Evidence Inspector**, showing `observed_or_inferred`, `basis_type`, machine-generated `basis`, `source_system`, time window, and seeks the HTML5 video player directly to `frame_offset_ms` in the MinIO MP4 clip.
- **Detection vs Prediction UI Separation**: `claim_kind = "prediction"` nodes/edges render with a distinct amber dotted outline and a mandatory `"PREDICTION (Unverified Forecast)"` banner so operators never confuse a forecast with an observed event.

### 2.2 Cross-Industry Reuse Sankey (`Industries -> Categories -> Agents`)
```text
+-----------------------------------------------------------------------------+
| Cross-Industry Agent Reuse (Active Catalog: 60 Agents | 7 Industries)       |
| Filter: [Show Active Feeds Only] [Color by: Tier / Reuse Count]             |
+-----------------------------------------------------------------------------+
|  Industries              Categories                 Top Reused Agents       |
|  [Warehousing] ========\ /== [Fire & Hazard] ======> [fire-smoke-detector]  |
|  [Manufacturing] =======X=== [Worker Safety/PPE] ==> [person-tracker-core]  |
|  [Construction] =======/ \== [Vehicle & Fleet] ====> [person-fall-posture]  |
|  [Healthcare] =============> [Healthcare Care] ====> [vlm-scene-verifier]   |
|                                                                             |
|  Selected: person-tracker-core | Reused in 7/7 industries | 38 active feeds |
+-----------------------------------------------------------------------------+
```

### 2.3 Feed Management & Site Profiler Audit
- Adding a feed requires only `Name`, `Source Type` (`RTSP`/`File`/`Webcam`/`Web Stream`), and `URI`.
- Polygon drawer lets users optionally name zones (`dock-bay-2`, `exclusion-zone`) over a live snapshot.
- Site Header shows: `Inferred Industry: Warehousing & Logistics (Confidence: 0.91)` with a `"Why?"` popover displaying the sampled frames, per-camera votes, and VLM reasoning from `site_profiling_audit`.

### 2.4 Natural-Language Query Screen
- Input box: *"What happened near the loading dock yesterday between 14:00 and 18:00?"*
- Response renders:
  1. Concise grounded timeline summary with inline clickable `[Event #...]` chips.
  2. Supporting graph subgraph snippet + playable evidence thumbnails.
  3. `"How this answer was built"` expandable footer showing the exact TimescaleDB SQL + Memgraph Cypher queries executed (never hallucinated summaries without citations).
