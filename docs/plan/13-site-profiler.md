# 13 — Site Profiler (`argus-site-profiler`)

The Site Profiler infers each site's **Industry** and each camera's **Feed Type** automatically, avoiding manual taxonomy configuration while providing a safe fallback and full audit trail.

## 1. Frame Sampling Strategy

| Source Type | Initial Profiling Sample | Ongoing Sampling |
| :--- | :--- | :--- |
| **Live RTSP / Webcam / Web Stream** | Immediate burst: 3 frames over 10s (for instant initial guess), followed by up to 12 frames spread across 24 hours (covering shift/lighting changes). | Re-sampled weekly (7d) or on **large scene shift** (Tier 0 background baseline SSIM < 0.55 sustained for >10 min). |
| **Video File (Batch / Phase 1)** | 6–8 uniformly spaced keyframes across `[0%, 100%]` of file duration (skipping black/static frames). | Re-run only if file replaced or manual re-profile requested. |

---

## 2. Inference & Site-Level Voting Flow

```mermaid
flowchart TD
    Add["Feed Added / Re-check Trigger"] --> Samp["Sample Keyframes + Feed Metadata"]
    Samp --> VLM["Call VLM with Registry Industry List\n(Return industry, feed_type, confidence, reasons)"]
    VLM --> Audit["Write site_profiling_audit Row"]
    Audit --> Vote["Site-Level Weighted Voting\nAcross All Active Site Cameras"]
    Vote --> Check{"Site Vote Confidence\n>= 0.70?"}
    Check -->|Yes & Known Industry| Assign["Set site.inferred_industry_id\nResolve Industry-Compatible Agents"]
    Check -->|Yes & New Industry Needed| Create["Create New industries Row (origin='llm_created')\nMap Safe + General Agents + Flag Review"]
    Check -->|No (< 0.70)| Fallback["Assign 'generic-fallback'\n(Fire/Smoke, Person, Intrusion)"]
    Fallback --> Re["Schedule Re-check (6h / Scene Shift)"]
```

### Voting Algorithm (Per Site)
- Each camera $c$ produces `(industry_id_c, conf_c, feed_type_c, feed_type_conf_c)`.
- Cameras with `conf_c < 0.45` (e.g., pointed at a blank wall or dark corridor) abstain from the site industry vote.
- Site score for industry $I$:
  $$\text{Score}(I) = \frac{\sum_{c \in \text{voting}} \mathbb{1}[\text{industry}_c = I] \cdot \text{conf}_c}{\sum_{c \in \text{voting}} \text{conf}_c}$$
- **Tie-breaker / Threshold**: Winner $I^*$ is adopted if `Score(I*) >= 0.70` and at least 1 camera has `conf >= 0.65` (or >=2 cameras agree on a multi-camera site).
- **Per-Camera `feed_type`**: Decided per feed (`gate`, `loading-dock`, `production-line`, `meter`, `security-zone`, `retail-aisle`, `corridor`, `parking-lot`). If `feed_type_conf < 0.60`, defaults to `general-zone`.

---

## 3. New Industry Creation & Fallback Policy

- **New Industry Entry**: The VLM receives the current `industries` list (`industry_id` + 1-line description). Only if `fit_score < 0.40` across all existing industries may it propose `new_industry: {id, display_name, description, closest_parent_industry}`.
  - New `llm_created` industries inherit agent compatibility from `closest_parent_industry` + `generic-fallback` until reviewed/refined.
- **Generic Safe Fallback (`generic-fallback`)**:
  - When confidence < 0.70 or VLM is unreachable, `argus-orchestrator` immediately assigns universal safety agents (`fire-smoke-detector`, `person-tracker-core`, `intrusion-zone-breach`, `person-fall-posture`). No camera is ever left unmonitored while waiting for profiling.

---

## 4. Audit Trail & Override Controls

Every profiling run writes an immutable row in `site_profiling_audit`:
- `sampled_clip_uris`, `vlm_model_id`, `prompt_version`
- `proposed_industry_id`, `proposed_feed_type`, `confidence`, `reasoning` (text)
- `vote_summary` (per-camera votes JSONB)
- Operators can inspect the exact sampled frames and reasoning in the UI, trigger a manual re-profile, or set `sites.industry_locked = true` if a site needs a fixed domain assignment.
