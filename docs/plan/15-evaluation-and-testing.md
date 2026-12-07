# 15 — Evaluation, Load Testing & Automated PR Verification

## 1. Per-Agent Accuracy & False-Alarm Benchmarks

Every agent in `catalog/agents/` must pass quantitative evaluation against labeled video clips (`evals/fixtures/`):

| Metric | Formula / Definition | Target Bar (Safety P0/P1) | Target Bar (Analytics P3) |
| :--- | :--- | :---: | :---: |
| **Precision** | `TP / (TP + FP)` within `±2s` temporal tolerance | `>= 0.85` | `>= 0.80` |
| **Recall** | `TP / (TP + FN)` on positive labeled windows | `>= 0.85` | `>= 0.75` |
| **False-Alarm Rate (FAR)** | False alerts per camera-hour on negative background clips | `<= 0.10 / cam-hr` | `<= 0.50 / cam-hr` |
| **Latency (Tier 1 / Tier 2)** | Frame-in to Event Bus `XADD` | `< 150 ms` (T1) / `< 5s` (T2) | `< 300 ms` (T1) / `< 10s` (T2) |

---

## 2. 42+ Feed Load & Degradation Testing

`evals/benchmarks/load_test_42_feeds.py` spawns 42+ simulated RTSP streams (via `mediamtx` + looping H.264 test reels) and validates:
1. **Nominal Throughput**: Sustained >= 2–5 FPS across 42 feeds on reference GPU profile (or graceful FPS step-down on constrained single-GPU profile).
2. **Scheduler Degrade Ladder**: Injecting synthetic GPU contention triggers Level 1 → Level 2 FPS step-down while P0 safety agents (`fire-smoke-detector`, `person-fall-posture`, `forklift-person-near-miss`) remain >= 2 FPS and zero frames stall `argus-ingest`.
3. **Bus & Graph Lag**: Redis Streams consumer lag (`XPENDING`) for `cg-graph-builder` and `cg-alert-engine` stays < 2s p95.
4. **Soak Stability**: 24-hour run shows flat worker RSS/VRAM (no PyTorch/ONNX tensor leaks).

---

## 3. Graph Quality & Provenance Checks

Automated graph assertions run after every integration test (`tests/integration/test_graph_quality.py`):
- **100% Basis Coverage**: `MATCH ()-[r]-() WHERE r.basis IS NULL OR r.basis_type IS NULL RETURN count(r)` MUST equal `0`.
- **No Unmarked Identity Links**: `MATCH ()-[r:SAME_ENTITY_AS]-() WHERE r.observed_or_inferred <> 'inferred' RETURN count(r)` MUST equal `0`.
- **Evidence Seek Validity**: Every sampled edge's `clip_uri` resolves to a valid playable MP4 in MinIO and `frame_offset_ms <= clip_duration_ms`.
- **Edge Merge Efficiency**: Continuous 60s co-presence at 5 FPS produces **1 merged edge** (not 300 edges).

---

## 4. Operator Feedback Loop

1. Operators click **`[Mark Accurate]`** or **`[False Positive]`** (with optional reason: `occlusion`, `shadow`, `authorized_personnel`, `wrong_zone`) on alerts or graph edges in `argus-ui`.
2. Feedback is written to `alert_feedback` in Postgres referencing `(event_id, agent_id, model_version, prompt_version, clip_uri)`.
3. Weekly/manual calibration script exports false-positive clips (with privacy masking) into candidate regression sets so maintainers can tune `default_thresholds` or prompt versions and verify improvements before release.

---

## 5. Automated CI Pipeline for Contributed Agent PRs

When an external contributor opens a PR touching `catalog/`:
1. **Schema & Reference Gate**: `validate_agent.py` checks `agent.schema.json`, verifies `model_id` exists in `models.yaml` with valid SPDX license, and checks prompt version bumps.
2. **Guardrail & Security Scanner**: Rejects prohibited traits, flags high-risk terms, scans prompt templates for injection patterns, and rejects any non-declarative executable scripts inside `catalog/`.
3. **Eval Clip Execution Gate**: Runs the contributed agent (CPU ONNX / rule engine / deterministic VLM mock or self-hosted GPU runner for approved PRs) against its declared `eval_clips` + negative background clips, enforcing `min_precision`, `min_recall`, and `max_false_positives`.
