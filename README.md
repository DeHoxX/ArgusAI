# Project Argus — Multi-Agent Video Intelligence Platform

Argus is an industry-agnostic, multi-agent video intelligence platform that runs **100% locally on Windows/Linux CPU** with **no Docker and no external services**. It infers site context, schedules tiered AI agents, emits deduplicated alerts, answers natural-language queries with cited clips, and constructs an explainable network graph where every edge states its system-generated **basis** and links to a browser-playable evidence clip.

> **Architecture & Decisions**: See [`docs/plan/`](docs/plan/00-summary.md) and [`docs/decisions.md`](docs/decisions.md).

---

## Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ and `npm`

No Docker, Redis, Postgres, MinIO, or Memgraph installation required.

---

## Quick Start from a Clean Clone

1. **Install dependencies & build UI (one command):**
   ```powershell
   make install
   # or on Windows without make:
   uv sync --extra dev; cd platform/ui; npm install; npm run build; cd ../..
   ```

2. **(Optional) Download Apache-2.0 ONNX CPU models (`yolox_s`, `person_det`, `pose_mp`):**
   ```powershell
   uv run python scripts/download_models.py --benchmark
   ```
   *(Without `models_cache/`, Argus runs seamlessly via its zero-weight CPU fallback detector; downloading enables `OnnxYoloxDetector` CPU inference.)*

3. **Run the full test suite (one command):**
   ```powershell
   uv run pytest -v
   ```

4. **Run the demo & open the UI (one command):**
   ```powershell
   uv run python scripts/run_demo.py --serve
   ```
   Open `http://127.0.0.1:8000` in your browser (status summary at `http://127.0.0.1:8000/status`, Prometheus metrics at `http://127.0.0.1:8000/metrics`).

5. **Run the synthetic pipeline-correctness check:**
   ```powershell
   uv run python scripts/run_eval.py
   ```
   > **Note on Evaluation**: `scripts/run_eval.py` runs over procedural synthetic fixtures and serves strictly as a **pipeline-correctness check**, **not** evidence of real-world CCTV accuracy.

6. **Evaluate your own real clips (privacy-local, gitignored):**
   1. Drop `.mp4` / `.avi` / `.mkv` / `.mov` files into `evals/real_clips/` (gitignored; never committed).
   2. Generate alerts and review sheets:
      ```powershell
      uv run python scripts/eval_real_clips.py
      ```
   3. Review `evals/real_clips/review_sheet.html` in your browser (or edit `evals/real_clips/review_sheet.csv` directly), marking each row `correct` or `false_alarm` and listing any `missed_events`. If using the HTML sheet, click **Download Marked CSV** to overwrite `evals/real_clips/review_sheet.csv`.
   4. Compute per-agent precision/recall into local `evals/agent_scorecard.json`:
      ```powershell
      uv run python scripts/eval_real_clips.py --score
      ```

7. **Run the 42-feed local CPU soak & load benchmark:**
   ```powershell
   uv run python evals/benchmarks/soak_42_feeds.py --feeds 42 --cycles 2 --frames 20
   ```

8. **Inspect local VLM hardware readiness (optional real local VLM):**
   ```powershell
   uv run python scripts/setup_local_vlm.py --verify
   ```
   *(Prints hardware RAM/CPU fit and manual `ollama` / `llama-server` setup steps without installing anything silently. Defaults safely to `MockVLMProvider` when free RAM `< 2.6 GB` headroom or endpoint is offline.)*

---

## Honest Status & Known Limits (`v0.3.1`)

| Area | Current Status | Details & Evidence |
| :--- | :--- | :--- |
| **Agent Catalog (`60` YAMLs)** | **`5 real_detector`** / **`14 vlm_dependent`** / **`41 experimental`** | Only `real_detector` (`person-tracker-core`, `vehicle-tracker-core`, `intrusion-zone-breach`, `forklift-person-near-miss`, `abandoned-object-detector`) and `vlm_dependent` run by default; all `41 experimental` scaffolds set `enabled_by_default: false`. |
| **CPU Vision Runtime** | **Real ONNX (`Apache-2.0`)** | When `yolox_s.onnx` is present, detection runs **exclusively** on OpenCV Zoo YOLOX-S ONNX (~6.3 FPS single-thread CPU) mapped honestly (`person`, `car`, `motorcycle`, `bus`, `truck`, `object`) with zero synthetic heuristic fallback unless explicitly opted in (`ARGUS_ALLOW_HEURISTIC_FALLBACK=true`); async `AsyncClipEncoderPool` draws bounding boxes/IDs and encodes browser-playable H.264 MP4s (`imageio-ffmpeg`). |
| **UI & D3 Network Graph** | **3-Step Flow + D3 Graph Clone** | Beginner 3-step workflow (`1. Upload or Choose Video` -> `2. Analysis Progress` -> `3. Results`) with annotated MP4 playback, timestamp-synced alerts, clickable edge evidence video clips, Louvain community detection, and D3 force-directed graph (`G-01`–`G-21` in [`docs/graph-clone-spec.md`](docs/graph-clone-spec.md)). |
| **Local VLM (`Tier 2` & NL Query)** | **Configurable Real (`Ollama`/`llama.cpp`) with Honest Mock Flag** | OpenAI-compatible `HttpVLMProvider` + `ResilientVLMProvider` auto-falls back to `MockVLMProvider` when endpoint is offline or free RAM `< 2.6 GB`. Mock alerts are strictly marked **`unverified (mock VLM)`**, never confirmed, and never escalated to `critical`. |
| **Authentication & RBAC** | **Real Local Accounts** | Argon2id password hashing, first-run interactive setup (`init_admin.py` / UI bootstrap), `429` brute-force lockouts, rotating refresh tokens, and AES-256-GCM feed secret encryption. |
| **42-Feed Local CPU Soak** | **Real Measured Benchmark** | Verified 42 concurrent feeds (`0` dropped clips, `0` unacked bus backlog, `301.96 MB` RSS) at **`5.56` aggregate FPS** (`0.132` effective FPS/feed, alert p95 `1930.85 ms`, query p95 `7.49 ms`). YOLOX-S CPU throughput is the primary scaling limit on single-process CPU hosts. |
| **Real-Footage Behavior & Limits** | **Empirically Observed (Unscored Ground Truth)** | Tested locally on three Apache-2.0 OpenCV videos (`tree.avi` swaying foliage -> `0` detections; `VID00003-20100701-2204.avi` night fireworks -> `0` detections; `vtest.avi` pedestrian CCTV -> real `person`/`car`/`truck` boxes and `0` false forklifts/fires/PPE alarms, with `IoUTracker` ID fragmentation across 0.5s sample steps). Real-world precision/recall requires user-marked `review_sheet.csv` ground truth. |
| **Cross-Camera Re-ID** | **Disabled by Default (`reid_opt_in=false`)** | Scaffold/opt-in contract only; anonymous per-camera track IDs are enforced by default. |

---

## Agent Skill & Contributing

- **Agent Skill Package**: [`SKILL.md`](.agents/skills/argus-video-intelligence/SKILL.md) (Antigravity & Agent Skills compatible). Validate via:
  ```powershell
  uv run python .agents/skills/argus-video-intelligence/scripts/validate_skill.py
  ```
- **Contribution CLI & Guardrails**: Scaffold new agents, capability skills, industries, and prompts via `scripts/argus_cli.py`, and read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/clip-privacy-rules.md`](docs/clip-privacy-rules.md).
- **Governance, Security & Release Verification**:
  - [`GOVERNANCE.md`](GOVERNANCE.md) | [`SECURITY.md`](SECURITY.md) | [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | [`NOTICE`](NOTICE) | [`CHANGELOG.md`](CHANGELOG.md)
  - License & Dependency Audit: [`docs/license-audit.md`](docs/license-audit.md) | SBOM: [`docs/sbom-0.3.1.cdx.json`](docs/sbom-0.3.1.cdx.json)
  - Verify signed release manifest: `uv run python scripts/release_manifest.py verify releases/v0.3.1-manifest.json`

> **Trademark & Naming Note**: Before launching commercial offerings, hosted services, or public brand domains under the name **"Argus"** / **"Project Argus"**, maintainers or adopters should independently verify trademark registrations and domain availability in their target jurisdictions.

---

## Security & Authentication

- **Local Password Accounts & First-Run Admin**: No default passwords exist in git. Initialize the first admin either interactively via CLI:
  ```powershell
  uv run python scripts/init_admin.py
  ```
  or on first launch in the UI (`POST /api/v1/auth/bootstrap-admin`), which is disabled automatically once any account exists (`409 Conflict`).
- **Argon2id + Rate Limiting + Refresh Rotation**: Passwords are hashed with `argon2-cffi` (Argon2id). Failed `/api/v1/auth/login` calls are rate-limited (`429 Too Many Requests` after 5 failures/60s). Access JWTs expire (`900s`) and rotate cleanly via `/api/v1/auth/refresh` and `/api/v1/auth/logout`.
- **RBAC Auth (`ARGUS_AUTH_ENABLED=true`)**: All `/api/v1/*` routes enforce Bearer JWT RBAC (`viewer`, `operator`, `analyst`, `analyst_reid`, `admin`).
- **Feed Credential Encryption**: RTSP/source URIs are encrypted at rest in SQLite using AES-256-GCM (`ARGUS_ENCRYPTION_KEY` or local 0600 keyfile under `.argus_data/`) and redacted on API reads.
- **Catalog Verification**: Optional HMAC-SHA256 manifest signing/verification (`sign_catalog_manifest` / `verify_catalog_manifest`) prevents tampered agent or skill definitions.

---

## Embedded Local Architecture

| Component | Local Embedded Engine | License |
| :--- | :--- | :--- |
| **Event Bus** | `SQLiteEventBus` (SQLite WAL, consumer groups, replay, backpressure) | Public Domain |
| **Registry & Events** | SQLite WAL (indexed time-range/feed tables) + DuckDB in-process analytics | Public Domain / MIT |
| **Object Store** | Local filesystem (`s3://argus-evidence/...` URIs, traversal-safe) | Apache-2.0 |
| **Network Graph** | `EmbeddedGraphStore` (SQLite WAL persistence + NetworkX `MultiDiGraph`) | BSD-3-Clause |
| **Vector Search** | `sqlite-vec` (with pure-NumPy fallback) | MIT / Apache-2.0 |

---

## Guardrails & License

- **License**: Apache-2.0 ([`LICENSE`](LICENSE)), with per-model SPDX tracking in `catalog/models/models.yaml`.
- **Privacy**: Anonymous per-camera track IDs by default (`ARGUS_REID_OPT_IN=false`); zero protected-trait inference; emotion/facial-expression agents flagged and rejected.
- **Untrusted Catalog Inputs**: All agent YAMLs and prompts are strictly schema-validated and sanitized (`platform/services/registry_sync/`).
