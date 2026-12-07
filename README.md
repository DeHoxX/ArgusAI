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

3. **Run the demo & open the UI (one command):**
   ```powershell
   uv run python scripts/run_demo.py --serve
   ```
   Open `http://127.0.0.1:8000` in your browser (status summary at `http://127.0.0.1:8000/status`, Prometheus metrics at `http://127.0.0.1:8000/metrics`).

4. **Run the synthetic pipeline-correctness check:**
   ```powershell
   uv run python scripts/run_eval.py
   ```
   > **Note on Evaluation**: `scripts/run_eval.py` runs over procedural synthetic fixtures and serves strictly as a **pipeline-correctness check**, **not** evidence of real-world CCTV accuracy.

5. **Evaluate your own real clips (privacy-local, gitignored):**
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

6. **Run the 42-feed local CPU soak & load benchmark:**
   ```powershell
   uv run python evals/benchmarks/soak_42_feeds.py --feeds 42 --cycles 2 --frames 20
   ```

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
