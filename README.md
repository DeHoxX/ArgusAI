# Project Argus — Local Video Analysis & Relationship Graph Tool

Argus is an open-source, **100% local CPU video analysis and entity-relationship graph tool** (no Docker, no cloud requirement, no mock/synthetic output on real videos). Upload or pick a video clip and Argus detects and tracks people, vehicles, and everyday COCO-80 objects using Apache-2.0 ONNX inference (`yolox-s-coco`) and a `ByteKalmanTracker`, computes deterministic spatial/kinematic relationships (`NEAR`, `STAYS_NEAR`, `MOVES_TOWARD`, `MOVES_AWAY`, `OVERLAPS`, `CROSSES_PATH`, `ENTERS_FRAME`, `LEAVES_FRAME`) with exact `basis` explanations, builds a chronological timeline summary from the data, and renders an interactive D3 network graph synchronized with annotated H.264 video playback.

*(Optional legacy multi-agent alerting, 60-agent catalog, Sankey reuse, and site profiling are disabled by default and kept behind `ARGUS_LEGACY_AGENT_MODE=true`.)*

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

4. **Start the local Video Analysis UI (one command, opens straight to Upload — no login on `127.0.0.1`):**
   ```powershell
   uv run python scripts/serve.py
   ```
   Open `http://127.0.0.1:8000` in your browser (opens straight to Step 1 Upload; status summary at `http://127.0.0.1:8000/status`, Prometheus metrics at `http://127.0.0.1:8000/metrics`).
   - **Loopback / Optional Auth Guard**: By default, Argus binds `127.0.0.1` only with authentication disabled (`ARGUS_AUTH_ENABLED=false`). If you bind a non-loopback host (e.g. `--host 0.0.0.0` or `ARGUS_GATEWAY_HOST=0.0.0.0`), the server refuses to start unless `ARGUS_AUTH_ENABLED=true` is explicitly set (protecting routes with `POST /api/v1/auth/bootstrap-admin` and `POST /api/v1/auth/login` Bearer JWTs).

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
   *(Prints hardware RAM/CPU fit and manual `ollama` / `llama-server` setup steps without installing anything silently. Defaults safely to `VLM: off` (`DisabledVLMProvider`) when free RAM `< 2.8 GB` headroom or endpoint is offline; click **Enable VLM** in the UI to configure local Ollama/llama.cpp or explicit cloud opt-in.)*

---

## Honest Status & Known Limits (`v0.5.0`)

| Area | Current Status | Details & Evidence |
| :--- | :--- | :--- |
| **Default Pipeline** | **Analysis-Only + Hierarchical Domains (`run_id` isolated)** | `video -> frame sampling -> yolox-s-coco ONNX -> ByteKalmanTracker -> Level 1/2 Domain Classifier (SigLIP+Detector+Cues) -> Requirement-Gated Domain + General Agents -> Pair-Aggregated D3 Graph + Annotated H.264 MP4`. Legacy alert/profiler subsystems default **OFF** (`ARGUS_LEGACY_AGENT_MODE=false`). |
| **Hierarchical Domain Classifier** | **Real (`Apache-2.0` SigLIP INT8 + Cues)** | Lazy-loaded `Xenova/siglip-base-patch16-224` INT8 ONNX (`~140 MB` delta RSS) + detector/motion stats + camera optical flow across 15 domains + `"general"` fallback (`D-055`). Frozen 14-clip indicative eval: `9/14` strict (`64.3%`), `10/14` acceptable (`71.4%`); `5/7` dev strict, `4/7` held-out strict. Supports 1-click UI manual override & audit re-run. |
| **Domain Agents & Gating** | **101 Declared (`71 real`, `30` gated)** | 16 domain/general packs (`platform/registry/domain_agents/`): `71 real` (`7` general + `4–5` per domain using COCO-80, tracker, `pose_mp.onnx`, HSV clothing histograms), `16 needs_vlm`, `13 needs_custom_model`, `1 planned`. Missing requirements skip honestly (`skipped: needs ...`); strict ethics guardrails reject protected-trait, age, gender, health, and emotion inference (`D-056`). |
| **CPU Object Detector (`Apache-2.0`)** | **YOLOX-S COCO-80 (`35.8 MB` ONNX)** | Maps all 80 COCO classes with 3-channel night-IR grayscale support and per-class confidence tiers (`0.18` candidate sensitivity for core actors/vehicles with temporal confirmation to filter 1–2 frame glare; `0.35–0.78` for cluttered background classes). No heuristic blobs unless explicitly opted in. |
| **Open-Vocabulary Evaluation** | **Evaluated — Deferred on Low-RAM CPU** | Measured `0.63 GB` free RAM (`7.84 GB` total). `YOLO-World` is `GPL-3.0` (excluded by default policy); `OWLv2` (`1.5–3 GB` RAM) and `GroundingDINO-Tiny` (`2–4 GB` RAM) exceed CPU headroom. Argus uses COCO-80 cleanly and states this class scope honestly (`D-048`). |
| **Multi-Object Tracker** | **ByteKalman + Tracklet Merger** | 8-state `[cx, cy, w, h, vx, vy, vw, vh]` Kalman predictor, high/low confidence two-stage association, `18`-frame lost buffer, motion+appearance tracklet merging, coarse vehicle class unification (`car`/`truck`/`bus`), and face-blurred thumbnail crops. |
| **UI & Synchronized D3 Graph** | **Video + Time Slider + Flash Cards** | 3-step analysis flow with run-ID isolation, synchronized video/graph time scrubber, data-built timeline chips, interactive D3 network graph, entity flash cards (class, first/last seen, duration, face-blurred crop, connections with `basis` + `Play Clip`), and no mock labels. |
| **Local VLM (`Tier 2` / NL)** | **`VLM: off` by default (Local or Opt-In Cloud)** | Defaults to `ARGUS_VLM_PROVIDER=none` (`VLM: off`). Never emits `"mock"` output on real runs. When enabled via **Enable VLM**, runs sequentially (`load -> <=3 face-blurred keyframes & entity crops -> unload`) via local Ollama (`moondream:v2` / `qwen2.5vl:3b` Apache-2.0 when free RAM >= 2.8 GB) or opt-in cloud API key (encrypted at rest; all crops/keyframes face-blurred before send). Added dashed `semantic` VLM relationship edges & entity flash card badges. Evaluated Apache-2.0 CPU action-recognition ONNX models; no official pre-packaged Kinetics ONNX asset meets accuracy/size goals better than pose + kinematic velocity + VLM crop descriptions (`D-053`). |
| **Real-Footage Observed Behavior** | **Verified Across 14 Real Clips (9 Domains)** | Verified via Playwright on user night-IR driveway (`8MP-4K-Dahua`), open office (`tareno-media`), factory floor + manual override (`vidssave`), Public Domain highway (`highway-traffic.webm`), and Public Domain basketball (`nsf-basketball-game.webm`), plus Intel `CC-BY-4.0` and OpenCV `Apache-2.0` clips (`evals/domain_eval_manifest.yaml`). Domains without raw real clips (`hospital_healthcare`, `banking_atm`, `construction_site`, `hospitality`, `public_transport`, `perimeter_infrastructure`) are verified on deterministic track + `pose_mp.onnx` fixtures only. |
| **Authentication & Security** | **Real Local Accounts (`Argon2id`)** | Argon2id password hashing, first-run admin bootstrap, `429` brute-force lockouts, rotating refresh tokens, and AES-256-GCM feed secret encryption. |

---

## Agent Skill & Contributing

- **Agent Skill Package**: [`SKILL.md`](.agents/skills/argus-video-intelligence/SKILL.md) (Antigravity & Agent Skills compatible). Validate via:
  ```powershell
  uv run python .agents/skills/argus-video-intelligence/scripts/validate_skill.py
  ```
- **Contribution CLI & Guardrails**: Scaffold new agents, capability skills, industries, and prompts via `scripts/argus_cli.py`, and read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/clip-privacy-rules.md`](docs/clip-privacy-rules.md).
- **Governance, Security & Release Verification**:
  - [`GOVERNANCE.md`](GOVERNANCE.md) | [`SECURITY.md`](SECURITY.md) | [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | [`NOTICE`](NOTICE) | [`CHANGELOG.md`](CHANGELOG.md)
  - License & Dependency Audit: [`docs/license-audit.md`](docs/license-audit.md) | SBOM: [`docs/sbom-0.5.0.cdx.json`](docs/sbom-0.5.0.cdx.json)
  - Verify signed release manifest: `uv run python scripts/release_manifest.py verify releases/v0.5.0-manifest.json`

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
