# Project Argus — Local Video Analysis & Relationship Graph Tool

Argus is an open-source, **100% local video analysis, entity-relationship graph, and Cross-Video Context Map tool** (no Docker, no cloud requirement, no mock/synthetic output; hybrid local `SmolVLM2-500M` via loopback `llama-server`). Upload or pick videos and Argus detects and tracks people, vehicles, and everyday COCO-80 objects using Apache-2.0 ONNX inference (`yolox-s-coco`) and `ByteKalmanTracker`, verifies eligible crops via lazy `SigLIP INT8`, classifies video domains across 16 declarative categories, executes requirement-gated domain & general agents, runs a sequential budgeted semantic layer (`SmolVLM2-500M` entity descriptions/actions, scene narrative, and closed-vocabulary relation proposals verified against box geometry), extracts compact float16 fingerprints (`vlm_activity` included) and concept scores, and connects multiple analyzed videos inside a **Cross-Video Context Map** (`D-067..D-083`) with side-by-side dual H.264 clip evidence in both Dark and Light WCAG AA themes.

> **Architecture & Decisions**: See [`docs/plan/`](docs/plan/00-summary.md), [`docs/vlm-spec.md`](docs/vlm-spec.md), [`docs/context-map-spec.md`](docs/context-map-spec.md), [`docs/performance.md`](docs/performance.md), [`docs/overfitting-audit.md`](docs/overfitting-audit.md), and [`docs/decisions.md`](docs/decisions.md).

---

## Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ and `npm`

No Docker, Redis, Postgres, MinIO, Memgraph, or DuckDB required. Hybrid Local VLM (`SmolVLM2-500M` via loopback `llama-server`) is **enabled by default when reachable** (`ARGUS_VLM_ENABLED=true`, `180s` per-run budget) and skips cleanly with `"VLM unreachable, semantic layer skipped"` when absent — no cloud APIs or external network calls ever run.

---

## Quick Start from a Clean Clone

1. **Install dependencies & build UI:**
   ```powershell
   make install
   # or on Windows without make:
   uv sync --extra dev; cd platform/ui; npm install; npm run build; cd ../..
   ```

2. **(Optional) Download Apache-2.0 ONNX CPU models (`yolox_s`, `siglip`, `person_det`, `pose_mp`):**
   ```powershell
   uv run python scripts/download_models.py --benchmark
   ```

3. **Run the full test suite:**
   ```powershell
   uv run pytest -v
   ```

4. **Start the local Video Analysis UI (opens straight to Upload — zero login on `127.0.0.1`):**
   ```powershell
   # One-command hybrid startup (launches local llama-server on loopback discrete Vulkan GPU + Gateway/UI):
   uv run python scripts/serve.py --with-vlm
   # Or start Gateway + UI alone (connects if llama-server is started separately; otherwise skips VLM cleanly):
   uv run python scripts/serve.py
   ```
   Open `http://127.0.0.1:8000` in your browser (opens straight to Step 1 Upload; status summary at `http://127.0.0.1:8000/status`, Prometheus metrics at `http://127.0.0.1:8000/metrics`).
   - **Loopback Guardrail**: By default, Argus binds `127.0.0.1` only (`ARGUS_AUTH_ENABLED=false`, zero login on local loopback). If you bind a non-loopback host (e.g. `--host 0.0.0.0` or `ARGUS_GATEWAY_HOST=0.0.0.0`), startup refuses unless `ARGUS_AUTH_ENABLED=true` is explicitly set (protecting routes with `POST /api/v1/auth/bootstrap-admin` and `POST /api/v1/auth/login` Bearer JWTs).

5. **Manual Local VLM Server Command (`SmolVLM2-500M` via `llama-server`, optional if using `--with-vlm`):**
   ```powershell
   winget install ggml.llamacpp
   uv run python scripts/start_vlm_server.py --port 8081 --device Vulkan1
   ```
   `ARGUS_VLM_URL` enforces strict loopback addresses (`127.0.0.1` / `localhost` / `::1`) and rejects non-loopback hosts. See [`docs/vlm-spec.md`](docs/vlm-spec.md).

6. **Run the indicative overfitting & sensitivity evaluation across `tune` / `held_out` splits:**
   ```powershell
   uv run python scripts/eval_pipeline_sanity.py --sensitivity
   ```
   > **Evaluation Scope**: `scripts/eval_pipeline_sanity.py` measures indicative entity counts, fragmentation ratios, domain predictions, and threshold sensitivity across un-annotated real clips ([`evals/real_clips_split.yaml`](evals/real_clips_split.yaml)) and serves strictly as an engineering sanity baseline rather than a labeled ground-truth accuracy benchmark.

---

## Honest Status & Known Limits (`v0.9.2`)

| Area | Current Status | Details & Evidence |
| :--- | :--- | :--- |
| **Default Pipeline** | **Analysis-Only + Hybrid VLM Semantic Layer (`run_id` isolated)** | `video -> cap.grab()/max_edge=960 -> yolox-s-coco ONNX -> ByteKalman + Non-Overlapping Tracklet Merger -> SigLIP INT8 Crop Relabeler -> Level 1/2 Domain Classifier -> Requirement-Gated Domain + General Agents -> Hybrid Local VLM Semantic Layer (if reachable) -> Compact Fingerprints + Concepts -> Pair-Aggregated D3 Graph + Annotated H.264 MP4`. Zero alerts, zero mock/legacy code paths. |
| **Hybrid Local VLM (`v0.9.0`)** | **Loopback Semantic Engine (`SmolVLM2-500M`, default ON when reachable)** | External or `--with-vlm`-managed `llama-server` (`ggml-org/SmolVLM2-500M-Video-Instruct-GGUF` Q8_0, Apache-2.0) on loopback (`127.0.0.1:8081`, auto-prefers discrete `Vulkan1` GTX 1650). Runs sequential passes within `ARGUS_VLM_TIME_BUDGET_S=180s`: prioritized crops (`<=12`, structured object/action/held/clothing), keyframe narrative (`<=8`, badged `"model-written, may contain errors"`), and closed-vocab relation proposals (`<=4` frames, rendered dashed amber, rule-verified consistency with `geometry-inconsistent` hidden by default, system-written `basis` + separate `Model claim`). Skips safely as `"VLM unreachable, semantic layer skipped"` if server is absent. See [`docs/vlm-spec.md`](docs/vlm-spec.md). |
| **Cross-Video Context Map (`v0.9.2`)** | **Structured Multi-Run Graph + Data-Built Summary (`Clustered | Side by side`)** | Connects `2+` runs via fixed `Video` anchors, collapsible `(run, class)` `Group` hubs with class glyphs, bridge `Concept` diamonds, `APPEARED_IN` soft hulls + hover tethers, aggregated `SHARES_CONCEPT` (`<= 40` default edges), color-blind-safe WCAG AA run palettes, label collision avoidance, side-by-side H.264 evidence popovers, toggleable `vlm_activity`, and a collapsible filter-reactive deterministic **`Summary` card** (`Built from map data, no model`) with clickable Concept/Group focus chips (`GET /api/v1/context-maps/{id}/summary`). Strictly non-identity (`SAME_CLASS`, `SIMILAR_MOTION`, `SIMILAR_APPEARANCE_ATTRIBUTES`, `SHARES_CONCEPT`, `SIMILAR_SCENE`); sensitive probes hidden by default as `"possible, unverified"`. See [`docs/context-map-spec.md`](docs/context-map-spec.md). |
| **Crop Relabeling & Tracklet Merge** | **Real (`SigLIP INT8` + High-IoU Merge)** | Merges same-class non-overlapping static/re-detected fragments (`max_gap <= 10.0s, iou >= 0.55`) and verifies eligible non-person tracks (`max 24` crops/run, pre-cached text embeddings, face-blurred crops) conservatively, flagging low-margin mismatches as `unidentified object` while retaining `detector_class` provenance (`D-060`). |
| **Hierarchical Domain Classifier** | **Real (`Apache-2.0` SigLIP INT8 + Cues)** | Lazy-loaded `SigLIP Base INT8` ONNX + COCO-80 detector/motion stats + optical flow across 15 domains + `"general"` fallback (`D-055`). Supports 1-click UI manual override & audit re-run. |
| **Domain Agents & Gating** | **85 Declared (`71 real`, `13` custom-model gated, `1` planned)** | 16 domain/general packs (`platform/registry/domain_agents/`) run deterministic geometry & `pose_mp.onnx` checks (`16 needs_vlm` specs archived in [`docs/planned-agents.md`](docs/planned-agents.md)). Rejects protected-trait & emotion inference. |
| **CPU Object Detector (`Apache-2.0`)** | **YOLOX-S COCO-80 (`35.8 MB` ONNX)** | Maps all 80 COCO classes with subsampled night-IR grayscale normalization and per-class confidence tiers (`0.18` core, `0.35` scene, `0.78` foliage/long-tail). See [`docs/overfitting-audit.md`](docs/overfitting-audit.md). |
| **UI, Pair Graph & WCAG AA Themes** | **Dark + Light Themes (`prefers-color-scheme` + `localStorage`)** | 3-step analysis flow, run-ID isolation, pair-aggregated D3 graph (`One edge/pair`), visible `Min strength` slider & edge counter, reversible N-hop focus, synchronized video scrubber, entity flash cards with face-blurred crops & provenance badges, and WCAG AA contrast across Dark and Light modes (`D-063`, `D-064`). |
| **CPU & RAM Performance (`v0.6.0`)** | **Optimized (`126 MB` startup, `-21% to -39%` runtime)** | Tuned ONNX sessions, zero-decode frame skipping, in-place post-agent annotation, and React code-splitting cut `tareno-media.mp4` (`1280x720`, `59.2s`) runtime from `59.87s -> 36.63s` and peak RSS from `1,964.6 MB -> 880.2 MB` (`docs/performance.md`). |

---

## Agent Skill & Contributing

- **Agent Skill Package**: [`SKILL.md`](.agents/skills/argus-video-intelligence/SKILL.md) (Antigravity & Agent Skills compatible). Validate via:
  ```powershell
  uv run python .agents/skills/argus-video-intelligence/scripts/validate_skill.py
  ```
- **Contribution CLI & Guardrails**: Validate registries/contributions via `uv run python scripts/argus_cli.py validate-contribution <path>`, and read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/clip-privacy-rules.md`](docs/clip-privacy-rules.md).
- **Governance, Security & Release Verification**:
  - [`GOVERNANCE.md`](GOVERNANCE.md) | [`SECURITY.md`](SECURITY.md) | [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | [`NOTICE`](NOTICE) | [`CHANGELOG.md`](CHANGELOG.md)
  - License & Dependency Audit: [`docs/license-audit.md`](docs/license-audit.md) | SBOM: [`docs/sbom-0.9.2.cdx.json`](docs/sbom-0.9.2.cdx.json)
  - Verify signed release manifest: `uv run python scripts/release_manifest.py verify releases/v0.9.2-manifest.json`

> **Trademark & Naming Note**: Before launching commercial offerings, hosted services, or public brand domains under the name **"Argus"** / **"Project Argus"**, maintainers or adopters should independently verify trademark registrations and domain availability in their target jurisdictions.

---

## Embedded Local Architecture

| Component | Local Embedded Engine | License |
| :--- | :--- | :--- |
| **Runs, Feeds & Users** | SQLite WAL (`argus_common.storage.StateStore`) | Public Domain |
| **Object Store** | Local filesystem (`LocalObjectStore`, traversal-safe) | Apache-2.0 |
| **Network Graph** | `EmbeddedGraphStore` (SQLite WAL + NetworkX `MultiDiGraph`) | BSD-3-Clause |
| **CPU Inference** | `onnxruntime` (`CPUExecutionProvider`: `yolox_s`, `siglip_int8`, `pose_mp`) | MIT / Apache-2.0 |

---

## Guardrails & License

- **License**: Apache-2.0 ([`LICENSE`](LICENSE)), with per-model SPDX tracking in `catalog/models/models.yaml`.
- **Privacy & Security**: No login required on local loopback (`127.0.0.1`), non-loopback binds refuse startup without `ARGUS_AUTH_ENABLED=true`, AES-256-GCM encrypted source URIs, upper-head Gaussian blur on all entity/relabel thumbnails, and strict contribution guardrails rejecting protected-trait and emotion inference.
