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

2. **Run the full test suite (one command):**
   ```powershell
   uv run pytest -v
   ```

3. **Run the demo & open the UI (one command):**
   ```powershell
   uv run python scripts/run_demo.py --serve
   ```
   Open `http://127.0.0.1:8000` in your browser (status summary at `http://127.0.0.1:8000/status`, Prometheus metrics at `http://127.0.0.1:8000/metrics`).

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
