# Project Argus — Multi-Agent Video Intelligence Platform (Phase 1)

Argus is an industry-agnostic, multi-agent video intelligence platform built to infer site context, schedule tiered compute-aware AI agents, emit deduplicated alerts, and construct an explainable network graph where every edge states its system-generated **basis** and links to the exact evidence clip.

> **Status**: Phase 1 MVP (CPU-only hybrid profile, 10 declarative agents, 5 synthetic feeds, local-first VLM stub, and React + Cytoscape.js Graph Explorer). See [`docs/plan/`](docs/plan/00-summary.md) for the full architecture and [`docs/decisions.md`](docs/decisions.md) for implementation decisions.

---

## Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ and `npm` (for building the React UI)
- Optional: Docker & Docker Compose v2+ (for Postgres/TimescaleDB, Redis 7, MinIO, and Memgraph)

---

## Quick Start from a Clean Clone (Local CPU Mode)

```bash
# 1. Install Python dependencies (includes OpenCV headless, FastAPI, pytest, ruff)
uv sync --extra dev

# 2. Build the React + Cytoscape.js UI
cd platform/ui
npm install
npm run build
cd ../..

# 3. Run the full unit + E2E test suite (one command)
uv run pytest

# 4. Run the Phase 1 5-feed synthetic warehouse demo (and print summary JSON)
uv run python scripts/run_demo.py

# 5. (Optional) Start Gateway + UI on http://localhost:8000 with demo data loaded
uv run python scripts/run_demo.py --serve
```

On Windows PowerShell, you can also run both tests and UI build in one command:
```powershell
./scripts/test.ps1 -IncludeUI
```

---

## Infrastructure Stack (Docker Compose)

1. Copy `.env.example` to `.env` and change local dev passwords:
   ```bash
   cp .env.example .env
   ```
2. Validate or start PostgreSQL/TimescaleDB, Redis Streams, MinIO, and Memgraph:
   ```bash
   docker compose --env-file .env -f deploy/docker-compose.yml up -d
   ```
3. Set `ARGUS_BACKEND_MODE=infra` in `.env` when targeting the containerized stores.
   *(Note on Memgraph: Memgraph Community uses BSL 1.1; see `docs/decisions.md` D-009. Neo4j is drop-in compatible via `ARGUS_GRAPH_URI` Bolt/openCypher.)*

---

## Key Endpoints (Gateway at `http://localhost:8000`)

- `GET /` — React + Cytoscape.js UI (Graph Explorer, Live Alerts, Feeds)
- `GET /healthz`, `GET /readyz`, `GET /metrics` (Prometheus)
- `GET/POST /api/v1/feeds` — Register & process video feeds
- `GET /api/v1/graph/subgraph` — Filterable network graph (time window, feed, min confidence)
- `GET /api/v1/alerts` & `POST /api/v1/alerts/{id}/feedback` — Alerts & operator feedback
- `GET /api/v1/evidence/clips?uri=...` — Stream evidence MP4 clips
- `POST /api/v1/query/nl` — Grounded natural-language event query

---

## Guardrails & License

- **License**: Apache-2.0 (`LICENSE`), with per-model SPDX tracking in `catalog/models/models.yaml`.
- **Privacy**: Anonymous per-camera track IDs by default (`ARGUS_REID_OPT_IN=false`); zero protected-trait inference; emotion agents flagged/blocked in `registry_sync`.
- **Untrusted Catalog Inputs**: All agent YAMLs and prompts are strictly schema-validated and sanitized (`platform/services/registry_sync/`).
