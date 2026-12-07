# 04 — Repository Structure & Module Boundaries

## 1. Public Repository Layout

```text
argus/
├── .agents/                          # Antigravity workspace discovery config
│   └── skills.json                   # Points to ../skill/argus so contributors get the skill automatically
├── .github/
│   ├── workflows/
│   │   ├── ci-core.yml               # Unit tests, lint, typecheck (ruff, mypy, pytest)
│   │   ├── ci-validate-catalog.yml   # JSON Schema, guardrail policy, license & prompt-injection checks
│   │   ├── ci-eval-clips.yml         # Runs benchmark & PR evaluation clips (CPU/ONNX)
│   │   └── release.yml               # Publishes Docker images + versioned Argus Skill archive
│   ├── ISSUE_TEMPLATE/
│   └── PULL_REQUEST_TEMPLATE.md
├── docs/
│   ├── plan/                         # Architectural planning documents (00–19)
│   ├── architecture/                 # Contributor-facing docs
│   └── contributing/                 # How to add agents, prompts, capability skills, evals
│
├── skill/                            # >>> THE ARGUS SKILL (Distributable Package) <<<
│   └── argus/
│       ├── SKILL.md
│       ├── LICENSE
│       ├── references/
│       ├── scripts/
│       ├── resources/
│       └── examples/
├── plugin/                           # Optional Antigravity Plugin wrapper bundling skill + rules + MCP
│   └── argus/
│       ├── plugin.json
│       ├── rules/AGENTS.md
│       └── mcp_config.json
│
├── catalog/                          # >>> DECLARATIVE DOMAIN KNOWLEDGE (Community PR Target) <<<
│   ├── schemas/                      # Canonical JSON Schemas (agent, capability_skill, model, industry)
│   │   ├── agent.schema.json
│   │   ├── capability-skill.schema.json
│   │   ├── model.schema.json
│   │   ├── industry.schema.json
│   │   └── event.schema.json
│   ├── models/                       # Model registry & license manifest (models.yaml)
│   ├── industries/                   # Industry profiles & compatibility defaults
│   ├── categories/                   # 10 category definitions
│   ├── capability-skills/            # Declarative capability skill YAMLs + workflows
│   ├── agents/                       # Declarative agent definitions grouped by category/
│   │   ├── fire-hazard-emergency/
│   │   ├── perimeter-access-security/
│   │   └── ... (10 categories)
│   └── prompts/                      # Reusable versioned Jinja2/Markdown prompt templates
│
├── platform/                         # >>> THE RUNNING PLATFORM (Reference Implementation) <<<
│   ├── libs/
│   │   └── argus_common/             # Shared Pydantic schemas, bus client, OTel, DB/S3 helpers, guardrails
│   ├── services/
│   │   ├── gateway/                  # argus-gateway (FastAPI REST/WS, RBAC, clip streaming)
│   │   ├── ingest/                   # argus-ingest (RTSP/file decode, Tier 0, ring buffer)
│   │   ├── orchestrator/             # argus-orchestrator (resolver, skill coordinator, scheduler)
│   │   ├── inference_worker/         # argus-inference-worker (Tier 1 & Tier 2 runtimes)
│   │   ├── site_profiler/            # argus-site-profiler (VLM sampling & industry voting)
│   │   ├── graph_builder/            # argus-graph-builder (rules, merger, opt-in Re-ID, Memgraph)
│   │   ├── alert_engine/             # argus-alert-engine (dedup, cooldown, routing)
│   │   ├── query_service/            # argus-query-service (NL RAG, summaries, Sankey)
│   │   └── registry_sync/            # Syncs catalog/ YAML into Postgres with provenance checks
│   ├── ui/                           # argus-ui (React + TypeScript + Cytoscape.js)
│   └── migrations/                   # Alembic SQL migrations for Postgres/TimescaleDB
│
├── deploy/
│   ├── docker-compose.yml            # Single-node default (CPU profile + GPU override)
│   ├── docker-compose.gpu.yml
│   ├── helm/argus/                   # Kubernetes-ready Helm chart
│   └── observability/                # Prometheus & Grafana dashboards
│
├── evals/
│   ├── fixtures/                     # Small synthetic/CC0 clips + ground-truth JSON labels
│   └── benchmarks/                   # 42-feed synthetic load generator & precision/recall scripts
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── security/                     # Guardrail & prompt-injection regression tests
│
├── pyproject.toml                    # Workspace uv/pip config
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
└── LICENSE                           # Apache-2.0
```

---

## 2. Service & Library Boundaries

1. **Strict Import Rule**: Services under `platform/services/*` NEVER import from each other directly. They share contracts exclusively via:
   - `platform/libs/argus_common` (Pydantic event/graph/registry models, `EventBus` interface, `ObjectStore` client, OpenTelemetry setup, config loader).
   - `catalog/schemas/*.json` (Single source of truth for JSON Schema validation across both `skill/argus/scripts/` and `platform/`).
2. **Catalog vs. Code Separation**:
   - External contributors modifying `catalog/` never touch `platform/services/`.
   - `registry_sync` validates `catalog/` against `catalog/schemas/` and policy guardrails before writing to Postgres.
3. **Skill vs. Platform Packaging**:
   - At release time, CI bundles `skill/argus/` together with a copied read-only snapshot of `catalog/schemas/` (into `skill/argus/references/schemas/`) so the Argus Skill works standalone when installed into `~/.gemini/config/skills/argus/` without cloning the full repo.

---

## 3. Configuration Management & Naming Conventions

- **Hierarchy of Config**:
  1. Static defaults in `deploy/` (`config.default.yaml`).
  2. Environment variables (`ARGUS_*`, e.g., `ARGUS_BUS_BACKEND=redis`, `ARGUS_GPU_VRAM_MB=8192`, `ARGUS_VLM_PROVIDER=local`).
  3. Dynamic runtime state in Postgres `registry` tables (sites, feeds, capability skill overrides, retention policies).
- **Secrets**: Never stored in `catalog/` or `skill/`. Injected via `.env` (Docker Compose) or Kubernetes Secrets (`ARGUS_DB_PASSWORD`, `ARGUS_S3_SECRET_KEY`, `ARGUS_JWT_SECRET`, optional `ARGUS_VLM_API_KEY`).
- **Naming Conventions**:
  - Identifiers (`agent_id`, `skill_id`, `category_id`, `industry_id`, `model_id`): lowercase `kebab-case` (`^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$`).
  - Service containers & OTel `service.name`: `argus-<service>` (`argus-ingest`, `argus-orchestrator`, etc.).
  - Event Bus streams/topics: `argus.events.raw`, `argus.events.enriched`, `argus.alerts`, `argus.commands.ingest`, `argus.commands.inference.t1`, `argus.commands.inference.t2`.
