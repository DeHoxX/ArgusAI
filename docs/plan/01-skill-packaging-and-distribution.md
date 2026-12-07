# 01 — Skill Packaging and Distribution

## 1. Verified Antigravity Skill & Plugin Format

Based on inspection of the installed Antigravity customization documentation (`agy-customizations/SKILL.md`, `docs/skills.md`, `docs/plugins.md`, `docs/json_configs.md`, `docs/rules.md`, and `plugin/SKILL.md`), the following format and discovery rules are **verified**:

### 1.1 Discovery Locations & Precedence
Antigravity discovers customizations by walking up from the current working directory to the repository root (e.g., `.git`):

| Precedence | Scope | Verified Paths |
| :--- | :--- | :--- |
| 1 (Highest) | **Workspace Hierarchical** | `.agents/` (also `.agent/`, `_agents/`, `_agent/`): `.agents/skills/*/SKILL.md`, `.agents/skills.json`, `.agents/plugins/*/plugin.json`, `.agents/plugins.json`, `GEMINI.md`, `AGENTS.md` |
| 2 | **Workspace Declared Config** | Explicitly registered via `.agents/skills.json` or `.agents/plugins.json` (`entries` scanned one level deep; `inherits` supported) |
| 3 | **Global Discovery** | `~/.gemini/config/skills/*/SKILL.md` and `~/.gemini/config/plugins/*/plugin.json` |
| 4 | **Built-in Customizations** | Bundled with Antigravity (mounted by name) |
| 5 (Lowest) | **Global Declared Config** | Global `skills.json` / `plugins.json` |

### 1.2 Verified Skill Directory Layout
```text
skills/<skill_name>/
├── SKILL.md          # Required: Main instruction file with YAML frontmatter
├── scripts/          # Optional: Helper scripts and utilities
├── examples/         # Optional: Reference implementations
├── resources/        # Optional: Additional assets or templates
└── references/       # Optional: Detailed documentation or manuals
```
*(Note: The open `agentskills.io` specification also uses `assets/`; Antigravity plugins use `assets/logo.svg`.)*

### 1.3 Verified `SKILL.md` Frontmatter & Progressive Disclosure
- **Frontmatter (Verified in Antigravity docs)**:
  - `name` (string, required): lowercase, hyphenated unique identifier.
  - `description` (string, required): third-person description stating **what** the skill does and **when** the agent should activate it.
- **Progressive Disclosure (Verified)**:
  1. At session start, only `name` and `description` are injected into the agent's context.
  2. When matched to a user request, the full `SKILL.md` body is loaded.
  3. Files in `references/`, `scripts/`, `examples/`, and `resources/` are read or executed **on demand** only when referenced by `SKILL.md`.
- **Rule Limits (Verified in `docs/rules.md`)**: Standalone rules (`AGENTS.md` / `GEMINI.md`) are capped at **24,000 bytes per file** and share a **20,000-token `defaultRulesBudget`**.

### 1.4 Verified Plugin Bundle Format (`plugin.json`)
If Argus is distributed both as a standalone skill and as a richer Antigravity **Plugin** (recommended for optional MCP server + rules + skill):
```text
plugins/argus/
├── plugin.json         # name, displayName, description, version, author, repository, logo, suggestedPrompts
├── assets/logo.svg     # Square >=128x128 logo
├── rules/AGENTS.md     # Always-on plugin guardrails (e.g., privacy/safety rules when plugin is enabled)
├── mcp_config.json     # Optional MCP server exposing live Platform query/feed tools
└── skills/
    └── argus/
        └── SKILL.md
```
Note: Native plugins must place `hooks.json` at the plugin root if hooks are used, and `plugin.json` silently discards unknown top-level keys.

### 1.5 Items That Could Not Be Verified Locally
The following details come from the external `agentskills.io` specification or remain **unverified** against Antigravity's internal runtime parser and Marketplace backend:
1. **Exact `SKILL.md` frontmatter character caps in Antigravity**: `agentskills.io` specifies `name` ≤ 64 chars (`a-z`, `0-9`, `-`, matching folder name), `description` ≤ 1,024 chars, and `compatibility` ≤ 500 chars; we design within these limits for safety, but Antigravity's exact internal parser limits could not be verified from local docs.
2. **Additional optional frontmatter keys (`license`, `compatibility`, `metadata`, `allowed-tools`)**: Documented in `agentskills.io`, not documented in Antigravity's local `docs/skills.md` (which only documents `name` and `description`). We will include only standard-safe keys and verify during Phase 6 testing.
3. **Exact `SKILL.md` body token/line cap in Antigravity**: `agentskills.io` recommends ≤ 500 lines (~5,000 tokens); Antigravity's `docs/skills.md` does not state an explicit numeric cap for skill bodies.
4. **Public Marketplace Submission & `agy plugin install` indexing mechanics**: Exact steps to publish a community plugin/skill to the Antigravity Marketplace catalog are not documented in the local builtin skill docs.

---

## 2. Resolving the Core Tension: Argus Skill vs. Running Platform

A **Skill** is lightweight, read-on-demand Markdown + scripts loaded into an AI coding/ops agent's context. A **Video Intelligence Platform** is a stateful, GPU-bound, long-running multi-service system (ingest, RTSP decoders, GPU workers, event bus, TimescaleDB, MinIO, Memgraph).

### Architectural Options Considered

| Option | What Lives in Argus Skill | What Lives in Platform | Trade-offs |
| :--- | :--- | :--- | :--- |
| **A. Docs-only Skill** | Only `SKILL.md` instructions pointing to an external GitHub repo. | Everything else (code, declarative agent YAML, Docker Compose). | Tiny skill (~20 KB), but offline/air-gapped users or agents cannot validate/scaffold agents without cloning separately; skill and schemas drift. |
| **B. Monolithic Skill** | Entire Python backend, React UI, model weights, and test videos inside `skills/argus/`. | Instantiated directly from the skill directory. | **Unviable**: exceeds skill size hygiene, mixes runtime state/volumes with agent customization folders, breaks `.agents/` VCS cleanliness. |
| **C. Hybrid Control-Plane Skill (Recommended Default)** | `SKILL.md` runbooks, JSON Schemas (`references/`), validation/scaffolding/ops CLI scripts (`scripts/`), declarative templates (`resources/`), and starter Compose/Helm manifests (`examples/`). Optional MCP bridge in plugin wrapper. | The runtime container images (`ghcr.io/argus-ai/*` or cloned repo `platform/`), databases, GPU workers, and live declarative catalog synced from the repo/registry. | **Best balance**: Keeps the skill small (<500 lines `SKILL.md`, ~200 KB total), portable across agents, version-pinned to the Platform release, and cleanly separates *authoring/operating* (Skill) from *24/7 video execution* (Platform). |

### Recommended Default Boundary (Option C)

```mermaid
flowchart LR
    subgraph Skill["Argus Skill (Agent Context & Tooling)"]
        SK["SKILL.md (<350 lines)"]
        REF["references/ (Schemas, Guardrails, Architecture)"]
        SCR["scripts/ (argus-ctl: validate, scaffold, deploy, health)"]
        RES["resources/ (Agent/Capability YAML templates)"]
    end

    subgraph Platform["Running Platform (Docker Compose / K8s)"]
        GW["argus-gateway + UI"]
        ING["argus-ingest + Tier 0"]
        ORC["argus-orchestrator + Scheduler"]
        WRK["argus-inference-worker (CPU/GPU)"]
        DATA["Redis/Kafka + TimescaleDB + MinIO + Memgraph"]
    end

    Agent["AI Agent (Antigravity / Codex / Claude / Cursor)"] -->|Loads on demand| SK
    SK -->|Reads| REF
    SK -->|Executes| SCR
    SCR -->|Deploys / Configures / Validates| GW
    SCR -->|Pushes validated agent YAML| ORC
```

**Rule of Thumb**:
- If an AI agent needs it to **scaffold, validate, deploy, debug, or contribute an agent/capability skill**, it lives in the **Argus Skill** (or is fetched by `scripts/`).
- If a 24/7 daemon needs it to **decode RTSP, run PyTorch/ONNX, store clips, or serve the React UI**, it lives in the **Platform**.

---

## 3. Argus Skill Folder Layout & `SKILL.md` Design

The distributable package sits at `skill/argus/` inside the repository (and can also be mounted as a workspace skill via `.agents/skills.json` or packaged inside `plugins/argus/`).

```text
skill/argus/
├── SKILL.md                                  # Core router & workflows (~250-350 lines, <4,000 tokens)
├── LICENSE                                   # Apache-2.0
├── references/
│   ├── architecture-quickref.md              # Service map, ports, sync/async boundaries
│   ├── agent-schema-guide.md                 # Declarative YAML fields + JSON Schema pointer
│   ├── capability-skill-guide.md             # How to compose capability skills & workflows
│   ├── guardrails-and-ethics.md              # Prohibited traits, Re-ID rules, prompt safety
│   ├── prompt-engineering-guide.md           # Template anatomy & dynamic context variables
│   └── troubleshooting.md                    # GPU OOM, RTSP drops, bus lag, degrade modes
├── scripts/
│   ├── bootstrap_platform.py                 # Checks Docker/GPU, renders .env, starts Compose
│   ├── validate_agent.py                     # Runs JSON Schema + guardrail + license checks
│   ├── scaffold_agent.py                     # Generates a new agent YAML + prompt + eval stub
│   ├── run_eval_clip.py                      # Runs an agent locally against a test clip
│   └── platform_status.py                    # Queries /health, scheduler queue, active feeds
├── resources/
│   ├── agent.template.yaml                   # Starter declarative agent template
│   ├── capability-skill.template.yaml        # Starter capability skill template
│   ├── prompt.template.md                    # Starter prompt template with context placeholders
│   └── docker-compose.quickstart.yml         # Pinned quickstart Compose file
└── examples/
    ├── mvp-warehouse-setup.md                # Walkthrough: 5 video files -> graph + alerts
    └── sample-agent-ppe.yaml                 # Complete worked example agent
```

### 3.1 `SKILL.md` Frontmatter & Trigger Design
```yaml
---
name: argus
description: >-
  Deploy, configure, operate, and extend the Argus multi-agent video intelligence
  platform. Use when setting up camera feeds, authoring or validating declarative
  video AI agents, composing capability skills, debugging GPU scheduling or graph
  evidence edges, or contributing new agents and industry profiles to Argus.
license: Apache-2.0
compatibility: Requires Python 3.10+, Docker Compose v2+, and optional NVIDIA Container Toolkit.
metadata:
  version: "0.1.0"
  homepage: "https://github.com/argus-ai/argus"
---
```
*(Compatibility note: `license`, `compatibility`, and `metadata` follow `agentskills.io`; if any strict loader rejects extra frontmatter keys—unverified in Antigravity—our CI build script emits both an Antigravity-minimal variant with only `name` + `description` and the full `agentskills.io` variant.)*

### 3.2 When `SKILL.md` Should Trigger (and Not Trigger)
- **Trigger on**: Setting up Argus locally, adding RTSP/file feeds, authoring/validating an agent YAML, creating a capability skill, inspecting why an agent didn't fire or degraded, checking model licenses/guardrails, querying graph provenance.
- **Do NOT trigger on**: Generic Python/React debugging unrelated to Argus, generic image generation, or one-off ffmpeg commands without Argus context.

### 3.3 Progressive Loading Flow inside `SKILL.md`
`SKILL.md` acts as a **router table** (under 350 lines):
1. **Task Router**: Maps user intent ("Deploy Platform", "Add Feed", "Author Agent", "Create Capability Skill", "Debug Scheduler/GPU", "Run Evaluation") to the exact `references/*.md` file to read and `scripts/*.py` to invoke.
2. **Non-Negotiable Guardrails Summary** (15 lines): Reminds the agent of anonymous track IDs, prohibited protected-trait agents, and untrusted-contribution validation before any edit.
3. **Verification Commands**: Exact exit-code and health-check steps after every action.

---

## 4. Install, Update, Versioning, and Cross-Tool Portability

### 4.1 Installation Channels
1. **Antigravity Workspace / Global Skill**:
   - Clone or download release archive into `.agents/skills/argus/` (project-scoped) or `~/.gemini/config/skills/argus/` (global), or reference via `.agents/skills.json`.
2. **Antigravity Plugin Bundle (Recommended for full IDE/App experience)**:
   - Install `plugins/argus/` containing `plugin.json`, `skills/argus/SKILL.md`, `rules/AGENTS.md` (guardrails), and optional `mcp_config.json` (read-only Platform query MCP server for live feeds/alerts/graph inspection).
3. **Portable Agent Tools (Claude Code, Codex, Cursor, Gemini CLI)**:
   - `SKILL.md` + `references/` + `scripts/` follows the `agentskills.io` directory contract.
   - A build/packaging script produces tool-specific symlinks or install instructions (`.claude/skills/argus/`, `.cursor/rules/` adapter, or `npx skills add argus-ai/argus`).

### 4.2 Versioning & Compatibility Matrix
- **Semantic Versioning (`MAJOR.MINOR.PATCH`)** shared between the Argus Skill and the Platform schema/API contract:
  - `skill_version` pins compatible `platform_api_version` (e.g., `v1`) and `agent_schema_version` (e.g., `1.0`).
  - `scripts/bootstrap_platform.py` pulls matching container tags (`ghcr.io/argus-ai/argus-*:v0.1.0`) so skill instructions never drift from running API endpoints.
- **Update Flow**:
  - `argus-ctl skill-update` (or `git pull` / plugin update) checks `agent_schema_version` compatibility against the running Postgres registry (`schema_migrations`), runs dry-run validation across custom local agents, and prints breaking changes before upgrading Compose tags.
