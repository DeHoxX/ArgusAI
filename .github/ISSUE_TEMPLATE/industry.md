---
name: New Industry Pack
about: Propose or submit a new industry taxonomy overlay and starter agents
title: "[Industry]: <industry-id>"
labels: industry-contribution
---

## Industry Summary
- **Industry ID**: `<industry-id>`
- **Scene Types Covered**:
- **Reused Core Horizontal Agents** (person/vehicle tracking, intrusion, PPE, fall, fire, etc.):
- **New Domain-Specific Agents Proposed** (default `experimental` until verified):

## Checklist
- [ ] Scaffolded via `uv run python scripts/argus_cli.py new-industry <industry-id>`
- [ ] Graph edge semantics obey explicit `basis_type` rules (`rule_trigger`, `spatial_proximity`, etc.)
- [ ] `uv run python scripts/argus_cli.py validate-contribution <path>` passes
