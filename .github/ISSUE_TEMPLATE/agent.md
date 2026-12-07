---
name: New Video Intelligence Agent Proposal
about: Propose or submit a new industry or horizontal agent YAML
title: "[Agent]: <agent-id>"
labels: agent-contribution
---

## Agent Summary
- **Agent ID**: `<agent-id>`
- **Industries**: `<industry>` (or `all` for horizontal safety/security)
- **Capability Skill**: `<capability_skill_id>`
- **Maturity Tier**: `real_detector` | `vlm_dependent` | `experimental` (`enabled_by_default: false` if `experimental`)
- **Model ID & SPDX License**: `<model-id>` (`Apache-2.0` / `MIT` / `BSD`)

## Guardrail Checklist
- [ ] Scaffolded via `uv run python scripts/argus_cli.py new-agent <agent-id>`
- [ ] Zero protected-trait inference (race, religion, gender, sexual orientation, disability, political affiliation)
- [ ] Zero emotion or facial-expression inference
- [ ] Uses anonymous per-camera track IDs (`reid_opt_in=false` preserved)
- [ ] `uv run python scripts/argus_cli.py validate-contribution <path>` passes
