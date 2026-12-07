# Project Governance

## Principles

Project Argus is maintained as a transparent, Apache-2.0, local-first open-source platform and Antigravity skill bundle. Technical choices and scope trade-offs are recorded in append-only Architecture Decision Records ([`docs/decisions.md`](docs/decisions.md)).

## Roles

- **Contributors**: Submit issues, bug reports, synthetic/CC0-blurred evaluation fixtures, VLM prompts, industry overlays, capability skills, and agent YAMLs that pass automated validation and review.
- **Reviewers**: Community contributors with domain or security expertise who review catalog PRs for maturity honesty, SPDX accuracy, and privacy compliance.
- **Maintainers**: Hold merge authority on `main`, maintain CI/release manifests (`releases/`), steward [`docs/decisions.md`](docs/decisions.md), and safeguard core privacy/security invariants.

## Decision-Making & Guardrail Veto

- Normal code and catalog PRs require automated CI pass (`.github/workflows/ci.yml` / `pr-contribution-check.yml`) plus maintainer review.
- Architectural changes, new dependencies, or license additions require a documented ADR entry in `docs/decisions.md` in the same PR.
- **Non-negotiable guardrails** (privacy-first track IDs, default `reid_opt_in=false`, rejection of protected-trait or emotion-inference agents, zero secrets in git, Apache-2.0 / default-OFF AGPL policy, and truthful `maturity` reporting) cannot be weakened without explicit RFC + major version governance vote.

## Promoting Agent Maturity

An `experimental` (`enabled_by_default: false`) agent may be promoted to `vlm_dependent` or `real_detector` only when a PR adds:
1. Reproducible CPU inference or grounded VLM prompt wiring verified by automated tests,
2. Permissive (`Apache-2.0` / `MIT` / `BSD`) model weights or clear optional SPDX entry in `catalog/models/models.yaml`, and
3. Verified synthetic evaluation AND documented precision/recall results on synthetic or authorized `evals/real_clips/` fixtures.
