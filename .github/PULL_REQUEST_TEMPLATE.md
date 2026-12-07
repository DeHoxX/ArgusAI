## Summary
<!-- Describe what this PR adds or fixes, and link any related issue. -->

## Contribution Type
- [ ] Core platform / UI / performance fix
- [ ] New agent / capability skill / industry overlay
- [ ] VLM prompt improvement
- [ ] Synthetic / CC0-blurred evaluation fixture
- [ ] Documentation / skill update

## Mandatory Guardrail & Hygiene Checklist
- [ ] **Local-only zero-Docker invariant preserved**: no Docker/Compose or required external servers introduced.
- [ ] **Maturity & status honesty**: new agents specify `maturity` (`real_detector` | `vlm_dependent` | `experimental`), and unverified scaffolds use `maturity: experimental` + `enabled_by_default: false`.
- [ ] **Privacy & safety guardrails**: zero protected-trait inference, zero emotion inference, default `reid_opt_in=false`, and anonymous track IDs preserved.
- [ ] **License & SPDX compliance**: new dependencies/models use Apache-2.0/MIT/BSD/MPL; any AGPL/non-commercial model reference is `enabled_by_default: false`.
- [ ] **Zero secrets / no private video**: verified no API keys, passwords, RTSP URLs, model weights, or unblurred surveillance clips (`docs/clip-privacy-rules.md`).
- [ ] **Decisions log updated**: architectural or license/trade-off changes append a `D-0XX` entry to `docs/decisions.md` in this PR.

## Verification Commands Run Locally
```powershell
uv run python scripts/argus_cli.py validate-contribution catalog/agents
uv run python scripts/argus_cli.py validate-contribution catalog/capability-skills
uv run python .agents/skills/argus-video-intelligence/scripts/validate_skill.py
uv run python scripts/audit_licenses_and_sbom.py --check
uv run ruff check platform tests scripts evals .agents/skills/argus-video-intelligence/scripts
uv run pytest -v
```
