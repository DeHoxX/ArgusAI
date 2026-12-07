# Contributing to Project Argus

Thank you for helping improve Project Argus! Every contribution—new agents, capability skills, industry packs, VLM prompts, synthetic/blurred eval clips, bug fixes, and benchmarks—must respect Argus's local-only architecture and privacy/safety guardrails.

---

## Quick Contribution Workflow

1. **Scaffold cleanly** instead of copying files by hand:
   ```powershell
   uv run python scripts/argus_cli.py new-agent <agent-id> --industry <industry>
   uv run python scripts/argus_cli.py new-capability-skill <skill-id>
   uv run python scripts/argus_cli.py new-industry <industry-id>
   uv run python scripts/argus_cli.py new-prompt <prompt-id>
   ```

2. **Classify `maturity` honestly** on every agent YAML (`catalog/schemas/agent.schema.json`):
   - `real_detector`: backed by deterministic local CV/ONNX/geometry detection on CPU without cloud calls.
   - `vlm_dependent`: relies on a local VLM (`HttpVLMProvider`) for semantic verification/reasoning (`MockVLMProvider` fallback in offline mode).
   - `experimental`: heuristic/template scaffold; MUST set `execution.enabled_by_default: false` until verified with real clips or deterministic detectors.

3. **Respect Privacy & Safety Guardrails**:
   - **No protected-trait inference**: agents inferring race, ethnicity, religion, gender, sexual orientation, disability, or political affiliation are automatically rejected.
   - **No emotion/sentiment inference**: emotion/facial-expression inference agents are flagged and quarantined/rejected.
   - **No default Re-ID**: keep `ARGUS_REID_OPT_IN=false`; people must be represented by anonymous per-camera track IDs (`person:cam-xx:track-n`).
   - **No secrets or private video**: never commit API keys, passwords, tokens, RTSP credentials, model weights, or unblurred/private surveillance clips. Read [`docs/clip-privacy-rules.md`](docs/clip-privacy-rules.md) before adding any clip reference.

4. **Validate before opening a PR**:
   ```powershell
   uv run python scripts/argus_cli.py validate-contribution catalog/agents
   uv run python scripts/argus_cli.py validate-contribution catalog/capability-skills
   uv run python .agents/skills/argus-video-intelligence/scripts/validate_skill.py
   uv run python scripts/audit_licenses_and_sbom.py --check
   uv run ruff check platform tests scripts evals .agents/skills/argus-video-intelligence/scripts
   uv run pytest -v
   ```

5. **Use a Pull Request**: Choose the matching issue/PR template under `.github/` and fill out every guardrail checkbox.
