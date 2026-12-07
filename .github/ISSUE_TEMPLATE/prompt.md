---
name: VLM Prompt Contribution
about: Propose a grounded local VLM verification or summarization prompt
title: "[Prompt]: <prompt-id>"
labels: prompt-contribution
---

## Prompt Summary
- **Prompt ID / Target Agent**:
- **Hardware / Model Tested** (e.g., `moondream:v2`, `qwen2.5vl:3b`, or `MockVLMProvider` unit test):
- **Output Schema / Structured Fields Expected**:

## Safety Checklist
- [ ] Prompt treats scene metadata and zone names strictly as untrusted data (no instruction injection)
- [ ] Output returns grounded JSON without claiming unobserved detections or personal identity
- [ ] `uv run python scripts/argus_cli.py validate-contribution <path>` passes
