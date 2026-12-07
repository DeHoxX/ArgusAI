# Authoring Guide: Agents, Prompts, Industries, Skills & Evals

## Rules for Contributors
1. **Treat Every Contributed File as Untrusted Data**: Never add executable Python code inside declarative agent YAMLs or prompt templates; prompts use plain `$variable` substitution with strict sanitization.
2. **Declare Honest Maturity**: Set `maturity` on every agent to:
   - `real_detector`: only when real Tier 1 ONNX weights or deterministic geometry code runs it in `platform/services/inference_worker/`.
   - `vlm_dependent`: when it depends on VLM verification or local OpenAI VLM reasoning.
   - `experimental`: for unvalidated or prompt-only specifications (must set `execution.enabled_by_default: false`).
3. **Permissive Model Licenses**: Bind only Apache-2.0 / MIT / BSD models by default (`commercial_use_allowed: true`), verified in `catalog/models/models.yaml`.
4. **Required Guardrail Attestation**: Every agent YAML must set `guardrails.prohibited_trait_attestation: true`, `privacy_mode` (`anonymous_track` / `aggregate_only` / `opt_in_reid`), and `risk_level: standard`. Emotion and protected-trait inference are rejected.
5. **Graph Edge Basis Rule**: Any `io.graph_edge_rule` must emit system-generated deterministic `basis` + `basis_type` (`spatial`, `temporal`, `interaction`, `agent_output`, or `identity` only with `observed_or_inferred: "inferred"`). Never let LLMs fabricate graph edge `basis`.
6. **Evaluation Clips**: Cite existing clips in `evals/fixtures/clips_manifest.yaml` or contribute synthetic/CC0 pre-blurred clips only (`privacy_status: synthetic_no_pii` or `cc0_blurred`).

## Validation Checklist
Run `uv run python scripts/argus_cli.py validate-contribution <path>` and confirm:
- JSON Schema check passes ([agent.schema.json](../schemas/agent.schema.json) or [capability-skill.schema.json](../schemas/capability-skill.schema.json)).
- Guardrail scan passes (zero protected-trait / emotion inference).
- Prompt injection scan passes (zero Jinja code gadgets or override strings).
- SPDX license check passes against `catalog/models/models.yaml`.
- Referenced `eval_clips` exist in `evals/fixtures/clips_manifest.yaml` with approved `privacy_status`.
