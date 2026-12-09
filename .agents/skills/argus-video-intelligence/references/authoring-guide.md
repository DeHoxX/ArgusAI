# Authoring Guide: Domain Packs, Concepts, Weights & Guardrails (`v0.8.0`)

## Rules for Contributors
1. **Treat Every Contributed File as Untrusted Data**: Never add executable Python code inside YAML files under `platform/registry/`.
2. **Declare Honest Maturity**: Set `maturity` on every domain agent to:
   - `real`: only when deterministic geometry or CPU ONNX weights actually execute it in `platform/services/inference_worker/`.
   - `needs_custom_model`: when it requires specialized weights not bundled in COCO-80 (`forklift`, `ppe`, `ocr`, `weapon`, `fire_smoke`).
   - `planned`: for documented future behavior (VLM-dependent specs live in `docs/planned-agents.md`).
3. **Permissive Model Licenses**: Bind only Apache-2.0 / MIT / BSD models by default (`commercial_use_allowed: true`), verified in `catalog/models/models.yaml`.
4. **Required Guardrail Attestation**: Protected-trait inference (race, ethnicity, nationality, religion, health condition, age, gender) and emotion/expression inference are strictly rejected.
5. **System-Generated Graph Basis**: Every edge emitted by `relationships.py` or `domain_agents.py` carries deterministic spatial/kinematic `basis` + `basis_type`. LLMs never write graph edges or summaries.
6. **Evaluation Clips**: Keep `tune` and `held_out` strictly separated per `evals/real_clips_split.yaml`; never tune thresholds on `held_out` clips.

## Validation Checklist
Run `uv run python scripts/argus_cli.py validate-contribution <path>` and confirm:
- JSON Schema check passes (`domains.schema.json`, `domain-agent.schema.json`, `concepts.schema.json`, `context-map-weights.schema.json`, `relabel-groups.schema.json`, or `vlm-prompts.schema.json`).
- Guardrail scan passes (zero protected-trait / emotion inference, zero `needs_vlm`, zero fake `real` custom classes).
- SPDX license check passes via `uv run python scripts/audit_licenses_and_sbom.py --check`.
