# 17 — Open-Source Strategy, Governance & Contribution Safety

## 1. Licensing Strategy

| Option | Pros | Cons |
| :--- | :--- | :--- |
| **Apache-2.0 (Recommended)** | Explicit patent grant, permissive commercial/enterprise adoption, standard for CNCF/AI infra, pairs cleanly with `SKILL.md`. | Does not force downstream SaaS forks to open-source modifications. |
| **MIT** | Ultra-short, maximum permissiveness. | Lacks explicit patent grant/retaliation clause. |
| **AGPL-3.0** | Forces cloud SaaS providers to share modifications. | Blocks many enterprise/manufacturing adopters and creates friction with Apache/MIT skill consumers. |

**Recommendation**: License the **Argus Skill**, **Platform source code**, and **declarative catalog (`catalog/`)** under **Apache-2.0**. Because AI weights carry heterogeneous licenses (e.g., Ultralytics AGPL-3.0 vs YOLOX/RT-DETR Apache-2.0 vs Qwen Apache-2.0), `catalog/models/models.yaml` tracks `license_spdx` and `commercial_use_allowed` per model so operators can enforce `ARGUS_LICENSE_POLICY=commercial_only` cleanly.

---

## 2. Safe Community Contribution Workflow (Untrusted Input Model)

Community PRs (`catalog/agents/`, `catalog/prompts/`, `catalog/industries/`, `catalog/capability-skills/`, `evals/fixtures/`) are treated as **untrusted input**:

1. **Declarative-Only Policy for Community Agents**: Contributors submit YAML + Jinja2/Markdown prompts + labeled clip metadata—**never arbitrary Python code**—eliminating remote code execution during catalog updates.
2. **Step-by-Step PR Flow**:
   - Contributor runs `python skill/argus/scripts/scaffold_agent.py` to generate YAML + prompt + eval stub.
   - Contributor runs `python skill/argus/scripts/validate_agent.py` locally (schema + guardrails + license check).
   - Contributor runs `python skill/argus/scripts/run_eval_clip.py` locally against their test clip.
   - Opens PR using `.github/PULL_REQUEST_TEMPLATE.md`.
3. **Automated CI Gates (Mandatory to Merge)**:
   - `schema-check`: Validates against `catalog/schemas/*.json`.
   - `guardrail-linter`: Blocks protected-trait keywords (`race`, `ethnicity`, `religion`, `gender`, `facial_expression`, `emotion`), checks `prohibited_trait_attestation: true`, validates `claim_kind`.
   - `prompt-injection-scanner`: Flags jailbreak phrasing, tool-override directives, or unsafe Jinja syntax (`__class__`, `import`, unwhitelisted filters).
   - `license-audit`: Verifies referenced `model_id` exists in `models.yaml` with valid SPDX identifier and downloadable checksum.
   - `eval-clip-runner`: Executes agent in an isolated, network-disabled container (`--network=none`, read-only rootfs) against submitted fixtures.
4. **Provenance & Signing**:
   - Maintainers review diffs (especially prompt changes & eval clips).
   - On release, CI generates a signed catalog manifest (`catalog-manifest.sig` via Sigstore Cosign) and SHA-256 hashes; `argus-registry-sync` verifies signatures in production mode.

---

## 3. Dataset & Privacy Rules for Shared Evaluation Clips

- **Allowed Sources**: Synthetic renders (Blender/Isaac Sim/Unreal), CC0/public-domain datasets, or contributor-owned footage with explicit signed waiver.
- **Mandatory Anonymization**: Real-world footage contributed to `evals/fixtures/` MUST have **all human faces and vehicle license plates blurred** (unless the clip is specifically an opt-in synthetic plate OCR fixture) and strip all EXIF/GPS metadata.
- **CI Media Check**: PR checks reject unapproved binary video blobs committed directly to Git (large clips use Git LFS / HuggingFace dataset pointers with SHA-256 checksums) and scan metadata with `exiftool`/FFprobe.

---

## 4. Governance, Releases, Templates & Community Growth

- **Maintainer Model**: Core Maintainers (architecture + security merges, 2-maintainer approval for `platform/` or `guardrails`), Domain/Catalog Reviewers (triaging `catalog/` PRs). Decisions via RFCs in `docs/rfcs/` for breaking schema/API changes.
- **Versioning & Releases**: Synchronized SemVer (`v0.1.0`, `v0.2.0`...) across Docker images, `catalog/schemas`, and the published `Argus Skill` archive, with `CHANGELOG.md` and upgrade notes.
- **Community Files**: `CODE_OF_CONDUCT.md` (Contributor Covenant v2.1), `SECURITY.md` (coordinated vulnerability disclosure), `CONTRIBUTING.md`, Issue Templates (`bug_report.yml`, `new_agent_proposal.yml`, `false_positive_report.yml`, `new_industry_profile.yml`), and `PULL_REQUEST_TEMPLATE.md`.
- **Attracting & Retaining Contributors**:
  - "Good First Agent" issues for well-scoped Tier 1/prompt agents with pre-made synthetic clips.
  - Public **Catalog Leaderboard / Reuse Matrix** crediting contributors on `agent.metadata.author`.
  - One-command `Argus Skill` workflow so contributors can ask their AI coding agent: *"Help me add a new Argus agent for X."*
