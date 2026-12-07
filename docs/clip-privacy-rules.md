# Evaluation Clip Privacy & Provenance Rules

Project Argus evaluates video agents strictly on privacy-preserving fixtures. **Real CCTV footage containing unblurred people, faces, badges, or license plates must NEVER be committed to git.**

## Allowed Repository Fixtures (`evals/fixtures/`)

Every clip listed in `evals/fixtures/clips_manifest.yaml` must specify:
- `clip_id`: stable lowercase identifier
- `source`: origin (`synthetic_generator`, URL/citation to a verified CC0 dataset, etc.)
- `privacy_status`: must be either:
  - `synthetic_no_pii` — generated procedurally with zero human subjects or PII
  - `cc0_blurred` — public-domain (`CC0-1.0`) footage where all identifiable faces and license plates have been verified blurred prior to inclusion
- `expected_events`: non-empty list of expected event types

Both `scripts/argus_cli.py validate-contribution` and CI enforce these exact fields and reject invalid or unverified `privacy_status` values.

## Prohibited Content in Git

- Unblurred faces, license plates, ID badges, screens with personal data, or private workplace/home recordings.
- Commercial or restricted-license video datasets that disallow redistribution.
- Raw large binary `.mp4` blobs beyond small synthetic test fixtures (binary `.mp4` fixtures under `evals/fixtures/*.mp4` are gitignored; `scripts/run_eval.py` generates synthetic frames on demand).

## Evaluating Your Own Private Clips Locally

If you want to measure real precision and recall on your own camera footage without sharing footage publicly:
1. Place `.mp4` / `.avi` / `.mkv` / `.mov` files inside `evals/real_clips/` (explicitly gitignored by `.gitignore`).
2. Run `uv run python scripts/eval_real_clips.py` to generate local `evals/real_clips/review_sheet.csv` and `evals/real_clips/review_sheet.html`.
3. Mark each alert `correct` or `false_alarm` locally and run `uv run python scripts/eval_real_clips.py --score` to generate local `evals/agent_scorecard.json` (also gitignored).
4. Share only aggregate numeric precision/recall summaries in discussions/PRs—never upload raw frames or clips without blurring and documented consent.
