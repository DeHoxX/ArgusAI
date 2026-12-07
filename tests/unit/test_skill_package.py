"""Tests validating the Project Argus Antigravity & Agent Skills package."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / ".agents" / "skills" / "argus-video-intelligence"
VALIDATOR_PATH = SKILL_DIR / "scripts" / "validate_skill.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("argus_validate_skill", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_argus_skill_bundle_passes_all_validation_rules() -> None:
    mod = _load_validator()
    ok, errors, summary = mod.validate_skill_dir(SKILL_DIR)
    assert ok is True, f"Skill validation failed: {errors}"
    assert errors == []
    assert summary["name"] == "argus-video-intelligence"
    assert summary["lines"] <= 500
    assert summary["approx_tokens"] <= 5000
    for subdir in ("references", "scripts", "templates", "schemas", "examples"):
        assert (SKILL_DIR / subdir).is_dir()


def test_skill_validator_rejects_bad_frontmatter_broken_links_and_secrets(tmp_path: Path) -> None:
    mod = _load_validator()
    bad_skill = tmp_path / "wrong-dir-name"
    shutil.copytree(SKILL_DIR, bad_skill)

    # Mismatched dir name vs 'argus-video-intelligence'
    ok, errs, _ = mod.validate_skill_dir(bad_skill)
    assert ok is False
    assert any("does not match directory name" in e for e in errs)

    # Fix dir name, inject broken link + secret string
    good_dir = tmp_path / "argus-video-intelligence"
    bad_skill.rename(good_dir)
    md = good_dir / "SKILL.md"
    md.write_text(
        md.read_text(encoding="utf-8") + "\nSee [Missing Doc](./references/does-not-exist.md)\n",
        encoding="utf-8",
    )
    (good_dir / "references" / "leak.md").write_text(
        "rtsp://admin:SecretPass99@10.0.0.1/stream\n", encoding="utf-8"
    )
    ok2, errs2, _ = mod.validate_skill_dir(good_dir)
    assert ok2 is False
    assert any("Broken relative link" in e for e in errs2)
    assert any("Forbidden credential/secret" in e for e in errs2)
