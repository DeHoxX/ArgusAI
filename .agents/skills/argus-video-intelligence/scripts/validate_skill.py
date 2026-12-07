"""Validate Argus Skill bundle (Antigravity & Claude Agent Skills compatibility checks)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
RESERVED_WORDS = ("anthropic", "claude")
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"rtsp://[^:\s/]+:[^@\s/]+@"),
]
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def validate_skill_dir(skill_dir: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate SKILL.md frontmatter, size limits, relative links, and secret hygiene."""
    errors: list[str] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return False, [f"Missing SKILL.md in {skill_dir}"], {}

    raw = skill_md.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if len(lines) > 500:
        errors.append(f"SKILL.md exceeds 500 lines ({len(lines)} lines); move detail into references/")
    approx_tokens = len(raw.split()) * 1.35
    if approx_tokens > 5000:
        errors.append(f"SKILL.md exceeds ~5000 token progressive-disclosure budget (~{int(approx_tokens)} tokens)")

    if not raw.startswith("---"):
        errors.append("SKILL.md must begin with YAML frontmatter delimited by '---'")
        return False, errors, {}

    parts = raw.split("---", 2)
    if len(parts) < 3:
        errors.append("SKILL.md frontmatter is missing closing '---'")
        return False, errors, {}

    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError as exc:
        return False, [f"Invalid YAML frontmatter: {exc}"], {}

    if not isinstance(meta, dict):
        return False, ["YAML frontmatter must parse as a mapping"], {}

    name = str(meta.get("name", "")).strip()
    desc = str(meta.get("description", "")).strip()

    if not name:
        errors.append("Frontmatter missing required 'name'")
    else:
        if len(name) > 64:
            errors.append(f"Frontmatter 'name' exceeds 64 chars ({len(name)})")
        if not SKILL_NAME_RE.match(name):
            errors.append(f"Frontmatter 'name' must be lowercase alphanumeric with single hyphens: '{name}'")
        if name != skill_dir.name:
            errors.append(f"Frontmatter name '{name}' does not match directory name '{skill_dir.name}'")
        if any(w in name for w in RESERVED_WORDS):
            errors.append(f"Frontmatter name '{name}' contains reserved vendor word")

    if not desc:
        errors.append("Frontmatter missing required 'description'")
    else:
        if len(desc) > 1024:
            errors.append(f"Frontmatter 'description' exceeds 1024 chars ({len(desc)})")
        if "<" in desc and ">" in desc:
            errors.append("Frontmatter 'description' must not contain XML/HTML tags")

    # Verify relative markdown links resolve strictly inside skill_dir
    for match in MD_LINK_RE.finditer(raw):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_path = (skill_dir / target.split("#", 1)[0]).resolve()
        try:
            target_path.relative_to(skill_dir.resolve())
        except ValueError:
            errors.append(f"Relative link escapes skill root: '{target}'")
            continue
        if not target_path.exists():
            errors.append(f"Broken relative link in SKILL.md: '{target}'")

    # Forbidden secret/credential patterns across all text files inside skill_dir
    for fpath in sorted(skill_dir.rglob("*")):
        if fpath.is_file() and fpath.suffix in {".md", ".yaml", ".yml", ".json", ".py", ".txt"}:
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(txt):
                    errors.append(f"Forbidden credential/secret pattern in {fpath.name}: {pat.pattern}")

    summary = {
        "skill_dir": str(skill_dir),
        "name": name,
        "lines": len(lines),
        "approx_tokens": int(approx_tokens),
        "frontmatter_keys": sorted(meta.keys()),
    }
    return len(errors) == 0, errors, summary


def main() -> None:
    default_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Validate an Antigravity / Agent Skills SKILL.md directory")
    parser.add_argument("skill_dir", nargs="?", type=Path, default=default_dir)
    args = parser.parse_args()
    ok, errors, summary = validate_skill_dir(args.skill_dir)
    print(json.dumps({"valid": ok, "errors": errors, "summary": summary}, indent=2))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
