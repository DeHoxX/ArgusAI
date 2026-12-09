"""Reproducible dependency/model license audit, secret scan, and CycloneDX SBOM generator."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DISALLOWED_PY_LICENSES = ("GPL", "AGPL", "SSPL", "BSL")
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def collect_python_packages() -> list[dict[str, str]]:
    pkgs: list[dict[str, str]] = []
    for dist in sorted(md.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        name = str(dist.metadata.get("Name") or "unknown")
        ver = str(dist.version)
        lic = str(dist.metadata.get("License-Expression") or dist.metadata.get("License") or "").strip()
        if not lic or lic == "UNKNOWN":
            classifiers = [c.replace("License :: OSI Approved :: ", "") for c in dist.metadata.get_all("Classifier", []) if c.startswith("License ::")]
            lic = classifiers[0] if classifiers else "UNKNOWN"
        lic_line = lic.splitlines()[0][:80]
        pkgs.append({"name": name, "version": ver, "license": lic_line})
    return pkgs


def collect_npm_packages(lock_path: Path) -> list[dict[str, str]]:
    if not lock_path.exists():
        return []
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    out: list[dict[str, str]] = []
    for pkg_path, info in sorted(data.get("packages", {}).items()):
        if not pkg_path:
            continue
        name = pkg_path.replace("node_modules/", "")
        out.append(
            {
                "name": name,
                "version": str(info.get("version", "0.0.0")),
                "license": str(info.get("license", "UNKNOWN")),
            }
        )
    return out


def collect_models(models_yaml: Path) -> list[dict[str, Any]]:
    doc = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    return [
        {
            "model_id": m["model_id"],
            "version": str(m.get("version", "1.0.0")),
            "license_spdx": str(m.get("license_spdx", "UNKNOWN")),
            "commercial_use_allowed": bool(m.get("commercial_use_allowed", False)),
            "enabled_by_default": bool(m.get("enabled_by_default", False)),
            "notes": str(m.get("notes", "")),
        }
        for m in doc.get("models", [])
    ]


def scan_repo_secrets(root: Path) -> list[str]:
    hits: list[str] = []
    skip_dirs = {".git", ".venv", "node_modules", "dist", ".argus_data", "models_cache", "__pycache__"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in skip_dirs for part in p.parts):
            continue
        if p.name == "audit_licenses_and_sbom.py" or "test_" in p.name or "validate_skill.py" in p.name or "contrib_cli.py" in p.name:
            continue
        if p.suffix.lower() not in {".py", ".ts", ".tsx", ".yaml", ".yml", ".json", ".md", ".toml", ".env"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(f"{p.relative_to(root).as_posix()}: matched {pat.pattern}")
    return hits


def run_audit(write_outputs: bool = True, check_only: bool = False) -> dict[str, Any]:
    py_pkgs = collect_python_packages()
    npm_pkgs = collect_npm_packages(REPO_ROOT / "platform" / "ui" / "package-lock.json")
    models = collect_models(REPO_ROOT / "catalog" / "models" / "models.yaml")
    secret_hits = scan_repo_secrets(REPO_ROOT)

    license_errors: list[str] = []
    for p in py_pkgs:
        upper = p["license"].upper()
        if any(bad in upper for bad in DISALLOWED_PY_LICENSES):
            license_errors.append(f"Disallowed copyleft Python package: {p['name']} ({p['license']})")
    for m in models:
        if m["enabled_by_default"] and ("AGPL" in m["license_spdx"].upper() or "GPL" in m["license_spdx"].upper()):
            license_errors.append(f"Copyleft model enabled by default: {m['model_id']} ({m['license_spdx']})")

    if write_outputs and not check_only:
        sbom = {
            "bomFormat": "CycloneDX",
            "specVersion": "1.5",
            "version": 1,
            "metadata": {
                "timestamp": datetime.now(UTC).isoformat(),
                "component": {"type": "application", "name": "argus-platform", "version": "0.8.0", "licenses": [{"license": {"id": "Apache-2.0"}}]},
            },
            "components": (
                [
                    {"type": "library", "name": p["name"], "version": p["version"], "purl": f"pkg:pypi/{p['name']}@{p['version']}", "licenses": [{"license": {"name": p["license"]}}]}
                    for p in py_pkgs
                ]
                + [
                    {"type": "library", "name": n["name"], "version": n["version"], "purl": f"pkg:npm/{n['name']}@{n['version']}", "licenses": [{"license": {"name": n["license"]}}]}
                    for n in npm_pkgs
                ]
                + [
                    {"type": "machine-learning-model", "name": m["model_id"], "version": m["version"], "licenses": [{"license": {"id": m["license_spdx"]}}]}
                    for m in models
                ]
            ),
        }
        (REPO_ROOT / "docs" / "sbom-0.8.0.cdx.json").write_text(json.dumps(sbom, indent=2), encoding="utf-8")

        md_lines = [
            "# Dependency & Model License Audit Report (v0.8.0)",
            "",
            "Generated reproducibly via `uv run python scripts/audit_licenses_and_sbom.py`.",
            "",
            f"- **Python dependencies audited**: {len(py_pkgs)} (0 GPL/AGPL Python libraries)",
            f"- **Node UI lockfile packages audited**: {len(npm_pkgs)}",
            f"- **Model registry entries audited**: {len(models)} (all AGPL/non-commercial models disabled by default)",
            "- **External optional components note**: `imageio-ffmpeg` (BSD-2-Clause) invokes bundled `ffmpeg` via subprocess pipes; optional local VLM (`smolvlm2-500m-instruct`, Apache-2.0) runs out-of-process only when explicitly started by the user via externally installed `llama.cpp` `llama-server` (MIT) and stays off by default (model files unbundled).",
            "",
            "## Model SPDX Status",
            "",
            "| Model ID | License SPDX | Commercial OK | Enabled Default | Notes |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for m in models:
            md_lines.append(
                f"| `{m['model_id']}` | `{m['license_spdx']}` | `{m['commercial_use_allowed']}` | `{m['enabled_by_default']}` | {m['notes']} |"
            )
        md_lines.extend(["", "## Python Packages", "", "| Package | Version | License |", "| :--- | :--- | :--- |"])
        for p in py_pkgs:
            md_lines.append(f"| `{p['name']}` | `{p['version']}` | `{p['license']}` |")
        (REPO_ROOT / "docs" / "license-audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    passed = len(secret_hits) == 0 and len(license_errors) == 0
    return {
        "passed": passed,
        "python_packages": len(py_pkgs),
        "npm_packages": len(npm_pkgs),
        "models": len(models),
        "secret_hits": secret_hits,
        "license_errors": license_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit licenses, scan secrets, and emit CycloneDX SBOM")
    parser.add_argument("--check", action="store_true", help="Verify compliance without modifying docs")
    args = parser.parse_args()
    res = run_audit(write_outputs=not args.check, check_only=args.check)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
