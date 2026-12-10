"""Tests for zero-Docker CI hygiene, license/secret audit, SBOM output, and Ed25519 release manifests."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml

from scripts.audit_licenses_and_sbom import run_audit
from scripts.release_manifest import create_signed_release_manifest, verify_release_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHA_PIN_RE = re.compile(r"^[^@]+@[0-9a-f]{40}(\s+#.*)?$")


def test_license_audit_and_secret_scan_pass() -> None:
    report = run_audit(write_outputs=False, check_only=True)
    assert report["passed"] is True
    assert report["secret_hits"] == []
    assert report["license_errors"] == []
    assert report["python_packages"] > 0
    assert report["npm_packages"] > 0
    assert report["models"] == 13
    assert (REPO_ROOT / "docs" / "sbom-0.9.0.cdx.json").exists()
    assert (REPO_ROOT / "docs" / "license-audit.md").exists()


def test_github_workflows_zero_docker_least_privilege_and_sha_pinned() -> None:
    workflows = [
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / ".github" / "workflows" / "pr-contribution-check.yml",
    ]
    for wf in workflows:
        text = wf.read_text(encoding="utf-8")
        assert "docker-compose" not in text.lower()
        assert "docker run" not in text.lower()
        assert "docker build" not in text.lower()
        assert "pull_request_target" not in text
        doc = yaml.safe_load(text)
        assert doc["permissions"] == {"contents": "read"}
        for job in doc["jobs"].values():
            assert "container" not in job
            assert "services" not in job
            for step in job["steps"]:
                if "uses" in step:
                    assert SHA_PIN_RE.match(step["uses"]), f"Unpinned action in {wf.name}: {step['uses']}"


def test_release_manifest_sign_verify_and_tamper_detection(tmp_path: Path) -> None:
    sample = tmp_path / "repo"
    (sample / "docs").mkdir(parents=True)
    (sample / "README.md").write_text("# Argus\n", encoding="utf-8")
    (sample / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (sample / "docs" / "decisions.md").write_text("# Decisions\n", encoding="utf-8")

    manifest_path = tmp_path / "v0.3.0-manifest.json"
    doc = create_signed_release_manifest("0.3.0", manifest_path, root=sample)
    assert doc["manifest"]["file_count"] == 3

    ok, errors = verify_release_manifest(manifest_path, root=sample)
    assert ok is True
    assert errors == []

    # Simulate Windows Git autocrlf CRLF checkout -> canonical verifier still passes
    (sample / "README.md").write_bytes(b"# Argus\r\n")
    ok_crlf, errs_crlf = verify_release_manifest(manifest_path, root=sample)
    assert ok_crlf is True
    assert errs_crlf == []

    # Tamper a file -> hash mismatch detected
    shutil.copy2(manifest_path, tmp_path / "v0.3.0-manifest.bak.json")
    (sample / "README.md").write_text("# Tampered Argus\n", encoding="utf-8")
    ok_bad, errs_bad = verify_release_manifest(manifest_path, root=sample)
    assert ok_bad is False
    assert any("README.md" in e for e in errs_bad)

    # Restore file, tamper signature -> Ed25519 verification fails
    (sample / "README.md").write_text("# Argus\n", encoding="utf-8")
    tampered_sig = manifest_path.read_text(encoding="utf-8").replace(
        doc["signature_b64"], "AAAA" + doc["signature_b64"][4:]
    )
    manifest_path.write_text(tampered_sig, encoding="utf-8")
    ok_sig, errs_sig = verify_release_manifest(manifest_path, root=sample)
    assert ok_sig is False
    assert any("signature" in e.lower() for e in errs_sig)
