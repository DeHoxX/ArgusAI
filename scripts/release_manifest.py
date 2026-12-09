"""Deterministic SHA-256 + Ed25519 release manifest builder and verifier (no private keys stored in repo)."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

REPO_ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ("platform", "catalog", ".agents", "scripts", "evals", "docs")
EXCLUDE_PARTS = {".git", ".venv", "node_modules", "dist", "__pycache__", ".argus_data", "models_cache", "real_clips"}


def _sha256_canonical(path: Path) -> str:
    raw = path.read_bytes()
    if b"\x00" not in raw:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def build_file_inventory(root: Path) -> dict[str, str]:
    inv: dict[str, str] = {}
    for top in INCLUDE_DIRS:
        base = root / top
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or any(part in EXCLUDE_PARTS for part in p.parts):
                continue
            if p.suffix.lower() in {".mp4", ".db", ".db-wal", ".db-shm", ".html"} or p.name in {
                "agent_scorecard.json",
                "vlm_eval_report.json",
            }:
                continue
            rel = p.relative_to(root).as_posix()
            inv[rel] = _sha256_canonical(p)
    for fname in (
        "README.md",
        "LICENSE",
        "NOTICE",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
        "GOVERNANCE.md",
        "Makefile",
        "pyproject.toml",
        "CHANGELOG.md",
    ):
        fp = root / fname
        if fp.exists():
            inv[fname] = _sha256_canonical(fp)
    return dict(sorted(inv.items()))


def create_signed_release_manifest(version: str, out_path: Path, root: Path | None = None) -> dict[str, Any]:
    repo = root or REPO_ROOT
    files = build_file_inventory(repo)
    payload = {
        "schema_version": "1.0",
        "release_version": version,
        "generated_at": datetime.now(UTC).isoformat(),
        "algorithm": "SHA-256 + Ed25519",
        "file_count": len(files),
        "files": files,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    priv = Ed25519PrivateKey.generate()  # Ephemeral signing key; only public key is saved in manifest
    sig_b64 = base64.b64encode(priv.sign(canonical)).decode("ascii")
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")

    signed_doc = {
        "manifest": payload,
        "signature_b64": sig_b64,
        "public_key_pem": pub_pem,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(signed_doc, indent=2), encoding="utf-8")
    return signed_doc


def verify_release_manifest(manifest_path: Path, root: Path | None = None) -> tuple[bool, list[str]]:
    repo = root or REPO_ROOT
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = doc["manifest"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pub_key = serialization.load_pem_public_key(doc["public_key_pem"].encode("utf-8"))
    assert isinstance(pub_key, Ed25519PublicKey)

    errors: list[str] = []
    try:
        pub_key.verify(base64.b64decode(doc["signature_b64"]), canonical)
    except InvalidSignature:
        errors.append("Ed25519 signature verification failed")

    actual = build_file_inventory(repo)
    for rel, sha in payload.get("files", {}).items():
        if actual.get(rel) != sha:
            errors.append(f"Hash mismatch or missing file: {rel}")
    return len(errors) == 0, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or verify Argus Ed25519 release manifests")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sign = sub.add_parser("sign")
    p_sign.add_argument("--version", default="0.8.0")
    p_sign.add_argument("--out", type=Path, default=REPO_ROOT / "releases" / "v0.8.0-manifest.json")

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("manifest", type=Path)

    args = parser.parse_args()
    if args.cmd == "sign":
        doc = create_signed_release_manifest(args.version, args.out)
        print(json.dumps({"signed": str(args.out), "file_count": doc["manifest"]["file_count"]}, indent=2))
    elif args.cmd == "verify":
        ok, errs = verify_release_manifest(args.manifest)
        print(json.dumps({"verified": ok, "errors": errs}, indent=2))
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
