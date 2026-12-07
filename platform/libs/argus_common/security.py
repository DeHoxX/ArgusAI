"""Security primitives: JWT auth, RBAC roles, AES-256-GCM feed credential encryption, and catalog signing."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

VALID_ROLES = frozenset({"viewer", "operator", "analyst", "analyst_reid", "admin"})
ROLE_RANK = {"viewer": 1, "operator": 2, "analyst": 3, "analyst_reid": 4, "admin": 5}
_RTSP_CRED_RE = re.compile(r"^([a-zA-Z0-9+.-]+://)([^:@/\s]+):([^@/\s]+)@(.+)$")


def _load_or_create_secret(env_val: str, fallback_file: Path, num_bytes: int = 32) -> bytes:
    """Resolve key from env or local protected keyfile (never committed to git)."""
    if env_val:
        raw = env_val.encode("utf-8")
        return hashlib.sha256(raw).digest() if len(raw) != num_bytes else raw
    fallback_file.parent.mkdir(parents=True, exist_ok=True)
    if fallback_file.exists():
        return base64.urlsafe_b64decode(fallback_file.read_text(encoding="utf-8").strip())
    generated = secrets.token_bytes(num_bytes)
    fallback_file.write_text(base64.urlsafe_b64encode(generated).decode("ascii"), encoding="utf-8")
    try:
        os.chmod(fallback_file, 0o600)
    except OSError:
        pass
    return generated


class AuthManager:
    """Issues and verifies HS256 JWT tokens with strict RBAC role validation."""

    def __init__(self, secret: str = "", key_path: Path | None = None) -> None:
        kf = key_path or Path(".argus_data/.jwt_secret")
        self._key = _load_or_create_secret(secret, kf, 32)

    def issue_token(self, subject: str, role: str, ttl_sec: int = 3600) -> str:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {sorted(VALID_ROLES)}")
        now = datetime.now(UTC)
        payload = {
            "sub": subject,
            "role": role,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(seconds=ttl_sec)).timestamp()),
        }
        return str(jwt.encode(payload, self._key, algorithm="HS256"))

    def verify_token(self, token: str) -> dict[str, Any]:
        decoded = jwt.decode(token, self._key, algorithms=["HS256"])
        role = decoded.get("role")
        if role not in VALID_ROLES:
            raise jwt.InvalidTokenError("Token contains unrecognized role")
        return dict(decoded)


class CredentialCipher:
    """AES-256-GCM encryptor/decryptor for stored camera feed URIs and credentials."""

    PREFIX = "enc:gcm:v1:"

    def __init__(self, key_env: str = "", key_path: Path | None = None) -> None:
        kf = key_path or Path(".argus_data/.enc_key")
        self._key = _load_or_create_secret(key_env, kf, 32)
        self._aes = AESGCM(self._key)

    def encrypt_uri(self, uri: str) -> str:
        if uri.startswith(self.PREFIX):
            return uri
        nonce = secrets.token_bytes(12)
        ct = self._aes.encrypt(nonce, uri.encode("utf-8"), None)
        return (
            f"{self.PREFIX}"
            f"{base64.urlsafe_b64encode(nonce).decode('ascii')}:"
            f"{base64.urlsafe_b64encode(ct).decode('ascii')}"
        )

    def decrypt_uri(self, stored: str) -> str:
        if not stored.startswith(self.PREFIX):
            return stored
        body = stored[len(self.PREFIX) :]
        nonce_b64, ct_b64 = body.split(":", 1)
        nonce = base64.urlsafe_b64decode(nonce_b64)
        ct = base64.urlsafe_b64decode(ct_b64)
        return self._aes.decrypt(nonce, ct, None).decode("utf-8")

    @staticmethod
    def redact_uri(uri: str) -> str:
        """Mask embedded user:password in RTSP/HTTP URIs for API responses."""
        m = _RTSP_CRED_RE.match(uri)
        if not m:
            return uri
        return f"{m.group(1)}***:***@{m.group(4)}"


def compute_catalog_hashes(catalog_dir: Path) -> dict[str, str]:
    """Compute sorted SHA-256 hashes of all YAML/JSON/prompt files in catalog/."""
    hashes: dict[str, str] = {}
    for p in sorted(catalog_dir.rglob("*")):
        if p.is_file() and p.suffix in {".yaml", ".yml", ".json", ".md"}:
            rel = p.relative_to(catalog_dir).as_posix()
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def sign_catalog_manifest(catalog_dir: Path, signing_key: bytes) -> dict[str, Any]:
    """Build an HMAC-SHA256 signed manifest of the catalog directory."""
    files = compute_catalog_hashes(catalog_dir)
    canonical = json.dumps(files, sort_keys=True).encode("utf-8")
    sig = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
    return {"schema_version": "1.0", "files": files, "hmac_sha256": sig}


def verify_catalog_manifest(
    catalog_dir: Path, manifest: dict[str, Any], signing_key: bytes
) -> tuple[bool, list[str]]:
    """Verify catalog files match signed manifest without tampering."""
    expected_files = manifest.get("files", {})
    canonical = json.dumps(expected_files, sort_keys=True).encode("utf-8")
    expected_sig = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, str(manifest.get("hmac_sha256", ""))):
        return False, ["Catalog manifest signature mismatch"]

    actual = compute_catalog_hashes(catalog_dir)
    errors: list[str] = []
    for rel, sha in expected_files.items():
        if actual.get(rel) != sha:
            errors.append(f"Tampered or missing catalog file: {rel}")
    return len(errors) == 0, errors
