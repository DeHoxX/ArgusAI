"""Security primitives: Argon2id password hashing, JWT auth+refresh, rate limiting, RBAC, AES-256-GCM, and signing."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

VALID_ROLES = frozenset({"viewer", "operator", "analyst", "analyst_reid", "admin"})
ROLE_RANK = {"viewer": 1, "operator": 2, "analyst": 3, "analyst_reid": 4, "admin": 5}
_RTSP_CRED_RE = re.compile(r"^([a-zA-Z0-9+.-]+://)([^:@/\s]+):([^@/\s]+)@(.+)$")
_PASSWORD_HASHER = PasswordHasher()


def hash_password(password: str) -> str:
    """Hash a user password with salted Argon2id (rejecting weak short passwords)."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long")
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Verify plaintext password against stored Argon2id hash safely."""
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


class LoginRateLimiter:
    """Sliding-window in-memory rate limiter for failed authentication attempts."""

    def __init__(self, max_attempts: int = 5, window_sec: float = 60.0) -> None:
        self.max_attempts = max(1, max_attempts)
        self.window_sec = max(1.0, window_sec)
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def _prune(self, key: str, now: float) -> deque[float]:
        dq = self._failures.setdefault(key, deque())
        cutoff = now - self.window_sec
        while dq and dq[0] < cutoff:
            dq.popleft()
        return dq

    def check_allowed(self, key: str, now: float | None = None) -> tuple[bool, int]:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            dq = self._prune(key, ts)
            if len(dq) >= self.max_attempts:
                retry_after = max(1, int(self.window_sec - (ts - dq[0])))
                return False, retry_after
            return True, 0

    def record_failure(self, key: str, now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            dq = self._prune(key, ts)
            dq.append(ts)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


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
    """Issues and verifies HS256 access/refresh JWT tokens with RBAC and expiry enforcement."""

    def __init__(self, secret: str = "", key_path: Path | None = None) -> None:
        kf = key_path or Path(".argus_data/.jwt_secret")
        self._key = _load_or_create_secret(secret, kf, 32)

    def issue_token(
        self,
        subject: str,
        role: str,
        ttl_sec: int = 900,
        token_type: str = "access",
        jti: str | None = None,
    ) -> str:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {sorted(VALID_ROLES)}")
        now = datetime.now(UTC)
        payload = {
            "sub": subject,
            "role": role,
            "typ": token_type,
            "jti": jti or str(uuid4()),
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(seconds=ttl_sec)).timestamp()),
        }
        return str(jwt.encode(payload, self._key, algorithm="HS256"))

    def issue_token_pair(
        self,
        subject: str,
        role: str,
        access_ttl_sec: int = 900,
        refresh_ttl_sec: int = 86400,
    ) -> dict[str, Any]:
        refresh_jti = str(uuid4())
        access_token = self.issue_token(subject, role, ttl_sec=access_ttl_sec, token_type="access")
        refresh_token = self.issue_token(
            subject, role, ttl_sec=refresh_ttl_sec, token_type="refresh", jti=refresh_jti
        )
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in": access_ttl_sec,
            "refresh_jti": refresh_jti,
            "refresh_expires_at": datetime.now(UTC) + timedelta(seconds=refresh_ttl_sec),
        }

    def verify_token(self, token: str, expected_type: str = "access") -> dict[str, Any]:
        decoded = jwt.decode(token, self._key, algorithms=["HS256"])
        role = decoded.get("role")
        if role not in VALID_ROLES:
            raise jwt.InvalidTokenError("Token contains unrecognized role")
        tok_type = decoded.get("typ", "access")
        if tok_type != expected_type:
            raise jwt.InvalidTokenError(f"Expected '{expected_type}' token, got '{tok_type}'")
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
