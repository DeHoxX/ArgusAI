"""Security tests: Argon2id accounts, CLI init, rate limiting, refresh/expiry, RBAC, AES-GCM, signing."""

from __future__ import annotations

import builtins
import getpass
import shutil
from pathlib import Path

import pytest
from argus_common.config import ArgusSettings
from argus_common.security import hash_password, sign_catalog_manifest, verify_password
from argus_common.storage import StateStore
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.registry_sync.sync import sync_catalog

from scripts import init_admin

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_argon2id_hashing_and_short_password_rejected() -> None:
    with pytest.raises(ValueError, match="at least 8"):
        hash_password("short")
    pw_hash = hash_password("StrongPass!2026")
    assert pw_hash.startswith("$argon2id$")
    assert verify_password(pw_hash, "StrongPass!2026") is True
    assert verify_password(pw_hash, "WrongPassword") is False


def test_bootstrap_once_rbac_rate_limit_expiry_and_refresh_rotation(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "sec_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_AUTH_ENABLED=True),
    )
    client = TestClient(create_app(rt))

    # Public health/auth-status work; protected /api/v1/* return 401
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/v1/auth/status").json()["initialized"] is False
    for path in ("/api/v1/feeds", "/api/v1/alerts", "/api/v1/graph/subgraph", "/api/v1/catalog/sankey"):
        assert client.get(path).status_code == 401

    # Old passwordless/role-pick payload must fail 422/401
    assert client.post("/api/v1/auth/login", json={"username": "adm", "role": "admin"}).status_code == 422

    # First-run bootstrap succeeds once, then locks with 409 Conflict
    boot = client.post(
        "/api/v1/auth/bootstrap-admin",
        json={"username": "rootadmin", "password": "AdminSecret!2026"},
    )
    assert boot.status_code == 200
    admin_tokens = boot.json()
    admin_hdr = {"Authorization": f"Bearer {admin_tokens['access_token']}"}
    assert client.get("/api/v1/auth/status").json()["initialized"] is True
    assert (
        client.post(
            "/api/v1/auth/bootstrap-admin",
            json={"username": "attacker", "password": "AttackPass!2026"},
        ).status_code
        == 409
    )

    # Admin creates a viewer account; viewer can read feeds but 403 on write/audit
    assert (
        client.post(
            "/api/v1/auth/users",
            headers=admin_hdr,
            json={"username": "viewer1", "password": "ViewerPass!2026", "role": "viewer"},
        ).status_code
        == 200
    )
    viewer_login = client.post(
        "/api/v1/auth/login", json={"username": "viewer1", "password": "ViewerPass!2026"}
    )
    assert viewer_login.status_code == 200
    viewer_tok = viewer_login.json()["access_token"]
    assert client.get("/api/v1/feeds", headers={"Authorization": f"Bearer {viewer_tok}"}).status_code == 200
    assert (
        client.post(
            "/api/v1/feeds",
            headers={"Authorization": f"Bearer {viewer_tok}"},
            json={"feed_id": "f1", "name": "f1", "source_uri": "x.mp4", "process_now": False},
        ).status_code
        == 403
    )

    # Rate limit brute force after 5 bad attempts -> 429 Too Many Requests
    for _ in range(5):
        r_bad = client.post("/api/v1/auth/login", json={"username": "viewer1", "password": "WrongPass!"})
        assert r_bad.status_code == 401
    r_locked = client.post("/api/v1/auth/login", json={"username": "viewer1", "password": "ViewerPass!2026"})
    assert r_locked.status_code == 429
    assert "Retry-After" in r_locked.headers

    # Expired access token rejected
    expired_tok = rt.auth.issue_token("rootadmin", "admin", ttl_sec=-10, token_type="access")
    assert client.get("/api/v1/feeds", headers={"Authorization": f"Bearer {expired_tok}"}).status_code == 401

    # Refresh token cannot be used as Bearer access token, but rotates via /api/v1/auth/refresh
    old_refresh = admin_tokens["refresh_token"]
    assert client.get("/api/v1/feeds", headers={"Authorization": f"Bearer {old_refresh}"}).status_code == 401
    ref_resp = client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
    assert ref_resp.status_code == 200
    new_refresh = ref_resp.json()["refresh_token"]
    # Old rotated refresh token must now be rejected (replay protection)
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh}).status_code == 401
    # Logout revokes active refresh token
    assert client.post("/api/v1/auth/logout", json={"refresh_token": new_refresh}).status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": new_refresh}).status_code == 401

    # Verify audit trail recorded failure, rate limit, bootstrap, and issuance
    audits = client.get("/api/v1/audit-logs", headers=admin_hdr).json()
    actions = {a["action"] for a in audits}
    assert {"auth_rejected_missing_token", "admin_bootstrapped", "auth_login_failed", "auth_rate_limited"}.issubset(
        actions
    )


def test_first_run_cli_init_admin(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ARGUS_LOCAL_DATA_DIR", str(tmp_path / "cli_data"))
    from argus_common.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "cliadmin")
    passwords = iter(["CliStrong!Pass1", "CliStrong!Pass1"])
    monkeypatch.setattr(getpass, "getpass", lambda _prompt="": next(passwords))
    init_admin.main()

    store = StateStore((tmp_path / "cli_data") / "argus.db")
    u = store.get_user("cliadmin")
    assert u is not None
    assert u["role"] == "admin"
    assert str(u["password_hash"]).startswith("$argon2id$")
    assert verify_password(str(u["password_hash"]), "CliStrong!Pass1") is True
    get_settings.cache_clear()


def test_feed_credentials_encrypted_aes_256_gcm_and_redacted(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "enc_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_AUTH_ENABLED=True),
    )
    client = TestClient(create_app(rt))
    op_tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "op1", "password": "OpPassword!2026"}
    ).json()["access_token"]

    secret_rtsp = "rtsp://camadmin:TopSecretPass99@192.168.1.50:554/stream1"
    resp = client.post(
        "/api/v1/feeds",
        headers={"Authorization": f"Bearer {op_tok}"},
        json={
            "feed_id": "rtsp-cam-1",
            "name": "Gate RTSP",
            "source_type": "rtsp",
            "source_uri": secret_rtsp,
            "process_now": False,
        },
    )
    assert resp.status_code == 200
    assert "TopSecretPass99" not in resp.text

    raw_stored = rt.store.get_feed("rtsp-cam-1")
    assert raw_stored is not None
    assert raw_stored.source_uri.startswith("enc:gcm:v1:")
    assert "TopSecretPass99" not in raw_stored.source_uri
    assert rt.cipher.decrypt_uri(raw_stored.source_uri) == secret_rtsp

    feeds_list = client.get("/api/v1/feeds", headers={"Authorization": f"Bearer {op_tok}"}).json()
    assert feeds_list[0]["source_uri"] == "rtsp://***:***@192.168.1.50:554/stream1"


def test_signed_catalog_manifest_rejects_tampering(tmp_path: Path) -> None:
    cat_copy = tmp_path / "catalog"
    shutil.copytree(REPO_ROOT / "catalog", cat_copy)
    key = b"test-signing-key-32bytes-minimum!"
    manifest = sign_catalog_manifest(cat_copy, key)

    store = StateStore(tmp_path / "cat.db")
    res = sync_catalog(cat_copy, store, signed_manifest=manifest, signing_key=key)
    assert len(res["approved"]) == 60

    victim = cat_copy / "agents" / "fire-hazard-emergency" / "fire-smoke-detector.yaml"
    victim.write_text(victim.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="signature verification failed"):
        sync_catalog(cat_copy, store, signed_manifest=manifest, signing_key=key)
