"""Security tests: JWT auth, RBAC enforcement, AES-256-GCM feed encryption, audit, and catalog signing."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from argus_common.config import ArgusSettings
from argus_common.security import sign_catalog_manifest
from argus_common.storage import StateStore
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.registry_sync.sync import sync_catalog

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_unauthenticated_requests_rejected_and_rbac_enforced(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "sec_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_AUTH_ENABLED=True),
    )
    client = TestClient(create_app(rt))

    # Public health/metrics endpoints work; protected /api/v1/* return 401
    assert client.get("/healthz").status_code == 200
    for path in ("/api/v1/feeds", "/api/v1/alerts", "/api/v1/graph/subgraph", "/api/v1/catalog/sankey"):
        assert client.get(path).status_code == 401
    assert client.post("/api/v1/query/nl", json={"question": "fire"}).status_code == 401

    # Issue viewer JWT -> can read feeds, forbidden (403) from creating feeds or reading audit logs
    viewer_tok = client.post(
        "/api/v1/auth/login", json={"username": "v1", "role": "viewer"}
    ).json()["access_token"]
    assert client.get("/api/v1/feeds", headers={"Authorization": f"Bearer {viewer_tok}"}).status_code == 200
    assert (
        client.post(
            "/api/v1/feeds",
            headers={"Authorization": f"Bearer {viewer_tok}"},
            json={"feed_id": "f1", "name": "f1", "source_uri": "x.mp4", "process_now": False},
        ).status_code
        == 403
    )
    assert (
        client.get("/api/v1/audit-logs", headers={"Authorization": f"Bearer {viewer_tok}"}).status_code
        == 403
    )

    # Admin can access audit logs & sees auth rejections/issuances logged
    admin_tok = client.post(
        "/api/v1/auth/login", json={"username": "a1", "role": "admin"}
    ).json()["access_token"]
    audits = client.get("/api/v1/audit-logs", headers={"Authorization": f"Bearer {admin_tok}"}).json()
    actions = {a["action"] for a in audits}
    assert "auth_rejected_missing_token" in actions
    assert "auth_token_issued" in actions
    assert "rbac_forbidden" in actions


def test_feed_credentials_encrypted_aes_256_gcm_and_redacted(tmp_path: Path) -> None:
    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "enc_data",
        settings=ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_AUTH_ENABLED=True),
    )
    client = TestClient(create_app(rt))
    op_tok = client.post(
        "/api/v1/auth/login", json={"username": "op1", "role": "operator"}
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

    # Stored row in SQLite must be AES-GCM ciphertext, not plaintext
    raw_stored = rt.store.get_feed("rtsp-cam-1")
    assert raw_stored is not None
    assert raw_stored.source_uri.startswith("enc:gcm:v1:")
    assert "TopSecretPass99" not in raw_stored.source_uri
    assert rt.cipher.decrypt_uri(raw_stored.source_uri) == secret_rtsp

    # GET /api/v1/feeds redacts password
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

    # Tamper with one agent file -> signature verification must reject
    victim = cat_copy / "agents" / "fire-hazard-emergency" / "fire-smoke-detector.yaml"
    victim.write_text(victim.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="signature verification failed"):
        sync_catalog(cat_copy, store, signed_manifest=manifest, signing_key=key)
