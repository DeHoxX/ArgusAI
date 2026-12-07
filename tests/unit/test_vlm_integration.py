"""Unit tests for HttpVLMProvider, ResilientVLMProvider fallback, and VLM status API."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from argus_common.config import ArgusSettings
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.inference_worker.vlm_client import (
    HttpVLMProvider,
    MockVLMProvider,
    ResilientVLMProvider,
    detect_hardware_and_recommend_vlm,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeOpenAIVLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "moondream:v2"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        req = json.loads(raw)
        user_content = req["messages"][0]["content"]
        text_prompt = (
            user_content[0]["text"]
            if isinstance(user_content, list)
            else str(user_content)
        )
        if "Classify camera feed" in text_prompt:
            reply_content = json.dumps(
                {
                    "industry_id": "warehousing-logistics",
                    "feed_type": "loading-dock",
                    "feed_type_confidence": 0.91,
                    "confidence": 0.93,
                    "reasoning": "Observed warehouse loading bay.",
                }
            )
        elif "Trigger:" in text_prompt:
            reply_content = json.dumps(
                {
                    "confirmed": True,
                    "claim_kind": "detection",
                    "confidence": 0.92,
                    "observed_summary": "Verified red flame near wall via OpenAI HTTP VLM.",
                    "observable_indicators": ["flame_glow"],
                }
            )
        else:
            reply_content = "Real HttpVLM summary citing event_id=ev-1."

        payload = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": reply_content}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_hardware_vlm_detection_returns_profile() -> None:
    prof = detect_hardware_and_recommend_vlm()
    assert prof.logical_cpus >= 1
    assert prof.ram_total_gb > 0
    assert prof.recommended_license_spdx == "Apache-2.0"


def test_resilient_vlm_uses_real_http_endpoint_and_falls_back_on_outage(tmp_path: Path) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIVLMHandler)
    port = srv.server_address[1]
    t = Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        endpoint = f"http://127.0.0.1:{port}/v1"
        http_vlm = HttpVLMProvider(endpoint=endpoint, model_id="moondream:v2")
        resilient = ResilientVLMProvider(primary=http_vlm, fallback=MockVLMProvider(), configured_mode="local_http")

        st = resilient.status()
        assert st["mode"] == "real"
        assert st["fallback_active"] is False

        cls_out = resilient.classify_site_feed("Loading Dock 1", [{"industry_id": "warehousing-logistics"}], [b"fakejpg"])
        assert cls_out["industry_id"] == "warehousing-logistics"
        assert cls_out["feed_type"] == "loading-dock"

        ver_out = resilient.verify_incident("Check fire", [b"fakejpg"], "fire_detected", 0.8)
        assert ver_out["confirmed"] is True
        assert "OpenAI HTTP VLM" in ver_out["observed_summary"]

        nl_out = resilient.answer_nl_query("Any fires?", [{"event_id": "ev-1"}], [], [])
        assert "ev-1" in nl_out
        assert http_vlm.last_latency_ms >= 0.0

        # Gateway /api/v1/vlm/status check when live
        rt = build_runtime(
            repo_root=REPO_ROOT,
            data_dir=tmp_path / "data_live",
            settings=ArgusSettings(ARGUS_VLM_PROVIDER="local_http", ARGUS_VLM_ENDPOINT=endpoint),
        )
        client = TestClient(create_app(rt))
        tok = client.post(
            "/api/v1/auth/bootstrap-admin", json={"username": "viewer-test", "password": "TestPass!2026"}
        ).json()["access_token"]
        r = client.get("/api/v1/vlm/status", headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 200
        assert r.json()["mode"] == "real"
    finally:
        srv.shutdown()
        srv.server_close()

    # Now endpoint is closed -> automatic fallback to MockVLMProvider!
    st_down = resilient.status()
    assert st_down["mode"] == "mock"
    assert st_down["fallback_active"] is True
    ver_fb = resilient.verify_incident("Check fire", [b"fakejpg"], "fire_detected", 0.8)
    assert ver_fb["confirmed"] is False
    assert ver_fb["verification_status"] == "unverified (mock VLM)"
    assert "unverified (mock VLM)" in ver_fb["observed_summary"]
