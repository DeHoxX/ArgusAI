"""End-to-end test for real sequential VLM configuration, cloud opt-in, privacy blurring, semantic dashed edges, and UI flow."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
import uvicorn
from argus_common.config import ArgusSettings
from playwright.sync_api import sync_playwright
from services.gateway.app import build_runtime, create_app

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4

REPO_ROOT = Path(__file__).resolve().parents[2]
DAHUA_CLIP = REPO_ROOT / "evals" / "real_clips" / "8MP-4K-Dahua-SnapYT.App.mp4"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeCloudVisionServer(BaseHTTPRequestHandler):
    recorded_prompts: ClassVar[list[str]] = []
    recorded_image_counts: ClassVar[list[int]] = []
    recorded_auth_headers: ClassVar[list[str]] = []

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "vision-test-v1"}]}).encode("utf-8")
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
        if self.path.endswith("/api/generate"):
            payload = json.dumps({"done": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.__class__.recorded_auth_headers.append(self.headers.get("Authorization", ""))
        content = req["messages"][0]["content"]
        txt = content[0]["text"] if isinstance(content, list) else str(content)
        imgs = [c for c in content if isinstance(c, dict) and c.get("type") == "image_url"] if isinstance(content, list) else []
        self.__class__.recorded_prompts.append(txt)
        self.__class__.recorded_image_counts.append(len(imgs))

        if "Describe only observable scene details" in txt:
            out = json.dumps(
                {
                    "caption": "Night driveway with a stationary light-colored vehicle and one person walking nearby.",
                    "confidence": 0.88,
                }
            )
        elif "Inspect this privacy-blurred crop" in txt:
            if "person" in txt.lower():
                out = json.dumps(
                    {
                        "description": "Person wearing dark hoodie walking across driveway (angry expression omitted).",
                        "action_label": "walking",
                        "relationships": [
                            {"target_hint": "car", "rel_type": "APPROACHING_VEHICLE", "confidence": 0.81}
                        ],
                        "confidence": 0.86,
                    }
                )
            else:
                out = json.dumps(
                    {
                        "description": "Light-colored parked SUV/sedan in driveway.",
                        "action_label": "stationary",
                        "relationships": [],
                        "confidence": 0.90,
                    }
                )
        else:
            out = "Grounded summary from vision-test-v1."

        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": out}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_real_vlm_ui_opt_in_sequential_jobs_and_dashed_semantic_edges(tmp_path: Path) -> None:
    if not (REPO_ROOT / "platform" / "ui" / "dist").exists():
        pytest.skip("UI dist not built")

    clip_path = DAHUA_CLIP if DAHUA_CLIP.exists() else (tmp_path / "synth.mp4")
    if not DAHUA_CLIP.exists():
        generate_synthetic_warehouse_mp4(clip_path, num_frames=18)

    _FakeCloudVisionServer.recorded_prompts.clear()
    _FakeCloudVisionServer.recorded_image_counts.clear()
    _FakeCloudVisionServer.recorded_auth_headers.clear()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeCloudVisionServer)
    srv_port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    data_dir = tmp_path / "vlm_e2e_data"
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=data_dir, settings=ArgusSettings(ARGUS_VLM_PROVIDER="none"))
    app = create_app(rt)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    app_thread = threading.Thread(target=server.run, daemon=True)
    app_thread.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.get_by_test_id("auth-username").fill("admin")
            page.get_by_test_id("auth-password").fill("AdminPass123!")
            page.get_by_test_id("auth-submit").click()
            page.get_by_test_id("vlm-status-pill").wait_for(timeout=15000)

            # Default state cleanly shows 'VLM: off' with Enable VLM button
            assert "VLM: off" in page.get_by_test_id("vlm-status-pill").inner_text()
            page.get_by_test_id("enable-vlm-btn").click()
            page.get_by_test_id("vlm-setup-panel").wait_for(timeout=5000)

            # Configure opt-in VLM endpoint in UI (simulating cloud/fake endpoint with API key)
            page.get_by_test_id("vlm-provider-select").select_option("cloud_openai_compatible")
            page.get_by_test_id("vlm-endpoint-input").fill(f"http://127.0.0.1:{srv_port}/v1")
            page.get_by_test_id("vlm-model-input").fill("vision-test-v1")
            page.get_by_test_id("vlm-cloud-optin").check()
            page.get_by_test_id("vlm-api-key-input").fill("sk-test-local-fake-123")
            page.get_by_test_id("save-vlm-btn").click()
            page.get_by_test_id("vlm-test-output").wait_for(timeout=10000)
            assert "VLM: vision-test-v1 active" in page.get_by_test_id("vlm-status-pill").inner_text()

            # Upload clip and run analysis with active sequential VLM
            page.locator("input[type='file']").set_input_files(str(clip_path))
            page.wait_for_function(
                "() => { const el = document.querySelector(\"input[placeholder='Path to .mp4 / .avi video']\"); return el && el.value.includes('uploads'); }",
                timeout=15000,
            )
            page.locator("button[type='submit']", has_text="Analyze Video").click()
            page.get_by_text("Annotated Video Playback").wait_for(timeout=60000)

            # Verify VLM summary box + guardrails ('angry' neutralized, VLM-described label visible)
            vlm_box = page.get_by_test_id("vlm-summary-box").inner_text()
            assert "VLM-described (vision-test-v1)" in vlm_box
            assert "Night driveway" in vlm_box

            # Open Network Graph tab and assert dashed semantic edge + entity flash card VLM description
            page.locator("button.tab", has_text="Network Graph").click()
            page.locator("path.ng-link-vis[stroke-dasharray='5,4']").first.wait_for(timeout=8000)
            dashed_edges = page.locator("path.ng-link-vis[stroke-dasharray='5,4']").count()
            assert dashed_edges >= 1

            person_node = page.locator("[data-testid='graph-node'][data-node-id*='Person']").first
            person_node.click()
            card_txt = page.get_by_test_id("entity-flash-card").inner_text()
            assert "VLM-described (vision-test-v1" in card_txt
            assert "walking" in card_txt
            assert "angry" not in card_txt.lower()
            browser.close()
    finally:
        server.should_exit = True
        app_thread.join(timeout=5)
        srv.shutdown()
        srv.server_close()

    # Verify fake server received Bearer key + images + observable-only guardrail prompts
    assert any("Bearer sk-test-local-fake-123" == h for h in _FakeCloudVisionServer.recorded_auth_headers)
    assert any(c == 1 for c in _FakeCloudVisionServer.recorded_image_counts)
    assert any("Faces are blurred" in pr or "privacy-blurred crop" in pr for pr in _FakeCloudVisionServer.recorded_prompts)
