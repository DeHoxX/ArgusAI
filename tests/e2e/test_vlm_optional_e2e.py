"""Playwright E2E verification for optional local SmolVLM2-500M UI flow."""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from argus_common.config import ArgusSettings
from playwright.sync_api import sync_playwright
from services.gateway.app import build_runtime, create_app
from services.inference_worker.vlm_client import LocalLlamaVlmClient

REPO_ROOT = Path(__file__).resolve().parents[2]
DAHUA_CLIP = REPO_ROOT / "evals" / "real_clips" / "8MP-4K-Dahua-SnapYT.App.mp4"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from start_vlm_server import find_llama_server_exe


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_cached_smolvlm() -> tuple[Path | None, Path | None]:
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--ggml-org--SmolVLM2-500M-Video-Instruct-GGUF" / "snapshots"
    if not hub.exists():
        return None, None
    for snap in sorted(hub.iterdir(), reverse=True):
        m = snap / "SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
        p = snap / "mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
        if m.is_file() and p.is_file():
            return m, p
    return None, None


def test_vlm_optional_ui_and_real_server_e2e(tmp_path: Path) -> None:
    if not DAHUA_CLIP.exists():
        pytest.skip("User Dahua clip not present under evals/real_clips/")
    if not (REPO_ROOT / "models_cache" / "yolox_s.onnx").exists():
        pytest.skip("yolox_s.onnx not present in models_cache/")
    ui_dist = REPO_ROOT / "platform" / "ui" / "dist"
    if not ui_dist.exists():
        pytest.skip("UI dist not built")

    exe = find_llama_server_exe()
    model_path, mmproj_path = _find_cached_smolvlm()
    if exe is None or model_path is None or mmproj_path is None:
        pytest.skip("Local llama-server.exe or cached SmolVLM2 GGUF files unavailable for live VLM E2E")

    vlm_port = _free_port()
    vlm_url = f"http://127.0.0.1:{vlm_port}"
    llama_proc = subprocess.Popen(
        [
            str(exe),
            "-m",
            str(model_path),
            "--mmproj",
            str(mmproj_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(vlm_port),
            "-ngl",
            "99",
            "--device",
            "Vulkan1",
            "--ctx-size",
            "2048",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    server = None
    try:
        # Wait for llama-server /health
        deadline = time.perf_counter() + 45.0
        vlm_client = LocalLlamaVlmClient(vlm_url, health_timeout_sec=1.5)
        while time.perf_counter() < deadline:
            if llama_proc.poll() is not None:
                pytest.skip("llama-server terminated early in this test environment")
            if vlm_client.probe_health(enabled=True).reachable:
                break
            time.sleep(0.5)
        else:
            pytest.skip("llama-server did not become healthy within 45s")

        dead_port = _free_port()
        settings = ArgusSettings(vlm_enabled=False, vlm_url=f"http://127.0.0.1:{dead_port}")
        rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "vlm_e2e", settings=settings)
        app = create_app(rt)
        port = _free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        for _ in range(40):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                    break
            except OSError:
                time.sleep(0.15)

        console_errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            assert page.get_by_test_id("vlm-status-pill").inner_text().strip() == "VLM: off"

            # Enable VLM while pointed at dead port -> honest server_unreachable + start command
            page.get_by_test_id("vlm-toggle-btn").click()
            page.get_by_test_id("vlm-start-helper").wait_for(state="visible", timeout=5000)
            assert "VLM unreachable, semantic layer skipped" in page.get_by_test_id("vlm-status-pill").inner_text()
            helper_txt = page.get_by_test_id("vlm-start-helper").inner_text()
            assert "start_vlm_server.py" in helper_txt or "--with-vlm" in helper_txt

            # Verify default-ON unreachable analysis completes cleanly without crashing
            page.locator('input[type="file"]').set_input_files(str(DAHUA_CLIP))
            submit_btn_u = page.locator('button[type="submit"]:has-text("Analyze Video")')
            page.wait_for_function("() => !document.querySelector('button[type=\"submit\"]').disabled", timeout=15000)
            submit_btn_u.click()
            page.get_by_test_id("timeline-summary-card").wait_for(state="visible", timeout=90000)
            assert "VLM unreachable, semantic layer skipped" in page.get_by_test_id("results-vlm-panel").inner_text()
            page.get_by_role("button", name="+ Analyze Another Video").click()

            # Point config at the live llama-server port via API & reload UI
            cfg_resp = page.request.post(
                f"http://127.0.0.1:{port}/api/v1/vlm/config",
                data={"enabled": True, "url": vlm_url},
            )
            assert cfg_resp.ok
            page.reload(wait_until="networkidle")
            assert "VLM: ready" in page.get_by_test_id("vlm-status-pill").inner_text()
            assert page.get_by_test_id("vlm-start-helper").count() == 0

            # Upload real clip via file input and analyze
            page.locator('input[type="file"]').set_input_files(str(DAHUA_CLIP))
            submit_btn = page.locator('button[type="submit"]:has-text("Analyze Video")')
            page.wait_for_function("() => !document.querySelector('button[type=\"submit\"]').disabled", timeout=15000)
            submit_btn.click()
            page.get_by_test_id("timeline-summary-card").wait_for(state="visible", timeout=90000)

            # Verify VLM narrative & results panel render side-by-side without replacing detector labels
            vlm_panel = page.get_by_test_id("results-vlm-panel")
            vlm_panel.wait_for(state="visible", timeout=15000)
            panel_text = vlm_panel.inner_text()
            assert "VLM Scene Narrative" in panel_text
            assert "model-written, may contain errors" in page.get_by_test_id("vlm-narrative-disclaimer").inner_text()
            assert "VLM-described" in panel_text
            assert "ms" in panel_text
            summary_text = page.get_by_test_id("timeline-summary-card").inner_text()
            assert "VLM-described" not in summary_text  # summary_text facts stay untouched

            # Verify Light & Dark themes render VLM panel with visible contrast
            page.get_by_test_id("theme-toggle-btn").click()
            theme_after = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
            assert theme_after in {"light", "dark"}
            vlm_fg_rgb = page.evaluate(
                "() => getComputedStyle(document.querySelector('[data-testid=\"results-vlm-panel\"] .vlm-badge')).color"
            )
            bg_rgb = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
            assert vlm_fg_rgb != bg_rgb

            # Open Network Graph tab and perform real mouse click on settled node
            page.get_by_role("button", name="Network Graph").click()
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=12000)
            page.get_by_test_id("edge-source-filter-pills").wait_for(state="visible", timeout=5000)
            svg_nodes = page.locator("[data-testid='graph-node']")
            assert svg_nodes.count() >= 2
            box = svg_nodes.first.bounding_box()
            assert box is not None and box["width"] > 0 and box["height"] > 0
            page.mouse.click(box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0)
            if page.get_by_test_id("flashcard-vlm-box").count() > 0:
                fc_text = page.get_by_test_id("flashcard-vlm-box").inner_text()
                assert "VLM-described" in fc_text

            # Stop llama-server -> reloading confirms VLM remains enabled & honestly reports unreachable
            llama_proc.terminate()
            llama_proc.wait(timeout=8)
            page.reload(wait_until="networkidle")
            page.get_by_test_id("vlm-start-helper").wait_for(state="visible", timeout=8000)
            assert "VLM unreachable, semantic layer skipped" in page.get_by_test_id("vlm-status-pill").inner_text()

            browser.close()
        assert not console_errors, f"Unexpected browser console errors: {console_errors}"
    finally:
        if server is not None:
            server.should_exit = True
        if llama_proc.poll() is None:
            llama_proc.terminate()
            try:
                llama_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                llama_proc.kill()
