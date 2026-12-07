"""Automated browser test verifying H.264 clip playback in React + Cytoscape.js UI."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig, ZonePolygon
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright
from services.gateway.app import build_runtime, create_app, run_feed_pipeline

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4

REPO_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_browser_graph_edge_click_plays_h264_clip(tmp_path: Path) -> None:
    ui_dist = REPO_ROOT / "platform" / "ui" / "dist"
    if not ui_dist.exists():
        pytest.skip("UI dist not built")

    mp4 = tmp_path / "browser_demo.mp4"
    generate_synthetic_warehouse_mp4(mp4, num_frames=36)

    settings = ArgusSettings(
        ARGUS_DEVICE="cpu",
        ARGUS_VLM_PROVIDER="mock",
        ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
        ARGUS_DISABLE_ONNX_FOR_TESTS=True,
    )
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "browser_data", settings=settings)
    site = SiteConfig(site_id="site-browser", name="Browser Demo Site")
    rt.store.upsert_site(site)
    feed = FeedConfig(
        feed_id="feed-browser-01",
        site_id=site.site_id,
        name="Loading Dock Browser Cam",
        source_type="file",
        source_uri=str(mp4),
        target_fps=5.0,
        zones=[
            ZonePolygon(
                zone_id="dock-zone",
                name="Dock Zone",
                polygon_norm=[[0.30, 0.25], [0.75, 0.25], [0.75, 0.85], [0.30, 0.85]],
            )
        ],
    )
    rt.store.upsert_feed(feed)
    run_feed_pipeline(rt, site, feed)

    app = create_app(rt)
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        # Wait for server ready
        for _ in range(40):
            if server.started:
                break
            time.sleep(0.1)

        with sync_playwright() as p:
            browser = None
            last_err: Exception | None = None
            for ch in ("msedge", "chrome", None):
                try:
                    browser = p.chromium.launch(channel=ch) if ch else p.chromium.launch()
                    break
                except PlaywrightError as exc:
                    last_err = exc
            if browser is None:
                pytest.skip(f"No Chromium/Edge browser binary available: {last_err}")

            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

            # Real first-run admin bootstrap form in browser UI
            page.fill("[data-testid='auth-username']", "uiadmin")
            page.fill("[data-testid='auth-password']", "BrowserPass!2026")
            page.click("[data-testid='auth-submit']")

            # Wait until Graph Explorer tab reports loaded edges
            page.wait_for_function(
                "() => document.body.innerText.includes('Graph Explorer') && !document.body.innerText.includes('Graph Explorer (0)')"
            )

            # Trigger Cytoscape edge tap programmatically or click canvas edge center via JS on window if exposed,
            # or inspect canvas bounding box & click directly until Evidence Inspector updates.
            # Let's click across the rendered graph canvas or dispatch tap on first edge cleanly via Cytoscape.
            #Wait: let's expose cy on window in App.tsx or click edge coordinates!
            page.wait_for_timeout(400)
            clicked = page.evaluate(
                """() => {
                    const cy = window.__argusCy;
                    if (!cy || cy.edges().length === 0) return false;
                    cy.edges()[0].emit('tap');
                    return true;
                }"""
            )
            assert clicked, "Cytoscape instance or edges missing"

            page.wait_for_selector("video")
            video_state = page.evaluate(
                """async () => {
                    const v = document.querySelector('video');
                    await new Promise((resolve, reject) => {
                        if (v.readyState >= 2) return resolve(true);
                        v.addEventListener('loadeddata', () => resolve(true), { once: true });
                        v.addEventListener('error', () => reject(new Error('video error')), { once: true });
                        setTimeout(() => resolve(false), 5000);
                    });
                    v.muted = true;
                    await v.play();
                    return {
                        readyState: v.readyState,
                        duration: v.duration,
                        videoWidth: v.videoWidth,
                        videoHeight: v.videoHeight,
                        error: v.error ? v.error.message : null,
                        paused: v.paused
                    };
                }"""
            )
            assert video_state["error"] is None
            assert video_state["readyState"] >= 2
            assert video_state["duration"] > 0
            assert video_state["videoWidth"] == 320
            assert video_state["videoHeight"] == 240
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
