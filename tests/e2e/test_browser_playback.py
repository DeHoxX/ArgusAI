"""Automated browser test verifying D3 Network Graph clone, Results annotated playback, and alert sync."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig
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
        ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
        ARGUS_DISABLE_ONNX_FOR_TESTS=True,
    )
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "browser_data", settings=settings)
    site = SiteConfig(site_id="site-browser", name="Browser Demo Site")
    rt.store.upsert_site(site)
    feed = FeedConfig(
        feed_id="feed-browser-01",
        site_id=site.site_id,
        name="Warehouse Clip",
        source_type="file",
        source_uri=str(mp4),
        target_fps=10.0,
        zones=[],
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

            ctx = browser.new_context(color_scheme="dark")
            page = ctx.new_page()
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

            # Wait until Network Graph tab reports loaded nodes and clean nav (VLM off by default)
            page.wait_for_function(
                "() => document.body.innerText.includes('Network Graph (') && !document.body.innerText.includes('Network Graph (0)')"
            )
            assert page.locator("[data-testid='vlm-status-pill']").inner_text().strip() in {
                "VLM unreachable, semantic layer skipped",
                "VLM: off",
            } or page.locator("[data-testid='vlm-status-pill']").inner_text().strip().startswith("VLM: ready")
            assert "mock" not in page.inner_text("body").lower()
            nav_txt = page.inner_text("header.topbar").lower()
            for hidden_word in ("alerts", "catalog", "sankey", "agents", "demo", "advanced"):
                assert hidden_word not in nav_txt

            # Check Results Step 3: annotated video + synchronized time slider + data summary
            page.get_by_role("button", name="View Latest Results").first.click()
            page.wait_for_selector("[data-testid='annotated-results-video']")
            page.wait_for_selector("[data-testid='sync-time-slider']")
            page.wait_for_selector("[data-testid='timeline-summary-card']")
            ann_state = page.evaluate(
                """async () => {
                    const v = document.querySelector("[data-testid='annotated-results-video']");
                    await new Promise((resolve, reject) => {
                        if (v.readyState >= 2) return resolve(true);
                        v.addEventListener('loadeddata', () => resolve(true), { once: true });
                        v.addEventListener('error', () => reject(new Error('video error')), { once: true });
                        setTimeout(() => resolve(false), 6000);
                    });
                    v.muted = true;
                    await v.play();
                    return { readyState: v.readyState, duration: v.duration, videoWidth: v.videoWidth, error: v.error ? v.error.message : null };
                }"""
            )
            assert ann_state["error"] is None
            assert ann_state["readyState"] >= 2
            assert ann_state["duration"] > 0
            assert ann_state["videoWidth"] == 320

            # Click a synced timeline row if present
            tl_row = page.locator("[data-testid='synced-timeline-row']").first
            if tl_row.count() > 0:
                tl_row.click()
            page.locator("button.tab", has_text="Network Graph").first.click()
            page.wait_for_selector(".ng-links path.ng-link-hit")
            page.wait_for_timeout(500)
            # Check cleaned graph controls: edge counter, strength slider, pair aggregation, N-hop reversibility
            assert "showing " in page.get_by_test_id("edge-count-counter").inner_text().lower()
            assert page.get_by_test_id("edge-strength-slider").is_visible()
            assert page.locator(".ng-toolbar button", has_text="1-hop").is_disabled()
            # Open Filters and switch Color by -> Community (no camera/density/time-window clutter)
            page.locator(".ng-filter-toggle-btn").click()
            page.wait_for_selector(".ng-filters-drawer")
            drawer_txt = page.locator(".ng-filters-drawer").inner_text()
            assert "Camera:" not in drawer_txt
            assert "Connection Density" not in drawer_txt
            page.locator(".ng-filters-drawer button", has_text="Community").click()
            page.locator(".ng-filter-toggle-btn").click()
            # Click first node to verify Entity Flash Card drawer & N-hop toggle/reset
            page.locator(".ng-nodes circle").first.click(force=True)
            page.wait_for_selector("[data-testid='entity-flash-card']")
            assert not page.locator(".ng-toolbar button", has_text="1-hop").is_disabled()
            page.locator(".ng-toolbar button", has_text="1-hop").click()
            page.get_by_test_id("full-network-btn").click()
            page.get_by_test_id("pair-aggregate-toggle").click()
            page.get_by_test_id("pair-aggregate-toggle").click()
            # Click Play Clip button on first direct connection to open edge evidence H.264 player
            play_btn = page.locator("[data-testid='entity-flash-card'] button", has_text="Play Clip").first
            if play_btn.count() > 0:
                play_btn.click()
            else:
                page.locator(".ng-links path.ng-link-hit").first.dispatch_event("click")
            page.wait_for_selector("[data-testid='edge-detail-panel'] video")
            video_state = page.evaluate(
                """async () => {
                    const v = document.querySelector("[data-testid='edge-detail-panel'] video");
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

            # Toggle Light Mode, verify live CSS + SVG label/edge contrast & localStorage persistence
            assert page.evaluate("() => document.documentElement.getAttribute('data-theme')") == "dark"
            page.get_by_test_id("theme-toggle-btn").click()
            page.wait_for_function("() => document.documentElement.getAttribute('data-theme') === 'light'")
            assert page.evaluate("() => window.localStorage.getItem('argus-theme')") == "light"

            light_svg = page.evaluate(
                """() => {
                    const parseRgb = (s) => {
                        const m = s.match(/\\d+(\\.\\d+)?/g);
                        return m ? m.slice(0, 3).map(Number) : [0, 0, 0];
                    };
                    const lum = ([r, g, b]) => {
                        const c = (v) => {
                            const x = v / 255;
                            return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
                        };
                        return 0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(b);
                    };
                    const cr = (a, b) => {
                        const la = lum(a), lb = lum(b);
                        return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
                    };
                    const bg = parseRgb(getComputedStyle(document.querySelector('.ng-canvas-wrap')).backgroundColor);
                    const lbl = document.querySelector("[data-testid='graph-node-label']");
                    const lblRgb = lbl ? parseRgb(getComputedStyle(lbl).fill) : [0, 0, 0];
                    const edge = document.querySelector("path.ng-link-vis");
                    const edgeRgb = edge ? parseRgb(getComputedStyle(edge).stroke) : [0, 0, 0];
                    return {
                        labelContrast: cr(lblRgb, bg),
                        edgeContrast: cr(edgeRgb, bg),
                    };
                }"""
            )
            assert light_svg["labelContrast"] >= 4.5, f"Light SVG label contrast too low: {light_svg}"
            assert light_svg["edgeContrast"] >= 3.0, f"Light SVG edge contrast too low: {light_svg}"

            # Persistence across reload, and toggle back to dark
            page.reload(wait_until="networkidle")
            assert page.evaluate("() => document.documentElement.getAttribute('data-theme')") == "light"
            page.get_by_test_id("theme-toggle-btn").click()
            page.wait_for_function("() => document.documentElement.getAttribute('data-theme') === 'dark'")
            assert page.evaluate("() => window.localStorage.getItem('argus-theme')") == "dark"
            ctx.close()

            # Fresh incognito context respecting OS prefers-color-scheme: light
            light_ctx = browser.new_context(color_scheme="light")
            light_page = light_ctx.new_page()
            light_page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            assert light_page.evaluate("() => document.documentElement.getAttribute('data-theme')") == "light"
            light_ctx.close()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
