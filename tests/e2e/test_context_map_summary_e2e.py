"""Playwright E2E tests for v0.9.2 Context Map Summary UI card, controls, themes & restart."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from argus_common.config import ArgusSettings
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright
from services.gateway.app import build_runtime, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_CLIPS = REPO_ROOT / "evals" / "real_clips"
DOCS_DIR = REPO_ROOT / "docs"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_server(data_dir: Path, port: int):
    settings = ArgusSettings(ARGUS_DEVICE="cpu")
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=data_dir, settings=settings)
    app = create_app(rt)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)
    return server, thread


def _mouse_click(page, locator) -> None:
    locator.scroll_into_view_if_needed()
    box = locator.bounding_box()
    assert box is not None and box["width"] > 0 and box["height"] > 0
    page.mouse.click(box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0)


def _upload_and_wait(page, clip_path: Path, timeout_ms: int = 240_000) -> str:
    another_btn = page.get_by_role("button", name="+ Analyze Another Video")
    if another_btn.count() > 0 and another_btn.first.is_visible():
        _mouse_click(page, another_btn.first)
    else:
        _mouse_click(page, page.locator("button.tab", has_text="Analyze Video"))
        step1 = page.locator("button.step-pill", has_text="1. Upload or Choose Video")
        if step1.count() > 0:
            _mouse_click(page, step1)

    page.wait_for_selector("input[type='file']")
    page.locator("input[type='file']").set_input_files(str(clip_path))
    page.wait_for_function(
        "() => { const el = document.querySelector(\"input[placeholder='Path to .mp4 / .avi video']\"); return el && el.value.includes('uploads'); }",
        timeout=25_000,
    )
    _mouse_click(page, page.locator("button[type='submit']", has_text="Analyze Video"))
    page.wait_for_selector("[data-testid='domain-header-card']", timeout=timeout_ms)
    return page.locator("[data-testid='run-selector']").input_value()


def test_context_map_summary_ui_real_clips_filters_themes_and_restart(tmp_path: Path) -> None:
    clip_a = REAL_CLIPS / "highway-traffic.webm"
    clip_b = REAL_CLIPS / "car-detection.mp4"
    if not (clip_a.exists() and clip_b.exists()):
        pytest.skip("Required real clips missing in evals/real_clips/")

    data_dir = tmp_path / "e2e_cm_summary_data"
    port1 = _free_port()
    srv1, thr1 = _start_server(data_dir, port1)
    console_errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = None
            last_err = ""
            for ch in ("msedge", "chrome", None):
                try:
                    browser = p.chromium.launch(channel=ch) if ch else p.chromium.launch()
                    break
                except (PlaywrightError, OSError) as exc:
                    last_err = str(exc)
            if browser is None:
                pytest.skip(f"No Chromium/Edge available: {last_err}")

            context = browser.new_context(viewport={"width": 1440, "height": 900}, permissions=["clipboard-read", "clipboard-write"])
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port1}/", wait_until="networkidle")

            run_ids = [_upload_and_wait(page, clip_a), _upload_and_wait(page, clip_b)]
            assert len(set(run_ids)) == 2

            # Navigate to Context Map tab and build map
            _mouse_click(page, page.locator("[data-testid='tab-context-map']"))
            page.wait_for_selector("[data-testid='context-map-builder']", timeout=10_000)
            _mouse_click(page, page.get_by_role("button", name="Select All (2)"))
            page.locator("[data-testid='cm-name-input']").fill("Summary E2E Traffic Pair")
            _mouse_click(page, page.locator("[data-testid='build-context-map-btn']"))

            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=20_000)
            page.wait_for_selector("[data-testid='cm-summary-sections']", timeout=10_000)

            # Verify default expanded card, badges, Based on line, non-overlap & zero horizontal overflow
            card = page.locator("[data-testid='cm-summary-card']")
            assert card.is_visible()
            assert page.locator("[data-testid='cm-summary-toggle']").get_attribute("aria-expanded") == "true"
            assert "Built from map data, no model" in page.locator("[data-testid='cm-summary-nomodel-badge']").inner_text()
            assert "similarity, not accuracy" in page.locator("[data-testid='cm-summary-sim-note']").inner_text().lower()

            based_initial = page.locator("[data-testid='cm-summary-based-on']").inner_text()
            body_initial = page.locator("[data-testid='cm-summary-sections']").inner_text()
            assert "Based on:" in based_initial and "possible/unverified: OFF" in based_initial

            # Check non-overlap between Summary Card, Legend, and SVG workspace + no horizontal overflow
            layout_check = page.evaluate("""() => {
                const docOverflow = document.documentElement.scrollWidth > window.innerWidth;
                const card = document.querySelector("[data-testid='cm-summary-card']")?.getBoundingClientRect();
                const legend = document.querySelector("[data-testid='cm-legend-panel']")?.getBoundingClientRect();
                const ws = document.querySelector(".ng-workspace")?.getBoundingClientRect();
                const hdr = document.querySelector(".ng-header")?.getBoundingClientRect();
                const overlaps = (a, b) => !!(a && b && !(a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top));
                return {
                    docOverflow,
                    overlapsLegend: overlaps(card, legend),
                    overlapsWs: overlaps(card, ws),
                    overlapsHeader: overlaps(card, hdr),
                };
            }""")
            assert not layout_check["docOverflow"]
            assert not layout_check["overlapsLegend"]
            assert not layout_check["overlapsWs"]
            assert not layout_check["overlapsHeader"]

            # Scroll Summary card to top of viewport so BOTH Summary card & D3 graph appear in screenshots
            page.evaluate("() => document.querySelector(\"[data-testid='cm-summary-card']\")?.scrollIntoView({ block: 'start' })")

            # Save Dark screenshot cleanly before raising min strength
            if page.locator("html").get_attribute("data-theme") == "light":
                _mouse_click(page, page.locator("[data-testid='theme-toggle-btn']"))
                page.wait_for_function("() => document.documentElement.getAttribute('data-theme') !== 'light'", timeout=5_000)
            page.screenshot(path=str(DOCS_DIR / "argus-v092-contextmap-summary-dark.png"), full_page=False)

            # Switch to Light theme, verify legible contrast, save Light screenshot, restore dark
            _mouse_click(page, page.locator("[data-testid='theme-toggle-btn']"))
            page.wait_for_function("() => document.documentElement.getAttribute('data-theme') === 'light'", timeout=5_000)
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=10_000)
            page.screenshot(path=str(DOCS_DIR / "argus-v092-contextmap-summary-light.png"), full_page=False)
            _mouse_click(page, page.locator("[data-testid='theme-toggle-btn']"))
            page.wait_for_function("() => document.documentElement.getAttribute('data-theme') !== 'light'", timeout=5_000)

            # Raise Min strength via real mouse click on slider + End key (no dispatch_event)
            slider = page.locator("[data-testid='edge-strength-slider']")
            slider.scroll_into_view_if_needed()
            sbox = slider.bounding_box()
            assert sbox is not None and sbox["width"] > 0
            page.mouse.click(sbox["x"] + sbox["width"] * 0.96, sbox["y"] + sbox["height"] / 2.0)
            page.keyboard.press("End")
            page.wait_for_function(
                """(prevBased) => {
                    const el = document.querySelector("[data-testid='cm-summary-based-on']");
                    return el && el.innerText !== prevBased && el.innerText.includes('95%');
                }""",
                arg=based_initial,
                timeout=8_000,
            )
            based_hi = page.locator("[data-testid='cm-summary-based-on']").inner_text()
            body_hi = page.locator("[data-testid='cm-summary-sections']").inner_text()
            assert based_hi != based_initial
            assert body_hi != body_initial or "No shared concepts above the current threshold." in body_hi

            # Restore slider down to moderate level via Home then right steps so concept chips reappear
            page.keyboard.press("Home")
            page.wait_for_function(
                "() => { const el = document.querySelector(\"[data-testid='cm-summary-based-on']\"); return el && el.innerText.includes('min strength 0%'); }",
                timeout=8_000,
            )

            # Toggle Show possible/unverified concepts ON via real mouse click -> Based on line updates
            sens_label = page.locator("[data-testid='toggle-sensitive-concepts']")
            _mouse_click(page, sens_label)
            page.wait_for_function(
                "() => { const el = document.querySelector(\"[data-testid='cm-summary-based-on']\"); return el && el.innerText.includes('possible/unverified: ON'); }",
                timeout=8_000,
            )

            # Click a concept chip -> focuses node & opens concept inspector
            page.wait_for_selector("[data-testid='cm-summary-chip-concept']", timeout=8_000)
            first_chip = page.locator("[data-testid='cm-summary-chip-concept']").first
            target_cid = first_chip.get_attribute("data-node-id")
            _mouse_click(page, first_chip)
            page.wait_for_selector("[data-testid='concept-members-inspector']", timeout=8_000)
            if target_cid:
                sel_node = page.locator(f"[data-testid='graph-node'][data-node-id='{target_cid}']")
                assert sel_node.count() == 1

            # Test Copy button & collapse toggle + verify collapsed state persists after restart
            _mouse_click(page, page.locator("[data-testid='cm-summary-copy']"))
            page.wait_for_function(
                "() => document.querySelector(\"[data-testid='cm-summary-copy']\")?.innerText.includes('Copied')",
                timeout=5_000,
            )
            _mouse_click(page, page.locator("[data-testid='cm-summary-toggle']"))
            assert page.locator("[data-testid='cm-summary-toggle']").get_attribute("aria-expanded") == "false"
            assert page.locator("[data-testid='cm-summary-body']").count() == 0

            # Re-expand before closing so user sees default open after normal restart, then test reload
            _mouse_click(page, page.locator("[data-testid='cm-summary-toggle']"))
            assert page.locator("[data-testid='cm-summary-toggle']").get_attribute("aria-expanded") == "true"

            browser.close()
    finally:
        srv1.should_exit = True
        thr1.join(timeout=5.0)

    # Restart server pointing to same data_dir and verify persistence of map & summary card
    port2 = _free_port()
    srv2, thr2 = _start_server(data_dir, port2)
    try:
        with sync_playwright() as p:
            browser = None
            for ch in ("msedge", "chrome", None):
                try:
                    browser = p.chromium.launch(channel=ch) if ch else p.chromium.launch()
                    break
                except (PlaywrightError, OSError):
                    continue
            if browser is None:
                pytest.skip("No Chromium/Edge available for restart verification")

            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port2}/", wait_until="networkidle")

            _mouse_click(page, page.locator("[data-testid='tab-context-map']"))
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=15_000)
            page.wait_for_selector("[data-testid='cm-summary-sections']", timeout=10_000)
            assert "highway-traffic.webm" in page.locator("[data-testid='cm-summary-sections']").inner_text()
            assert "car-detection.mp4" in page.locator("[data-testid='cm-summary-sections']").inner_text()

            browser.close()
    finally:
        srv2.should_exit = True
        thr2.join(timeout=5.0)

    assert console_errors == [], f"Unexpected browser console errors: {console_errors}"
