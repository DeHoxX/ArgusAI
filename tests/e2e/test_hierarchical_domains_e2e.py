"""Playwright E2E tests for hierarchical domain specialization across user + real CC0 clips."""

from __future__ import annotations

import re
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


def _upload_and_wait(page, clip_path: Path, timeout_ms: int = 300_000) -> str:
    """Upload a video clip via real UI Step 1 and wait for Step 3 domain results."""
    another_btn = page.get_by_role("button", name="+ Analyze Another Video")
    if another_btn.count() > 0 and another_btn.first.is_visible():
        another_btn.first.click()
    else:
        page.locator("button.tab", has_text="Analyze Video").click()
        step1 = page.locator("button.step-pill", has_text="1. Upload or Choose Video")
        if step1.count() > 0:
            step1.click()

    page.wait_for_selector("input[type='file']")
    page.locator("input[type='file']").set_input_files(str(clip_path))
    page.wait_for_function(
        "() => { const el = document.querySelector(\"input[placeholder='Path to .mp4 / .avi video']\"); return el && el.value.includes('uploads'); }",
        timeout=20_000,
    )
    page.locator("button[type='submit']", has_text="Analyze Video").click()

    # Wait until Step 3 Domain header renders cleanly
    page.wait_for_selector("[data-testid='domain-header-card']", timeout=timeout_ms)
    page.wait_for_selector("[data-testid='agent-report-section']", timeout=15_000)
    return page.locator("[data-testid='run-selector']").input_value()


def test_hierarchical_domains_real_ui_and_screenshots(tmp_path: Path) -> None:
    required_real = [
        REAL_CLIPS / "8MP-4K-Dahua-SnapYT.App.mp4",
        REAL_CLIPS / "vidssave.com Example of Hi-Definition Video Surveillance of a Factory Floor - by CCTVDOC.COM 1080P.mp4",
        REAL_CLIPS / "tareno-media.mp4",
        REAL_CLIPS / "highway-traffic.webm",
        REAL_CLIPS / "nsf-basketball-game.webm",
    ]
    if not all(p.exists() for p in required_real):
        pytest.skip("Real clips in evals/real_clips/ not all present locally")

    settings = ArgusSettings(ARGUS_DEVICE="cpu", ARGUS_LEGACY_AGENT_MODE=False, ARGUS_VLM_PROVIDER="none")
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "e2e_dom_data", settings=settings)
    app = create_app(rt)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)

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

            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")

            page.fill("[data-testid='auth-username']", "domain_admin")
            page.fill("[data-testid='auth-password']", "ArgusDomain!2026")
            page.click("[data-testid='auth-submit']")
            page.wait_for_selector("[data-testid='vlm-status-pill']")

            # Clean nav check
            nav_txt = page.inner_text("header.topbar").lower()
            for hidden_word in ("alerts", "catalog", "sankey", "agents"):
                assert hidden_word not in nav_txt

            # 1. Driveway IR clip
            r1 = _upload_and_wait(page, required_real[0])
            hdr1 = page.locator("[data-testid='domain-header-card']").inner_text().lower()
            assert "home & residential" in hdr1 or "general" in hdr1
            assert page.locator("[data-testid='domain-reasons-list'] li").count() >= 2
            rep1 = page.locator("[data-testid='agent-report-section']").inner_text().lower()
            assert "skipped: needs vlm" in rep1
            assert "mock" not in page.inner_text("body").lower()
            page.screenshot(path=str(DOCS_DIR / "argus-v05-driveway.png"), full_page=True)

            # 2. Factory floor -> override to manufacturing_industrial > packaging & verify re-run audit
            r2 = _upload_and_wait(page, required_real[1])
            assert r2 != r1
            page.select_option("[data-testid='override-domain-select']", "manufacturing_industrial")
            page.select_option("[data-testid='override-subtype-select']", "packaging")
            page.click("[data-testid='rerun-domain-btn']")
            page.wait_for_selector("[data-testid='domain-override-badge']", timeout=120_000)
            hdr2 = page.locator("[data-testid='domain-header-card']").inner_text().lower()
            assert "manufacturing" in hdr2 and "packaging" in hdr2
            rep2 = page.locator("[data-testid='agent-report-section']").inner_text().lower()
            assert "ppe" in rep2 and "skipped: needs" in rep2
            # Verify warehouse custom forklift agent is NOT inside ran agents
            assert page.locator("[data-testid='agent-ran-warehouse-forklift-safety-custom']").count() == 0
            page.screenshot(path=str(DOCS_DIR / "argus-v05-factory-override.png"), full_page=True)

            # 3. Office open_office clip
            r3 = _upload_and_wait(page, required_real[2])
            assert r3 not in (r1, r2)
            hdr3 = page.locator("[data-testid='domain-header-card']").inner_text().lower()
            assert "office" in hdr3
            if page.locator("[data-testid='dynamic-edge-legend']").count() > 0:
                legend_txt = page.locator("[data-testid='dynamic-edge-legend']").inner_text()
                assert len(legend_txt.strip()) > 0
            page.screenshot(path=str(DOCS_DIR / "argus-v05-office.png"), full_page=True)

            # 4. Traffic highway clip (Wikimedia CC0-1.0)
            _upload_and_wait(page, required_real[3])
            hdr4 = page.locator("[data-testid='domain-header-card']").inner_text().lower()
            assert "traffic" in hdr4
            rep4 = page.locator("[data-testid='agent-report-section']").inner_text().lower()
            assert "directional vehicle count" in rep4
            page.screenshot(path=str(DOCS_DIR / "argus-v05-traffic.png"), full_page=True)

            # 5. Sports basketball clip (Wikimedia CC0-1.0)
            _upload_and_wait(page, required_real[4])
            hdr5 = page.locator("[data-testid='domain-header-card']").inner_text().lower()
            assert "sports" in hdr5
            rep5 = page.locator("[data-testid='agent-report-section']").inner_text().lower()
            assert "jersey color team grouping" in rep5
            assert "scoreboard ocr reader" in rep5 and "skipped: needs" in rep5
            page.screenshot(path=str(DOCS_DIR / "argus-v05-sports.png"), full_page=True)

            # Verify Graph tab shows ONLY current run's nodes (not accumulated) & Advanced view works off topbar
            nav_graph_btn = page.locator("header.topbar button", has_text="Network Graph").inner_text()
            m = re.search(r"Network Graph \((\d+)\)", nav_graph_btn)
            assert m is not None
            nav_count = int(m.group(1))
            page.locator("header.topbar button", has_text="Network Graph").click()
            page.locator("[data-testid='graph-node']").first.wait_for(timeout=10_000)
            svg_nodes = page.locator("[data-testid='graph-node']").count()
            assert svg_nodes == nav_count and svg_nodes < 120

            page.click("[data-testid='advanced-registry-btn']")
            page.wait_for_selector("[data-testid='advanced-registry-view']")
            adv_txt = page.locator("[data-testid='advanced-registry-view']").inner_text()
            assert "Domains: 16" in adv_txt

            assert len(console_errors) == 0, f"Browser console errors: {console_errors}"
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
