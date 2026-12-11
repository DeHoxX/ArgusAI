"""Real-UI Playwright E2E test for v0.7.0 Cross-Video Context Map (fresh DB, restart, delete, themes)."""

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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _upload_and_wait(page, clip_path: Path, timeout_ms: int = 240_000) -> str:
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
        timeout=25_000,
    )
    page.locator("button[type='submit']", has_text="Analyze Video").click()
    page.wait_for_selector("[data-testid='domain-header-card']", timeout=timeout_ms)
    return page.locator("[data-testid='run-selector']").input_value()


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


def test_context_map_real_ui_four_clips_restart_and_delete(tmp_path: Path) -> None:
    clips = [
        REAL_CLIPS / "car-detection.mp4",
        REAL_CLIPS / "highway-traffic.webm",
        REAL_CLIPS / "8MP-4K-Dahua-SnapYT.App.mp4",
        REAL_CLIPS / "store-aisle-detection.mp4",
    ]
    if not all(p.exists() for p in clips):
        pytest.skip("Required real clips missing in evals/real_clips/")

    data_dir = tmp_path / "e2e_cm_data"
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

            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port1}/", wait_until="networkidle")

            # Upload 4 real clips (2 road/vehicle + 2 person/other)
            run_ids: list[str] = []
            for cp in clips:
                run_ids.append(_upload_and_wait(page, cp))
            assert len(set(run_ids)) == 4

            # Open Context Map tab & verify all 4 runs appear
            page.locator("[data-testid='tab-context-map']").click()
            page.wait_for_selector("[data-testid='context-map-builder']", timeout=10_000)

            page.get_by_role("button", name="Select All (4)").click()
            page.locator("[data-testid='cm-name-input']").fill("E2E Four Clips Map")
            page.locator("[data-testid='build-context-map-btn']").click()

            # Wait for rendered structured Context Map (Videos + Class-Groups + Concepts; Entities collapsed by default)
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=20_000)
            video_count = page.locator("[data-testid='graph-node'][data-node-kind='Video']").count()
            assert video_count == 4
            assert page.locator("[data-testid='graph-node'][data-node-kind='Group']").count() >= 2
            assert page.locator("[data-testid='graph-node'][data-node-kind='Entity']").count() == 0
            assert page.locator("[data-testid='graph-node'][data-node-kind='Concept']").count() >= 1
            assert page.locator("path.ng-link-vis").count() <= 40
            assert page.locator("path.ng-link-vis[data-rel-type='APPEARED_IN']").count() == 0

            # Legend panel is visible, lists all 4 run swatches, and toggles cleanly
            page.locator("[data-testid='cm-legend-panel']").wait_for(state="visible", timeout=5_000)
            assert page.locator("[data-testid='legend-run-colors']").inner_text() != ""
            page.locator("[data-testid='cm-legend-toggle']").click()
            assert page.locator("[data-testid='cm-legend-panel']").count() == 0
            page.locator("[data-testid='cm-legend-toggle']").click()
            page.locator("[data-testid='cm-legend-panel']").wait_for(state="visible", timeout=5_000)

            # Both layouts (Clustered and Side by side) settle cleanly
            page.locator("[data-testid='cm-layout-sidebyside']").click()
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=15_000)
            assert page.locator("[data-testid='graph-node'][data-node-kind='Video']").count() == 4
            page.locator("[data-testid='cm-layout-clustered']").click()
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=15_000)

            # Expand and collapse a Class-Group node with real mouse clicks + verify selection dimming (~15%)
            first_group_shape = page.locator("[data-testid='graph-node'][data-node-kind='Group'] .ng-node-shape").first
            first_group_shape.scroll_into_view_if_needed()
            box_g = first_group_shape.bounding_box()
            assert box_g is not None and box_g["width"] > 0
            page.mouse.click(box_g["x"] + box_g["width"] / 2.0, box_g["y"] + box_g["height"] / 2.0)
            page.wait_for_selector("[data-testid='group-members-inspector']", timeout=8_000)
            assert page.locator("[data-testid='graph-node'][data-node-kind='Entity']").count() >= 1
            dimmed_nodes = page.evaluate(
                "() => Array.from(document.querySelectorAll(\"[data-testid='graph-node']\")).filter(el => parseFloat(getComputedStyle(el).opacity) <= 0.2).length"
            )
            assert dimmed_nodes >= 1, "Expected unconnected nodes dimmed to ~15% when a node is selected"

            # Click expanded group hub again to collapse
            first_group_id = page.locator("[data-testid='graph-node'][data-node-kind='Group']").first.get_attribute("data-node-id")
            hub_shape = page.locator(f"[data-testid='graph-node'][data-node-id='{first_group_id}'] .ng-node-shape")
            hub_shape.scroll_into_view_if_needed()
            box_h = hub_shape.bounding_box()
            assert box_h is not None
            page.mouse.click(box_h["x"] + box_h["width"] / 2.0, box_h["y"] + box_h["height"] / 2.0)
            page.wait_for_function("() => document.querySelectorAll(\"[data-testid='graph-node'][data-node-kind='Entity']\").length === 0", timeout=8_000)

            # Expand all entities toggle reveals individual entity nodes cleanly
            page.locator("[data-testid='cm-expand-all-toggle']").click()
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=15_000)
            assert page.locator("[data-testid='graph-node'][data-node-kind='Entity']").count() >= 4

            # Toggle sensitive concepts defaults OFF
            sens_cb = page.locator("[data-testid='toggle-sensitive-concepts'] input")
            assert not sens_cb.is_checked()

            # Shared Vehicle Passing / Roadway / Person concept links clips
            concept_labels = [t for t in page.locator("[data-testid='graph-node-label']").all_text_contents() if t]
            assert any("Vehicle" in lbl or "Roadway" in lbl or "Person" in lbl for lbl in concept_labels)

            # Click Vehicle Passing (or first Concept) node using real mouse coordinates once D3 layout settles
            page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=15_000)
            first_concept_shape = page.locator("[data-testid='graph-node'][data-node-kind='Concept'] .ng-node-shape").first
            first_concept_shape.scroll_into_view_if_needed()
            box_c = first_concept_shape.bounding_box()
            assert box_c is not None and box_c["width"] > 0 and box_c["height"] > 0
            page.mouse.click(box_c["x"] + box_c["width"] / 2.0, box_c["y"] + box_c["height"] / 2.0)
            page.wait_for_selector("[data-testid='concept-members-inspector']", timeout=8_000)
            members_text = page.locator("[data-testid='concept-members-inspector']").inner_text()
            assert "%" in members_text and "Why:" in members_text

            # Reset focus and verify confidence slider changes visible edge count
            page.locator("[data-testid='full-network-btn']").click()
            counter_before = page.locator("[data-testid='edge-count-counter']").inner_text()
            slider = page.locator("[data-testid='edge-strength-slider']")
            slider.fill("95")
            slider.dispatch_event("change")
            counter_high = page.locator("[data-testid='edge-count-counter']").inner_text()
            slider.fill("40")
            slider.dispatch_event("change")
            counter_low = page.locator("[data-testid='edge-count-counter']").inner_text()
            assert counter_high != counter_low or counter_before != counter_low

            # Click a cross-run Entity<->Entity link in DOM or inspect cross-run edge popover
            cross_edge_id = page.evaluate("""async (cmId) => {
                const maps = await (await fetch('/api/v1/context-maps')).json();
                const id = cmId || maps[0]?.context_map_id;
                const g = await (await fetch(`/api/v1/context-maps/${id}/graph?min_confidence=0.4`)).json();
                const ce = (g.edges || []).find(e => e.is_cross_run && e.evidence && e.evidence.clip_uri_b);
                return ce ? ce.edge_id : null;
            }""", None)
            if cross_edge_id:
                # Click entity node involved & verify cross-run evidence popover can open via UI connection list
                src_entity = page.evaluate("""async () => {
                    const maps = await (await fetch('/api/v1/context-maps')).json();
                    const g = await (await fetch(`/api/v1/context-maps/${maps[0].context_map_id}/graph?min_confidence=0.4`)).json();
                    const ce = (g.edges || []).find(e => e.is_cross_run && e.evidence && e.evidence.clip_uri_b);
                    return ce ? ce.src_id : null;
                }""")
                page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=15_000)
                ent_shape = page.locator(f"[data-testid='graph-node'][data-node-id='{src_entity}'] .ng-node-shape")
                ent_shape.scroll_into_view_if_needed()
                box_e = ent_shape.bounding_box()
                assert box_e is not None and box_e["width"] > 0 and box_e["height"] > 0
                page.mouse.click(box_e["x"] + box_e["width"] / 2.0, box_e["y"] + box_e["height"] / 2.0)
                page.wait_for_selector(".ng-conn-row[data-cross-run='true']", timeout=8_000)
                page.locator(".ng-conn-row[data-cross-run='true']").first.click()
                page.wait_for_selector("[data-testid='cross-edge-component-table']", timeout=8_000)
                page.wait_for_selector("[data-testid='evidence-video-a']", timeout=8_000)
                page.wait_for_selector("[data-testid='evidence-video-b']", timeout=8_000)
                src_a = page.locator("[data-testid='evidence-video-a']").get_attribute("src") or ""
                src_b = page.locator("[data-testid='evidence-video-b']").get_attribute("src") or ""
                assert "/api/v1/evidence/clips" in src_a
                assert "/api/v1/evidence/clips" in src_b

            # Toggle Light & Dark themes
            initial_theme = page.locator("html").get_attribute("data-theme") or "dark"
            other_theme = "light" if initial_theme == "dark" else "dark"
            page.locator("[data-testid='theme-toggle-btn']").click()
            assert page.locator("html").get_attribute("data-theme") == other_theme
            page.locator("[data-testid='theme-toggle-btn']").click()
            assert page.locator("html").get_attribute("data-theme") == initial_theme

            # Verify zero prohibited words in rendered body
            body_text = page.locator("body").inner_text().lower()
            for banned in ("mock vlm", "same person across", "same vehicle confirmed", "alert!", "threat detected"):
                assert banned not in body_text

            browser.close()
    finally:
        srv1.should_exit = True
        thr1.join(timeout=5.0)

    # Restart server pointing to the same data_dir and verify persistence + delete behavior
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
                pytest.skip("No Chromium/Edge available for restart check")

            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port2}/", wait_until="networkidle")

            page.locator("[data-testid='tab-context-map']").click()
            page.wait_for_selector("[data-testid='cm-saved-select']", timeout=10_000)
            assert page.locator("[data-testid='graph-node'][data-node-kind='Video']").count() == 4

            # Deleting map preserves all 4 runs
            page.locator("[data-testid='delete-context-map-btn']").click()
            page.wait_for_selector("[data-testid='cm-empty-state']", timeout=8_000)
            assert len(page.locator(".cm-run-check").all()) == 4

            # Rebuild map, then delete one participating run -> map becomes outdated
            page.get_by_role("button", name="Select All (4)").click()
            page.locator("[data-testid='build-context-map-btn']").click()
            page.wait_for_selector("[data-testid='cm-saved-select']", timeout=20_000)

            page.locator("button.tab", has_text="Network Graph").click()
            page.get_by_role("button", name="Delete Run").click()
            time.sleep(0.6)
            page.locator("[data-testid='tab-context-map']").click()
            page.wait_for_selector("[data-testid='cm-outdated-banner']", timeout=10_000)
            banner_txt = page.locator("[data-testid='cm-outdated-banner']").inner_text()
            assert "deleted" in banner_txt.lower() and "outdated" in banner_txt.lower()

            browser.close()
    finally:
        srv2.should_exit = True
        thr2.join(timeout=5.0)

    assert console_errors == [], f"Console errors observed: {console_errors}"
