"""Automated acceptance test on user's real night-IR grayscale Dahua driveway clip."""

from __future__ import annotations

import json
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

REPO_ROOT = Path(__file__).resolve().parents[2]
DAHUA_CLIP = REPO_ROOT / "evals" / "real_clips" / "8MP-4K-Dahua-SnapYT.App.mp4"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_dahua_ir_real_clip_end_to_end(tmp_path: Path) -> None:
    if not DAHUA_CLIP.exists():
        pytest.skip("User night-IR Dahua test clip not present in gitignored evals/real_clips/")
    if not (REPO_ROOT / "models_cache" / "yolox_s.onnx").exists():
        pytest.skip("yolox_s.onnx not present in models_cache/")
    ui_dist = REPO_ROOT / "platform" / "ui" / "dist"
    if not ui_dist.exists():
        pytest.skip("UI dist not built")

    # Strict default Analysis-Only settings (zero heuristics, zero legacy agents, no VLM)
    settings = ArgusSettings()
    assert settings.legacy_agent_mode is False
    assert settings.vlm_provider == "none"

    rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "dahua_data", settings=settings)
    site = SiteConfig(site_id="site-driveway", name="Driveway")
    rt.store.upsert_site(site)
    feed = FeedConfig(
        feed_id="cam-dahua-ir",
        site_id=site.site_id,
        name="Dahua Night IR Driveway",
        source_type="file",
        source_uri=str(DAHUA_CLIP),
        target_fps=10.0,
        zones=[],
    )
    rt.store.upsert_feed(feed)
    res = run_feed_pipeline(rt, site, feed)
    run_id = res["run_id"]

    # Backend acceptance assertions
    assert res["mode"] == "analysis_only"
    assert res["is_grayscale_ir"] is True
    assert res["active_detector_model"] == "yolox-s-coco"
    assert res["vlm_mode"] == "none"
    tracks = res["tracks"]
    persons = [t for t in tracks if t["label"] == "person"]
    cars = [t for t in tracks if t["label"] in {"car", "truck", "bus"}]
    assert 1 <= len(persons) <= 3, f"Expected moving person property within sanity range [1..3], got: {persons}"
    assert 1 <= len(cars) <= 3, f"Expected stationary vehicle property within sanity range [1..3], got: {cars}"
    assert any(not c["is_moving"] for c in cars), "Expected at least one stationary vehicle"
    assert any(p["is_moving"] for p in persons), "Expected at least one moving person"

    sub = rt.graph_store.query_subgraph(run_id=run_id, limit=100)
    nodes = sub["nodes"]
    edges = sub["edges"]
    assert 2 <= len(nodes) <= 10
    assert all(n["node_kind"] != "Event" for n in nodes)
    entity_ids = {n["node_id"] for n in nodes if n["node_kind"] == "Entity"}
    connected_entities = {e["src_id"] for e in edges if e["src_id"] in entity_ids} | {
        e["dst_id"] for e in edges if e["dst_id"] in entity_ids
    }
    assert len(connected_entities) >= 2, "Expected connected components linking tracked actors"

    serialized = json.dumps({"res": res, "sub": sub}).lower()
    for forbidden in ("forklift", "trailer", "ppe_violation", "ppe_vest", "fire_detected", "zone_intrusion", "incident_verified", "mock"):
        assert forbidden not in serialized, f"Forbidden output leaked: {forbidden}"

    rel_types = {e["rel_type"] for e in edges}
    assert "NEAR" in rel_types
    assert any(r in rel_types for r in ("MOVES_TOWARD", "STAYS_NEAR", "MOVES_AWAY", "ENTERS_FRAME", "LEAVES_FRAME"))
    for e in edges:
        assert len(e["basis"]) >= 5

    # Verify Gateway API & Playwright Browser UI live on this run
    app = create_app(rt)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(40):
            if server.started:
                break
            time.sleep(0.1)

        with sync_playwright() as p:
            browser = None
            for ch in ("msedge", "chrome", None):
                try:
                    browser = p.chromium.launch(channel=ch) if ch else p.chromium.launch()
                    break
                except PlaywrightError:
                    continue
            if browser is None:
                pytest.skip("No Chromium/Edge available")

            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.fill("[data-testid='auth-username']", "dahua_admin")
            page.fill("[data-testid='auth-password']", "NightIrPass!2026")
            page.click("[data-testid='auth-submit']")

            page.wait_for_selector("[data-testid='vlm-status-pill']")
            assert "mock" not in page.inner_text("body").lower()
            nav_txt = page.inner_text("header.topbar").lower()
            for tab_bad in ("alerts", "catalog", "sankey", "agents"):
                assert tab_bad not in nav_txt

            page.get_by_role("button", name="View Latest Results").first.click()
            page.wait_for_selector("[data-testid='annotated-results-video']")
            vid_state = page.evaluate(
                """async () => {
                    const v = document.querySelector("[data-testid='annotated-results-video']");
                    await new Promise((resolve) => {
                        if (v.readyState >= 2) return resolve(true);
                        v.addEventListener('loadeddata', () => resolve(true), { once: true });
                        setTimeout(() => resolve(false), 6000);
                    });
                    v.currentTime = 2.0;
                    await new Promise((r) => setTimeout(r, 300));
                    return { readyState: v.readyState, videoWidth: v.videoWidth, videoHeight: v.videoHeight, duration: v.duration };
                }"""
            )
            assert vid_state["videoWidth"] >= 320
            assert vid_state["videoHeight"] >= 240
            assert vid_state["duration"] > 5.0

            # Test synchronized slider & click Person-1 node for flash card
            page.locator("[data-testid='sync-time-slider']").fill("3.5")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(REPO_ROOT / "docs" / "argus-v04-dahua-results.png"), full_page=False)

            page.locator("button.tab", has_text="Network Graph").first.click()
            page.wait_for_selector(".ng-nodes circle")
            page.wait_for_timeout(1200)
            # Click Person-1 node circle by finding label or first circle
            page.locator(".ng-nodes circle").first.click(force=True)
            page.wait_for_selector("[data-testid='entity-flash-card']")
            card_txt = page.inner_text("[data-testid='entity-flash-card']").lower()
            assert "person" in card_txt or "car" in card_txt or "frame" in card_txt
            assert "direct connections" in card_txt
            page.screenshot(path=str(REPO_ROOT / "docs" / "argus-v04-dahua-graph.png"), full_page=False)
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
