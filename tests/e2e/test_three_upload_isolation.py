"""Regression E2E tests for 3 sequential video uploads, run isolation, run deletion, and restart persistence."""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig, ZonePolygon
from playwright.sync_api import sync_playwright
from services.gateway.app import build_runtime, create_app, run_feed_pipeline

from evals.fixtures.sample_video import generate_eval_clip, generate_synthetic_warehouse_mp4

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_CLIPS_DIR = REPO_ROOT / "evals" / "real_clips"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pick_three_clips(tmp_path: Path) -> list[Path]:
    """Use 3 distinct real clips if present locally, otherwise generate 3 distinct synthetic fixtures."""
    candidates = [
        REAL_CLIPS_DIR / "8MP-4K-Dahua-SnapYT.App.mp4",
        REAL_CLIPS_DIR / "vidssave.com Example of Hi-Definition Video Surveillance of a Factory Floor - by CCTVDOC.COM 1080P.mp4",
        REAL_CLIPS_DIR / "tareno-media.mp4",
    ]
    if all(p.exists() for p in candidates):
        return candidates
    fallback: list[Path] = []
    for name, clip_id in (
        ("clip_warehouse.mp4", "eval-synth-wh-01"),
        ("clip_retail.mp4", "eval-synth-retail-01"),
        ("clip_safe.mp4", "eval-synth-safe-01"),
    ):
        dest = tmp_path / name
        generate_eval_clip(clip_id, dest, num_frames=18)
        fallback.append(dest)
    return fallback


def _start_server(data_dir: Path, *, legacy_mode: bool = False, seed_demo: bool = False) -> tuple[uvicorn.Server, threading.Thread, int]:
    settings = ArgusSettings(
        ARGUS_DEVICE="cpu",
        ARGUS_LEGACY_AGENT_MODE=legacy_mode,
        ARGUS_VLM_PROVIDER="none",
    )
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=data_dir, settings=settings)
    if seed_demo:
        # Simulate pre-existing demo/legacy data in DB from prior sessions
        site = SiteConfig(site_id="site-wh-demo", name="Demo Distribution Center")
        rt.store.upsert_site(site)
        demo_mp4 = data_dir / "demo_seed.mp4"
        generate_synthetic_warehouse_mp4(demo_mp4, num_frames=16)
        old_settings = rt.settings.model_copy(update={"legacy_agent_mode": True, "allow_heuristic_fallback": True})
        rt.settings = old_settings
        feed = FeedConfig(
            feed_id="demo-legacy-feed",
            site_id=site.site_id,
            name="Legacy Demo Dock",
            source_type="file",
            source_uri=str(demo_mp4),
            target_fps=5.0,
            zones=[
                ZonePolygon(
                    zone_id="z-demo",
                    name="Demo Restricted",
                    polygon_norm=[[0.3, 0.25], [0.75, 0.25], [0.75, 0.85], [0.3, 0.85]],
                )
            ],
        )
        rt.store.upsert_feed(feed)
        run_feed_pipeline(rt, site, feed, is_demo=True)
        rt.settings = settings

    app = create_app(rt)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)
    return server, thread, port


def test_three_sequential_uploads_isolated_and_persist_across_restart(tmp_path: Path) -> None:
    if not (REPO_ROOT / "platform" / "ui" / "dist").exists():
        pytest.skip("UI dist not built")

    clips = _pick_three_clips(tmp_path)
    data_dir = tmp_path / "argus_persistent_data"
    # Deliberately test when server has legacy_agent_mode=True AND pre-seeded demo data in DB
    # to ensure user Upload/Analyze still executes the real run_id-isolated flow with zero leakage.
    server, thread, port = _start_server(data_dir, legacy_mode=True, seed_demo=True)

    observed_runs: list[dict] = []
    console_errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.get_by_test_id("auth-username").fill("admin")
            page.get_by_test_id("auth-password").fill("AdminPass123!")
            page.get_by_test_id("auth-submit").click()
            page.get_by_text("Choose or Upload a Video").wait_for(timeout=15000)

            # Before any user upload, default nav graph MUST be (0), NOT legacy/demo 400!
            initial_nav = page.locator("button.tab", has_text="Network Graph").inner_text()
            assert initial_nav == "Network Graph (0)", f"Leaked demo/legacy nodes on startup: {initial_nav}"

            for idx, clip in enumerate(clips, start=1):
                if idx > 1:
                    page.get_by_role("button", name="Analyze Video").first.click()
                    step1 = page.locator("button.step-pill", has_text="1. Upload or Choose Video")
                    if step1.count() > 0:
                        step1.click()

                page.locator("input[type='file']").set_input_files(str(clip))
                page.wait_for_function(
                    "() => { const el = document.querySelector(\"input[placeholder='Path to .mp4 / .avi video']\"); return el && el.value.includes('uploads'); }",
                    timeout=15000,
                )
                page.locator("button[type='submit']", has_text="Analyze Video").click()

                # Must finish and auto-open Step 3 Results (NEVER 'No video analysis run yet')
                page.get_by_text("Annotated Video Playback").wait_for(timeout=180000)
                assert page.get_by_text("No video analysis run yet").count() == 0

                run_select = page.get_by_test_id("run-selector")
                active_run_id = run_select.input_value()
                assert active_run_id.startswith("run-")
                assert active_run_id not in {r["run_id"] for r in observed_runs}

                # Capture nav count and verify Graph tab matches exact run entity count
                nav_text = page.locator("button.tab", has_text="Network Graph").inner_text()
                m = re.search(r"Network Graph \((\d+)\)", nav_text)
                assert m is not None
                nav_count = int(m.group(1))
                assert nav_count < 40, f"Unexpectedly high node count suggesting global leak: {nav_count}"

                page.screenshot(path=str(REPO_ROOT / "docs" / f"argus-v041-clip{idx}-results.png"), full_page=True)

                page.locator("button.tab", has_text="Network Graph").click()
                page.locator("[data-testid='graph-node']").first.wait_for(timeout=8000)
                rendered_nodes = page.locator("[data-testid='graph-node']").count()
                assert rendered_nodes == nav_count, f"SVG nodes {rendered_nodes} != nav count {nav_count}"
                page.screenshot(path=str(REPO_ROOT / "docs" / f"argus-v041-clip{idx}-graph.png"), full_page=True)

                node_ids = [
                    page.locator("[data-testid='graph-node']").nth(k).get_attribute("data-node-id") or ""
                    for k in range(rendered_nodes)
                ]
                assert all(active_run_id in nid or nid.startswith("run:") is False for nid in node_ids)
                # Ensure zero legacy forklift/ppe/fire demo nodes
                joined = json.dumps(node_ids).lower()
                for forbidden in ("forklift", "ppe", "fire_detected", "demo-legacy-feed"):
                    assert forbidden not in joined

                page.locator("button.tab", has_text="Analyze Video").click()
                summary_box = page.get_by_test_id("timeline-summary-card").inner_text()

                observed_runs.append(
                    {
                        "run_id": active_run_id,
                        "clip": clip.name,
                        "nav_count": nav_count,
                        "node_ids": node_ids,
                        "summary": summary_box,
                    }
                )
            print("OBSERVED_3_CLIPS_SUMMARY:", json.dumps(observed_runs, indent=2))

            # Switch back to run 1 in the selector and confirm graph swaps to run 1's exact nodes
            first_run = observed_runs[0]
            page.locator("button.tab", has_text="Analyze Video").click()
            page.get_by_test_id("run-selector").select_option(first_run["run_id"])
            page.wait_for_timeout(400)
            nav_after_switch = page.locator("button.tab", has_text="Network Graph").inner_text()
            assert nav_after_switch == f"Network Graph ({first_run['nav_count']})"

            # Delete run 2 cleanly
            second_run = observed_runs[1]
            page.get_by_test_id("run-selector").select_option(second_run["run_id"])
            page.wait_for_timeout(300)
            page.get_by_test_id("delete-run-btn").click()
            page.wait_for_timeout(500)
            remaining_options = page.get_by_test_id("run-selector").inner_text()
            assert second_run["run_id"] not in remaining_options
            assert first_run["run_id"] in remaining_options
            assert observed_runs[2]["run_id"] in remaining_options

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert not console_errors, f"Browser console errors occurred: {console_errors}"

    # Restart server cleanly against SAME data_dir and verify remaining 2 runs are still listed and loadable
    server2, thread2, port2 = _start_server(data_dir, legacy_mode=False, seed_demo=False)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            page.goto(f"http://127.0.0.1:{port2}/", wait_until="networkidle")
            page.get_by_test_id("auth-username").fill("admin")
            page.get_by_test_id("auth-password").fill("AdminPass123!")
            page.get_by_test_id("auth-submit").click()
            page.locator("button.step-pill", has_text="3. Results").wait_for(timeout=15000)
            page.locator("button.step-pill", has_text="3. Results").click()
            page.get_by_test_id("run-selector").wait_for(timeout=15000)
            options_text = page.get_by_test_id("run-selector").inner_text()
            assert observed_runs[0]["run_id"] in options_text
            assert observed_runs[2]["run_id"] in options_text
            assert observed_runs[1]["run_id"] not in options_text
            page.get_by_test_id("run-selector").select_option(observed_runs[0]["run_id"])
            expected_nav = f"Network Graph ({observed_runs[0]['nav_count']})"
            page.locator("button.tab", has_text=expected_nav).wait_for(timeout=10000)
            assert page.locator("button.tab", has_text="Network Graph").inner_text() == expected_nav
            browser.close()
    finally:
        server2.should_exit = True
        thread2.join(timeout=5)
