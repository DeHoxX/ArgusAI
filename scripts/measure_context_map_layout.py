"""Test/dev helper measuring DOM layout readability metrics on Context Map graphs (before vs after v0.9.1).

Usage:
    uv run python scripts/measure_context_map_layout.py --phase before
    uv run python scripts/measure_context_map_layout.py --phase after
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "platform" / "libs"), str(REPO_ROOT / "platform")]

import httpx
import uvicorn
from argus_common.config import ArgusSettings
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright
from services.gateway.app import build_runtime, create_app

REAL_CLIPS = REPO_ROOT / "evals" / "real_clips"
OUT_DIR = REAL_CLIPS / "output"
DB_DIR = OUT_DIR / "cm_layout_db"
METRICS_JSON = OUT_DIR / "cm_layout_metrics.json"

SCENARIOS: dict[str, tuple[str, list[str]]] = {
    "2runs": (
        "2 runs (highway-traffic + tareno-media)",
        ["highway-traffic.webm", "tareno-media.mp4"],
    ),
    "3runs": (
        "3 runs (+ car-detection)",
        ["highway-traffic.webm", "tareno-media.mp4", "car-detection.mp4"],
    ),
    "4runs": (
        "4 runs (E2E Context Map set)",
        [
            "car-detection.mp4",
            "highway-traffic.webm",
            "8MP-4K-Dahua-SnapYT.App.mp4",
            "store-aisle-detection.mp4",
        ],
    ),
}

DOM_MEASURE_JS = """() => {
  const svg = document.querySelector("svg.ng-canvas-svg");
  if (!svg) return { error: "missing svg" };
  const svgRect = svg.getBoundingClientRect();

  const visibleShapes = [];
  for (const el of document.querySelectorAll("[data-testid='graph-node'] .ng-node-shape")) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity || "1") < 0.05) continue;
    const g = el.closest("[data-testid='graph-node']");
    const gcs = g ? getComputedStyle(g) : cs;
    if (gcs.display === "none" || parseFloat(gcs.opacity || "1") < 0.05) continue;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) continue;
    visibleShapes.push({
      id: g?.getAttribute("data-node-id") || "",
      kind: g?.getAttribute("data-node-kind") || "",
      rect: { left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height },
    });
  }

  let nodeOverlaps = 0;
  for (let i = 0; i < visibleShapes.length; i++) {
    const a = visibleShapes[i].rect;
    for (let j = i + 1; j < visibleShapes.length; j++) {
      const b = visibleShapes[j].rect;
      const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ox > 1.5 && oy > 1.5) nodeOverlaps++;
    }
  }

  let nodesOutsideViewport = 0;
  for (const s of visibleShapes) {
    const r = s.rect;
    if (r.left < svgRect.left - 2 || r.right > svgRect.right + 2 || r.top < svgRect.top - 2 || r.bottom > svgRect.bottom + 2) {
      nodesOutsideViewport++;
    }
  }

  const visibleLabels = [];
  for (const el of document.querySelectorAll("[data-testid='graph-node-label']")) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity || "1") < 0.05) continue;
    const txt = (el.textContent || "").trim();
    if (!txt) continue;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) continue;
    visibleLabels.push({
      text: txt,
      rect: { left: r.left, right: r.right, top: r.top, bottom: r.bottom },
    });
  }

  let visibleLabelOverlaps = 0;
  for (let i = 0; i < visibleLabels.length; i++) {
    const a = visibleLabels[i].rect;
    for (let j = i + 1; j < visibleLabels.length; j++) {
      const b = visibleLabels[j].rect;
      const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ox > 1.0 && oy > 1.0) visibleLabelOverlaps++;
    }
  }

  let edgesDrawn = 0;
  const edgeTypes = {};
  for (const el of document.querySelectorAll("path.ng-link-vis")) {
    const cs = getComputedStyle(el);
    const op = parseFloat(el.getAttribute("stroke-opacity") || cs.strokeOpacity || "1");
    if (cs.display === "none" || op <= 0.01) continue;
    edgesDrawn++;
    const rt = el.getAttribute("data-rel-type") || "edge";
    edgeTypes[rt] = (edgeTypes[rt] || 0) + 1;
  }

  const counterText = document.querySelector("[data-testid='edge-count-counter']")?.textContent || "";
  return {
    node_count: visibleShapes.length,
    node_overlaps: nodeOverlaps,
    visible_label_count: visibleLabels.length,
    visible_label_overlaps: visibleLabelOverlaps,
    edges_drawn: edgesDrawn,
    nodes_outside_viewport: nodesOutsideViewport,
    edge_types: edgeTypes,
    counter_text: counterText.trim(),
  };
}"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ensure_runs_and_maps(base_url: str) -> dict[str, str]:
    with httpx.Client(timeout=180.0) as client:
        existing_maps = client.get(f"{base_url}/api/v1/context-maps").json()
        map_by_name = {str(m["name"]): str(m["context_map_id"]) for m in existing_maps}
        if all(label in map_by_name for label, _ in SCENARIOS.values()):
            return {k: map_by_name[label] for k, (label, _) in SCENARIOS.items()}

        existing_runs = client.get(f"{base_url}/api/v1/runs").json()
        run_by_name = {str(r["source_name"]): str(r["run_id"]) for r in existing_runs}

        needed_files = sorted({fn for _, files in SCENARIOS.values() for fn in files})
        for fn in needed_files:
            if fn in run_by_name:
                continue
            clip_path = REAL_CLIPS / fn
            if not clip_path.exists():
                raise FileNotFoundError(f"Missing real clip: {clip_path}")
            print(f"[seed] analyzing {fn}...", flush=True)
            with clip_path.open("rb") as fh:
                up = client.post(
                    f"{base_url}/api/v1/videos/upload",
                    files={"file": (fn, fh, "application/octet-stream")},
                )
            up.raise_for_status()
            source_uri = up.json()["source_uri"]
            feed_id = f"bench-{Path(fn).stem[:18]}"
            resp = client.post(
                f"{base_url}/api/v1/jobs/analyze",
                json={
                    "feed_id": feed_id,
                    "name": fn,
                    "source_type": "file",
                    "source_uri": source_uri,
                },
            )
            resp.raise_for_status()
            job_data = resp.json()
            job_id = job_data["job_id"]
            run_id = job_data["run_id"]
            for _ in range(360):
                st = client.get(f"{base_url}/api/v1/jobs/{job_id}").json()
                if st.get("status") == "done":
                    run_by_name[fn] = run_id
                    break
                if st.get("status") == "failed":
                    raise RuntimeError(f"Run failed for {fn}: {st}")
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Run timed out for {fn}")

        existing_maps = client.get(f"{base_url}/api/v1/context-maps").json()
        map_by_name = {str(m["name"]): str(m["context_map_id"]) for m in existing_maps}
        map_ids: dict[str, str] = {}
        for key, (label, files) in SCENARIOS.items():
            if label in map_by_name:
                map_ids[key] = map_by_name[label]
                continue
            resp = client.post(
                f"{base_url}/api/v1/context-maps",
                json={"run_ids": [run_by_name[f] for f in files], "name": label},
            )
            resp.raise_for_status()
            map_ids[key] = resp.json()["context_map_id"]
        return map_ids


def measure_phase(phase: str, save_screenshots: bool = False) -> dict[str, Any]:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = ArgusSettings(local_data_dir=str(DB_DIR), vlm_enabled=False)
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=DB_DIR, settings=settings)
    app = create_app(rt)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thr = threading.Thread(target=srv.run, daemon=True)
    thr.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.1)

    results: dict[str, Any] = {}
    try:
        map_ids = _ensure_runs_and_maps(base_url)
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
                raise RuntimeError(f"No Chromium browser available: {last_err}")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            console_errors: list[str] = []
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.goto(f"{base_url}/", wait_until="networkidle")
            page.locator("[data-testid='tab-context-map']").click()
            page.wait_for_selector("[data-testid='context-map-builder']", timeout=10_000)

            def ensure_theme(target_theme: str) -> None:
                cur = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'dark'")
                if cur != target_theme:
                    page.get_by_test_id("theme-toggle-btn").click()
                    time.sleep(0.25)

            page.locator("[data-testid='cm-saved-select']").wait_for(state="visible", timeout=10_000)
            docs_dir = REPO_ROOT / "docs"
            for key, cm_id in map_ids.items():
                page.locator("[data-testid='cm-saved-select']").select_option(cm_id)
                time.sleep(0.4)
                page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=20_000)
                time.sleep(0.35)
                if phase == "after":
                    ensure_theme("dark")
                raw_m = page.evaluate(DOM_MEASURE_JS)
                results[key] = raw_m

                if phase == "after":
                    if save_screenshots and key in {"2runs", "3runs"}:
                        ng = page.locator("[data-testid='network-graph-clone']")
                        ng.scroll_into_view_if_needed()
                        ensure_theme("dark")
                        ng.screenshot(path=str(docs_dir / f"argus-v091-contextmap-{key}-clustered-dark.png"))
                        ensure_theme("light")
                        results[f"{key}_clustered_light"] = page.evaluate(DOM_MEASURE_JS)
                        ng.screenshot(path=str(docs_dir / f"argus-v091-contextmap-{key}-clustered-light.png"))
                        ensure_theme("dark")

                    sb_btn = page.locator("[data-testid='cm-layout-sidebyside']")
                    if sb_btn.count() > 0:
                        sb_btn.click()
                        page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=20_000)
                        time.sleep(0.35)
                        ensure_theme("dark")
                        results[f"{key}_sidebyside"] = page.evaluate(DOM_MEASURE_JS)
                        if save_screenshots and key in {"2runs", "3runs"}:
                            ng = page.locator("[data-testid='network-graph-clone']")
                            ng.scroll_into_view_if_needed()
                            ensure_theme("dark")
                            ng.screenshot(path=str(docs_dir / f"argus-v091-contextmap-{key}-sidebyside-dark.png"))
                            ensure_theme("light")
                            results[f"{key}_sidebyside_light"] = page.evaluate(DOM_MEASURE_JS)
                            ng.screenshot(path=str(docs_dir / f"argus-v091-contextmap-{key}-sidebyside-light.png"))
                            ensure_theme("dark")
                        page.locator("[data-testid='cm-layout-clustered']").click()
                        page.wait_for_selector("svg.ng-canvas-svg[data-layout-settled='true']", timeout=20_000)
                        time.sleep(0.25)

            results["_console_errors"] = console_errors
            browser.close()
    finally:
        srv.should_exit = True
        thr.join(timeout=8)

    existing: dict[str, Any] = {}
    if METRICS_JSON.exists():
        existing = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    existing[phase] = results
    METRICS_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["before", "after"], required=True)
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()
    out = measure_phase(args.phase, save_screenshots=bool(args.screenshots))
    print(json.dumps({args.phase: out}, indent=2))


if __name__ == "__main__":
    main()
