"""Phase 1 end-to-end demo runner: 1 industry, ~10 agents, 5 synthetic feeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "platform" / "libs"))
sys.path.insert(0, str(REPO_ROOT / "platform"))

from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig, ZonePolygon
from services.gateway.app import build_runtime, create_app, run_feed_pipeline

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4


def run_demo(data_dir: Path | None = None, serve: bool = False) -> dict[str, object]:
    """Generate 5 synthetic warehouse feeds and run the full Phase 1 pipeline."""
    settings = ArgusSettings(
        ARGUS_DEVICE="cpu",
        ARGUS_VLM_PROVIDER="mock",
        ARGUS_LEGACY_AGENT_MODE=True,
        ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
        ARGUS_DISABLE_ONNX_FOR_TESTS=True,
    )
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=data_dir, settings=settings)

    site = SiteConfig(site_id="site-wh-demo", name="Demo Distribution Center")
    rt.store.upsert_site(site)

    fixtures_dir = REPO_ROOT / "evals" / "fixtures"
    feed_specs = [
        ("feed-dock-01", "Loading Dock 1", "loading_dock_1.mp4"),
        ("feed-dock-02", "Loading Dock 2", "loading_dock_2.mp4"),
        ("feed-aisle-01", "Forklift Aisle A", "warehouse_aisle_1.mp4"),
        ("feed-aisle-02", "Forklift Aisle B", "warehouse_aisle_2.mp4"),
        ("feed-gate-01", "Warehouse Gate 1", "warehouse_gate_1.mp4"),
    ]

    total_events = 0
    total_alerts = 0
    for feed_id, name, fname in feed_specs:
        mp4_path = fixtures_dir / fname
        generate_synthetic_warehouse_mp4(mp4_path, num_frames=36)
        feed = FeedConfig(
            feed_id=feed_id,
            site_id=site.site_id,
            name=name,
            source_type="file",
            source_uri=str(mp4_path),
            target_fps=5.0,
            zones=[
                ZonePolygon(
                    zone_id=f"{feed_id}-restricted",
                    name=f"{name} Restricted Zone",
                    zone_type="restricted",
                    polygon_norm=[[0.30, 0.25], [0.75, 0.25], [0.75, 0.85], [0.30, 0.85]],
                )
            ],
        )
        rt.store.upsert_feed(feed)
        res = run_feed_pipeline(rt, site, feed)
        total_events += int(res["events_written"])
        total_alerts += int(res["alerts_fired"])

    subgraph = rt.graph_store.query_subgraph(site_id=site.site_id, min_confidence=0.5, limit=500)
    alerts = rt.store.list_alerts(limit=100)

    summary = {
        "site_id": site.site_id,
        "inferred_industry": rt.store.get_site(site.site_id).inferred_industry_id,  # type: ignore[union-attr]
        "feeds_processed": len(feed_specs),
        "approved_agents": len(rt.store.list_agents()),
        "bus_raw_count": rt.bus.stream_length("argus.events.raw"),
        "bus_enriched_count": rt.bus.stream_length("argus.events.enriched"),
        "events_in_store": len(rt.store.list_events(limit=500)),
        "alerts_in_store": len(alerts),
        "graph_nodes": len(subgraph["nodes"]),
        "graph_edges": len(subgraph["edges"]),
        "sample_edge": subgraph["edges"][0] if subgraph["edges"] else None,
        "sample_alert": alerts[0].model_dump(mode="json") if alerts else None,
    }
    print(json.dumps(summary, indent=2, default=str))

    if serve:
        import uvicorn

        # Keep interactive UI clean in analysis-only mode while synthetic demo feeds are explicitly isolated as is_demo
        rt.settings = rt.settings.model_copy(update={"legacy_agent_mode": False})
        app = create_app(rt)
        uvicorn.run(app, host=settings.gateway_host, port=settings.gateway_port)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Argus Phase 1 end-to-end demo.")
    parser.add_argument("--serve", action="store_true", help="Keep Gateway + UI running on port 8000.")
    args = parser.parse_args()
    run_demo(serve=args.serve)
