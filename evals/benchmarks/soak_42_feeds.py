"""Local-only 42+ feed soak & load benchmark (zero Docker, Windows CPU-only).

Measures real CPU utilization, RSS RAM, effective per-feed FPS, SQLiteEventBus lag,
event throughput, alert latency, EmbeddedGraphStore size, and query latency across 42+ feeds.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import psutil
from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig, ZonePolygon
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.ingest.pipeline import ClipRingBuffer, Tier0MotionGate, read_video_samples
from services.orchestrator.scheduler import ComputeScheduler, InferenceJob

from evals.fixtures.sample_video import generate_synthetic_warehouse_mp4


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 3)


def run_soak_benchmark(
    num_feeds: int = 42,
    cycles: int = 2,
    frames_per_clip: int = 20,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a realistic multi-site, multi-cycle load test across `num_feeds` feeds."""
    proc = psutil.Process()
    cpu_count = psutil.cpu_count(logical=True) or 1
    proc.cpu_percent(interval=None)
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    rss_samples_mb = [rss_start_mb]
    cpu_samples: list[float] = []

    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="argus_soak42_", ignore_cleanup_errors=True)
        base_dir = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        base_dir = work_dir
        base_dir.mkdir(parents=True, exist_ok=True)

    try:
        settings = ArgusSettings(
            ARGUS_DEVICE="cpu",
            ARGUS_VLM_PROVIDER="mock",
            ARGUS_ALLOW_HEURISTIC_FALLBACK=True,
            ARGUS_DISABLE_ONNX_FOR_TESTS=True,
        )
        rt = build_runtime(repo_root=REPO_ROOT, data_dir=base_dir / "data", settings=settings)
        rt.scheduler = ComputeScheduler(device="cpu", ram_budget_mb=1536, max_batch_size=8)

        # Generate one shared base synthetic clip per site template to measure inference throughput cleanly
        site_templates = [
            ("site-wh-1", "Warehouse Hub North", "Loading Dock"),
            ("site-wh-2", "Warehouse Hub South", "Forklift Aisle"),
            ("site-ret-1", "Retail Store Central", "Checkout Counter"),
            ("site-mfg-1", "Manufacturing Plant A", "Press Bay"),
            ("site-con-1", "Construction Zone B", "Scaffold perimeter"),
            ("site-log-1", "Logistics Yard C", "Gatehouse"),
        ]
        clips_dir = base_dir / "clips"
        base_clip = clips_dir / "soak_base.mp4"
        generate_synthetic_warehouse_mp4(base_clip, num_frames=frames_per_clip)

        feeds_with_sites: list[tuple[SiteConfig, FeedConfig]] = []
        for idx in range(num_feeds):
            tmpl_site_id, tmpl_site_name, tmpl_feed_label = site_templates[idx % len(site_templates)]
            site = rt.store.get_site(tmpl_site_id) or SiteConfig(site_id=tmpl_site_id, name=tmpl_site_name)
            rt.store.upsert_site(site)
            feed = FeedConfig(
                feed_id=f"soak-feed-{idx + 1:02d}",
                site_id=site.site_id,
                name=f"{tmpl_feed_label} {idx + 1}",
                source_type="file",
                source_uri=str(base_clip),
                target_fps=5.0,
                zones=[
                    ZonePolygon(
                        zone_id=f"zone-{idx + 1:02d}",
                        name=f"Dock {idx + 1}",
                        polygon_norm=[[0.30, 0.25], [0.75, 0.25], [0.75, 0.85], [0.30, 0.85]],
                    )
                ],
            )
            rt.store.upsert_feed(feed)
            feeds_with_sites.append((site, feed))

        agents = rt.store.list_agents(approved_only=True)
        skills = rt.store.list_capability_skills()

        t_bench_start = time.perf_counter()
        frames_processed_total = 0
        events_emitted_total = 0
        alert_latencies_ms: list[float] = []
        degrade_levels_seen: list[int] = []
        batch_sizes_seen: list[int] = []

        # Profile all feeds once (simulates onboarding wave)
        profiled_pairs: list[tuple[SiteConfig, FeedConfig, list[dict[str, Any]], list[Any]]] = []
        for site, feed in feeds_with_sites:
            site, feed, _audit = rt.profiler.profile_site_feed(site, feed, video_path=base_clip, sample_count=3)
            rt.store.upsert_feed(feed.model_copy(update={"source_uri": rt.cipher.encrypt_uri(str(base_clip))}))
            resolved = rt.resolver.resolve_for_feed(site, feed, agents, capability_skills=skills)
            plan = rt.scheduler.build_execution_plan(feed, resolved)
            for p in plan:
                ram_mb = int(p.spec.get("execution", {}).get("estimated_ram_mb", 120))
                rt.scheduler.ensure_model_resident(p.model_id, ram_mb=ram_mb, priority=p.priority)
            profiled_pairs.append((site, feed, resolved, plan))

        rss_samples_mb.append(round(proc.memory_info().rss / (1024 * 1024), 2))
        cpu_samples.append(proc.cpu_percent(interval=None))

        motion_gate = Tier0MotionGate()
        for cycle in range(cycles):
            # Simulate realistic queue lag pulse in middle cycle to exercise scheduler degrade + recovery
            sim_queue_ms = 950.0 if (cycles > 1 and cycle == 1) else 120.0
            sim_cpu_pct = 86.0 if (cycles > 1 and cycle == 1) else 35.0
            degrade_lvl = rt.scheduler.update_load(
                queue_lag_ms=sim_queue_ms,
                cpu_util_pct=sim_cpu_pct,
                queue_depth_t1=rt.bus.pending_count("argus.events.raw", rt.event_writer.GROUP),
            )
            degrade_levels_seen.append(degrade_lvl)

            # Build cross-feed inference batches
            jobs = [
                InferenceJob(
                    feed_id=feed.feed_id,
                    model_id=plan[0].model_id if plan else "yolox-s-coco",
                    tier=plan[0].tier if plan else 1,
                    priority=plan[0].priority if plan else 0,
                    payload=feed.feed_id,
                )
                for _site, feed, _resolved, plan in profiled_pairs
            ]
            batches = rt.scheduler.build_cross_feed_batches(jobs)
            batch_sizes_seen.extend(len(b) for b in batches)

            base_ts = datetime.now(UTC) + timedelta(seconds=cycle * 10)
            for site, feed, resolved, _plan in profiled_pairs:
                scheduled = rt.scheduler.build_execution_plan(feed, resolved)
                ring = ClipRingBuffer(max_frames=frames_per_clip, fps=10.0)
                samples = read_video_samples(
                    base_clip,
                    site_id=site.site_id,
                    feed_id=feed.feed_id,
                    target_fps=min(5.0, max(0.5, feed.target_fps)),
                    start_time=base_ts,
                    motion_gate=motion_gate,
                    ring_buffer=ring,
                )
                frames_processed_total += len(samples)
                t_ev_start = time.perf_counter()
                ev_list = rt.worker.process_sampled_frames(site, feed, samples, ring, scheduled)
                events_emitted_total += len(ev_list)

                # Drain consumers per wave to measure realistic event-to-alert latency
                rt.event_writer.drain_once(max_per_topic=200)
                fired = rt.alert_engine.drain_once(max_per_topic=200)
                rt.graph_builder.drain_once(max_per_topic=200)
                if fired:
                    alert_latencies_ms.append((time.perf_counter() - t_ev_start) * 1000.0)

                rss_samples_mb.append(round(proc.memory_info().rss / (1024 * 1024), 2))
                c = proc.cpu_percent(interval=None)
                if c > 0:
                    cpu_samples.append(c)

        # Final recovery check and consumer drain (recorded before waiting for background ffmpeg pool)
        rec_lvl = rt.scheduler.update_load(queue_lag_ms=80.0, cpu_util_pct=25.0)
        degrade_levels_seen.append(rec_lvl)
        rt.event_writer.drain_once(max_per_topic=5000)
        rt.alert_engine.drain_once(max_per_topic=5000)
        rt.graph_builder.drain_once(max_per_topic=5000)

        elapsed_sec = max(0.001, time.perf_counter() - t_bench_start)
        t_drain0 = time.perf_counter()
        rt.clip_encoder.drain(timeout=60.0)
        clip_drain_sec = round(time.perf_counter() - t_drain0, 2)
        clip_metrics = rt.clip_encoder.metrics()
        rt.clip_encoder.shutdown(wait=False)

        # Query latencies via authenticated TestClient
        client = TestClient(create_app(rt))
        tok = client.post(
            "/api/v1/auth/bootstrap-admin", json={"username": "soakadmin", "password": "SoakPass!2026"}
        ).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        sub_latencies_ms: list[float] = []
        for site_id, _sn, _fl in site_templates:
            t0 = time.perf_counter()
            r = client.get("/api/v1/graph/subgraph", params={"site_id": site_id, "limit": 500}, headers=hdr)
            assert r.status_code == 200
            sub_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        t_nl0 = time.perf_counter()
        nl_resp = client.post(
            "/api/v1/query/nl",
            json={"question": "What fire or zone intrusion detections occurred across warehouse docks?"},
            headers=hdr,
        )
        assert nl_resp.status_code == 200
        nl_latency_ms = round((time.perf_counter() - t_nl0) * 1000.0, 2)

        all_sub = rt.graph_store.query_subgraph(min_confidence=0.0, limit=5000)
        pending_event_writer = rt.bus.pending_count("argus.events.raw", rt.event_writer.GROUP)
        pending_alert_engine = rt.bus.pending_count("argus.events.raw", rt.alert_engine.GROUP)
        pending_graph_builder = rt.bus.pending_count("argus.events.raw", rt.graph_builder.GROUP)
        cpu_proc_avg = round(statistics.mean(cpu_samples), 1) if cpu_samples else 0.0
        cpu_proc_peak = round(max(cpu_samples), 1) if cpu_samples else 0.0

        metrics = {
            "feed_count": num_feeds,
            "cycles": cycles,
            "duration_sec": round(elapsed_sec, 2),
            "frames_processed_total": frames_processed_total,
            "aggregate_fps": round(frames_processed_total / elapsed_sec, 2),
            "effective_fps_per_feed": round((frames_processed_total / num_feeds) / elapsed_sec, 3),
            "events_emitted_total": events_emitted_total,
            "event_rate_eps": round(events_emitted_total / elapsed_sec, 2),
            "alerts_total": len(rt.store.list_alerts(limit=5000)),
            "alert_latency_p50_ms": _percentile(alert_latencies_ms, 50),
            "alert_latency_p95_ms": _percentile(alert_latencies_ms, 95),
            "bus_raw_length": rt.bus.stream_length("argus.events.raw"),
            "bus_pending_event_writer": pending_event_writer,
            "bus_pending_alert_engine": pending_alert_engine,
            "bus_pending_graph_builder": pending_graph_builder,
            "graph_nodes": len(all_sub["nodes"]),
            "graph_edges": len(all_sub["edges"]),
            "query_subgraph_p50_ms": _percentile(sub_latencies_ms, 50),
            "query_subgraph_p95_ms": _percentile(sub_latencies_ms, 95),
            "nl_query_ms": nl_latency_ms,
            "logical_cpus": cpu_count,
            "cpu_percent_process_avg": cpu_proc_avg,
            "cpu_percent_process_peak": cpu_proc_peak,
            "cpu_percent_normalized_avg": round(cpu_proc_avg / cpu_count, 1),
            "cpu_percent_normalized_peak": round(cpu_proc_peak / cpu_count, 1),
            "rss_mb_start": rss_start_mb,
            "rss_mb_peak": max(rss_samples_mb),
            "rss_mb_end": round(proc.memory_info().rss / (1024 * 1024), 2),
            "degrade_levels_observed": degrade_levels_seen,
            "model_evictions_total": rt.scheduler.state.evictions_count,
            "max_batch_size_used": max(batch_sizes_seen) if batch_sizes_seen else 0,
            "ram_budget_mb": rt.scheduler.state.ram_budget_mb,
            "scheduler_ram_used_mb": rt.scheduler.state.ram_used_mb,
            "clip_encoder_drain_sec": clip_drain_sec,
            "clip_encoder_metrics": clip_metrics,
        }
        return metrics
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Argus 42+ feed local soak & load benchmark")
    parser.add_argument("--feeds", type=int, default=42)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    result = run_soak_benchmark(num_feeds=args.feeds, cycles=args.cycles, frames_per_clip=args.frames)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
