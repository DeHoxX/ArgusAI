"""Synthetic evaluation harness measuring precision, recall, F1, false-alarm rate, and graph provenance."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from argus_common.config import ArgusSettings
from argus_common.schemas import FeedConfig, SiteConfig, ZonePolygon
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app, run_feed_pipeline

from evals.fixtures.sample_video import generate_eval_clip

HAZARD_EVENTS = {
    "fire_detected",
    "near_miss",
    "zone_intrusion",
    "ppe_violation",
    "person_fall",
    "abandoned_object",
}

CLIP_SCENARIOS: dict[str, dict[str, Any]] = {
    "eval-synth-wh-01": {
        "site_id": "eval-site-wh",
        "site_name": "Eval Warehouse Hub",
        "feed_name": "Loading Dock",
        "industry_id": "warehousing-logistics",
        "zones": [
            ZonePolygon(
                zone_id="eval-dock-zone",
                name="Dock Zone",
                polygon_norm=[[0.30, 0.25], [0.75, 0.25], [0.75, 0.85], [0.30, 0.85]],
            )
        ],
    },
    "eval-synth-fire-01": {
        "site_id": "eval-site-fire",
        "site_name": "Eval Fire Bay",
        "feed_name": "Loading Dock",
        "industry_id": "warehousing-logistics",
        "zones": [],
    },
    "eval-synth-fall-01": {
        "site_id": "eval-site-fall",
        "site_name": "Eval Fall Corridor",
        "feed_name": "Loading Dock",
        "industry_id": "warehousing-logistics",
        "zones": [],
    },
    "eval-synth-safe-01": {
        "site_id": "eval-site-safe",
        "site_name": "Eval Safe Floor",
        "feed_name": "Loading Dock",
        "industry_id": "warehousing-logistics",
        "zones": [
            ZonePolygon(
                zone_id="far-right-restricted",
                name="Far Right Restricted",
                polygon_norm=[[0.78, 0.20], [0.95, 0.20], [0.95, 0.90], [0.78, 0.90]],
            )
        ],
    },
    "eval-synth-retail-01": {
        "site_id": "eval-site-retail",
        "site_name": "Eval Retail Atrium",
        "feed_name": "Retail Checkout Counter",
        "industry_id": "retail",
        "feed_type": "lobby",
        "zones": [],
    },
    "eval-synth-health-01": {
        "site_id": "eval-site-health",
        "site_name": "Eval Healthcare Ward",
        "feed_name": "Hospital Ward Corridor",
        "industry_id": "healthcare",
        "zones": [],
    },
}


def run_evaluation(work_dir: Path | None = None) -> dict[str, Any]:
    """Execute evaluation suite over evals/fixtures/clips_manifest.yaml."""
    manifest_path = REPO_ROOT / "evals" / "fixtures" / "clips_manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])

    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="argus_eval_", ignore_cleanup_errors=True)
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
            ARGUS_LEGACY_AGENT_MODE=True,
        )
        rt = build_runtime(repo_root=REPO_ROOT, data_dir=base_dir / "data", settings=settings)

        tp = 0
        fp = 0
        fn = 0
        negative_hazard_checks = 0
        negative_hazard_false_alarms = 0
        clip_results: list[dict[str, Any]] = []

        for idx, entry in enumerate(clips):
            clip_id = entry["clip_id"]
            expected = set(entry.get("expected_events", []))
            sc = CLIP_SCENARIOS[clip_id]

            site = SiteConfig(
                site_id=sc["site_id"],
                name=sc["site_name"],
                inferred_industry_id=sc["industry_id"],
                industry_confidence=0.95,
                industry_locked=True,
            )
            rt.store.upsert_site(site)

            mp4_path = base_dir / "clips" / f"{clip_id}.mp4"
            generate_eval_clip(clip_id, mp4_path, num_frames=24)

            feed = FeedConfig(
                feed_id=f"eval-feed-{idx + 1}",
                site_id=site.site_id,
                name=sc["feed_name"],
                feed_type=sc.get("feed_type", "unknown"),
                source_type="file",
                source_uri=str(mp4_path),
                target_fps=5.0,
                zones=sc["zones"],
            )
            rt.store.upsert_feed(feed)
            run_feed_pipeline(rt, site, feed)

            feed_events = rt.store.list_events(feed_id=feed.feed_id, limit=200)
            emitted_core = {
                ev.event_type
                for ev in feed_events
                if ev.event_type in expected or ev.event_type in HAZARD_EVENTS
            }

            clip_tp = len(expected & emitted_core)
            clip_fp = len(emitted_core - expected)
            clip_fn = len(expected - emitted_core)
            tp += clip_tp
            fp += clip_fp
            fn += clip_fn

            absent_hazards = HAZARD_EVENTS - expected
            negative_hazard_checks += len(absent_hazards)
            negative_hazard_false_alarms += len(absent_hazards & emitted_core)

            clip_results.append(
                {
                    "clip_id": clip_id,
                    "expected": sorted(expected),
                    "observed": sorted(emitted_core),
                    "tp": clip_tp,
                    "fp": clip_fp,
                    "fn": clip_fn,
                }
            )

        precision = round(tp / max(tp + fp, 1), 4)
        recall = round(tp / max(tp + fn, 1), 4)
        f1 = round((2 * precision * recall) / max(precision + recall, 1e-9), 4)
        false_alarm_rate = round(negative_hazard_false_alarms / max(negative_hazard_checks, 1), 4)

        # Graph provenance check: 100% of edges must have valid basis + working HTTP 200 clip link
        sub = rt.graph_store.query_subgraph(min_confidence=0.0, limit=2000)
        edges = sub["edges"]
        client = TestClient(create_app(rt))
        tok = client.post(
            "/api/v1/auth/bootstrap-admin", json={"username": "evaladmin", "password": "EvalPass!2026"}
        ).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        provenance_ok = 0
        playable_cache: dict[str, bool] = {}
        for edge in edges:
            clip_uri = edge.get("clip_uri", "")
            if clip_uri not in playable_cache:
                resp = client.get("/api/v1/evidence/clips", params={"uri": clip_uri}, headers=hdr)
                playable_cache[clip_uri] = resp.status_code == 200 and len(resp.content) > 100
            if (
                edge.get("basis")
                and edge.get("basis_type") in {"spatial", "temporal", "interaction", "agent_output", "identity"}
                and edge.get("source_system")
                and playable_cache[clip_uri]
            ):
                provenance_ok += 1

        provenance_coverage = round(provenance_ok / max(len(edges), 1), 4)
        passed = f1 >= 0.85 and false_alarm_rate <= 0.05 and len(edges) > 0 and provenance_coverage == 1.0

        return {
            "passed": passed,
            "clips_evaluated": len(clips),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_alarm_rate": false_alarm_rate,
            "graph_edges_checked": len(edges),
            "graph_provenance_coverage": provenance_coverage,
            "clips": clip_results,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    report = run_evaluation()
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
