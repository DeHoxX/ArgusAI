"""Evaluate Context Map pair linking, +/-20% sensitivity sweep, sensitive probe FPs, and scale."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "platform"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "libs"))

from argus_common.schemas import AnalysisRunRecord, FeedConfig, GraphEdge, SiteConfig
from argus_common.storage import EmbeddedGraphStore, LocalObjectStore, StateStore
from services.inference_worker.concepts import score_entity_and_run_concepts
from services.inference_worker.context_map import (
    benchmark_context_map_scale,
    build_context_map,
    filter_context_map_graph,
    load_context_map_weights,
)
from services.inference_worker.fingerprints import decode_f16_b64
from services.inference_worker.worker import InferencePipelineWorker
from services.ingest.pipeline import read_video_samples


def _analyze_clip_once(
    clip_path: Path,
    worker: InferencePipelineWorker,
    store: StateStore,
    gstore: EmbeddedGraphStore,
    idx: int,
) -> tuple[str, dict[str, Any]]:
    run_id = f"eval-run-{idx:02d}"
    feed_id = f"eval-feed-{idx:02d}"
    samples = read_video_samples(
        clip_path,
        site_id="eval",
        feed_id=feed_id,
        target_fps=6.0,
        use_motion_gate=False,
        max_edge=960,
    )[:72]
    dur_sec = (
        max(0.1, (samples[-1].timestamp - samples[0].timestamp).total_seconds())
        if len(samples) >= 2
        else float(len(samples)) / 8.0
    )
    eff_fps = float(len(samples)) / max(dur_sec, 0.5)
    site = SiteConfig(site_id="eval", name="Eval Site")
    feed = FeedConfig(
        feed_id=feed_id,
        site_id="eval",
        name=clip_path.name,
        source_type="file",
        source_uri=str(clip_path),
        target_fps=8.0,
        zones=[],
    )
    analysis = worker.run_video_analysis(
        run_id=run_id,
        site=site,
        feed=feed,
        sampled_frames=samples,
    )
    for n in analysis["nodes"]:
        gstore.upsert_node(n)
    for e in analysis["edges"]:
        gstore.upsert_edge(e)
    dom = analysis.get("domain_classification") or {}
    rec = AnalysisRunRecord(
        run_id=run_id,
        feed_id=feed_id,
        site_id="eval",
        source_name=clip_path.name,
        duration_sec=round(dur_sec, 2),
        fps=round(eff_fps, 2),
        frames_analyzed=len(samples),
        detector_model=str(analysis["detector_model"]),
        summary_text=str(analysis["summary_text"]),
        entity_count=len(analysis["tracks"]),
        edge_count=len(analysis["edges"]),
        domain_id=str(dom.get("domain_id", "general")),
        domain_name=str(dom.get("domain_name", "General")),
        sub_type=str(dom.get("sub_type", "general_scene")),
        sub_type_name=str(dom.get("sub_type_name", "general scene")),
    )
    store.upsert_analysis_run(rec)
    if analysis.get("run_fingerprint") is not None:
        store.upsert_run_fingerprint(analysis["run_fingerprint"])
    if analysis.get("entity_fingerprints"):
        store.upsert_entity_fingerprints(run_id, analysis["entity_fingerprints"])
    return run_id, analysis


def _eval_pair_split(
    pairs: list[dict[str, Any]],
    run_by_clip: dict[str, str],
    store: StateStore,
    gstore: EmbeddedGraphStore,
    ostore: LocalObjectStore,
    threshold: float,
    weights_path: Path | None = None,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    details: list[dict[str, Any]] = []
    for p in pairs:
        ca, cb = p["clip_a"], p["clip_b"]
        if ca not in run_by_clip or cb not in run_by_clip:
            continue
        cm = build_context_map(
            store,
            gstore,
            ostore,
            [run_by_clip[ca], run_by_clip[cb]],
            weights_path=weights_path,
            include_sensitive=False,
        )
        fg = filter_context_map_graph(cm, min_confidence=threshold, include_sensitive=False)
        cross_links = [
            e for e in fg["edges"] if e.get("is_cross_run") and float(e.get("confidence", 0.0)) >= threshold
        ]
        shared_concepts = [
            n for n in fg["nodes"] if n.get("node_kind") == "Concept" and (n.get("properties") or {}).get("cross_run")
        ]
        predicted_link = len(cross_links) > 0 or len(shared_concepts) > 0
        expected = bool(p["should_link"])
        if expected and predicted_link:
            tp += 1
        elif not expected and predicted_link:
            fp += 1
        elif not expected and not predicted_link:
            tn += 1
        else:
            fn += 1
        max_conf = max([float(e["confidence"]) for e in cross_links] + [0.0])
        details.append(
            {
                "id": p["id"],
                "should_link": expected,
                "predicted_link": predicted_link,
                "cross_edges": len(cross_links),
                "shared_concepts": [n["label"] for n in shared_concepts],
                "max_cross_conf": round(max_conf, 3),
            }
        )
    precision = round(tp / max(1, tp + fp), 4) if (tp + fp) > 0 else (1.0 if fp == 0 else 0.0)
    recall = round(tp / max(1, tp + fn), 4) if (tp + fn) > 0 else 1.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "indicative_precision": precision,
        "indicative_recall": recall,
        "details": details,
    }


def main() -> None:
    clips_dir = REPO_ROOT / "evals" / "real_clips"
    pairs_doc = yaml.safe_load((REPO_ROOT / "evals" / "context_map_pairs.yaml").read_text(encoding="utf-8"))
    weights_cfg = load_context_map_weights()
    default_thresh = float(weights_cfg["thresholds"]["default_min_confidence"])

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        store = StateStore(tdir / "argus.db")
        gstore = EmbeddedGraphStore(tdir / "graph.db")
        ostore = LocalObjectStore(tdir / "obj")
        worker = InferencePipelineWorker(
            object_store=ostore,
            tmp_dir=tdir / "tmp",
            models_cache_dir=REPO_ROOT / "models_cache",
            allow_heuristic_fallback=False,
        )

        clips = sorted(
            p for p in clips_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".webm", ".mkv", ".mov"}
        )

        run_by_clip: dict[str, str] = {}
        sensitive_audit: list[dict[str, Any]] = []
        tracemalloc.start()
        t_start = time.perf_counter()

        for idx, clip_path in enumerate(clips):
            rid, _analysis = _analyze_clip_once(clip_path, worker, store, gstore, idx)
            run_by_clip[clip_path.name] = rid
            efps = store.list_entity_fingerprints(rid)
            sens_hits = []
            for fp in efps:
                for cs in fp.concept_scores:
                    if cs.get("sensitivity") == "sensitive":
                        sens_hits.append(
                            {
                                "track_id": fp.track_id,
                                "confidence": cs.get("confidence"),
                                "badge_text": cs.get("badge_text"),
                                "basis": cs.get("basis"),
                            }
                        )
            sensitive_audit.append(
                {
                    "clip": clip_path.name,
                    "entities": len(efps),
                    "sensitive_probe_hits": sens_hits,
                }
            )

        ingest_sec = round(time.perf_counter() - t_start, 2)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tune_pairs = pairs_doc["pairs"]["tune"]
        held_pairs = pairs_doc["pairs"]["held_out"]

        tune_eval = _eval_pair_split(tune_pairs, run_by_clip, store, gstore, ostore, default_thresh)
        held_eval = _eval_pair_split(held_pairs, run_by_clip, store, gstore, ostore, default_thresh)

        # +/- 20% Sensitivity Sweep on TUNE ONLY (held_out never used for tuning!)
        sweep_results: list[dict[str, Any]] = []
        for mult_label, mult in [("minus_20pct", 0.8), ("baseline", 1.0), ("plus_20pct", 1.2)]:
            t_val = round(min(0.95, max(0.05, default_thresh * mult)), 4)
            mod_weights = yaml.safe_load((REPO_ROOT / "platform" / "registry" / "context_map_weights.yaml").read_text(encoding="utf-8"))
            # Perturb visual_cosine vs motion_sim cleanly by +/-20% as well
            mod_weights["entity_similarity_weights"]["visual_cosine"] = round(
                min(0.9, mod_weights["entity_similarity_weights"]["visual_cosine"] * mult), 4
            )
            mod_path = tdir / f"weights_{mult_label}.yaml"
            mod_path.write_text(yaml.safe_dump(mod_weights), encoding="utf-8")
            res = _eval_pair_split(tune_pairs, run_by_clip, store, gstore, ostore, t_val, weights_path=mod_path)
            sweep_results.append(
                {
                    "perturbation": mult_label,
                    "threshold_tested": t_val,
                    "visual_weight_tested": mod_weights["entity_similarity_weights"]["visual_cosine"],
                    "tune_precision": res["indicative_precision"],
                    "tune_recall": res["indicative_recall"],
                    "tp": res["tp"],
                    "fp": res["fp"],
                    "tn": res["tn"],
                    "fn": res["fn"],
                }
            )

        # +/- 20% Concept floor perturbation audit on existing tune entity fingerprints
        tune_rids = [run_by_clip[c] for c in ("8MP-4K-Dahua-SnapYT.App.mp4", "store-aisle-detection.mp4") if c in run_by_clip]
        concept_sweep: dict[str, int] = {}
        for label, mult in [("minus_20pct_floor", 0.8), ("baseline_floor", 1.0), ("plus_20pct_floor", 1.2)]:
            mod_reg = yaml.safe_load((REPO_ROOT / "platform" / "registry" / "concepts.yaml").read_text(encoding="utf-8"))
            for c in mod_reg["concepts"]:
                c["min_confidence_floor"] = round(min(0.95, max(0.10, float(c["min_confidence_floor"]) * mult)), 4)
            mod_concepts_path = tdir / f"concepts_{label}.yaml"
            mod_concepts_path.write_text(yaml.safe_dump(mod_reg), encoding="utf-8")
            matches = 0
            for rid in tune_rids:
                rfp = store.get_run_fingerprint(rid)
                efps_orig = store.list_entity_fingerprints(rid)
                if rfp is None or not efps_orig:
                    continue
                efps_copy = [e.model_copy(deep=True) for e in efps_orig]
                emb_map = {
                    e.track_id: vec
                    for e in efps_copy
                    if (vec := decode_f16_b64(e.embedding_f16_b64, e.embedding_dim)) is not None
                }
                raw_edges = gstore.query_subgraph(run_id=rid).get("edges", [])
                edges = [GraphEdge.model_validate(e) for e in raw_edges]
                score_entity_and_run_concepts(
                    run_fp=rfp.model_copy(deep=True),
                    entity_fps=efps_copy,
                    tracks=[],
                    edges=edges,
                    entity_emb_map=emb_map,
                    scene_embedding=decode_f16_b64(rfp.scene_embedding_f16_b64, rfp.embedding_dim),
                    models_cache_dir=REPO_ROOT / "models_cache",
                    concepts_yaml=mod_concepts_path,
                )
                matches += sum(len(e.concept_scores) for e in efps_copy)
            concept_sweep[label] = matches

        # 10s scale benchmark (separate fresh stores)
        scale = benchmark_context_map_scale(
            StateStore(tdir / "scale.db"),
            EmbeddedGraphStore(tdir / "scale_graph.db"),
            LocalObjectStore(tdir / "scale_obj"),
            max_runs=36,
            entities_per_run=30,
        )

    report = {
        "note": "Indicative metrics ONLY (small public clip evaluation set; confidence is similarity score, not accuracy).",
        "clips_evaluated": len(clips),
        "clip_ingest_sec": ingest_sec,
        "peak_eval_ram_mb": round(peak_b / (1024.0 * 1024.0), 2),
        "default_min_confidence": default_thresh,
        "tune_pairs_eval": tune_eval,
        "held_out_pairs_eval": held_eval,
        "tune_sensitivity_sweep_plus_minus_20pct": sweep_results,
        "tune_concept_floor_sweep_rule_matches": concept_sweep,
        "sensitive_probe_audit": {
            "limitation": "No real weapon footage exists in evals/real_clips/; audit measures false-positive suppression across benign clips only.",
            "clips_audited": len(sensitive_audit),
            "total_sensitive_hits": sum(len(x["sensitive_probe_hits"]) for x in sensitive_audit),
            "per_clip": sensitive_audit,
        },
        "scale_benchmark_10s": scale,
    }
    out_path = REPO_ROOT / "evals" / "context_map_eval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
