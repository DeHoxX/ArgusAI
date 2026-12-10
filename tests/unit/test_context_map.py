"""Unit & API integration tests for v0.7.0 Cross-Video Context Map engine and Gateway routes."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest
from argus_common.config import ArgusSettings
from argus_common.schemas import (
    AnalysisRunRecord,
    EntityFingerprint,
    RunFingerprint,
)
from argus_common.storage import EmbeddedGraphStore, LocalObjectStore, StateStore
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.inference_worker.context_map import (
    ALLOWED_CONTEXT_MAP_RELATIONS,
    _assert_safe_relation,
    benchmark_context_map_scale,
    build_context_map,
    filter_context_map_graph,
)


def _make_norm_vec_b64(seed: int, dim: int = 16) -> str:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-6)
    return base64.b64encode(vec.astype(np.float16).tobytes()).decode("ascii")


def _seed_synthetic_run(
    store: StateStore,
    run_id: str,
    source_name: str,
    entity_specs: list[dict[str, object]],
    domain_id: str = "traffic_road",
    domain_name: str = "Traffic & Road",
    sub_type: str = "urban_street",
) -> None:
    store.upsert_analysis_run(
        AnalysisRunRecord(
            run_id=run_id,
            feed_id=f"feed-{run_id}",
            site_id="s1",
            source_name=source_name,
            duration_sec=10.0,
            fps=5.0,
            frames_analyzed=50,
            summary_text=f"Tracked {len(entity_specs)} object(s)",
            entity_count=len(entity_specs),
            edge_count=0,
            domain_id=domain_id,
            domain_name=domain_name,
            sub_type=sub_type,
            sub_type_name=sub_type.replace("_", " "),
            annotated_clip_uri=f"s3://local/clips/{run_id}.mp4",
        )
    )
    store.upsert_run_fingerprint(
        RunFingerprint(
            run_id=run_id,
            source_name=source_name,
            domain_id=domain_id,
            domain_name=domain_name,
            sub_type=sub_type,
            sub_type_name=sub_type.replace("_", " "),
            duration_sec=10.0,
            entity_count=len(entity_specs),
            class_counts={str(s["cls"]): 1 for s in entity_specs},
            scene_embedding_f16_b64=_make_norm_vec_b64(777, dim=16),
            embedding_dim=16,
            run_concepts=[
                {
                    "concept_id": "scene_road",
                    "concept_name": "Roadway Scene",
                    "concept_type": "scene",
                    "confidence": 0.9,
                    "sensitivity": "standard",
                    "badge_text": "",
                    "basis": "rule: domain=traffic_road",
                }
            ]
            if domain_id == "traffic_road"
            else [],
        )
    )
    efps: list[EntityFingerprint] = []
    for spec in entity_specs:
        tid = str(spec["track_id"])
        efps.append(
            EntityFingerprint(
                fingerprint_id=f"{run_id}:track:{tid}",
                run_id=run_id,
                feed_id=f"feed-{run_id}",
                track_id=tid,
                node_id=f"{run_id}:track:{tid}",
                entity_class=str(spec["cls"]),
                refined_label=str(spec.get("refined", spec["cls"])),
                first_seen_sec=float(spec.get("t0", 0.5)),
                last_seen_sec=float(spec.get("t1", 4.5)),
                duration_sec=float(spec.get("dur", 4.0)),
                thumbnail_uri=f"s3://local/crops/{run_id}_{tid}.jpg",
                motion={
                    "mean_speed": float(spec.get("speed", 0.14)),
                    "dir_hist_8bin": list(spec.get("dir_hist", [0.9, 0.1, 0, 0, 0, 0, 0, 0])),
                    "stationary_ratio": float(spec.get("stationary", 0.1)),
                    "dominant_dir": str(spec.get("dir_name", "left_to_right")),
                    "enter_side": "left",
                    "leave_side": "right",
                },
                appearance={
                    "upper_hsv_hist": list(spec.get("hsv", [0.8, 0.2] + [0.0] * 10)),
                    "lower_hsv_hist": list(spec.get("hsv", [0.8, 0.2] + [0.0] * 10)),
                    "dominant_hue_deg": float(spec.get("hue", 15.0)),
                },
                posture={"posture_geometry": str(spec.get("posture", "unknown"))},
                vlm_attributes=dict(spec.get("vlm_attributes", {})),
                embedding_f16_b64=str(spec["emb_b64"]),
                embedding_dim=16,
                concept_scores=list(spec.get("concepts", [])),
            )
        )
    store.upsert_entity_fingerprints(run_id, efps)


def test_similarity_engine_anti_identity_cross_run_only_and_evidence(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    gstore = EmbeddedGraphStore(tmp_path / "graph.db")
    ostore = LocalObjectStore(tmp_path)

    shared_car_vec = _make_norm_vec_b64(10, dim=16)
    other_vec = _make_norm_vec_b64(99, dim=16)
    car_concept = [
        {
            "concept_id": "vehicle_passing",
            "concept_name": "Vehicle Passing",
            "concept_type": "activity",
            "confidence": 0.90,
            "sensitivity": "standard",
            "badge_text": "",
            "basis": "rule: class=car, motion>0.03",
        }
    ]
    _seed_synthetic_run(
        store,
        "run-a",
        "road_a.mp4",
        [
            {"track_id": "Car-1", "cls": "car", "emb_b64": shared_car_vec, "concepts": car_concept},
            {"track_id": "Car-2", "cls": "car", "emb_b64": shared_car_vec, "concepts": car_concept},
        ],
    )
    _seed_synthetic_run(
        store,
        "run-b",
        "road_b.mp4",
        [
            {"track_id": "Car-1", "cls": "car", "emb_b64": shared_car_vec, "concepts": car_concept},
            {"track_id": "Person-1", "cls": "person", "emb_b64": other_vec, "dir_hist": [0, 0, 0, 0, 1, 0, 0, 0], "speed": 0.02, "stationary": 0.9, "hsv": [0, 0, 0, 0, 0, 0.9, 0.1, 0, 0, 0, 0, 0]},
        ],
    )

    cm = build_context_map(store, gstore, ostore, ["run-a", "run-b"])
    assert cm.status == "ready"
    assert cm.stats["shared_concept_nodes"] >= 1

    # Strict cross-run-only invariant for entity<->entity edges
    cross_ent_edges = [
        e for e in cm.edges
        if e.get("is_cross_run") and e.get("rel_type") != "SIMILAR_SCENE"
    ]
    assert len(cross_ent_edges) >= 1
    for e in cross_ent_edges:
        assert e["run_id_a"] != e["run_id_b"]
        assert e["rel_type"] in ALLOWED_CONTEXT_MAP_RELATIONS
        ev = e["evidence"]
        assert "component_breakdown" in ev
        assert len(ev["component_breakdown"]) == 7
        assert any(r["component"] == "vlm_activity" for r in ev["component_breakdown"])
        assert "fused_confidence" in ev
        assert ev["clip_uri_a"] != ev["clip_uri_b"]

    # Anti-identity enforcement guard
    with pytest.raises(ValueError, match="identity"):
        _assert_safe_relation("SAME_PERSON", "matched")
    with pytest.raises(ValueError, match="identity"):
        _assert_safe_relation("SHARES_CONCEPT", "same person across cams")


def test_degenerate_cases_run_cap_and_non_destructive_delete(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    gstore = EmbeddedGraphStore(tmp_path / "graph.db")
    ostore = LocalObjectStore(tmp_path)

    # Fewer than 2 runs rejected
    _seed_synthetic_run(store, "run-only", "only.mp4", [])
    with pytest.raises(ValueError, match="at least 2"):
        build_context_map(store, gstore, ostore, ["run-only"])

    # 0-entity clip + populated clip works gracefully
    v1 = _make_norm_vec_b64(11, dim=16)
    _seed_synthetic_run(store, "run-empty", "empty.mp4", [])
    _seed_synthetic_run(store, "run-car", "car.mp4", [{"track_id": "Car-1", "cls": "car", "emb_b64": v1}])
    cm_empty = build_context_map(store, gstore, ostore, ["run-empty", "run-car"])
    assert any(n["node_id"] == "cm:video:run-empty" for n in cm_empty.nodes)

    # Deleting Context Map leaves runs intact
    assert store.delete_context_map(cm_empty.context_map_id) is True
    assert store.get_analysis_run("run-empty") is not None
    assert store.get_analysis_run("run-car") is not None

    # 10+ runs hits pair cap gracefully
    run_ids = []
    for k in range(10):
        rid = f"run-multi-{k:02d}"
        run_ids.append(rid)
        _seed_synthetic_run(
            store,
            rid,
            f"clip_{k:02d}.mp4",
            [{"track_id": f"Car-{j}", "cls": "car", "emb_b64": v1} for j in range(1, 5)],
        )
    cm10 = build_context_map(store, gstore, ostore, run_ids)
    assert cm10.stats["runs_count"] == 10
    assert cm10.stats["cross_entity_edges"] <= 400

    # Deleting a participating run marks Context Map outdated without touching other runs
    assert store.delete_analysis_run("run-multi-00") is True
    refreshed = store.get_context_map(cm10.context_map_id)
    assert refreshed is not None
    assert refreshed.status == "outdated"
    assert "run-multi-00" in refreshed.invalidated_reason
    assert store.get_analysis_run("run-multi-01") is not None


def test_context_map_gateway_endpoints_and_scale_benchmark(tmp_path: Path) -> None:
    cfg = ArgusSettings(local_data_dir=str(tmp_path / "data"), disable_onnx_for_tests=True)
    rt = build_runtime(repo_root=Path(__file__).resolve().parents[2], data_dir=tmp_path / "data", settings=cfg)
    app = create_app(rt)
    client = TestClient(app)
    store: StateStore = app.state.runtime.store

    v1 = _make_norm_vec_b64(21, dim=16)
    _seed_synthetic_run(
        store,
        "run-api-1",
        "cam1.mp4",
        [{"track_id": "Car-1", "cls": "car", "emb_b64": v1, "concepts": [{"concept_id": "vehicle_passing", "concept_name": "Vehicle Passing", "concept_type": "activity", "confidence": 0.9, "sensitivity": "standard", "badge_text": "", "basis": "rule"}]}],
    )
    _seed_synthetic_run(
        store,
        "run-api-2",
        "cam2.mp4",
        [{"track_id": "Car-1", "cls": "car", "emb_b64": v1, "concepts": [{"concept_id": "vehicle_passing", "concept_name": "Vehicle Passing", "concept_type": "activity", "confidence": 0.88, "sensitivity": "standard", "badge_text": "", "basis": "rule"}]}],
    )

    # < 2 runs -> 400
    r_bad = client.post("/api/v1/context-maps", json={"run_ids": ["run-api-1"]})
    assert r_bad.status_code == 400

    r_cpt = client.get("/api/v1/concepts")
    assert r_cpt.status_code == 200
    assert len(r_cpt.json()["concepts"]) >= 20

    r_create = client.post("/api/v1/context-maps", json={"run_ids": ["run-api-1", "run-api-2"], "name": "Test Pair"})
    assert r_create.status_code == 200
    payload = r_create.json()
    cm_id = payload["context_map_id"]
    assert payload["name"] == "Test Pair"

    r_list = client.get("/api/v1/context-maps")
    assert r_list.status_code == 200
    assert any(item["context_map_id"] == cm_id for item in r_list.json())

    r_graph = client.get(f"/api/v1/context-maps/{cm_id}/graph?min_confidence=0.45")
    assert r_graph.status_code == 200
    g_data = r_graph.json()
    cross = [e for e in g_data["edges"] if e.get("is_cross_run") and e.get("rel_type") != "SIMILAR_SCENE"]
    assert len(cross) >= 1

    r_ev = client.get(f"/api/v1/context-maps/{cm_id}/edges/{cross[0]['edge_id']}/evidence")
    assert r_ev.status_code == 200
    ev = r_ev.json()
    assert ev["clip_uri_a"] and ev["clip_uri_b"]
    assert len(ev["component_breakdown"]) == 7
    assert any(r["component"] == "vlm_activity" for r in ev["component_breakdown"])

    # Filter sensitivity toggle check
    cm_obj = store.get_context_map(cm_id)
    assert cm_obj is not None
    filtered_low = filter_context_map_graph(cm_obj, min_confidence=0.99, include_sensitive=False)
    assert all(not e.get("is_cross_run") or e["confidence"] >= 0.99 for e in filtered_low["edges"])

    # Delete map endpoint preserves runs
    r_del = client.delete(f"/api/v1/context-maps/{cm_id}")
    assert r_del.status_code == 200
    assert store.get_analysis_run("run-api-1") is not None

    # Quick scale benchmark (sanity check: well under 10s for 160 entities)
    bench = benchmark_context_map_scale(
        StateStore(tmp_path / "bench.db"),
        EmbeddedGraphStore(tmp_path / "bgraph.db"),
        LocalObjectStore(tmp_path / "bobj"),
        max_runs=8,
        entities_per_run=20,
    )
    assert bench["max_entities_under_10s"] >= 160


def test_vlm_activity_signal_and_toggle_off_renormalization(tmp_path: Path) -> None:
    """Verify vlm_activity contributes when VLM action/held tags exist and cleanly drops on toggle OFF."""
    store = StateStore(tmp_path / "argus.db")
    gstore = EmbeddedGraphStore(tmp_path / "graph.db")
    ostore = LocalObjectStore(tmp_path)
    pvec = _make_norm_vec_b64(33, dim=16)
    _seed_synthetic_run(
        store,
        "run-vlm-1",
        "corridor_a.mp4",
        [
            {
                "track_id": "Person-1",
                "cls": "person",
                "emb_b64": pvec,
                "vlm_attributes": {"action": "carrying", "held_object": "cardboard box", "object": "person"},
            }
        ],
    )
    _seed_synthetic_run(
        store,
        "run-vlm-2",
        "corridor_b.mp4",
        [
            {
                "track_id": "Person-1",
                "cls": "person",
                "emb_b64": pvec,
                "vlm_attributes": {"action": "carrying", "held_object": "cardboard box", "object": "person"},
            }
        ],
    )
    cm = build_context_map(store, gstore, ostore, ["run-vlm-1", "run-vlm-2"], include_vlm_signal=True)
    cross_on = [e for e in cm.edges if e.get("is_cross_run") and e.get("rel_type") != "SIMILAR_SCENE"]
    assert len(cross_on) == 1
    edge_on = cross_on[0]
    assert edge_on["includes_vlm_signal"] is True
    assert edge_on["badge_text"] == "includes VLM-derived signal"
    assert "includes VLM-derived signal" in edge_on["basis"]
    vlm_row_on = next(r for r in edge_on["evidence"]["component_breakdown"] if r["component"] == "vlm_activity")
    assert vlm_row_on["active"] is True
    assert vlm_row_on["score"] == 1.0

    # Toggle VLM signal OFF dynamically via filter_context_map_graph
    off_graph = filter_context_map_graph(cm, include_vlm_signal=False)
    cross_off = [e for e in off_graph["edges"] if e.get("is_cross_run") and e.get("rel_type") != "SIMILAR_SCENE"]
    assert len(cross_off) == 1
    edge_off = cross_off[0]
    assert edge_off["includes_vlm_signal"] is False
    assert edge_off.get("badge_text", "") == ""
    assert "includes VLM-derived signal" not in edge_off["basis"]
    vlm_row_off = next(r for r in edge_off["evidence"]["component_breakdown"] if r["component"] == "vlm_activity")
    assert vlm_row_off["active"] is False
    assert vlm_row_off["weighted_contribution"] == 0.0
