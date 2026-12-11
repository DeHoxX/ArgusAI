"""Unit tests for v0.9.2 Context Map Summary builder and REST endpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
from argus_common.config import ArgusSettings
from argus_common.schemas import ContextMapRecord, ContextMapSummaryResponse
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.inference_worker.context_map_summary import (
    BANNED_SUMMARY_PHRASES,
    build_context_map_summary,
    clean_video_name,
)


def _sample_record(
    *,
    run_ids: list[str] | None = None,
    status: str = "ready",
    invalidated_reason: str = "",
) -> ContextMapRecord:
    return ContextMapRecord(
        context_map_id="cm-test-01",
        name="Context Map: Sample",
        run_ids=run_ids if run_ids is not None else ["run-a", "run-b"],
        status=status,  # type: ignore[arg-type]
        invalidated_reason=invalidated_reason,
    )


def _sample_nodes_and_edges() -> tuple[list[dict], list[dict]]:
    nodes = [
        {
            "node_id": "cm:video:run-a",
            "run_id": "run-a",
            "node_kind": "Video",
            "label": "highway-traffic_deadbeef.webm",
            "properties": {
                "source_name": "uploads/highway-traffic_deadbeef.webm",
                "duration_sec": 8.5,
                "domain_name": "Traffic & Roadways",
                "sub_type_name": "highway",
            },
        },
        {
            "node_id": "cm:video:run-b",
            "run_id": "run-b",
            "node_kind": "Video",
            "label": "tareno-media_1234abcd.mp4",
            "properties": {
                "source_name": "tareno-media_1234abcd.mp4",
                "duration_sec": 12.0,
                "domain_name": "Office & Corporate",
                "sub_type_name": "open office",
            },
        },
        {
            "node_id": "cm:ent:run-a:Car-1",
            "run_id": "run-a",
            "node_kind": "Entity",
            "entity_type": "car",
            "label": "Car-1 (highway-traffic)",
            "source_agent": "detector: yolox-s-coco",
            "properties": {"class": "car", "refined_label": "car", "short_label": "Car-1"},
        },
        {
            "node_id": "cm:ent:run-a:Car-2",
            "run_id": "run-a",
            "node_kind": "Entity",
            "entity_type": "car",
            "label": "Car-2 (highway-traffic)",
            "source_agent": "detector: yolox-s-coco",
            "properties": {"class": "car", "refined_label": "car", "short_label": "Car-2"},
        },
        {
            "node_id": "cm:ent:run-b:Box-1",
            "run_id": "run-b",
            "node_kind": "Entity",
            "entity_type": "box",
            "label": "Box-1 (tareno-media)",
            "source_agent": "crop relabel: siglip-base-patch16-224, score 0.77",
            "properties": {
                "class": "truck",
                "detector_class": "truck",
                "refined_label": "box",
                "short_label": "Box-1",
            },
        },
        {
            "node_id": "cm:ent:run-b:Object-1",
            "run_id": "run-b",
            "node_kind": "Entity",
            "entity_type": "Object (unidentified)",
            "label": "Object (unidentified) (tareno-media)",
            "source_agent": "crop relabel: siglip-base-patch16-224, score 0.29 (low conf -> unidentified)",
            "properties": {
                "class": "suitcase",
                "refined_label": "Object (unidentified)",
                "short_label": "Object-1",
            },
        },
        {
            "node_id": "cm:ent:run-b:Object-2",
            "run_id": "run-b",
            "node_kind": "Entity",
            "entity_type": "Object (unidentified)",
            "label": "Object (unidentified) (tareno-media)",
            "source_agent": "crop relabel: siglip-base-patch16-224, score 0.21 (unidentified)",
            "properties": {
                "class": "chair",
                "refined_label": "Object (unidentified)",
                "short_label": "Object-2",
            },
        },
        {
            "node_id": "cm:concept:vehicle_passing",
            "run_id": None,
            "node_kind": "Concept",
            "entity_type": "activity",
            "label": "Vehicle Passing",
            "properties": {
                "concept_id": "vehicle_passing",
                "concept_name": "Vehicle Passing",
                "concept_type": "activity",
                "sensitivity": "standard",
            },
        },
        {
            "node_id": "cm:concept:moving_object",
            "run_id": None,
            "node_kind": "Concept",
            "entity_type": "activity",
            "label": "Moving Object",
            "properties": {
                "concept_id": "moving_object",
                "concept_name": "Moving Object",
                "concept_type": "activity",
                "sensitivity": "standard",
            },
        },
        {
            "node_id": "cm:concept:weapon_probe",
            "run_id": None,
            "node_kind": "Concept",
            "entity_type": "held_or_carried_object",
            "label": "Holding Weapon-Like Object",
            "properties": {
                "concept_id": "weapon_probe",
                "concept_name": "Holding Weapon-Like Object",
                "concept_type": "held_or_carried_object",
                "sensitivity": "sensitive",
                "badge_text": "possible, unverified",
            },
        },
    ]
    edges = [
        # Structural APPEARED_IN (must be excluded from similarity counts)
        {
            "edge_id": "cm:in:run-a:Car-1",
            "src_id": "cm:ent:run-a:Car-1",
            "dst_id": "cm:video:run-a",
            "rel_type": "APPEARED_IN",
            "confidence": 1.0,
            "is_cross_run": False,
        },
        # Concept memberships
        {
            "edge_id": "cm:cpt:moving_object:a1",
            "src_id": "cm:ent:run-a:Car-1",
            "dst_id": "cm:concept:moving_object",
            "rel_type": "SHARES_CONCEPT",
            "confidence": 0.86,
            "is_cross_run": False,
            "sensitivity": "standard",
            "basis": "rule: speed >= 0.03",
        },
        {
            "edge_id": "cm:cpt:moving_object:b1",
            "src_id": "cm:ent:run-b:Box-1",
            "dst_id": "cm:concept:moving_object",
            "rel_type": "SHARES_CONCEPT",
            "confidence": 0.82,
            "is_cross_run": False,
            "sensitivity": "standard",
            "basis": "rule: speed >= 0.03",
        },
        # Single-run standard concept
        {
            "edge_id": "cm:cpt:vehicle_passing:a1",
            "src_id": "cm:ent:run-a:Car-1",
            "dst_id": "cm:concept:vehicle_passing",
            "rel_type": "SHARES_CONCEPT",
            "confidence": 0.91,
            "is_cross_run": False,
            "sensitivity": "standard",
            "basis": "rule: vehicle class moving",
        },
        # Sensitive shared concept
        {
            "edge_id": "cm:cpt:weapon_probe:a",
            "src_id": "cm:ent:run-a:Car-1",
            "dst_id": "cm:concept:weapon_probe",
            "rel_type": "SHARES_CONCEPT",
            "confidence": 0.67,
            "is_cross_run": False,
            "sensitivity": "sensitive",
            "badge_text": "possible, unverified",
            "basis": "siglip probe + geometry",
        },
        {
            "edge_id": "cm:cpt:weapon_probe:b",
            "src_id": "cm:ent:run-b:Box-1",
            "dst_id": "cm:concept:weapon_probe",
            "rel_type": "SHARES_CONCEPT",
            "confidence": 0.64,
            "is_cross_run": False,
            "sensitivity": "sensitive",
            "badge_text": "possible, unverified",
            "basis": "siglip probe + geometry",
        },
        # Strong cross-run edge WITH VLM signal
        {
            "edge_id": "cm:ent:cross-strong",
            "src_id": "cm:ent:run-a:Car-1",
            "dst_id": "cm:ent:run-b:Box-1",
            "rel_type": "SIMILAR_MOTION",
            "confidence": 0.84,
            "is_cross_run": True,
            "includes_vlm_signal": True,
            "basis": "moving right (0.88), shared Moving Object; includes VLM-derived signal",
            "evidence": {
                "component_breakdown": [
                    {"component": "motion_sim", "weight": 0.60, "score": 0.80, "weighted_contribution": 0.48, "active": True},
                    {"component": "vlm_activity", "weight": 0.40, "score": 0.90, "weighted_contribution": 0.36, "active": True},
                ]
            },
        },
        # Weak cross-run edge
        {
            "edge_id": "cm:ent:cross-weak",
            "src_id": "cm:ent:run-a:Car-2",
            "dst_id": "cm:ent:run-b:Object-1",
            "rel_type": "SIMILAR_APPEARANCE_ATTRIBUTES",
            "confidence": 0.52,
            "is_cross_run": True,
            "basis": "visual cosine 0.52 [alpha/beta: exact_system_basis#42]",
        },
    ]
    return nodes, edges


def test_clean_video_name_strips_paths_and_hex_suffix():
    assert clean_video_name("uploads/highway-traffic_a1b2c3d4.webm") == "highway-traffic.webm"
    assert clean_video_name(r"C:\tmp\car-detection_09af12bc.mp4") == "car-detection.mp4"
    assert clean_video_name("8MP-4K-Dahua-SnapYT.App.mp4") == "8MP-4K-Dahua-SnapYT.App.mp4"


def test_determinism_under_shuffled_inputs():
    rec = _sample_record()
    nodes, edges = _sample_nodes_and_edges()
    flt = {"min_strength": 0.5, "include_possible": True, "include_vlm": True}
    s1 = build_context_map_summary(rec, edges, nodes, flt)
    s2 = build_context_map_summary(rec, list(reversed(edges)), list(reversed(nodes)), flt)
    assert s1["text"] == s2["text"]
    assert s1["sections"] == s2["sections"]
    assert s1["based_on"] == s2["based_on"]


def test_filter_respect_possible_slider_and_vlm():
    rec = _sample_record()
    nodes, edges = _sample_nodes_and_edges()

    base = build_context_map_summary(rec, edges, nodes, {"min_strength": 0.5, "include_possible": True, "include_vlm": True})
    assert "Based on: 7 edges at min strength 50%, possible/unverified: ON, VLM signal: ON" == base["based_on"]["line"]
    assert "Holding Weapon-Like Object" in base["text"]
    assert "[possible, unverified]" in base["text"]

    # possible/unverified OFF must completely erase sensitive concepts everywhere
    no_poss = build_context_map_summary(rec, edges, nodes, {"min_strength": 0.5, "include_possible": False, "include_vlm": True})
    assert no_poss["based_on"]["line"] == "Based on: 5 edges at min strength 50%, possible/unverified: OFF, VLM signal: ON"
    assert "Weapon-Like" not in no_poss["text"]
    assert "weapon_probe" not in no_poss["text"]

    # Raising min_strength slider drops weak 0.52 edge and sensitive 0.67/0.64 edges when >= 0.70
    hi = build_context_map_summary(rec, edges, nodes, {"min_strength": 0.70, "include_possible": True, "include_vlm": True})
    assert hi["based_on"]["edge_count"] < base["based_on"]["edge_count"]
    assert "exact_system_basis#42" not in hi["text"]

    # Toggling VLM OFF renormalizes score (0.80 instead of 0.84) & strips VLM suffix
    no_vlm = build_context_map_summary(rec, edges, nodes, {"min_strength": 0.5, "include_possible": False, "include_vlm": False})
    assert "VLM signal: OFF" in no_vlm["based_on"]["line"]
    assert "SIMILAR_MOTION (80%)" in no_vlm["text"]
    assert "includes VLM-derived signal" not in no_vlm["text"]


def test_relabelled_unidentified_verbatim_basis_and_banned_phrase_scan():
    rec = _sample_record()
    nodes, edges = _sample_nodes_and_edges()
    out = build_context_map_summary(rec, edges, nodes, {"min_strength": 0.4, "include_possible": True, "include_vlm": True})
    txt = out["text"]

    # Clean names & provenance marks
    assert "highway-traffic.webm" in txt
    assert "tareno-media.mp4" in txt
    assert "_deadbeef" not in txt
    assert "Car x2" in txt
    assert "Box x1 (relabelled)" in txt
    assert "Object (unidentified) x2" in txt
    assert "built from map data, no model" in txt.lower()
    assert "not accuracy" in txt.lower()

    # Exact verbatim basis preserved in strongest links
    assert "moving right (0.88), shared Moving Object; includes VLM-derived signal" in txt

    # Differences (Only in one video) captured cleanly
    sec_map = {s["key"]: s for s in out["sections"]}
    assert "unique_to_one_video" in sec_map
    uniq_text = " ".join(it["text"] for it in sec_map["unique_to_one_video"]["items"])
    assert "highway-traffic.webm" in uniq_text
    assert "Vehicle Passing" in uniq_text
    assert "tareno-media.mp4" in uniq_text

    # Anti-identity banned phrase scan
    lower_txt = txt.lower()
    for banned in BANNED_SUMMARY_PHRASES:
        assert banned not in lower_txt


def test_edge_cases_zero_shared_one_run_many_runs_outdated_and_zero_entities():
    nodes, edges = _sample_nodes_and_edges()
    rec = _sample_record()

    # 0 shared concepts above high threshold
    high = build_context_map_summary(rec, edges, nodes, {"min_strength": 0.95, "include_possible": True, "include_vlm": True})
    assert "No shared concepts above the current threshold." in high["text"]
    assert all(s["key"] != "strongest_links" for s in high["sections"])

    # 1 run refused
    with pytest.raises(ValueError, match="at least 2"):
        build_context_map_summary(_sample_record(run_ids=["run-a"]), edges, nodes, {})

    # 5+ runs capped with "+N more"
    many_rids = [f"run-{i}" for i in range(6)]
    many_nodes = []
    many_edges = [
        {"edge_id": "c-cpt", "src_id": "cm:ent:run-0:0", "dst_id": "cm:concept:shared", "rel_type": "SHARES_CONCEPT", "confidence": 0.9, "is_cross_run": False}
    ]
    for i, rid in enumerate(many_rids):
        many_nodes.append(
            {
                "node_id": f"cm:video:{rid}",
                "run_id": rid,
                "node_kind": "Video",
                "label": f"cam-{i}.mp4",
                "properties": {"source_name": f"cam-{i}.mp4", "duration_sec": 5.0, "domain_name": "General"},
            }
        )
        many_nodes.append(
            {
                "node_id": f"cm:ent:{rid}:0",
                "run_id": rid,
                "node_kind": "Entity",
                "entity_type": "person",
                "source_agent": "detector",
                "properties": {"class": "person", "refined_label": "person", "short_label": "Person-1"},
            }
        )
        if i > 0:
            many_edges.append(
                {
                    "edge_id": f"c-cpt-{i}",
                    "src_id": f"cm:ent:{rid}:0",
                    "dst_id": "cm:concept:shared",
                    "rel_type": "SHARES_CONCEPT",
                    "confidence": 0.9,
                    "is_cross_run": False,
                }
            )
    many_nodes.append(
        {
            "node_id": "cm:concept:shared",
            "node_kind": "Concept",
            "entity_type": "object",
            "label": "Person",
            "properties": {"concept_id": "shared", "concept_name": "Person", "concept_type": "object", "sensitivity": "standard"},
        }
    )
    many_out = build_context_map_summary(_sample_record(run_ids=many_rids), many_edges, many_nodes, {"min_strength": 0.5})
    assert "+2 more videos (6 total)" in many_out["text"]
    assert "+2 more" in many_out["text"]

    # Outdated + zero entities
    zero_nodes = [n for n in nodes if n["node_kind"] == "Video"]
    outdated = build_context_map_summary(
        _sample_record(status="outdated", invalidated_reason="Source video 'run-a' was deleted."),
        [],
        zero_nodes,
        {},
    )
    assert outdated["status"] == "outdated"
    assert "Outdated Context Map:" in outdated["text"]
    assert "Zero tracked entities" in outdated["text"]
    assert "0 tracked entities" in outdated["text"]


def test_gateway_summary_endpoint_validation_and_404(tmp_path: Path):
    cfg = ArgusSettings(local_data_dir=str(tmp_path / "data"), disable_onnx_for_tests=True)
    rt = build_runtime(repo_root=Path(__file__).resolve().parents[2], data_dir=tmp_path / "data", settings=cfg)
    app = create_app(rt)
    client = TestClient(app)

    assert client.get("/api/v1/context-maps/does-not-exist/summary").status_code == 404

    nodes, edges = _sample_nodes_and_edges()
    cm = ContextMapRecord(
        context_map_id="cm-ep-01",
        name="Endpoint Map",
        run_ids=["run-a", "run-b"],
        nodes=nodes,
        edges=edges,
    )
    rt.store.upsert_context_map(cm)

    resp = client.get("/api/v1/context-maps/cm-ep-01/summary?min_strength=0.6&include_possible=false&include_vlm=false")
    assert resp.status_code == 200
    parsed = ContextMapSummaryResponse.model_validate(resp.json())
    assert parsed.based_on.min_strength_pct == 60
    assert parsed.based_on.include_possible is False
    assert parsed.based_on.include_vlm is False
    assert "Weapon-Like" not in parsed.text
