"""Unit tests for v0.7.0 Entity/Run Fingerprints, Concept Registry, Sensitive Gate, and Lazy Migration."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from argus_common.contrib_cli import validate_contribution
from argus_common.schemas import AnalysisRunRecord, ContextMapRecord, GraphEdge, GraphNode
from argus_common.storage import EmbeddedGraphStore, LocalObjectStore, StateStore
from services.inference_worker.concepts import score_entity_and_run_concepts
from services.inference_worker.fingerprints import (
    FINGERPRINT_SCHEMA_VERSION,
    compute_appearance_attributes,
    compute_motion_descriptor,
    decode_f16_b64,
    encode_f16_b64,
    ensure_run_fingerprints,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_concepts_yaml_validates_and_rejects_guardrail_violations(tmp_path: Path) -> None:
    res = validate_contribution(REPO_ROOT / "platform" / "registry" / "concepts.yaml", repo_root=REPO_ROOT)
    assert res["passed"] is True, res["errors"]

    bad_trait = tmp_path / "bad_trait_concepts.yaml"
    bad_trait.write_text(
        """schema_version: "1.0"
confidence_calibration:
  raw_low: 0.04
  raw_high: 0.22
  min_conf: 0.10
  max_conf: 0.95
  note: "Similarity calibration note for test validation"
concepts:
  - id: bad_age
    type: object
    display_name: "Age Guess"
    sensitivity: standard
    min_confidence_floor: 0.45
    margin_vs_negative: 0.01
    positive_prompts: ["person age_group estimate"]
    negative_prompts: ["none of these"]
""",
        encoding="utf-8",
    )
    bad_res = validate_contribution(bad_trait, repo_root=REPO_ROOT)
    assert bad_res["passed"] is False
    assert any("prohibited" in e.lower() for e in bad_res["errors"])

    bad_sens = tmp_path / "bad_sens_concepts.yaml"
    bad_sens.write_text(
        """schema_version: "1.0"
confidence_calibration:
  raw_low: 0.04
  raw_high: 0.22
  min_conf: 0.10
  max_conf: 0.95
  note: "Similarity calibration note for test validation"
concepts:
  - id: sens_low_floor
    type: held_or_carried_object
    display_name: "Sensitive Probe"
    sensitivity: sensitive
    badge_text: "confirmed"
    min_confidence_floor: 0.30
    margin_vs_negative: 0.02
    positive_prompts: ["object in hand"]
    negative_prompts: ["empty hands"]
""",
        encoding="utf-8",
    )
    sens_res = validate_contribution(bad_sens, repo_root=REPO_ROOT)
    assert sens_res["passed"] is False


def test_motion_appearance_and_f16_embedding_compact_roundtrip() -> None:
    traj = [
        {"frame_index": 0, "t_sec": 0.0, "bbox_norm": [0.10, 0.30, 0.20, 0.50]},
        {"frame_index": 10, "t_sec": 1.0, "bbox_norm": [0.30, 0.30, 0.40, 0.50]},
        {"frame_index": 20, "t_sec": 2.0, "bbox_norm": [0.50, 0.30, 0.62, 0.52]},
    ]
    mot = compute_motion_descriptor(traj, 0.0, 2.0)
    assert mot["dominant_dir"] == "left_to_right"
    assert mot["enter_side"] == "left"
    assert mot["mean_speed"] > 0.15
    assert len(mot["dir_hist_8bin"]) == 8
    assert mot["straightness"] > 0.95

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[22:58, 22:78] = (200, 100, 50)
    app = compute_appearance_attributes(img, [0.0, 0.0, 1.0, 1.0], "person")
    assert len(app["upper_hsv_hist"]) == 12
    assert len(app["lower_hsv_hist"]) == 12

    vec = np.linspace(-1.0, 1.0, 768, dtype=np.float32)
    b64, dim = encode_f16_b64(vec)
    assert dim == 768
    assert len(b64) <= 2100
    dec = decode_f16_b64(b64, dim)
    assert dec is not None
    assert float(np.dot(vec / np.linalg.norm(vec), dec)) > 0.999


def test_rule_concepts_work_without_model_and_sensitive_requires_siglip_and_geometry(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "argus.db")
    gstore = EmbeddedGraphStore(tmp_path / "graph.db")
    ostore = LocalObjectStore(tmp_path)
    now = datetime.now(UTC)
    run_id = "run-old-01"

    run_rec = AnalysisRunRecord(
        run_id=run_id,
        feed_id="cam-road",
        site_id="s1",
        source_name="road.mp4",
        duration_sec=5.0,
        fps=5.0,
        frames_analyzed=25,
        summary_text="Tracked 2 object(s)",
        entity_count=2,
        edge_count=1,
        domain_id="traffic_road",
        domain_name="Traffic & Road",
        sub_type="urban_street",
        sub_type_name="urban street",
    )
    store.upsert_analysis_run(run_rec)

    gstore.upsert_node(
        GraphNode(
            node_id=f"{run_id}:track:Car-1",
            run_id=run_id,
            node_kind="Entity",
            entity_type="car",
            label="Car-1",
            feed_id="cam-road",
            site_id="s1",
            track_id="Car-1",
            first_seen=now,
            last_seen=now,
            confidence=0.9,
            source_agent="yolox-s-coco",
            properties={
                "class": "car",
                "first_seen_sec": 0.0,
                "last_seen_sec": 3.0,
                "trajectory": [
                    {"t_sec": 0.0, "bbox_norm": [0.1, 0.4, 0.25, 0.55]},
                    {"t_sec": 1.5, "bbox_norm": [0.4, 0.4, 0.55, 0.55]},
                    {"t_sec": 3.0, "bbox_norm": [0.7, 0.4, 0.85, 0.55]},
                ],
            },
        )
    )
    gstore.upsert_node(
        GraphNode(
            node_id=f"{run_id}:track:Person-1",
            run_id=run_id,
            node_kind="Entity",
            entity_type="person",
            label="Person-1",
            feed_id="cam-road",
            site_id="s1",
            track_id="Person-1",
            first_seen=now,
            last_seen=now,
            confidence=0.88,
            source_agent="yolox-s-coco",
            properties={
                "class": "person",
                "first_seen_sec": 0.0,
                "last_seen_sec": 3.0,
                "trajectory": [
                    {"t_sec": 0.0, "bbox_norm": [0.65, 0.45, 0.72, 0.70]},
                    {"t_sec": 3.0, "bbox_norm": [0.75, 0.45, 0.82, 0.70]},
                ],
            },
        )
    )
    gstore.upsert_edge(
        GraphEdge(
            edge_id=f"{run_id}:e1",
            run_id=run_id,
            src_id=f"{run_id}:track:Person-1",
            dst_id=f"{run_id}:track:Car-1",
            rel_type="NEAR",
            relation="near",
            t_start=now,
            t_end=now,
            duration_sec=2.0,
            confidence=0.85,
            observed_or_inferred="observed",
            basis_type="spatial",
            basis="spatial:near",
            source_system="geometry.proximity",
            clip_uri="s3://local/clips/test.mp4",
        )
    )

    # Lazy migration runs cleanly with empty models_cache (no SigLIP loaded)
    rf, efs = ensure_run_fingerprints(store, gstore, ostore, run_rec, models_cache_dir=tmp_path / "no_models")
    assert rf.schema_version == FINGERPRINT_SCHEMA_VERSION
    assert len(efs) == 2
    car_fp = next(f for f in efs if f.track_id == "Car-1")
    pers_fp = next(f for f in efs if f.track_id == "Person-1")
    assert any(c["concept_id"] == "vehicle_passing" and c["matched_rule"] for c in car_fp.concept_scores)
    assert any(c["concept_id"] == "person_near_vehicle" and c["matched_rule"] for c in pers_fp.concept_scores)
    assert any(c["concept_id"] == "scene_road" for c in rf.run_concepts)
    # Without SigLIP model, sensitive concept MUST NOT fire
    assert not any(c["concept_id"] == "person_holding_weapon_like_object" for c in pers_fp.concept_scores)

    # Also test deleting run invalidates context map without deleting other runs
    cm = ContextMapRecord(context_map_id="cmap-1", name="Test Map", run_ids=[run_id, "run-other"])
    store.upsert_context_map(cm)
    assert store.delete_analysis_run(run_id) is True
    cm_after = store.get_context_map("cmap-1")
    assert cm_after is not None
    assert cm_after.status == "outdated"
    assert "deleted" in cm_after.invalidated_reason.lower()
    # Keep score_entity_and_run_concepts imported cleanly
    assert callable(score_entity_and_run_concepts)
    store.close()
    gstore.close()
