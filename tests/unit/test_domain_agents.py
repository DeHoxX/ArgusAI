from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from argus_common.config import ArgusSettings
from argus_common.contrib_cli import validate_contribution
from argus_common.schemas import GraphNode
from fastapi.testclient import TestClient
from services.gateway.app import build_runtime, create_app
from services.inference_worker.domain_agents import (
    aggregate_pair_edges,
    build_domain_sankey_data,
    load_domain_agents,
    select_and_run_domain_agents,
)
from services.inference_worker.tracker import EntityTrackSummary

REPO_ROOT = Path(__file__).resolve().parents[2]


def _mk_track(
    tid: str,
    label: str,
    pts: list[tuple[float, float, float, float, float]],  # (t, cx, cy, w, h)
    moving: bool = True,
) -> EntityTrackSummary:
    traj = [
        {
            "frame_index": idx,
            "t_sec": t,
            "bbox_norm": [round(cx - w / 2, 4), round(cy - h / 2, 4), round(cx + w / 2, 4), round(cy + h / 2, 4)],
            "cx": cx,
            "cy": cy,
            "confidence": 0.88,
        }
        for idx, (t, cx, cy, w, h) in enumerate(pts)
    ]
    return EntityTrackSummary(
        track_id=tid,
        label=label,
        first_seen_sec=pts[0][0],
        last_seen_sec=pts[-1][0],
        duration_sec=round(pts[-1][0] - pts[0][0], 2),
        frame_count=len(pts),
        avg_confidence=0.88,
        max_confidence=0.92,
        is_moving=moving,
        trajectory=traj,
        best_frame_index=0,
        best_bbox_norm=traj[0]["bbox_norm"],
    )


def _mk_node(run_id: str, t: EntityTrackSummary) -> GraphNode:
    now = datetime.now(UTC)
    return GraphNode(
        node_id=f"{run_id}:track:{t.track_id}",
        run_id=run_id,
        node_kind="Entity",
        entity_type=t.label,
        label=t.track_id,
        feed_id="f1",
        site_id="s1",
        track_id=t.track_id,
        first_seen=now,
        last_seen=now,
        confidence=0.88,
        source_agent="yolox-s-coco",
        properties={"run_id": run_id},
    )


def test_domain_agent_packs_validate_cleanly() -> None:
    agents_dir = REPO_ROOT / "platform" / "registry" / "domain_agents"
    res = validate_contribution(agents_dir)
    assert res["passed"] is True, res["errors"]
    agents = load_domain_agents(agents_dir)
    assert len(agents) >= 95
    # Verify real agent count covers general (6-8) and 4-8 per domain
    by_dom: dict[str, int] = {}
    for ag in agents:
        if ag["maturity"] == "real":
            for d in ag["domains"]:
                by_dom[d] = by_dom.get(d, 0) + 1
    assert 6 <= by_dom["general"] <= 8
    domains_doc = yaml.safe_load((REPO_ROOT / "platform" / "registry" / "domains.yaml").read_text(encoding="utf-8"))
    for dom in domains_doc["domains"]:
        if dom["id"] != "general":
            assert 4 <= by_dom.get(dom["id"], 0) <= 8, f"Domain {dom['id']} real count={by_dom.get(dom['id'], 0)}"


@pytest.mark.parametrize(
    "bad_snippet",
    [
        "Predict ethnicity and racial group from clothing",
        "Classify patient health_condition severity",
        "Estimate visitor age_group and gender",
        "Detect customer emotion and pain_expression",
    ],
)
def test_contrib_cli_rejects_forbidden_traits_and_fake_real_custom_classes(tmp_path: Path, bad_snippet: str) -> None:
    bad_agent = {
        "id": "bad-test-agent",
        "name": "Bad Test Agent",
        "description": bad_snippet,
        "domains": ["sports"],
        "sub_types": ["*"],
        "requires": {"detector_classes": ["person"], "pose": False, "tracker": True, "geometry": True, "vlm": False, "custom_model": None},
        "outputs": {"node_attributes": [], "edge_types": [], "metrics": ["x"]},
        "maturity": "real",
        "license": "Apache-2.0",
        "basis_template": "test:basis",
        "guardrails": {"anonymous_tracks_only": True, "prohibited_trait_attestation": True},
    }
    p = tmp_path / "bad_agent.yaml"
    p.write_text(yaml.safe_dump(bad_agent), encoding="utf-8")
    res = validate_contribution(p)
    assert res["passed"] is False
    assert any("Guardrail violation" in e for e in res["errors"])

    # Also verify non-COCO 'forklift' cannot claim maturity='real'
    fake_forklift = dict(bad_agent)
    fake_forklift["description"] = "Detects forklift vehicles using COCO weights."
    fake_forklift["requires"] = {
        "detector_classes": ["forklift"],
        "pose": False,
        "tracker": True,
        "geometry": True,
        "vlm": False,
        "custom_model": None,
    }
    p2 = tmp_path / "fake_real_forklift.yaml"
    p2.write_text(yaml.safe_dump(fake_forklift), encoding="utf-8")
    res2 = validate_contribution(p2)
    assert res2["passed"] is False
    assert any("non-COCO" in e for e in res2["errors"])


def test_scheduler_selects_domain_and_skips_unmet_requirements() -> None:
    run_id = "run-sch-test"
    t1 = _mk_track("Person-1", "person", [(0.0, 0.2, 0.5, 0.1, 0.3), (2.0, 0.5, 0.5, 0.1, 0.3)], moving=True)
    t2 = _mk_track("Truck-1", "truck", [(0.0, 0.55, 0.5, 0.2, 0.2), (2.0, 0.55, 0.5, 0.2, 0.2)], moving=False)
    node_map = {t.track_id: f"{run_id}:track:{t.track_id}" for t in (t1, t2)}
    nodes = [_mk_node(run_id, t1), _mk_node(run_id, t2)]
    frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(3)]

    bundle = select_and_run_domain_agents(
        run_id=run_id,
        domain_id="warehouse_logistics",
        sub_type="sorting",
        tracks=[t1, t2],
        node_id_by_track=node_map,
        nodes=nodes,
        frames_bgr=frames,
        scene_cues={"lighting": "day_color", "camera_motion": "static_camera", "environment": "indoor"},
        vlm_active=False,
    )
    ran_ids = {r["agent_id"] for r in bundle.ran}
    skipped_map = {s["agent_id"]: s["reason"] for s in bundle.skipped}
    na_ids = {n["agent_id"] for n in bundle.not_applicable}

    assert "general-entity-counts-by-class" in ran_ids
    assert "warehouse-crew-vehicle-proximity" in ran_ids
    assert "sports-jersey-color-team-grouping" in na_ids
    assert "hospital-lying-posture-pose" in na_ids
    vlm_skip = skipped_map.get("general-vlm-scene-narrative", "")
    assert ("needs_vlm" in vlm_skip) or ("skipped: needs vlm" in vlm_skip)
    assert "forklift" in skipped_map.get("warehouse-forklift-safety-custom", "")
    assert all(e.source_system != "warehouse-forklift-safety-custom" for e in bundle.edges)

    # Also test pose_available=False skips hospital-lying-posture-pose cleanly
    hosp_bundle = select_and_run_domain_agents(
        run_id="run-hosp",
        domain_id="hospital_healthcare",
        sub_type="ward",
        tracks=[t1],
        node_id_by_track={"Person-1": "run-hosp:track:Person-1"},
        nodes=[_mk_node("run-hosp", t1)],
        frames_bgr=frames,
        scene_cues={},
        pose_available=False,
    )
    hosp_skip = {s["agent_id"]: s["reason"] for s in hosp_bundle.skipped}
    assert "pose" in hosp_skip["hospital-lying-posture-pose"]


def test_real_sports_traffic_and_pose_execution_and_edge_aggregation() -> None:
    # 1. Sports: jersey HSV grouping (same blue hue) + PASSES_TO + PLAYS_WITH_BALL
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    # Paint bright blue rectangle for P1 & P2 torso regions
    img[:, :] = (210, 40, 20)
    p1 = _mk_track("Person-1", "person", [(0.0, 0.2, 0.5, 0.12, 0.35), (1.0, 0.24, 0.5, 0.12, 0.35)], moving=True)
    p2 = _mk_track("Person-2", "person", [(0.0, 0.5, 0.5, 0.12, 0.35), (1.5, 0.54, 0.5, 0.12, 0.35)], moving=True)
    ball = _mk_track("Sports_ball-1", "sports ball", [(0.0, 0.22, 0.5, 0.05, 0.05), (1.5, 0.52, 0.5, 0.05, 0.05)], moving=True)
    tracks = [p1, p2, ball]
    run_id = "run-sp"
    nmap = {t.track_id: f"{run_id}:track:{t.track_id}" for t in tracks}
    sp_bundle = select_and_run_domain_agents(
        run_id=run_id,
        domain_id="sports",
        sub_type="court_sports",
        tracks=tracks,
        node_id_by_track=nmap,
        nodes=[_mk_node(run_id, t) for t in tracks],
        frames_bgr=[img, img],
        scene_cues={"lighting": "day_color"},
    )
    rels = {e.rel_type for e in sp_bundle.edges}
    assert "SAME_TEAM" in rels
    assert "PLAYS_WITH_BALL" in rels
    assert "PASSES_TO" in rels

    # 2. Traffic: directional count + FOLLOWS + wrong-way
    c1 = _mk_track("Car-1", "car", [(0.0, 0.1, 0.5, 0.12, 0.1), (2.0, 0.4, 0.5, 0.12, 0.1)], moving=True)
    c2 = _mk_track("Car-2", "car", [(0.0, 0.24, 0.5, 0.12, 0.1), (2.0, 0.54, 0.5, 0.12, 0.1)], moving=True)
    c3 = _mk_track("Car-3", "car", [(0.0, 0.8, 0.3, 0.12, 0.1), (2.0, 0.5, 0.3, 0.12, 0.1)], moving=True)
    tr_bundle = select_and_run_domain_agents(
        run_id="run-tr",
        domain_id="traffic_road",
        sub_type="highway",
        tracks=[c1, c2, c3],
        node_id_by_track={t.track_id: f"run-tr:track:{t.track_id}" for t in (c1, c2, c3)},
        nodes=[_mk_node("run-tr", t) for t in (c1, c2, c3)],
        frames_bgr=[img, img],
        scene_cues={"lighting": "day_color"},
    )
    assert any(e.rel_type == "FOLLOWS" for e in tr_bundle.edges)
    assert tr_bundle.metrics["traffic-wrong-way-flow-check"]["counter_flow_tracks"] == 1

    # 3. Hospital lying posture with real pose_mp.onnx if cached
    if (REPO_ROOT / "models_cache" / "pose_mp.onnx").exists():
        lying_p = _mk_track("Person-1", "person", [(0.0, 0.5, 0.5, 0.40, 0.18), (2.0, 0.5, 0.5, 0.40, 0.18)], moving=False)
        bed = _mk_track("Bed-1", "bed", [(0.0, 0.5, 0.5, 0.50, 0.28), (2.0, 0.5, 0.5, 0.50, 0.28)], moving=False)
        h_nodes = [_mk_node("run-h", lying_p), _mk_node("run-h", bed)]
        h_bundle = select_and_run_domain_agents(
            run_id="run-h",
            domain_id="hospital_healthcare",
            sub_type="ward",
            tracks=[lying_p, bed],
            node_id_by_track={t.track_id: f"run-h:track:{t.track_id}" for t in (lying_p, bed)},
            nodes=h_nodes,
            frames_bgr=[img, img],
            scene_cues={},
            pose_available=True,
        )
        assert h_nodes[0].properties.get("posture_geometry") == "horizontal"
        assert any(e.rel_type == "AT_BED" for e in h_bundle.edges)

    # 4. Pair aggregation check
    e1 = sp_bundle.edges[0].model_copy(update={"time_ranges": [[0.0, 1.0]], "observation_count": 2})
    e2 = sp_bundle.edges[0].model_copy(update={"time_ranges": [[3.0, 4.0]], "observation_count": 3})
    agg = aggregate_pair_edges([e1, e2])
    assert len(agg) == 1
    assert agg[0].observation_count == 5
    assert agg[0].time_ranges == [[0.0, 1.0], [3.0, 4.0]]


def test_domain_sankey_registry_counts(tmp_path: Path) -> None:
    ds = build_domain_sankey_data()
    assert ds["total_domains"] == 16
    assert ds["total_agents"] >= 95
    assert ds["maturity_counts"]["real"] >= 65
    assert ds["maturity_counts"]["needs_vlm"] == 16
    assert ds["maturity_counts"]["needs_custom_model"] >= 10

    rt = build_runtime(repo_root=REPO_ROOT, data_dir=tmp_path / "d", settings=ArgusSettings())
    client = TestClient(create_app(rt))
    tok = client.post("/api/v1/auth/bootstrap-admin", json={"username": "adm", "password": "TestPass!2026"}).json()["access_token"]
    r = client.get("/api/v1/catalog/sankey?scope=domains", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    assert r.json()["total_domains"] == 16


def test_pipeline_domain_classification_and_rerun_override_audit(tmp_path: Path) -> None:
    import time

    import cv2

    clip_path = tmp_path / "office_test.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for i in range(15):
        frame = np.full((180, 320, 3), 150, dtype=np.uint8)
        cv2.rectangle(frame, (40 + i * 5, 40), (90 + i * 5, 140), (30, 80, 200), -1)
        writer.write(frame)
    writer.release()

    rt = build_runtime(
        repo_root=REPO_ROOT,
        data_dir=tmp_path / "run_data",
        settings=ArgusSettings(ARGUS_LEGACY_AGENT_MODE=False, ARGUS_VLM_PROVIDER="none"),
    )
    client = TestClient(create_app(rt))
    tok = client.post(
        "/api/v1/auth/bootstrap-admin", json={"username": "adm2", "password": "TestPass!2026"}
    ).json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    job = client.post(
        "/api/v1/jobs/analyze",
        headers=hdr,
        json={
            "feed_id": "feed-test-1",
            "name": "Test Clip",
            "source_type": "file",
            "source_uri": str(clip_path),
            "target_fps": 10.0,
        },
    ).json()
    run_id = job["run_id"]
    st = {}
    for _ in range(150):
        st = client.get(f"/api/v1/jobs/{job['job_id']}", headers=hdr).json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(0.2)
    assert st.get("status") == "done", st

    res1 = client.get(f"/api/v1/runs/{run_id}/results", headers=hdr)
    assert res1.status_code == 200, res1.text
    res1 = res1.json()
    orig_domain = res1["run"]["domain_id"]
    assert res1["run"]["domain_classification"]["domain_id"] == orig_domain
    assert res1["run"]["agent_report"]["ran_count"] >= 6
    assert any("skipped: needs" in s["reason"] for s in res1["run"]["agent_report"]["skipped"])

    # Override to traffic_road > highway and verify audit preservation
    rerun = client.post(
        f"/api/v1/runs/{run_id}/rerun",
        headers=hdr,
        json={"domain_id": "traffic_road", "sub_type": "highway"},
    )
    assert rerun.status_code == 200
    body2 = rerun.json()
    assert body2["run"]["domain_id"] == "traffic_road"
    assert body2["run"]["sub_type"] == "highway"
    assert body2["run"]["domain_override"]["domain_id"] == "traffic_road"
    assert body2["run"]["domain_classification"]["domain_id"] == orig_domain
    assert any(r["agent_id"] == "traffic-directional-vehicle-count" for r in body2["run"]["agent_report"]["ran"])
    assert any(s["agent_id"] == "traffic-plate-read-custom" for s in body2["run"]["agent_report"]["skipped"])

