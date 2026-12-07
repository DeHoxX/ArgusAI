"""Declarative hierarchical domain agent loader, requirement-gated scheduler, and deterministic executors."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from argus_common.schemas import GraphEdge, GraphNode

from services.inference_worker.detectors import COCO_CLASSES
from services.inference_worker.domain_classifier import REPO_ROOT
from services.inference_worker.relationships import (
    _contiguous_intervals,
    _edge_id,
    _fmt_mmss,
    _sync_pairs,
)
from services.inference_worker.tracker import EntityTrackSummary

DEFAULT_DOMAIN_AGENTS_DIR = REPO_ROOT / "platform" / "registry" / "domain_agents"
DEFAULT_DOMAINS_YAML = REPO_ROOT / "platform" / "registry" / "domains.yaml"
DEFAULT_MODELS_CACHE = REPO_ROOT / "models_cache"
COCO_CLASS_SET = set(COCO_CLASSES)


def load_domain_agents(agents_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load all declarative domain and general agent specifications."""
    target = agents_dir or DEFAULT_DOMAIN_AGENTS_DIR
    if not target.exists():
        return []
    agents: list[dict[str, Any]] = []
    for fpath in sorted(target.glob("*.yaml")):
        doc = yaml.safe_load(fpath.read_text(encoding="utf-8")) or {}
        for item in doc.get("agents", []):
            if isinstance(item, dict):
                agents.append(item)
    return agents


@dataclass
class AgentExecutionBundle:
    """Structured output returned by the domain agent scheduler."""

    domain_id: str
    sub_type: str
    node_attributes: dict[str, dict[str, Any]] = field(default_factory=dict)  # node_id -> attrs
    edges: list[GraphEdge] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    timeline_items: list[dict[str, Any]] = field(default_factory=list)
    ran: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    not_applicable: list[dict[str, Any]] = field(default_factory=list)

    def to_agent_report(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "sub_type": self.sub_type,
            "ran": self.ran,
            "skipped": self.skipped,
            "not_applicable": self.not_applicable,
            "ran_count": len(self.ran),
            "skipped_count": len(self.skipped),
            "not_applicable_count": len(self.not_applicable),
        }


def check_agent_requirements(
    agent: dict[str, Any],
    *,
    available_classes: set[str],
    pose_available: bool,
    tracker_available: bool,
    geometry_available: bool,
    vlm_active: bool,
    loaded_custom_models: set[str],
) -> tuple[bool, str]:
    """Return (True, '') when requirements are satisfied, else (False, 'skipped: needs ...')."""
    mat = str(agent.get("maturity", "planned"))
    req = agent.get("requires") or {}

    if mat == "planned":
        cm = req.get("custom_model")
        return False, f"skipped: needs {cm or 'planned implementation'}"

    if req.get("vlm") and not vlm_active:
        return False, "skipped: needs vlm"

    cm = req.get("custom_model")
    if cm and str(cm) not in loaded_custom_models:
        return False, f"skipped: needs custom_model:{cm}"

    for cls_name in req.get("detector_classes", []):
        if cls_name not in available_classes:
            return False, f"skipped: needs detector_class:{cls_name}"

    if req.get("pose") and not pose_available:
        return False, "skipped: needs pose (pose_mp.onnx)"

    if req.get("tracker") and not tracker_available:
        return False, "skipped: needs tracker"

    if req.get("geometry") and not geometry_available:
        return False, "skipped: needs geometry"

    if mat == "needs_vlm" and not vlm_active:
        return False, "skipped: needs vlm"

    if mat == "needs_custom_model" and (not cm or str(cm) not in loaded_custom_models):
        return False, f"skipped: needs {cm or 'custom_model'}"

    return True, ""


def _compass_8(dx: float, dy: float) -> str:
    if math.hypot(dx, dy) < 0.025:
        return "stationary"
    ang = math.degrees(math.atan2(-dy, dx))  # screen y points down; +north is -dy
    dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    return dirs[int(((ang + 22.5) % 360) // 45)]


def _track_vector(t: EntityTrackSummary) -> tuple[float, float, float, float]:
    """Return (dx, dy, dist, speed_norm_per_s)."""
    if len(t.trajectory) < 2:
        return 0.0, 0.0, 0.0, 0.0
    p0, p1 = t.trajectory[0], t.trajectory[-1]
    dx = float(p1["cx"]) - float(p0["cx"])
    dy = float(p1["cy"]) - float(p0["cy"])
    dist = math.hypot(dx, dy)
    dt = max(0.2, float(t.duration_sec or (float(p1["t_sec"]) - float(p0["t_sec"]))))
    return dx, dy, dist, dist / dt


def _make_edge(
    *,
    run_id: str,
    src_id: str,
    dst_id: str,
    rel_type: str,
    relation: str,
    t0: float,
    t1: float,
    obs_count: int,
    time_ranges: list[list[float]],
    confidence: float,
    basis_type: str,
    basis: str,
    source_system: str,
    clip_uri: str,
    video_start_ts: datetime,
    min_distance: float | None = None,
    observed_or_inferred: str = "inferred",
) -> GraphEdge:
    return GraphEdge(
        edge_id=_edge_id(run_id, src_id, rel_type, dst_id),
        run_id=run_id,
        src_id=src_id,
        dst_id=dst_id,
        rel_type=rel_type,
        relation=relation,
        t_start=video_start_ts + timedelta(seconds=t0),
        t_end=video_start_ts + timedelta(seconds=max(t0, t1)),
        duration_sec=round(max(0.0, t1 - t0), 2),
        observation_count=max(1, obs_count),
        time_ranges=time_ranges,
        min_distance=round(min_distance, 4) if min_distance is not None else None,
        confidence=round(min(1.0, max(0.05, confidence)), 3),
        observed_or_inferred=observed_or_inferred,  # type: ignore[arg-type]
        basis_type=basis_type,  # type: ignore[arg-type]
        basis=basis,
        source_system=source_system,
        clip_uri=clip_uri or "memory://clip",
        frame_offset_ms=max(0, int(t0 * 1000)),
    )


def aggregate_pair_edges(edges: list[GraphEdge]) -> list[GraphEdge]:
    """Collapse repeated edges sharing (src_id, rel_type, dst_id) into a single edge with merged time_ranges."""
    grouped: dict[tuple[str, str, str], list[GraphEdge]] = {}
    for e in edges:
        grouped.setdefault((e.src_id, e.rel_type, e.dst_id), []).append(e)

    merged_out: list[GraphEdge] = []
    for (src_id, rel_type, dst_id), bucket in grouped.items():
        if len(bucket) == 1:
            merged_out.append(bucket[0])
            continue
        bucket.sort(key=lambda e: e.t_start)
        first = bucket[0]
        ranges: list[list[float]] = []
        for item in bucket:
            if item.time_ranges:
                ranges.extend(item.time_ranges)
            else:
                s0 = round(item.frame_offset_ms / 1000.0, 2)
                s1 = round(s0 + item.duration_sec, 2)
                ranges.append([s0, s1])
        ranges.sort(key=lambda r: (r[0], r[1]))
        coalesced: list[list[float]] = []
        for rng in ranges:
            if not coalesced or rng[0] > coalesced[-1][1] + 0.35:
                coalesced.append([rng[0], rng[1]])
            else:
                coalesced[-1][1] = max(coalesced[-1][1], rng[1])

        total_dur = round(sum(max(0.0, r[1] - r[0]) for r in coalesced), 2)
        total_obs = sum(max(1, e.observation_count) for e in bucket)
        dists = [e.min_distance for e in bucket if e.min_distance is not None]
        merged_out.append(
            first.model_copy(
                update={
                    "edge_id": _edge_id(first.run_id or "", src_id, rel_type, dst_id),
                    "t_start": min(e.t_start for e in bucket),
                    "t_end": max(e.t_end for e in bucket),
                    "duration_sec": total_dur,
                    "observation_count": total_obs,
                    "time_ranges": coalesced,
                    "min_distance": round(min(dists), 4) if dists else None,
                    "confidence": round(max(e.confidence for e in bucket), 3),
                    "basis": f"{first.basis} ({len(coalesced)} window(s), {total_obs} obs)",
                }
            )
        )
    return merged_out


def _run_pose_posture_check(
    tracks: list[EntityTrackSummary],
    pose_model_path: Path,
    track_records_by_id: dict[str, Any],
    fallback_frames: list[np.ndarray],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Lazily run pose_mp.onnx on person crops to record upright vs horizontal geometry only."""
    person_tracks = [t for t in tracks if t.label == "person"]
    if not person_tracks:
        return {}, 0

    sess = ort.InferenceSession(str(pose_model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    node_updates: dict[str, dict[str, Any]] = {}
    horiz_count = 0
    try:
        for t in person_tracks:
            rec = track_records_by_id.get(t.track_id)
            img = getattr(rec, "best_image_bgr", None) if rec is not None else None
            if img is None and fallback_frames:
                img = fallback_frames[min(len(fallback_frames) - 1, max(0, len(fallback_frames) // 2))]
            if img is None:
                continue
            h, w = img.shape[:2]
            bx = getattr(rec, "best_bbox_norm", None) if rec is not None else None
            if not bx and t.trajectory:
                bx = t.trajectory[len(t.trajectory) // 2]["bbox_norm"]
            if not bx:
                continue
            x1 = max(0, min(w - 2, int(bx[0] * w)))
            y1 = max(0, min(h - 2, int(bx[1] * h)))
            x2 = max(x1 + 2, min(w, int(bx[2] * w)))
            y2 = max(y1 + 2, min(h, int(bx[3] * h)))
            crop = img[y1:y2, x1:x2]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rsz = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            outs = sess.run(None, {in_name: rsz[None, ...]})
            lm = outs[0][0].reshape(39, 5)
            pose_conf = float(outs[1][0][0])
            # Landmarks 11,12 = shoulders; 23,24 = hips
            sh_x = 0.5 * (lm[11, 0] + lm[12, 0])
            sh_y = 0.5 * (lm[11, 1] + lm[12, 1])
            hp_x = 0.5 * (lm[23, 0] + lm[24, 0])
            hp_y = 0.5 * (lm[23, 1] + lm[24, 1])
            torso_dx = abs(float(sh_x - hp_x))
            torso_dy = abs(float(sh_y - hp_y))
            bbox_ar = (bx[2] - bx[0]) / max(1e-4, (bx[3] - bx[1]))
            if (pose_conf >= 0.35 and torso_dx > torso_dy * 1.15) or bbox_ar >= 1.25:
                posture = "horizontal"
                horiz_count += 1
            else:
                posture = "upright"
            node_updates[t.track_id] = {
                "posture_geometry": posture,
                "pose_confidence": round(pose_conf, 3),
                "bbox_aspect_ratio": round(bbox_ar, 2),
            }
    finally:
        del sess
        gc.collect()
    return node_updates, horiz_count


def _extract_torso_hsv(img: np.ndarray, bbox_norm: list[float]) -> tuple[np.ndarray, float] | None:
    """Compute torso clothing HSV histogram & dominant hue cleanly (excludes upper head/face)."""
    h, w = img.shape[:2]
    bw = bbox_norm[2] - bbox_norm[0]
    bh = bbox_norm[3] - bbox_norm[1]
    x1 = max(0, min(w - 2, int((bbox_norm[0] + 0.25 * bw) * w)))
    x2 = max(x1 + 2, min(w, int((bbox_norm[0] + 0.75 * bw) * w)))
    y1 = max(0, min(h - 2, int((bbox_norm[1] + 0.22 * bh) * h)))
    y2 = max(y1 + 2, min(h, int((bbox_norm[1] + 0.58 * bh) * h)))
    torso = img[y1:y2, x1:x2]
    if torso.size == 0:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist)) or 1.0
    dom_hue = float(np.median(hsv[:, :, 0]))
    return hist / norm, dom_hue


def select_and_run_domain_agents(
    *,
    run_id: str,
    domain_id: str,
    sub_type: str,
    tracks: list[EntityTrackSummary],
    node_id_by_track: dict[str, str],
    nodes: list[GraphNode],
    frames_bgr: list[np.ndarray],
    scene_cues: dict[str, Any],
    vlm_active: bool = False,
    vlm_summary: str = "",
    clip_uri: str = "memory://clip",
    video_start_ts: datetime | None = None,
    available_classes: set[str] | None = None,
    pose_available: bool | None = None,
    loaded_custom_models: set[str] | None = None,
    track_records_by_id: dict[str, Any] | None = None,
    agents_dir: Path | None = None,
    models_cache_dir: Path | None = None,
) -> AgentExecutionBundle:
    """Schedule and execute ONLY selected domain + general agents whose requirements are met."""
    all_agents = load_domain_agents(agents_dir)
    cache_dir = models_cache_dir or DEFAULT_MODELS_CACHE
    pose_path = cache_dir / "pose_mp.onnx"
    pose_ok = pose_path.exists() if pose_available is None else pose_available
    cls_ok = set(available_classes) if available_classes is not None else set(COCO_CLASS_SET)
    custom_ok = set(loaded_custom_models or set())
    tracker_ok = True
    geometry_ok = True
    v_start = video_start_ts or datetime.now()

    bundle = AgentExecutionBundle(domain_id=domain_id, sub_type=sub_type)
    node_by_id = {n.node_id: n for n in nodes}
    t_recs = track_records_by_id or {}

    selected_agents: list[dict[str, Any]] = []
    for ag in all_agents:
        ag_domains = list(ag.get("domains", []))
        ag_subs = list(ag.get("sub_types", ["*"]))
        dom_match = ("general" in ag_domains) or (domain_id in ag_domains)
        sub_match = ("*" in ag_subs) or (sub_type in ag_subs)
        if not dom_match:
            bundle.not_applicable.append(
                {"agent_id": ag["id"], "name": ag["name"], "reason": f"domain mismatch (requires {', '.join(ag_domains)})"}
            )
            continue
        if not sub_match:
            bundle.not_applicable.append(
                {"agent_id": ag["id"], "name": ag["name"], "reason": f"sub_type mismatch ({sub_type} not in {', '.join(ag_subs)})"}
            )
            continue
        selected_agents.append(ag)

    for ag in selected_agents:
        aid = str(ag["id"])
        ok, skip_reason = check_agent_requirements(
            ag,
            available_classes=cls_ok,
            pose_available=pose_ok,
            tracker_available=tracker_ok,
            geometry_available=geometry_ok,
            vlm_active=vlm_active,
            loaded_custom_models=custom_ok,
        )
        if not ok:
            bundle.skipped.append(
                {"agent_id": aid, "name": ag["name"], "maturity": ag.get("maturity", "planned"), "reason": skip_reason}
            )
            continue

        # Execute verified agent logic cleanly
        out_count = 0
        emitted_edges: list[GraphEdge] = []
        agent_metrics: dict[str, Any] = {}

        def _set_attr(tid: str, key: str, val: Any) -> None:
            nonlocal out_count
            nid = node_id_by_track.get(tid)
            if not nid:
                return
            bundle.node_attributes.setdefault(nid, {})[key] = val
            if nid in node_by_id:
                node_by_id[nid].properties[key] = val
            out_count += 1

        # 1. Counts & Lighting
        if aid == "general-entity-counts-by-class":
            by_cls: dict[str, int] = {}
            mv, st = 0, 0
            for t in tracks:
                by_cls[t.label] = by_cls.get(t.label, 0) + 1
                if t.is_moving:
                    mv += 1
                else:
                    st += 1
            agent_metrics = {"entity_counts_by_class": by_cls, "moving_count": mv, "static_count": st}
            out_count += len(by_cls) + 2

        elif aid in ("general-scene-lighting-profile", "home-night-ir-motion-profile"):
            agent_metrics = {
                "lighting_mode": scene_cues.get("lighting", "unknown"),
                "camera_motion": scene_cues.get("camera_motion", "unknown"),
                "environment": scene_cues.get("environment", "unknown"),
                "track_count": len(tracks),
            }
            out_count += 1

        # 2. Dwell Time & Stationary Profiles
        elif aid in (
            "general-track-dwell-time",
            "retail-aisle-stop-dwell",
            "home-porch-dwell-departure",
            "banking-terminal-dwell-duration",
            "parking-static-vehicle-dwell",
            "manufacturing-station-dwell-balance",
            "traffic-stopped-vehicle-dwell",
            "warehouse-bay-vehicle-dwell",
            "construction-static-machinery-dwell",
            "hospitality-station-dwell-balance",
            "perimeter-static-dwell-duration",
        ):
            req_cls = set(ag.get("requires", {}).get("detector_classes") or [])
            relevant = [t for t in tracks if (not req_cls or t.label in req_cls)]
            dwells = [round(t.duration_sec, 2) for t in relevant]
            static_relevant = [t for t in relevant if not t.is_moving]
            for t in relevant:
                if aid == "general-track-dwell-time":
                    _set_attr(t.track_id, "dwell_sec", round(t.duration_sec, 2))
                    bucket = "extended" if t.duration_sec >= 6.0 else ("moderate" if t.duration_sec >= 2.0 else "brief")
                    _set_attr(t.track_id, "dwell_bucket", bucket)
                elif aid in ("parking-static-vehicle-dwell", "traffic-stopped-vehicle-dwell"):
                    if not t.is_moving:
                        _set_attr(t.track_id, "stopped_dwell_sec", round(t.duration_sec, 2))
                elif aid == "retail-aisle-stop-dwell":
                    if not t.is_moving:
                        _set_attr(t.track_id, "browsing_pause_sec", round(t.duration_sec, 2))
                elif aid == "home-porch-dwell-departure":
                    dx, dy, _, _ = _track_vector(t)
                    _set_attr(t.track_id, "visit_dwell_sec", round(t.duration_sec, 2))
                    _set_attr(t.track_id, "entry_vector", _compass_8(dx, dy))
                elif aid == "banking-terminal-dwell-duration":
                    _set_attr(t.track_id, "terminal_dwell_sec", round(t.duration_sec, 2))
                elif aid == "manufacturing-station-dwell-balance":
                    _set_attr(t.track_id, "station_dwell_sec", round(t.duration_sec, 2))
            agent_metrics = {
                "tracks_measured": len(relevant),
                "static_tracks": len(static_relevant),
                "mean_dwell_sec": round(sum(dwells) / len(dwells), 2) if dwells else 0.0,
                "max_dwell_sec": max(dwells) if dwells else 0.0,
            }
            if relevant:
                out_count += 1

        # 3. Directional Flow & Speed
        elif aid in (
            "general-dominant-flow-direction",
            "traffic-directional-vehicle-count",
            "hospital-corridor-flow-metrics",
            "manufacturing-walkway-flow-direction",
            "warehouse-aisle-throughput-flow",
            "office-corridor-directional-flow",
            "banking-corridor-direction-check",
            "education-hallway-transition-surge",
            "hospitality-lobby-corridor-flow",
            "transit-concourse-flow-directions",
            "parking-entry-exit-balance",
            "construction-site-entry-flow",
            "retail-entry-exit-balance",
            "education-playground-activity-balance",
            "parking-moving-vs-parked-ratio",
            "transit-platform-dwell-density",
            "perimeter-low-light-track-continuity",
        ):
            req_cls = set(ag.get("requires", {}).get("detector_classes") or [])
            relevant = [t for t in tracks if (not req_cls or t.label in req_cls)]
            heading_hist: dict[str, int] = {}
            speeds: list[float] = []
            for t in relevant:
                dx, dy, dist, spd = _track_vector(t)
                hdir = _compass_8(dx, dy)
                heading_hist[hdir] = heading_hist.get(hdir, 0) + 1
                if t.is_moving:
                    speeds.append(spd)
                if aid == "general-dominant-flow-direction":
                    _set_attr(t.track_id, "flow_direction", hdir)
                    _set_attr(t.track_id, "net_displacement", round(dist, 3))
                    _set_attr(t.track_id, "mean_speed_norm_s", round(spd, 3))
                elif aid == "traffic-directional-vehicle-count":
                    _set_attr(t.track_id, "travel_heading", hdir)
            mv_n = sum(1 for t in relevant if t.is_moving)
            st_n = len(relevant) - mv_n
            agent_metrics = {
                "heading_histogram": heading_hist,
                "moving_count": mv_n,
                "static_count": st_n,
                "mean_speed_norm_s": round(sum(speeds) / len(speeds), 3) if speeds else 0.0,
            }
            if relevant:
                out_count += 1

        # 4. Counter-Flow Vehicle Check
        elif aid == "traffic-wrong-way-flow-check":
            vehs = [t for t in tracks if t.label in {"car", "truck", "bus", "motorcycle"} and t.is_moving]
            vecs = [_track_vector(v) for v in vehs]
            norms = [(dx, dy) for dx, dy, dist, _ in vecs if dist >= 0.06]
            flagged = 0
            if len(norms) >= 2:
                sum_dx = sum(v[0] for v in norms)
                sum_dy = sum(v[1] for v in norms)
                mag = math.hypot(sum_dx, sum_dy) or 1.0
                ux, uy = sum_dx / mag, sum_dy / mag
                for v, (dx, dy, dist, _) in zip(vehs, vecs):
                    if dist < 0.06:
                        continue
                    cos = (dx * ux + dy * uy) / dist
                    is_opp = cos < -0.55
                    _set_attr(v.track_id, "against_dominant_flow", is_opp)
                    if is_opp:
                        flagged += 1
            agent_metrics = {"counter_flow_tracks": flagged, "moving_vehicles_evaluated": len(norms)}

        # 5. Spatial Density, Speed-Spacing, Court Thirds, Boundary Approach
        elif aid in (
            "general-spatial-density-profile",
            "general-pair-interaction-summary",
            "banking-vestibule-single-occupancy",
            "sports-player-speed-spacing",
            "sports-court-zone-presence",
            "perimeter-boundary-approach-vector",
        ):
            if aid == "sports-court-zone-presence":
                thirds = {"left": 0, "center": 0, "right": 0}
                for t in tracks:
                    if t.label != "person" or not t.trajectory:
                        continue
                    mx = sum(float(o["cx"]) for o in t.trajectory) / len(t.trajectory)
                    zone_tag = "left" if mx < 0.33 else ("right" if mx > 0.67 else "center")
                    thirds[zone_tag] += 1
                    _set_attr(t.track_id, "dominant_court_third", zone_tag)
                agent_metrics = {"left_center_right_ratio": thirds}
            elif aid == "sports-player-speed-spacing":
                players = [t for t in tracks if t.label == "person"]
                spds = []
                for p in players:
                    _, _, _, spd = _track_vector(p)
                    spds.append(spd)
                    _set_attr(p.track_id, "peak_speed_norm_s", round(spd, 3))
                agent_metrics = {"players_measured": len(players), "mean_speed_norm_s": round(sum(spds) / len(spds), 3) if spds else 0.0}
            elif aid == "perimeter-boundary-approach-vector":
                conv = 0
                for t in tracks:
                    if len(t.trajectory) < 2:
                        continue
                    p0, p1 = t.trajectory[0], t.trajectory[-1]
                    d0 = math.hypot(float(p0["cx"]) - 0.5, float(p0["cy"]) - 0.5)
                    d1 = math.hypot(float(p1["cx"]) - 0.5, float(p1["cy"]) - 0.5)
                    app = "to_boundary" if d1 > d0 + 0.05 else "inward_or_static"
                    if app == "to_boundary":
                        conv += 1
                    _set_attr(t.track_id, "boundary_approach", app)
                agent_metrics = {"boundary_approaches": conv}
            else:
                # Peak concurrency across track intervals
                ts_pts = sorted({float(o["t_sec"]) for t in tracks for o in t.trajectory})
                peak_c = 0
                for ts in ts_pts:
                    c = sum(1 for t in tracks if t.first_seen_sec <= ts <= t.last_seen_sec)
                    peak_c = max(peak_c, c)
                agent_metrics = {"peak_concurrent_entities": peak_c, "total_tracks": len(tracks)}
                if tracks:
                    out_count += 1

        # 6. Pose Posture (hospital-lying-posture-pose)
        elif aid == "hospital-lying-posture-pose":
            updates, horiz_n = _run_pose_posture_check(tracks, pose_path, t_recs, frames_bgr)
            for tid, attrs in updates.items():
                for k, v in attrs.items():
                    _set_attr(tid, k, v)
            agent_metrics = {"persons_evaluated": len(updates), "horizontal_posture_tracks": horiz_n}

        # 7. Jersey Color Team Grouping (sports-jersey-color-team-grouping)
        elif aid == "sports-jersey-color-team-grouping":
            players = [t for t in tracks if t.label == "person"]
            hists: dict[str, tuple[np.ndarray, float]] = {}
            for p in players:
                rec = t_recs.get(p.track_id)
                img = getattr(rec, "best_image_bgr", None) if rec is not None else None
                bx = getattr(rec, "best_bbox_norm", None) if rec is not None else None
                if img is None and frames_bgr:
                    img = frames_bgr[len(frames_bgr) // 2]
                if not bx and p.trajectory:
                    bx = p.trajectory[len(p.trajectory) // 2]["bbox_norm"]
                if img is not None and bx is not None:
                    hv = _extract_torso_hsv(img, bx)
                    if hv is not None:
                        hists[p.track_id] = hv
            # Assign hue bucket tag strictly from clothing histogram
            for tid, (_, dom_h) in hists.items():
                grp = f"clothing_hue_{int(dom_h // 30) * 30}"
                _set_attr(tid, "jersey_color_group", grp)
            p_list = list(hists.keys())
            for i in range(len(p_list)):
                for j in range(i + 1, len(p_list)):
                    t1, t2 = p_list[i], p_list[j]
                    h1, hue1 = hists[t1]
                    h2, hue2 = hists[t2]
                    sim = float(np.dot(h1, h2))
                    if sim >= 0.78 and abs(hue1 - hue2) <= 24.0:
                        ta = next(p for p in players if p.track_id == t1)
                        tb = next(p for p in players if p.track_id == t2)
                        emitted_edges.append(
                            _make_edge(
                                run_id=run_id,
                                src_id=node_id_by_track[t1],
                                dst_id=node_id_by_track[t2],
                                rel_type="SAME_TEAM",
                                relation="same_clothing_color_group",
                                t0=max(ta.first_seen_sec, tb.first_seen_sec),
                                t1=min(ta.last_seen_sec, tb.last_seen_sec),
                                obs_count=1,
                                time_ranges=[[round(max(ta.first_seen_sec, tb.first_seen_sec), 2), round(min(ta.last_seen_sec, tb.last_seen_sec), 2)]],
                                confidence=min(0.95, sim),
                                basis_type="semantic",
                                basis=f"appearance_hsv:torso_clothing_similarity(cos={sim:.2f}, hue~{int(hue1)})",
                                source_system=aid,
                                clip_uri=clip_uri,
                                video_start_ts=v_start,
                            )
                        )
            agent_metrics = {"players_clustered": len(hists), "same_team_edges": len(emitted_edges)}
            out_count += len(emitted_edges)

        # 8. Sports Possession Pass Links (sports-possession-pass-links)
        elif aid == "sports-possession-pass-links":
            balls = [t for t in tracks if t.label == "sports ball"]
            players = [t for t in tracks if t.label == "person"]
            touches: list[tuple[float, str]] = []
            for b in balls:
                for p in players:
                    synced = _sync_pairs(p, b, max_dt=0.35)
                    near = _contiguous_intervals(synced, lambda s: s["d_gap"] <= 0.14)
                    for grp in near:
                        touches.append((float(grp[0]["t_sec"]), p.track_id))
            touches.sort(key=lambda x: x[0])
            for idx in range(len(touches) - 1):
                t_a, pid_a = touches[idx]
                t_b, pid_b = touches[idx + 1]
                if pid_a != pid_b and 0.1 <= (t_b - t_a) <= 3.5:
                    emitted_edges.append(
                        _make_edge(
                            run_id=run_id,
                            src_id=node_id_by_track[pid_a],
                            dst_id=node_id_by_track[pid_b],
                            rel_type="PASSES_TO",
                            relation="sequential_ball_proximity_transfer",
                            t0=t_a,
                            t1=t_b,
                            obs_count=1,
                            time_ranges=[[round(t_a, 2), round(t_b, 2)]],
                            confidence=0.72,
                            basis_type="temporal",
                            basis=f"temporal:ball_proximity_transfer(dt={t_b - t_a:.1f}s)",
                            source_system=aid,
                            clip_uri=clip_uri,
                            video_start_ts=v_start,
                        )
                    )
            agent_metrics = {"pass_links": len(emitted_edges)}
            out_count += len(emitted_edges)

        # 9. Co-Movement & Traffic Following Distance
        elif aid in ("general-co-movement-grouping", "traffic-following-distance-gap"):
            is_traffic = aid == "traffic-following-distance-gap"
            cands = (
                [t for t in tracks if t.label in {"car", "truck", "bus", "motorcycle"} and t.is_moving]
                if is_traffic
                else [t for t in tracks if t.is_moving]
            )
            rel_name = "FOLLOWS" if is_traffic else "CO_MOVES_WITH"
            for i in range(len(cands)):
                dx1, dy1, dist1, _ = _track_vector(cands[i])
                if dist1 < 0.05:
                    continue
                for j in range(i + 1, len(cands)):
                    dx2, dy2, dist2, _ = _track_vector(cands[j])
                    if dist2 < 0.05:
                        continue
                    cos = (dx1 * dx2 + dy1 * dy2) / (dist1 * dist2)
                    if cos < 0.72:
                        continue
                    synced = _sync_pairs(cands[i], cands[j], max_dt=0.35)
                    thr = 0.28 if is_traffic else 0.18
                    close = _contiguous_intervals(synced, lambda s, _thr=thr: s["d_gap"] <= _thr)
                    for grp in close:
                        t0, t1 = float(grp[0]["t_sec"]), float(grp[-1]["t_sec"])
                        min_gap = min(float(s["d_gap"]) for s in grp)
                        emitted_edges.append(
                            _make_edge(
                                run_id=run_id,
                                src_id=node_id_by_track[cands[i].track_id],
                                dst_id=node_id_by_track[cands[j].track_id],
                                rel_type=rel_name,
                                relation=rel_name.lower(),
                                t0=t0,
                                t1=t1,
                                obs_count=len(grp),
                                time_ranges=[[round(t0, 2), round(t1, 2)]],
                                confidence=min(cands[i].avg_confidence, cands[j].avg_confidence),
                                basis_type="kinematic",
                                basis=f"kinematic:aligned_flow(cos={cos:.2f}, min_gap={min_gap:.3f})",
                                source_system=aid,
                                clip_uri=clip_uri,
                                video_start_ts=v_start,
                                min_distance=min_gap,
                            )
                        )
            out_count += len(emitted_edges)
            agent_metrics = {"edges_emitted": len(emitted_edges)}

        # 10. Pairwise Spatial Associations across Domains
        elif aid in (
            "sports-player-ball-proximity",
            "hospital-bed-occupancy-dwell",
            "hospital-seating-waiting-density",
            "hospital-bedside-care-proximity",
            "office-seating-utilization",
            "office-laptop-workstation-pairing",
            "office-group-gathering-overlap",
            "education-classroom-seating-occupancy",
            "education-desk-device-cooccurrence",
            "education-campus-path-vru-mix",
            "hospitality-table-seating-occupancy",
            "hospitality-luggage-person-pairing",
            "transit-vehicle-boarding-proximity",
            "transit-luggage-accompaniment",
            "retail-queue-clustering-density",
            "retail-shelf-item-interaction",
            "manufacturing-item-count-conveyor",
            "manufacturing-worker-clustering",
            "warehouse-crew-vehicle-proximity",
            "warehouse-staging-congestion",
            "construction-equipment-person-proximity",
            "construction-crew-clustering",
            "banking-teller-queue-spacing",
            "parking-pedestrian-vehicle-proximity",
            "traffic-vru-crosswalk-proximity",
            "home-driveway-vehicle-approach",
            "home-pet-person-cooccurrence",
            "perimeter-gate-vehicle-person-cooccurrence",
        ):
            spec_map: dict[str, tuple[set[str], set[str], str, float]] = {
                "sports-player-ball-proximity": ({"person"}, {"sports ball"}, "PLAYS_WITH_BALL", 0.14),
                "hospital-bed-occupancy-dwell": ({"person"}, {"bed"}, "AT_BED", 0.08),
                "hospital-seating-waiting-density": ({"person"}, {"chair"}, "SEATED_AT", 0.06),
                "hospital-bedside-care-proximity": ({"person"}, {"bed", "person"}, "ATTENDS_BEDSIDE", 0.10),
                "office-seating-utilization": ({"person"}, {"chair"}, "OCCUPIES_SEAT", 0.06),
                "office-laptop-workstation-pairing": ({"person"}, {"laptop"}, "USES_WORKSTATION", 0.10),
                "office-group-gathering-overlap": ({"person"}, {"person"}, "MEETS_WITH", 0.14),
                "education-classroom-seating-occupancy": ({"person"}, {"chair", "dining table"}, "SEATED_AT", 0.08),
                "education-desk-device-cooccurrence": ({"person"}, {"laptop", "book"}, "USES_MATERIAL", 0.10),
                "education-campus-path-vru-mix": ({"person"}, {"bicycle", "car"}, "SHARES_PATH", 0.14),
                "hospitality-table-seating-occupancy": ({"person"}, {"dining table", "chair"}, "SHARES_TABLE", 0.08),
                "hospitality-luggage-person-pairing": ({"person"}, {"suitcase", "backpack"}, "CARRIES_LUGGAGE", 0.10),
                "transit-vehicle-boarding-proximity": ({"person"}, {"bus", "train"}, "BOARDS_TRANSIT", 0.16),
                "transit-luggage-accompaniment": ({"person"}, {"suitcase", "backpack"}, "CARRIES_LUGGAGE", 0.10),
                "retail-queue-clustering-density": ({"person"}, {"person"}, "QUEUED_WITH", 0.12),
                "retail-shelf-item-interaction": ({"person"}, {"bottle", "handbag", "backpack"}, "INTERACTS_WITH_ITEM", 0.10),
                "manufacturing-item-count-conveyor": ({"person"}, {"bottle"}, "HANDLES_ITEM", 0.12),
                "manufacturing-worker-clustering": ({"person"}, {"person"}, "WORKS_NEAR", 0.12),
                "warehouse-crew-vehicle-proximity": ({"person"}, {"truck", "car"}, "WORKS_NEAR_VEHICLE", 0.14),
                "warehouse-staging-congestion": ({"person"}, {"person"}, "CO_STAGING", 0.14),
                "construction-equipment-person-proximity": ({"person"}, {"truck", "car"}, "WORKS_NEAR_EQUIPMENT", 0.15),
                "construction-crew-clustering": ({"person"}, {"person"}, "WORKS_WITH", 0.14),
                "banking-teller-queue-spacing": ({"person"}, {"person"}, "QUEUED_WITH", 0.12),
                "parking-pedestrian-vehicle-proximity": ({"person"}, {"car", "truck"}, "WALKS_NEAR_VEHICLE", 0.14),
                "traffic-vru-crosswalk-proximity": ({"person", "bicycle"}, {"car", "truck", "bus"}, "VRU_NEAR_VEHICLE", 0.15),
                "home-driveway-vehicle-approach": ({"person"}, {"car"}, "APPROACHES_VEHICLE", 0.14),
                "home-pet-person-cooccurrence": ({"person"}, {"dog", "cat"}, "ACCOMPANIES_PET", 0.15),
                "perimeter-gate-vehicle-person-cooccurrence": ({"person"}, {"car", "truck"}, "CO_OCCURS_AT_GATE", 0.25),
            }
            src_cls, dst_cls, rel_lbl, gap_thr = spec_map[aid]
            srcs = [t for t in tracks if t.label in src_cls]
            dsts = [t for t in tracks if t.label in dst_cls]
            seen_pairs: set[tuple[str, str]] = set()
            for a in srcs:
                for b in dsts:
                    if a.track_id == b.track_id:
                        continue
                    pair_key = (a.track_id, b.track_id) if src_cls != dst_cls else tuple(sorted((a.track_id, b.track_id)))  # type: ignore[assignment]
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    if aid == "hospital-bedside-care-proximity" and not a.is_moving:
                        continue
                    if aid == "home-driveway-vehicle-approach" and not a.is_moving:
                        continue
                    synced = _sync_pairs(a, b, max_dt=0.35)
                    near = _contiguous_intervals(synced, lambda s, _thr=gap_thr: s["d_gap"] <= _thr)
                    for grp in near:
                        t0, t1 = float(grp[0]["t_sec"]), float(grp[-1]["t_sec"])
                        min_gap = min(float(s["d_gap"]) for s in grp)
                        emitted_edges.append(
                            _make_edge(
                                run_id=run_id,
                                src_id=node_id_by_track[a.track_id],
                                dst_id=node_id_by_track[b.track_id],
                                rel_type=rel_lbl,
                                relation=rel_lbl.lower(),
                                t0=t0,
                                t1=t1,
                                obs_count=len(grp),
                                time_ranges=[[round(t0, 2), round(t1, 2)]],
                                confidence=min(a.avg_confidence, b.avg_confidence),
                                basis_type="spatial",
                                basis=f"spatial:{aid}(min_gap={min_gap:.3f}, frames={len(grp)})",
                                source_system=aid,
                                clip_uri=clip_uri,
                                video_start_ts=v_start,
                                min_distance=min_gap,
                            )
                        )
            out_count += len(emitted_edges)
            agent_metrics = {"edges_emitted": len(emitted_edges)}

        # 11. Active Real VLM Agent
        elif ag.get("maturity") == "needs_vlm" and vlm_active:
            agent_metrics = {"vlm_narrative": vlm_summary or "Real VLM active"}
            out_count += 1 if vlm_summary else 0

        if emitted_edges:
            emitted_edges = aggregate_pair_edges(emitted_edges)
            bundle.edges.extend(emitted_edges)
            for ed in emitted_edges:
                s0 = round(ed.frame_offset_ms / 1000.0, 2)
                bundle.timeline_items.append(
                    {
                        "t_start_sec": s0,
                        "t_end_sec": round(s0 + ed.duration_sec, 2),
                        "rel_type": ed.rel_type,
                        "text": f"{ed.src_id.split(':')[-1]} {ed.relation.replace('_', ' ')} {ed.dst_id.split(':')[-1]} ({_fmt_mmss(s0)})",
                        "basis": ed.basis,
                    }
                )

        if agent_metrics:
            bundle.metrics[aid] = agent_metrics

        bundle.ran.append(
            {
                "agent_id": aid,
                "name": ag["name"],
                "maturity": ag.get("maturity", "real"),
                "outputs_count": out_count,
                "metrics": agent_metrics,
                "basis": ag.get("basis_template", ""),
            }
        )

    bundle.edges = aggregate_pair_edges(bundle.edges)
    return bundle


def build_domain_sankey_data(
    domains_yaml: Path | None = None,
    agents_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute real domain -> maturity/agent counts directly from declarative registry files."""
    dpath = domains_yaml or DEFAULT_DOMAINS_YAML
    domains = (yaml.safe_load(dpath.read_text(encoding="utf-8")) or {}).get("domains", [])
    agents = load_domain_agents(agents_dir)

    maturity_counts: dict[str, int] = {"real": 0, "needs_vlm": 0, "needs_custom_model": 0, "planned": 0}
    dom_mat_counts: dict[tuple[str, str], int] = {}
    reuse_rows: list[dict[str, Any]] = []

    for ag in agents:
        aid = str(ag["id"])
        mat = str(ag.get("maturity", "planned"))
        maturity_counts[mat] = maturity_counts.get(mat, 0) + 1
        doms = list(ag.get("domains", []))
        for d in doms:
            dom_mat_counts[(d, mat)] = dom_mat_counts.get((d, mat), 0) + 1
        reuse_rows.append(
            {
                "agent_id": aid,
                "name": ag.get("name", aid),
                "category_id": ", ".join(doms),
                "domains": doms,
                "maturity": mat,
                "license": ag.get("license", "Apache-2.0"),
                "requires": ag.get("requires", {}),
                "industry_count": len(doms),
            }
        )

    domain_ids = [str(d["id"]) for d in domains]
    mat_keys = [m for m in ("real", "needs_vlm", "needs_custom_model", "planned") if maturity_counts.get(m, 0) > 0]
    top_agents = [r["agent_id"] for r in sorted(reuse_rows, key=lambda x: (0 if x["maturity"] == "real" else 1, x["agent_id"]))[:24]]

    nodes = (
        [{"id": f"dom:{d}", "label": d, "column": 0} for d in domain_ids]
        + [{"id": f"mat:{m}", "label": m, "column": 1} for m in mat_keys]
        + [{"id": f"agt:{a}", "label": a, "column": 2, "maturity": next((r["maturity"] for r in reuse_rows if r["agent_id"] == a), "planned")} for a in top_agents]
    )
    links = [
        {"source": f"dom:{d}", "target": f"mat:{m}", "value": cnt}
        for (d, m), cnt in sorted(dom_mat_counts.items())
    ] + [
        {"source": f"mat:{r['maturity']}", "target": f"agt:{r['agent_id']}", "value": 1}
        for r in reuse_rows
        if r["agent_id"] in set(top_agents)
    ]

    return {
        "source": "hierarchical_domain_registry",
        "total_domains": len(domain_ids),
        "total_agents": len(agents),
        "maturity_counts": maturity_counts,
        "nodes": nodes,
        "links": links,
        "reuse_summary": reuse_rows,
    }
