"""Deterministic kinematic/spatial relationship builder and data-driven timeline summarizer."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta
from typing import Any

from argus_common.schemas import GraphEdge, GraphNode, ZonePolygon

from services.inference_worker.tracker import EntityTrackSummary, bbox_iou


def _fmt_mmss(sec: float) -> str:
    s = max(0, round(sec))
    return f"{s // 60}:{s % 60:02d}"


def _box_edge_gap(a: list[float], b: list[float]) -> float:
    """Euclidean gap between two normalized [x1, y1, x2, y2] boxes (0.0 if overlapping)."""
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _segments_intersect(p1: tuple[float, float], p2: tuple[float, float], q1: tuple[float, float], q2: tuple[float, float]) -> bool:
    def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _point_in_polygon(px: float, py: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _edge_id(run_id: str, src_id: str, rel_type: str, dst_id: str) -> str:
    return hashlib.sha256(f"{run_id}|{src_id}|{rel_type}|{dst_id}".encode()).hexdigest()[:24]


def _sync_pairs(a: EntityTrackSummary, b: EntityTrackSummary, max_dt: float = 0.25) -> list[dict[str, Any]]:
    """Pair temporally synchronized trajectory observations between tracks a and b."""
    synced: list[dict[str, Any]] = []
    if not a.trajectory or not b.trajectory:
        return synced
    bi = 0
    nb = len(b.trajectory)
    for oa in a.trajectory:
        ta = float(oa["t_sec"])
        while bi + 1 < nb and abs(float(b.trajectory[bi + 1]["t_sec"]) - ta) <= abs(float(b.trajectory[bi]["t_sec"]) - ta):
            bi += 1
        ob = b.trajectory[bi]
        if abs(float(ob["t_sec"]) - ta) > max_dt:
            continue
        ba = oa["bbox_norm"]
        bb = ob["bbox_norm"]
        d_c = math.hypot(float(oa["cx"]) - float(ob["cx"]), float(oa["cy"]) - float(ob["cy"]))
        d_gap = _box_edge_gap(ba, bb)
        iou = bbox_iou(ba, bb)
        aa = max(1e-6, (ba[2] - ba[0]) * (ba[3] - ba[1]))
        ab = max(1e-6, (bb[2] - bb[0]) * (bb[3] - bb[1]))
        inter = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0])) * max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
        min_ratio = inter / min(aa, ab)
        synced.append(
            {
                "t_sec": ta,
                "d_center": d_c,
                "d_gap": d_gap,
                "iou": iou,
                "min_ratio": min_ratio,
                "conf": min(float(oa["confidence"]), float(ob["confidence"])),
            }
        )
    return synced


def _contiguous_intervals(samples: list[dict[str, Any]], predicate: Any, max_gap_sec: float = 0.65) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for item in samples:
        if predicate(item):
            if not cur or (item["t_sec"] - cur[-1]["t_sec"]) <= max_gap_sec:
                cur.append(item)
            else:
                groups.append(cur)
                cur = [item]
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def build_entity_relationship_graph(
    run_id: str,
    feed_id: str,
    site_id: str,
    video_start_ts: datetime,
    video_duration_sec: float,
    tracks: list[EntityTrackSummary],
    clip_uri: str,
    detector_model: str,
    zones: list[ZonePolygon] | None = None,
) -> dict[str, Any]:
    """Build Entity + optional Scene/User-Zone nodes, deterministic edges, and a data-driven summary."""
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    timeline_items: list[dict[str, Any]] = []

    def _ts(offset_sec: float) -> datetime:
        return video_start_ts + timedelta(seconds=max(0.0, offset_sec))

    node_id_by_track: dict[str, str] = {}
    for t in tracks:
        nid = f"{run_id}:{t.track_id}"
        node_id_by_track[t.track_id] = nid
        det_cls = t.detector_class or t.label
        lbl_prov = t.label_provenance or f"detector: {detector_model}"
        display_cls = "Object (unidentified)" if t.label == "unidentified object" else t.label
        nodes.append(
            GraphNode(
                node_id=nid,
                run_id=run_id,
                node_kind="Entity",
                entity_type=t.label,
                label=t.track_id,
                feed_id=feed_id,
                site_id=site_id,
                track_id=t.track_id,
                first_seen=_ts(t.first_seen_sec),
                last_seen=_ts(t.last_seen_sec),
                confidence=t.avg_confidence,
                source_agent=detector_model,
                properties={
                    "run_id": run_id,
                    "class": display_cls,
                    "detector_class": det_cls,
                    "label_provenance": lbl_prov,
                    "relabel_score": t.relabel_score,
                    "first_seen_sec": t.first_seen_sec,
                    "last_seen_sec": t.last_seen_sec,
                    "duration_sec": t.duration_sec,
                    "frame_count": t.frame_count,
                    "avg_confidence": t.avg_confidence,
                    "max_confidence": t.max_confidence,
                    "is_moving": t.is_moving,
                    "motion_state": "moving" if t.is_moving else "static",
                    "trajectory": t.trajectory,
                    "thumbnail_uri": t.thumbnail_uri,
                    "bbox_norm": t.best_bbox_norm,
                },
            )
        )

    # Optional Scene frame anchor ONLY if at least one moving object enters/leaves frame
    moving_tracks = [t for t in tracks if t.is_moving]
    scene_node_id = f"{run_id}:Camera-Frame"
    has_frame_events = False
    for t in moving_tracks:
        nid = node_id_by_track[t.track_id]
        if t.first_seen_sec >= 0.0:
            has_frame_events = True
            eid = _edge_id(run_id, nid, "ENTERS_FRAME", scene_node_id)
            basis = f"kinematic: first seen at {_fmt_mmss(t.first_seen_sec)} ({t.first_seen_sec:.1f}s) moving at start of track"
            edges.append(
                GraphEdge(
                    edge_id=eid,
                    run_id=run_id,
                    src_id=nid,
                    dst_id=scene_node_id,
                    rel_type="ENTERS_FRAME",
                    relation="enters_frame",
                    t_start=_ts(t.first_seen_sec),
                    t_end=_ts(min(t.last_seen_sec, t.first_seen_sec + 0.5)),
                    duration_sec=0.5,
                    observation_count=1,
                    time_ranges=[[t.first_seen_sec, round(min(t.last_seen_sec, t.first_seen_sec + 0.5), 2)]],
                    confidence=t.avg_confidence,
                    observed_or_inferred="observed",
                    basis_type="kinematic",
                    basis=basis,
                    source_system="tracker.byte_kalman",
                    clip_uri=clip_uri or "memory://clip",
                    frame_offset_ms=max(0, int(t.first_seen_sec * 1000)),
                )
            )
            timeline_items.append(
                {
                    "t_start_sec": t.first_seen_sec,
                    "t_end_sec": t.first_seen_sec,
                    "rel_type": "ENTERS_FRAME",
                    "src_label": t.track_id,
                    "dst_label": "Camera Frame",
                    "edge_id": eid,
                    "text": f"{t.track_id} appears at {_fmt_mmss(t.first_seen_sec)}",
                }
            )
        if video_duration_sec > 1.5 and t.last_seen_sec <= (video_duration_sec - 0.6):
            has_frame_events = True
            eid = _edge_id(run_id, nid, "LEAVES_FRAME", scene_node_id)
            basis = (
                f"kinematic: moving track last detected at {_fmt_mmss(t.last_seen_sec)} ({t.last_seen_sec:.1f}s) "
                f"before clip end ({video_duration_sec:.1f}s)"
            )
            edges.append(
                GraphEdge(
                    edge_id=eid,
                    run_id=run_id,
                    src_id=nid,
                    dst_id=scene_node_id,
                    rel_type="LEAVES_FRAME",
                    relation="leaves_frame",
                    t_start=_ts(max(0.0, t.last_seen_sec - 0.5)),
                    t_end=_ts(t.last_seen_sec),
                    duration_sec=0.5,
                    observation_count=1,
                    time_ranges=[[round(max(0.0, t.last_seen_sec - 0.5), 2), t.last_seen_sec]],
                    confidence=t.avg_confidence,
                    observed_or_inferred="observed",
                    basis_type="kinematic",
                    basis=basis,
                    source_system="tracker.byte_kalman",
                    clip_uri=clip_uri or "memory://clip",
                    frame_offset_ms=max(0, int(t.last_seen_sec * 1000)),
                )
            )
            timeline_items.append(
                {
                    "t_start_sec": t.last_seen_sec,
                    "t_end_sec": t.last_seen_sec,
                    "rel_type": "LEAVES_FRAME",
                    "src_label": t.track_id,
                    "dst_label": "Camera Frame",
                    "edge_id": eid,
                    "text": f"{t.track_id} leaves at {_fmt_mmss(t.last_seen_sec)}",
                }
            )

    if has_frame_events:
        nodes.append(
            GraphNode(
                node_id=scene_node_id,
                run_id=run_id,
                node_kind="Scene",
                entity_type="scene",
                label="Camera Frame",
                feed_id=feed_id,
                site_id=site_id,
                first_seen=video_start_ts,
                last_seen=_ts(video_duration_sec),
                confidence=1.0,
                source_agent="ingest.camera",
                properties={
                    "run_id": run_id,
                    "class": "scene",
                    "first_seen_sec": 0.0,
                    "last_seen_sec": round(video_duration_sec, 2),
                    "duration_sec": round(video_duration_sec, 2),
                    "motion_state": "static",
                },
            )
        )

    # Pairwise geometric & kinematic relationships (strictly computed, never fabricated)
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            # Put moving actor first as source when pairing moving actor with static object
            if not a.is_moving and b.is_moving:
                a, b = b, a
            na, nb = node_id_by_track[a.track_id], node_id_by_track[b.track_id]
            synced = _sync_pairs(a, b)
            if not synced:
                continue

            # 1. NEAR & STAYS_NEAR (spatial gap <= 0.12 OR center distance <= 0.32)
            near_groups = _contiguous_intervals(synced, lambda s: s["d_gap"] <= 0.10 or s["d_center"] <= 0.30)
            near_valid = [g for g in near_groups if len(g) >= 2]
            if near_valid:
                t0 = near_valid[0][0]["t_sec"]
                t1 = near_valid[-1][-1]["t_sec"]
                total_dur = round(sum(max(0.1, g[-1]["t_sec"] - g[0]["t_sec"]) for g in near_valid), 2)
                total_cnt = sum(len(g) for g in near_valid)
                min_gap = round(min(s["d_gap"] for g in near_valid for s in g), 3)
                min_center = round(min(s["d_center"] for g in near_valid for s in g), 3)
                peak_conf = round(max(s["conf"] for g in near_valid for s in g), 3)
                ranges = [[round(g[0]["t_sec"], 2), round(g[-1]["t_sec"], 2)] for g in near_valid]
                eid = _edge_id(run_id, na, "NEAR", nb)
                edges.append(
                    GraphEdge(
                        edge_id=eid,
                        run_id=run_id,
                        src_id=na,
                        dst_id=nb,
                        rel_type="NEAR",
                        relation="near",
                        t_start=_ts(t0),
                        t_end=_ts(t1),
                        duration_sec=total_dur,
                        observation_count=total_cnt,
                        time_ranges=ranges,
                        min_distance=min_gap,
                        confidence=peak_conf,
                        observed_or_inferred="observed",
                        basis_type="spatial",
                        basis=(
                            f"spatial:box_gap={min_gap:.3f},center_dist={min_center:.3f} (threshold <=0.30) "
                            f"for {total_dur:.1f}s ({total_cnt} frames)"
                        ),
                        source_system="geometry.proximity",
                        clip_uri=clip_uri or "memory://clip",
                        frame_offset_ms=max(0, int(t0 * 1000)),
                    )
                )
                timeline_items.append(
                    {
                        "t_start_sec": round(t0, 2),
                        "t_end_sec": round(t1, 2),
                        "rel_type": "NEAR",
                        "src_label": a.track_id,
                        "dst_label": b.track_id,
                        "edge_id": eid,
                        "text": f"{a.track_id} near {b.track_id} ({_fmt_mmss(t0)}–{_fmt_mmss(t1)})",
                    }
                )

                dwell_groups = [g for g in near_valid if (g[-1]["t_sec"] - g[0]["t_sec"]) >= 1.5]
                if dwell_groups:
                    dt0 = dwell_groups[0][0]["t_sec"]
                    dt1 = dwell_groups[-1][-1]["t_sec"]
                    d_dur = round(sum(g[-1]["t_sec"] - g[0]["t_sec"] for g in dwell_groups), 2)
                    d_cnt = sum(len(g) for g in dwell_groups)
                    d_ranges = [[round(g[0]["t_sec"], 2), round(g[-1]["t_sec"], 2)] for g in dwell_groups]
                    deid = _edge_id(run_id, na, "STAYS_NEAR", nb)
                    edges.append(
                        GraphEdge(
                            edge_id=deid,
                            run_id=run_id,
                            src_id=na,
                            dst_id=nb,
                            rel_type="STAYS_NEAR",
                            relation="stays_near",
                            t_start=_ts(dt0),
                            t_end=_ts(dt1),
                            duration_sec=d_dur,
                            observation_count=d_cnt,
                            time_ranges=d_ranges,
                            min_distance=min_gap,
                            confidence=peak_conf,
                            observed_or_inferred="observed",
                            basis_type="temporal",
                            basis=f"temporal:dwell_near(min_gap={min_gap:.3f}, dwell_sec={d_dur:.1f}s >= 1.5s)",
                            source_system="geometry.dwell",
                            clip_uri=clip_uri or "memory://clip",
                            frame_offset_ms=max(0, int(dt0 * 1000)),
                        )
                    )

            # 2. OVERLAPS / OCCLUDES
            ov_groups = _contiguous_intervals(synced, lambda s: s["iou"] >= 0.04 or s["min_ratio"] >= 0.12)
            ov_valid = [g for g in ov_groups if len(g) >= 2]
            if ov_valid:
                ot0, ot1 = ov_valid[0][0]["t_sec"], ov_valid[-1][-1]["t_sec"]
                odur = round(sum(max(0.1, g[-1]["t_sec"] - g[0]["t_sec"]) for g in ov_valid), 2)
                ocnt = sum(len(g) for g in ov_valid)
                max_iou = round(max(s["iou"] for g in ov_valid for s in g), 3)
                max_sr = round(max(s["min_ratio"] for g in ov_valid for s in g), 3)
                oeid = _edge_id(run_id, na, "OVERLAPS", nb)
                edges.append(
                    GraphEdge(
                        edge_id=oeid,
                        run_id=run_id,
                        src_id=na,
                        dst_id=nb,
                        rel_type="OVERLAPS",
                        relation="overlaps",
                        t_start=_ts(ot0),
                        t_end=_ts(ot1),
                        duration_sec=odur,
                        observation_count=ocnt,
                        time_ranges=[[round(g[0]["t_sec"], 2), round(g[-1]["t_sec"], 2)] for g in ov_valid],
                        min_distance=0.0,
                        confidence=round(max(s["conf"] for g in ov_valid for s in g), 3),
                        observed_or_inferred="observed",
                        basis_type="spatial",
                        basis=f"spatial:bbox_overlap(max_iou={max_iou:.2f}, containment={max_sr:.2f}, dur={odur:.1f}s)",
                        source_system="geometry.overlap",
                        clip_uri=clip_uri or "memory://clip",
                        frame_offset_ms=max(0, int(ot0 * 1000)),
                    )
                )

            # 3. MOVES_TOWARD and MOVES_AWAY (sliding directional trend over >= 0.7s segments)
            if len(synced) >= 4 and (a.is_moving or b.is_moving):
                toward_pts: list[dict[str, Any]] = []
                away_pts: list[dict[str, Any]] = []
                step_k = min(8, max(3, len(synced) // 6))
                for idx in range(step_k, len(synced)):
                    prev_s = synced[idx - step_k]
                    cur_s = synced[idx]
                    dt = cur_s["t_sec"] - prev_s["t_sec"]
                    if dt <= 0.2:
                        continue
                    rate = (cur_s["d_center"] - prev_s["d_center"]) / dt
                    if rate <= -0.035:
                        toward_pts.append({**cur_s, "rate": rate, "start_t": prev_s["t_sec"], "d0": prev_s["d_center"]})
                    elif rate >= 0.045:
                        away_pts.append({**cur_s, "rate": rate, "start_t": prev_s["t_sec"], "d0": prev_s["d_center"]})

                toward_segs = _contiguous_intervals(toward_pts, lambda _x: True, max_gap_sec=0.8)
                best_tw = max(toward_segs, key=len) if toward_segs else []
                if len(best_tw) >= 2:
                    tw0 = best_tw[0]["start_t"]
                    tw1 = best_tw[-1]["t_sec"]
                    tw_dur = round(max(0.1, tw1 - tw0), 2)
                    d_start = round(best_tw[0]["d0"], 3)
                    d_end = round(min(p["d_center"] for p in best_tw), 3)
                    if d_start - d_end >= 0.03:
                        teid = _edge_id(run_id, na, "MOVES_TOWARD", nb)
                        edges.append(
                            GraphEdge(
                                edge_id=teid,
                                run_id=run_id,
                                src_id=na,
                                dst_id=nb,
                                rel_type="MOVES_TOWARD",
                                relation="moves_toward",
                                t_start=_ts(tw0),
                                t_end=_ts(tw1),
                                duration_sec=tw_dur,
                                observation_count=len(best_tw),
                                time_ranges=[[round(g[0]["start_t"], 2), round(g[-1]["t_sec"], 2)] for g in toward_segs],
                                min_distance=d_end,
                                confidence=round(max(p["conf"] for p in best_tw), 3),
                                observed_or_inferred="inferred",
                                basis_type="kinematic",
                                basis=f"kinematic:center_distance_closing({d_start:.3f}->{d_end:.3f} over {tw_dur:.1f}s)",
                                source_system="geometry.kinematics",
                                clip_uri=clip_uri or "memory://clip",
                                frame_offset_ms=max(0, int(tw0 * 1000)),
                            )
                        )
                        timeline_items.append(
                            {
                                "t_start_sec": round(tw0, 2),
                                "t_end_sec": round(tw1, 2),
                                "rel_type": "MOVES_TOWARD",
                                "src_label": a.track_id,
                                "dst_label": b.track_id,
                                "edge_id": teid,
                                "text": f"{a.track_id} moves toward {b.track_id} ({_fmt_mmss(tw0)}–{_fmt_mmss(tw1)})",
                            }
                        )

                away_segs = _contiguous_intervals(away_pts, lambda _x: True, max_gap_sec=0.8)
                best_aw = max(away_segs, key=len) if away_segs else []
                if len(best_aw) >= 2:
                    aw0 = best_aw[0]["start_t"]
                    aw1 = best_aw[-1]["t_sec"]
                    aw_dur = round(max(0.1, aw1 - aw0), 2)
                    d_start = round(min(p["d0"] for p in best_aw), 3)
                    d_end = round(max(p["d_center"] for p in best_aw), 3)
                    if d_end - d_start >= 0.04:
                        aeid = _edge_id(run_id, na, "MOVES_AWAY", nb)
                        edges.append(
                            GraphEdge(
                                edge_id=aeid,
                                run_id=run_id,
                                src_id=na,
                                dst_id=nb,
                                rel_type="MOVES_AWAY",
                                relation="moves_away",
                                t_start=_ts(aw0),
                                t_end=_ts(aw1),
                                duration_sec=aw_dur,
                                observation_count=len(best_aw),
                                time_ranges=[[round(g[0]["start_t"], 2), round(g[-1]["t_sec"], 2)] for g in away_segs],
                                min_distance=d_start,
                                confidence=round(max(p["conf"] for p in best_aw), 3),
                                observed_or_inferred="inferred",
                                basis_type="kinematic",
                                basis=f"kinematic:center_distance_increasing({d_start:.3f}->{d_end:.3f} over {aw_dur:.1f}s)",
                                source_system="geometry.kinematics",
                                clip_uri=clip_uri or "memory://clip",
                                frame_offset_ms=max(0, int(aw0 * 1000)),
                            )
                        )
                        timeline_items.append(
                            {
                                "t_start_sec": round(aw0, 2),
                                "t_end_sec": round(aw1, 2),
                                "rel_type": "MOVES_AWAY",
                                "src_label": a.track_id,
                                "dst_label": b.track_id,
                                "edge_id": aeid,
                                "text": f"{a.track_id} moves away from {b.track_id} ({_fmt_mmss(aw0)}–{_fmt_mmss(aw1)})",
                            }
                        )

            # 4. CROSSES_PATH (only when BOTH entities are moving)
            if a.is_moving and b.is_moving and len(a.trajectory) >= 2 and len(b.trajectory) >= 2:
                crossed_at: float | None = None
                step_a = max(1, len(a.trajectory) // 12)
                step_b = max(1, len(b.trajectory) // 12)
                for ia in range(0, len(a.trajectory) - step_a, step_a):
                    p1 = (float(a.trajectory[ia]["cx"]), float(a.trajectory[ia]["cy"]))
                    p2 = (float(a.trajectory[ia + step_a]["cx"]), float(a.trajectory[ia + step_a]["cy"]))
                    for ib in range(0, len(b.trajectory) - step_b, step_b):
                        q1 = (float(b.trajectory[ib]["cx"]), float(b.trajectory[ib]["cy"]))
                        q2 = (float(b.trajectory[ib + step_b]["cx"]), float(b.trajectory[ib + step_b]["cy"]))
                        if _segments_intersect(p1, p2, q1, q2):
                            crossed_at = float(a.trajectory[ia]["t_sec"])
                            break
                    if crossed_at is not None:
                        break
                if crossed_at is not None:
                    ceid = _edge_id(run_id, na, "CROSSES_PATH", nb)
                    edges.append(
                        GraphEdge(
                            edge_id=ceid,
                            run_id=run_id,
                            src_id=na,
                            dst_id=nb,
                            rel_type="CROSSES_PATH",
                            relation="crosses_path",
                            t_start=_ts(crossed_at),
                            t_end=_ts(crossed_at),
                            duration_sec=0.0,
                            observation_count=1,
                            time_ranges=[[round(crossed_at, 2), round(crossed_at, 2)]],
                            confidence=round(min(a.avg_confidence, b.avg_confidence), 3),
                            observed_or_inferred="inferred",
                            basis_type="kinematic",
                            basis=f"kinematic:2d_trajectory_intersection(t={crossed_at:.1f}s)",
                            source_system="geometry.trajectory",
                            clip_uri=clip_uri or "memory://clip",
                            frame_offset_ms=max(0, int(crossed_at * 1000)),
                        )
                    )

    # User-drawn Zones ONLY (never auto-invented!)
    for z in zones or []:
        znid = f"{run_id}:zone:{z.zone_id}"
        inside_tracks: list[tuple[EntityTrackSummary, list[float]]] = []
        for t in tracks:
            hit_times = [
                float(o["t_sec"])
                for o in t.trajectory
                if _point_in_polygon(float(o["cx"]), float(o["cy"]), z.polygon_norm)
            ]
            if hit_times:
                inside_tracks.append((t, hit_times))
        if not inside_tracks:
            continue
        nodes.append(
            GraphNode(
                node_id=znid,
                run_id=run_id,
                node_kind="Zone",
                entity_type="zone",
                label=z.name or z.zone_id,
                feed_id=feed_id,
                site_id=site_id,
                zone_id=z.zone_id,
                first_seen=video_start_ts,
                last_seen=_ts(video_duration_sec),
                confidence=1.0,
                source_agent="user.zone",
                properties={"run_id": run_id, "polygon_norm": z.polygon_norm, "zone_type": z.zone_type},
            )
        )
        for t, hit_times in inside_tracks:
            edges.append(
                GraphEdge(
                    edge_id=_edge_id(run_id, node_id_by_track[t.track_id], "ENTERED", znid),
                    run_id=run_id,
                    src_id=node_id_by_track[t.track_id],
                    dst_id=znid,
                    rel_type="ENTERED",
                    relation="entered_user_zone",
                    t_start=_ts(hit_times[0]),
                    t_end=_ts(hit_times[-1]),
                    duration_sec=round(hit_times[-1] - hit_times[0], 2),
                    observation_count=len(hit_times),
                    time_ranges=[[round(hit_times[0], 2), round(hit_times[-1], 2)]],
                    confidence=t.avg_confidence,
                    observed_or_inferred="observed",
                    basis_type="spatial",
                    basis=f"spatial:user_zone_containment(zone={z.name}, frames={len(hit_times)})",
                    source_system="user.zone",
                    clip_uri=clip_uri or "memory://clip",
                    frame_offset_ms=max(0, int(hit_times[0] * 1000)),
                )
            )

    # Sort chronological timeline & construct human-readable data-built summary
    timeline_items.sort(key=lambda item: (item["t_start_sec"], item["rel_type"]))
    if not tracks:
        summary_text = f"No objects detected above confidence thresholds across {video_duration_sec:.1f}s of video."
    else:
        ent_parts = [
            f"{t.track_id} ({t.label}, {'moving' if t.is_moving else 'static'}, {_fmt_mmss(t.first_seen_sec)}–{_fmt_mmss(t.last_seen_sec)})"
            for t in tracks
        ]
        rel_clauses = [item["text"] for item in timeline_items]
        if rel_clauses:
            summary_text = (
                f"Tracked {len(tracks)} object(s): " + "; ".join(ent_parts) + ". "
                + "Sequence: " + ", ".join(rel_clauses) + "."
            )
        else:
            summary_text = f"Tracked {len(tracks)} object(s): " + "; ".join(ent_parts) + "."

    return {
        "nodes": nodes,
        "edges": edges,
        "timeline_items": timeline_items,
        "summary_text": summary_text,
    }
