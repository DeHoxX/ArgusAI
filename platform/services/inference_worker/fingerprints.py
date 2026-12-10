"""Per-entity and run-level compact context fingerprint extraction and lazy migration."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from argus_common.schemas import (
    AnalysisRunRecord,
    EntityFingerprint,
    GraphEdge,
    GraphNode,
    RunFingerprint,
)
from argus_common.storage import GraphStore, ObjectStore, StateStore

from services.inference_worker.crop_relabeler import _blur_faces_in_crop
from services.inference_worker.domain_classifier import (
    DEFAULT_MODELS_CACHE,
    SiglipVisionSession,
    sample_evenly_spaced,
)
from services.inference_worker.tracker import EntityTrackSummary, TrackRecord

FINGERPRINT_SCHEMA_VERSION = "1.0"

RELATION_KEYS = (
    "NEAR",
    "STAYS_NEAR",
    "MOVES_TOWARD",
    "MOVES_AWAY",
    "OVERLAPS",
    "CROSSES_PATH",
    "ENTERS_FRAME",
    "LEAVES_FRAME",
)


def encode_f16_b64(vec: np.ndarray | None) -> tuple[str, int]:
    """Encode a 1D float vector compactly as base64 float16 bytes."""
    if vec is None:
        return "", 0
    arr = np.asarray(vec, dtype=np.float32).flatten()
    if arr.size == 0:
        return "", 0
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    f16 = arr.astype(np.float16)
    return base64.b64encode(f16.tobytes()).decode("ascii"), int(f16.size)


def decode_f16_b64(b64_text: str, dim: int) -> np.ndarray | None:
    """Decode base64 float16 vector back into normalized float32 ndarray."""
    if not b64_text or dim <= 0:
        return None
    raw = base64.b64decode(b64_text.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.float16, count=dim).astype(np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr


def _frame_side(cx: float, cy: float) -> str:
    if cx < 0.22:
        return "left"
    if cx > 0.78:
        return "right"
    if cy < 0.22:
        return "top"
    if cy > 0.78:
        return "bottom"
    return "center"


def compute_motion_descriptor(
    trajectory: list[dict[str, Any]],
    first_seen_sec: float = 0.0,
    last_seen_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute normalized trajectory speed, 8-bin direction histogram, straightness, and dwell."""
    dwell_sec = round(max(0.0, float(last_seen_sec) - float(first_seen_sec)), 3)
    dir_hist = [0.0] * 8
    if len(trajectory) < 2:
        cx, cy = (0.5, 0.5)
        if trajectory:
            b0 = trajectory[0].get("bbox_norm", [0.4, 0.4, 0.6, 0.6])
            cx = 0.5 * (float(b0[0]) + float(b0[2]))
            cy = 0.5 * (float(b0[1]) + float(b0[3]))
        side = _frame_side(cx, cy)
        return {
            "mean_speed": 0.0,
            "max_speed": 0.0,
            "dir_hist_8bin": dir_hist,
            "stationary_ratio": 1.0,
            "straightness": 0.0,
            "enter_side": side,
            "leave_side": side,
            "dwell_sec": dwell_sec,
            "size_change_ratio": 1.0,
            "dominant_dir": "stationary",
        }

    pts: list[tuple[float, float, float, float]] = []
    for p in trajectory:
        bx = p.get("bbox_norm") or [0.0, 0.0, 0.0, 0.0]
        t_sec = float(p.get("t_sec", 0.0))
        cx = 0.5 * (float(bx[0]) + float(bx[2]))
        cy = 0.5 * (float(bx[1]) + float(bx[3]))
        area = max(1e-5, abs(float(bx[2]) - float(bx[0])) * abs(float(bx[3]) - float(bx[1])))
        pts.append((t_sec, cx, cy, area))

    speeds: list[float] = []
    step_dists: list[float] = []
    stationary_steps = 0
    for i in range(1, len(pts)):
        dt = max(1e-3, pts[i][0] - pts[i - 1][0])
        dx = pts[i][1] - pts[i - 1][1]
        dy = pts[i][2] - pts[i - 1][2]
        dist = math.hypot(dx, dy)
        spd = dist / dt
        speeds.append(spd)
        step_dists.append(dist)
        if spd < 0.025:
            stationary_steps += 1
        if dist >= 1e-4:
            ang = math.atan2(-dy, dx)  # image y points down -> invert for intuitive N/E/S/W
            bidx = int(((ang + math.pi / 8.0) % (2.0 * math.pi)) / (math.pi / 4.0)) % 8
            dir_hist[bidx] += dist

    total_path = sum(step_dists)
    if total_path > 1e-6:
        dir_hist = [round(v / total_path, 4) for v in dir_hist]
    net_dx = pts[-1][1] - pts[0][1]
    net_dy = pts[-1][2] - pts[0][2]
    net_disp = math.hypot(net_dx, net_dy)
    straightness = round(min(1.0, net_disp / total_path) if total_path > 1e-5 else 0.0, 3)

    mean_spd = round(sum(speeds) / max(1, len(speeds)), 4)
    max_spd = round(max(speeds) if speeds else 0.0, 4)
    stat_ratio = round(stationary_steps / max(1, len(speeds)), 3)
    size_ratio = round(min(5.0, max(0.2, pts[-1][3] / max(1e-5, pts[0][3]))), 3)

    if net_disp < 0.04 and mean_spd < 0.03:
        dom_dir = "stationary"
    elif abs(net_dx) >= abs(net_dy):
        dom_dir = "left_to_right" if net_dx >= 0 else "right_to_left"
    else:
        dom_dir = "top_to_bottom" if net_dy >= 0 else "bottom_to_top"

    return {
        "mean_speed": mean_spd,
        "max_speed": max_spd,
        "dir_hist_8bin": dir_hist,
        "stationary_ratio": stat_ratio,
        "straightness": straightness,
        "enter_side": _frame_side(pts[0][1], pts[0][2]),
        "leave_side": _frame_side(pts[-1][1], pts[-1][2]),
        "dwell_sec": dwell_sec,
        "size_change_ratio": size_ratio,
        "dominant_dir": dom_dir,
    }


def compute_relation_pattern(
    node_id: str,
    edges: list[GraphEdge],
    node_class_by_id: dict[str, str],
) -> dict[str, Any]:
    """Summarize observed spatial/kinematic relation counts, durations, and partner classes."""
    counts = {k: 0 for k in RELATION_KEYS}
    durations = {k: 0.0 for k in RELATION_KEYS}
    partner_classes: dict[str, int] = {}
    for e in edges:
        if e.src_id != node_id and e.dst_id != node_id:
            continue
        if e.rel_type in counts:
            counts[e.rel_type] += 1
            durations[e.rel_type] = round(durations[e.rel_type] + float(e.duration_sec), 3)
        other_id = e.dst_id if e.src_id == node_id else e.src_id
        other_cls = node_class_by_id.get(other_id)
        if other_cls and other_cls != "scene":
            partner_classes[other_cls] = partner_classes.get(other_cls, 0) + 1
            pair_key = f"{e.rel_type}:{other_cls}"
            partner_classes[pair_key] = partner_classes.get(pair_key, 0) + 1
    return {"counts": counts, "durations": durations, "partner_classes": partner_classes}


def compute_appearance_attributes(
    image_bgr: np.ndarray | None,
    bbox_norm: list[float],
    label: str,
) -> dict[str, Any]:
    """Extract observable HSV color histograms (upper/lower clothing for person, object crop otherwise; skips face)."""
    if image_bgr is None or image_bgr.size == 0 or len(bbox_norm) != 4:
        return {"upper_hsv_hist": [], "lower_hsv_hist": [], "dominant_hue_deg": -1.0}
    h, w = image_bgr.shape[:2]
    bw = max(0.01, float(bbox_norm[2]) - float(bbox_norm[0]))
    bh = max(0.01, float(bbox_norm[3]) - float(bbox_norm[1]))

    def _hist_slice(rx1: float, ry1: float, rx2: float, ry2: float) -> tuple[list[float], float]:
        x1 = max(0, min(w - 2, int(rx1 * w)))
        x2 = max(x1 + 2, min(w, int(rx2 * w)))
        y1 = max(0, min(h - 2, int(ry1 * h)))
        y2 = max(y1 + 2, min(h, int(ry2 * h)))
        patch = image_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return [], -1.0
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [6, 2], [0, 180, 0, 256]).flatten().astype(np.float32)
        norm = float(np.linalg.norm(hist)) or 1.0
        vals = [round(float(v), 4) for v in (hist / norm).tolist()]
        dom_hue = round(float(np.median(hsv[:, :, 0])) * 2.0, 1)
        return vals, dom_hue

    if label == "person":
        # Strictly exclude head/face region (top 22%) for privacy
        up_hist, dom_h = _hist_slice(
            bbox_norm[0] + 0.22 * bw, bbox_norm[1] + 0.22 * bh,
            bbox_norm[0] + 0.78 * bw, bbox_norm[1] + 0.58 * bh,
        )
        lo_hist, _ = _hist_slice(
            bbox_norm[0] + 0.22 * bw, bbox_norm[1] + 0.58 * bh,
            bbox_norm[0] + 0.78 * bw, bbox_norm[1] + 0.94 * bh,
        )
        return {"upper_hsv_hist": up_hist, "lower_hsv_hist": lo_hist, "dominant_hue_deg": dom_h}

    obj_hist, dom_h = _hist_slice(bbox_norm[0], bbox_norm[1], bbox_norm[2], bbox_norm[3])
    return {"upper_hsv_hist": obj_hist, "lower_hsv_hist": [], "dominant_hue_deg": dom_h}


def _extract_vlm_attributes(
    vlm_entry: dict[str, Any] | None = None,
    node_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract observable VLM action/held-object tags only when populated cleanly."""
    props = node_props or {}
    entry = vlm_entry or {}
    if entry and entry.get("status") not in (None, "ok"):
        entry = {}
    action = str(entry.get("action") or props.get("vlm_action") or "").strip().lower()
    held = str(entry.get("held_object") or props.get("vlm_held_object") or "").strip().lower()
    obj = str(entry.get("object") or props.get("vlm_object") or "").strip().lower()
    if not action and not held:
        return {}
    return {
        "action": action or "other",
        "held_object": held,
        "object": obj,
        "model_name": str(entry.get("model_name") or "SmolVLM2-500M"),
    }


def build_run_and_entity_fingerprints(
    *,
    run_id: str,
    feed_id: str,
    source_name: str,
    duration_sec: float,
    is_grayscale_ir: bool,
    tracks: list[EntityTrackSummary],
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    rec_by_id: dict[str, TrackRecord],
    classifier_dict: dict[str, Any],
    frames_bgr: list[np.ndarray],
    siglip_vision_session: SiglipVisionSession | None = None,
    crop_embeddings: dict[str, np.ndarray] | None = None,
    scene_embedding: np.ndarray | None = None,
    models_cache_dir: Path | None = None,
    vlm_entities: dict[str, dict[str, Any]] | None = None,
) -> tuple[RunFingerprint, list[EntityFingerprint]]:
    """Build RunFingerprint and list[EntityFingerprint] reusing loaded SigLIP session and crops."""
    from services.inference_worker.concepts import score_entity_and_run_concepts

    cache_dir = models_cache_dir or DEFAULT_MODELS_CACHE
    node_by_track: dict[str, GraphNode] = {
        n.track_id: n for n in nodes if n.node_kind == "Entity" and n.track_id
    }
    node_class_by_id: dict[str, str] = {
        n.node_id: ("scene" if n.node_kind == "Scene" else str(n.entity_type))
        for n in nodes
    }
    person_boxes = [t.best_bbox_norm for t in tracks if t.label == "person" and t.best_bbox_norm]

    emb_map: dict[str, np.ndarray] = dict(crop_embeddings or {})
    missing_tracks: list[EntityTrackSummary] = []
    missing_crops: list[np.ndarray] = []

    for trk in tracks:
        if trk.track_id in emb_map:
            continue
        rec = rec_by_id.get(trk.track_id)
        if rec is not None and rec.best_image_bgr is not None and trk.best_bbox_norm:
            crop = _blur_faces_in_crop(rec.best_image_bgr, trk.best_bbox_norm, person_boxes)
            if crop is not None:
                missing_tracks.append(trk)
                missing_crops.append(crop)

    if missing_crops and siglip_vision_session is not None and siglip_vision_session.session is not None:
        vis = siglip_vision_session.encode_bgr_images(missing_crops)
        for i, trk in enumerate(missing_tracks):
            if i < vis.shape[0]:
                emb_map[trk.track_id] = np.asarray(vis[i], dtype=np.float32)

    if scene_embedding is None and frames_bgr and siglip_vision_session is not None and siglip_vision_session.session is not None:
        sampled = sample_evenly_spaced(frames_bgr, max_items=4)
        vis_s = siglip_vision_session.encode_bgr_images(sampled)
        if vis_s.shape[0] > 0:
            scene_embedding = vis_s.mean(axis=0).astype(np.float32)

    ent_fps: list[EntityFingerprint] = []
    class_counts: dict[str, int] = {}

    for trk in tracks:
        lbl = str(trk.label)
        class_counts[lbl] = class_counts.get(lbl, 0) + 1
        nd = node_by_track.get(trk.track_id)
        node_id = nd.node_id if nd is not None else f"{run_id}:track:{trk.track_id}"
        rec = rec_by_id.get(trk.track_id)

        motion = compute_motion_descriptor(trk.trajectory, trk.first_seen_sec, trk.last_seen_sec)
        relations = compute_relation_pattern(node_id, edges, node_class_by_id)

        posture: dict[str, Any] = {}
        if nd is not None and nd.properties:
            pg = nd.properties.get("posture_geometry")
            if pg:
                posture = {
                    "posture_geometry": str(pg),
                    "pose_confidence": float(nd.properties.get("pose_confidence", 0.0)),
                    "upright_ratio": 1.0 if pg == "upright" else 0.0,
                    "horizontal_ratio": 1.0 if pg == "horizontal" else 0.0,
                    "bbox_aspect_ratio": float(nd.properties.get("bbox_aspect_ratio", 1.0)),
                }

        app_img = rec.best_image_bgr if rec is not None else None
        appearance = compute_appearance_attributes(app_img, trk.best_bbox_norm, trk.label)
        emb_b64, emb_dim = encode_f16_b64(emb_map.get(trk.track_id))

        ent_fps.append(
            EntityFingerprint(
                schema_version=FINGERPRINT_SCHEMA_VERSION,
                fingerprint_id=f"{run_id}:{trk.track_id}",
                run_id=run_id,
                feed_id=feed_id,
                track_id=trk.track_id,
                node_id=node_id,
                entity_class=trk.detector_class or trk.label,
                refined_label=trk.label,
                label_provenance=trk.label_provenance or "detector",
                relabel_score=trk.relabel_score,
                first_seen_sec=trk.first_seen_sec,
                last_seen_sec=trk.last_seen_sec,
                duration_sec=trk.duration_sec,
                best_frame_index=trk.best_frame_index,
                best_bbox_norm=list(trk.best_bbox_norm),
                thumbnail_uri=trk.thumbnail_uri,
                motion=motion,
                relations=relations,
                posture=posture,
                appearance=appearance,
                embedding_f16_b64=emb_b64,
                embedding_dim=emb_dim,
                vlm_attributes=_extract_vlm_attributes(
                    (vlm_entities or {}).get(trk.track_id),
                    nd.properties if nd is not None else None,
                ),
                concept_scores=[],
            )
        )

    cues = dict(classifier_dict.get("scene_cues", {}))
    scene_b64, scene_dim = encode_f16_b64(scene_embedding)
    run_fp = RunFingerprint(
        schema_version=FINGERPRINT_SCHEMA_VERSION,
        run_id=run_id,
        source_name=source_name,
        domain_id=str(classifier_dict.get("domain_id", "general")),
        domain_name=str(classifier_dict.get("domain_name", "General (Fallback)")),
        sub_type=str(classifier_dict.get("sub_type", "general_scene")),
        sub_type_name=str(classifier_dict.get("sub_type_name", "general scene")),
        camera_motion=str(cues.get("camera_motion", "static_camera")),
        environment=str(cues.get("environment", "mixed")),
        lighting=str(cues.get("lighting", "day_color")),
        is_grayscale_ir=bool(is_grayscale_ir),
        duration_sec=float(duration_sec),
        entity_count=len(ent_fps),
        class_counts=class_counts,
        scene_embedding_f16_b64=scene_b64,
        embedding_dim=scene_dim,
        run_concepts=[],
    )

    score_entity_and_run_concepts(
        run_fp=run_fp,
        entity_fps=ent_fps,
        tracks=tracks,
        edges=edges,
        entity_emb_map=emb_map,
        scene_embedding=scene_embedding,
        models_cache_dir=cache_dir,
    )
    return run_fp, ent_fps


def ensure_run_fingerprints(
    store: StateStore,
    graph_store: GraphStore,
    object_store: ObjectStore,
    run_rec: AnalysisRunRecord,
    models_cache_dir: Path | None = None,
) -> tuple[RunFingerprint, list[EntityFingerprint]]:
    """Return cached fingerprints or lazily compute + persist them for older pre-v0.7.0 runs."""
    existing_rf = store.get_run_fingerprint(run_rec.run_id)
    existing_ef = store.list_entity_fingerprints(run_rec.run_id)
    if existing_rf is not None and existing_rf.schema_version == FINGERPRINT_SCHEMA_VERSION and (
        len(existing_ef) == run_rec.entity_count or run_rec.entity_count == 0
    ):
        return existing_rf, existing_ef

    from services.inference_worker.concepts import score_entity_and_run_concepts

    cache_dir = models_cache_dir or DEFAULT_MODELS_CACHE
    sub = graph_store.query_subgraph(run_id=run_rec.run_id, limit=500)
    raw_nodes = [GraphNode.model_validate(n) for n in sub.get("nodes", [])]
    raw_edges = [GraphEdge.model_validate(e) for e in sub.get("edges", [])]
    node_class_by_id = {
        n.node_id: ("scene" if n.node_kind == "Scene" else str(n.entity_type))
        for n in raw_nodes
    }

    entity_nodes = [n for n in raw_nodes if n.node_kind == "Entity"]
    crop_imgs: list[tuple[int, np.ndarray]] = []
    ent_fps: list[EntityFingerprint] = []
    class_counts: dict[str, int] = {}

    vlm_entities_map = dict((run_rec.vlm_report or {}).get("entities", {}) or {})
    for nd in entity_nodes:
        props = dict(nd.properties or {})
        trk_id = str(nd.track_id or nd.label)
        lbl = str(props.get("class") or nd.entity_type or trk_id)
        det_cls = str(props.get("detector_class") or lbl)
        class_counts[lbl] = class_counts.get(lbl, 0) + 1
        traj = list(props.get("trajectory", []))
        fs = float(props.get("first_seen_sec", 0.0))
        ls = float(props.get("last_seen_sec", fs))
        dur = float(props.get("duration_sec", max(0.0, ls - fs)))
        thumb_uri = str(props.get("thumbnail_uri", ""))

        crop_bgr: np.ndarray | None = None
        if thumb_uri and object_store.exists(thumb_uri):
            arr = np.frombuffer(object_store.get_bytes(thumb_uri), dtype=np.uint8)
            crop_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if crop_bgr is not None:
            crop_imgs.append((len(ent_fps), crop_bgr))

        app = compute_appearance_attributes(crop_bgr, [0.0, 0.0, 1.0, 1.0], lbl) if crop_bgr is not None else {"upper_hsv_hist": [], "lower_hsv_hist": [], "dominant_hue_deg": -1.0}
        posture: dict[str, Any] = {}
        if props.get("posture_geometry"):
            pg = str(props["posture_geometry"])
            posture = {
                "posture_geometry": pg,
                "pose_confidence": float(props.get("pose_confidence", 0.0)),
                "upright_ratio": 1.0 if pg == "upright" else 0.0,
                "horizontal_ratio": 1.0 if pg == "horizontal" else 0.0,
                "bbox_aspect_ratio": float(props.get("bbox_aspect_ratio", 1.0)),
            }

        ent_fps.append(
            EntityFingerprint(
                schema_version=FINGERPRINT_SCHEMA_VERSION,
                fingerprint_id=f"{run_rec.run_id}:{trk_id}",
                run_id=run_rec.run_id,
                feed_id=run_rec.feed_id,
                track_id=trk_id,
                node_id=nd.node_id,
                entity_class=det_cls,
                refined_label=lbl,
                label_provenance=str(props.get("label_provenance") or f"detector: {run_rec.detector_model}"),
                relabel_score=float(props["relabel_score"]) if props.get("relabel_score") is not None else None,
                first_seen_sec=fs,
                last_seen_sec=ls,
                duration_sec=dur,
                best_frame_index=int(props.get("best_frame_index", 0)),
                best_bbox_norm=[0.0, 0.0, 1.0, 1.0],
                thumbnail_uri=thumb_uri,
                motion=compute_motion_descriptor(traj, fs, ls),
                relations=compute_relation_pattern(nd.node_id, raw_edges, node_class_by_id),
                posture=posture,
                appearance=app,
                vlm_attributes=_extract_vlm_attributes(vlm_entities_map.get(trk_id), props),
            )
        )

    entity_emb_map: dict[str, np.ndarray] = {}
    scene_emb: np.ndarray | None = None
    if crop_imgs:
        with SiglipVisionSession(cache_dir) as vs:
            if vs.is_available():
                vis = vs.encode_bgr_images([c[1] for c in crop_imgs])
                for pos, (ef_idx, _) in enumerate(crop_imgs):
                    if pos < vis.shape[0]:
                        vec = np.asarray(vis[pos], dtype=np.float32)
                        b64, dim = encode_f16_b64(vec)
                        ent_fps[ef_idx].embedding_f16_b64 = b64
                        ent_fps[ef_idx].embedding_dim = dim
                        entity_emb_map[ent_fps[ef_idx].track_id] = vec
                if vis.shape[0] > 0:
                    scene_emb = vis.mean(axis=0).astype(np.float32)

    cues = dict((run_rec.domain_classification or {}).get("scene_cues", {}))
    scene_b64, scene_dim = encode_f16_b64(scene_emb)
    run_fp = RunFingerprint(
        schema_version=FINGERPRINT_SCHEMA_VERSION,
        run_id=run_rec.run_id,
        source_name=run_rec.source_name,
        domain_id=run_rec.domain_id,
        domain_name=run_rec.domain_name,
        sub_type=run_rec.sub_type,
        sub_type_name=run_rec.sub_type_name,
        camera_motion=str(cues.get("camera_motion", "static_camera")),
        environment=str(cues.get("environment", "mixed")),
        lighting=str(cues.get("lighting", "day_color")),
        is_grayscale_ir=run_rec.is_grayscale_ir,
        duration_sec=run_rec.duration_sec,
        entity_count=len(ent_fps),
        class_counts=class_counts,
        scene_embedding_f16_b64=scene_b64,
        embedding_dim=scene_dim,
    )
    score_entity_and_run_concepts(
        run_fp=run_fp,
        entity_fps=ent_fps,
        tracks=[],
        edges=raw_edges,
        entity_emb_map=entity_emb_map,
        scene_embedding=scene_emb,
        models_cache_dir=cache_dir,
    )
    store.upsert_run_fingerprint(run_fp)
    store.upsert_entity_fingerprints(run_rec.run_id, ent_fps)
    return run_fp, ent_fps
