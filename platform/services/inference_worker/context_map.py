"""Cross-Video Context Map similarity engine and graph builder (v0.7.0).

Computes transparent, vectorized multi-modal similarity across distinct analysis runs
using persisted EntityFingerprint & RunFingerprint records, producing:
- Video nodes + Entity nodes + Concept nodes
- Structural membership (APPEARED_IN, SHARES_CONCEPT)
- Cross-run Entity<->Entity similarity edges (SAME_CLASS, SIMILAR_MOTION,
  SIMILAR_APPEARANCE_ATTRIBUTES, SHARES_CONCEPT)
- Cross-run Video<->Video edges (SIMILAR_SCENE)

Strict guardrail: NEVER asserts cross-video entity identity ("same person",
"same vehicle", "matched identity"). Every edge carries a plain-language
component breakdown and system-generated basis.
"""

from __future__ import annotations

import logging
import time
import tracemalloc
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import yaml
from argus_common.schemas import (
    AnalysisRunRecord,
    ContextMapRecord,
    EntityFingerprint,
    RunFingerprint,
)
from argus_common.storage import GraphStore, ObjectStore, StateStore

from services.inference_worker.fingerprints import decode_f16_b64, ensure_run_fingerprints

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "platform" / "registry" / "context_map_weights.yaml"

ALLOWED_CROSS_ENTITY_RELATIONS = frozenset(
    {
        "SAME_CLASS",
        "SIMILAR_MOTION",
        "SIMILAR_APPEARANCE_ATTRIBUTES",
        "SHARES_CONCEPT",
    }
)
ALLOWED_CONTEXT_MAP_RELATIONS = ALLOWED_CROSS_ENTITY_RELATIONS | frozenset(
    {
        "SIMILAR_SCENE",
        "APPEARED_IN",
    }
)
BANNED_IDENTITY_RELS = frozenset(
    {
        "SAME_ENTITY",
        "SAME_PERSON",
        "SAME_VEHICLE",
        "IDENTITY_MATCH",
        "REID_MATCH",
    }
)

_VEHICLE_GROUP = frozenset({"car", "truck", "bus", "motorcycle", "van", "suv", "pickup", "bicycle"})


def load_context_map_weights(weights_path: Path | None = None) -> dict[str, Any]:
    """Load YAML fusion weights and thresholds."""
    path = weights_path or DEFAULT_WEIGHTS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Context Map weights config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "entity_similarity_weights" not in raw or "thresholds" not in raw:
        raise ValueError(f"Invalid context_map_weights.yaml at {path}")
    return raw


def _assert_safe_relation(rel_type: str, basis: str) -> None:
    """Enforce anti-identity invariant: no edge may claim cross-video entity identity."""
    up_rel = rel_type.upper()
    if up_rel in BANNED_IDENTITY_RELS or up_rel not in ALLOWED_CONTEXT_MAP_RELATIONS:
        raise ValueError(f"Disallowed Context Map relation '{rel_type}' (cross-video identity claims are forbidden)")
    low_basis = basis.lower()
    for banned in ("same person", "same individual", "same vehicle", "identity confirmed", "re-id match"):
        if banned in low_basis:
            raise ValueError(f"Disallowed identity claim in edge basis: '{basis}'")


def _vec_cosine_matrix(rows: list[np.ndarray], dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return pairwise clamped cosine matrix (N,N) and boolean validity mask (N,)."""
    n = len(rows)
    mat = np.zeros((n, dim), dtype=np.float32)
    valid = np.zeros((n,), dtype=bool)
    for idx, vec in enumerate(rows):
        if vec is not None and vec.shape[0] == dim:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                mat[idx] = vec / norm
                valid[idx] = True
    if n == 0 or dim == 0:
        return np.zeros((n, n), dtype=np.float32), valid
    sim = np.clip(mat @ mat.T, 0.0, 1.0)
    pair_valid = np.outer(valid, valid)
    sim = np.where(pair_valid, sim, 0.0)
    return sim, valid


def _class_similarity(fp_a: EntityFingerprint, fp_b: EntityFingerprint) -> float:
    lbl_a = (fp_a.refined_label or fp_a.entity_class or "").lower().strip()
    lbl_b = (fp_b.refined_label or fp_b.entity_class or "").lower().strip()
    cls_a = (fp_a.entity_class or "").lower().strip()
    cls_b = (fp_b.entity_class or "").lower().strip()
    if lbl_a and lbl_a == lbl_b:
        return 1.0
    if cls_a and cls_a == cls_b:
        return 0.78
    if cls_a in _VEHICLE_GROUP and cls_b in _VEHICLE_GROUP:
        return 0.45
    return 0.0


def _motion_similarity(fp_a: EntityFingerprint, fp_b: EntityFingerprint) -> float:
    ma = fp_a.motion or {}
    mb = fp_b.motion or {}
    bins_a = np.asarray(ma.get("dir_hist_8bin") or [0.0] * 8, dtype=np.float32)
    bins_b = np.asarray(mb.get("dir_hist_8bin") or [0.0] * 8, dtype=np.float32)
    na = float(np.linalg.norm(bins_a))
    nb = float(np.linalg.norm(bins_b))
    dir_sim = float(np.clip(np.dot(bins_a, bins_b) / (na * nb), 0.0, 1.0)) if (na > 1e-6 and nb > 1e-6) else 0.0

    sa = float(ma.get("mean_speed", 0.0) or 0.0)
    sb = float(mb.get("mean_speed", 0.0) or 0.0)
    spd_sim = 1.0 - abs(sa - sb) / max(sa, sb, 0.04)
    spd_sim = max(0.0, min(1.0, spd_sim))

    st_a = float(ma.get("stationary_ratio", 0.5) or 0.0)
    st_b = float(mb.get("stationary_ratio", 0.5) or 0.0)
    st_sim = max(0.0, 1.0 - abs(st_a - st_b))

    side_match = 0.0
    if ma.get("enter_side") and ma.get("enter_side") == mb.get("enter_side"):
        side_match += 0.5
    if ma.get("leave_side") and ma.get("leave_side") == mb.get("leave_side"):
        side_match += 0.5

    if na <= 1e-6 and nb <= 1e-6 and sa == 0.0 and sb == 0.0:
        return 0.0
    return round(0.45 * dir_sim + 0.25 * spd_sim + 0.15 * st_sim + 0.15 * side_match, 4)


def _relation_similarity(fp_a: EntityFingerprint, fp_b: EntityFingerprint) -> float:
    ra = (fp_a.relations or {}).get("counts") or {}
    rb = (fp_b.relations or {}).get("counts") or {}
    pa = set((fp_a.relations or {}).get("partner_classes") or [])
    pb = set((fp_b.relations or {}).get("partner_classes") or [])
    if not ra and not rb:
        return 0.0
    keys = sorted(set(ra.keys()) | set(rb.keys()))
    va = np.array([float(ra.get(k, 0.0)) for k in keys], dtype=np.float32)
    vb = np.array([float(rb.get(k, 0.0)) for k in keys], dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    rel_cos = float(np.clip(np.dot(va, vb) / (na * nb), 0.0, 1.0)) if (na > 1e-6 and nb > 1e-6) else 0.0
    if pa or pb:
        partner_jacc = len(pa & pb) / float(max(1, len(pa | pb)))
        return round(0.6 * rel_cos + 0.4 * partner_jacc, 4)
    return round(rel_cos, 4)


def _attribute_similarity(fp_a: EntityFingerprint, fp_b: EntityFingerprint) -> float:
    aa = fp_a.appearance or {}
    ab = fp_b.appearance or {}

    def _cos_list(l1: list[Any] | None, l2: list[Any] | None) -> tuple[float, bool]:
        if not l1 or not l2 or len(l1) != len(l2):
            return 0.0, False
        v1 = np.asarray(l1, dtype=np.float32)
        v2 = np.asarray(l2, dtype=np.float32)
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 <= 1e-6 or n2 <= 1e-6:
            return 0.0, False
        return float(np.clip(np.dot(v1, v2) / (n1 * n2), 0.0, 1.0)), True

    up_sim, has_up = _cos_list(aa.get("upper_hsv_hist"), ab.get("upper_hsv_hist"))
    lo_sim, has_lo = _cos_list(aa.get("lower_hsv_hist"), ab.get("lower_hsv_hist"))

    pa = str((fp_a.posture or {}).get("posture_geometry", "unknown"))
    pb = str((fp_b.posture or {}).get("posture_geometry", "unknown"))
    posture_sim = 0.0
    has_posture = False
    if pa != "unknown" and pb != "unknown":
        has_posture = True
        posture_sim = 1.0 if pa == pb else 0.25

    parts: list[tuple[float, float]] = []
    if has_up:
        parts.append((0.45, up_sim))
    if has_lo:
        parts.append((0.35, lo_sim))
    if has_posture:
        parts.append((0.20, posture_sim))
    if not parts:
        return 0.0
    w_sum = sum(w for w, _ in parts)
    return round(sum(w * v for w, v in parts) / w_sum, 4)


_VLM_MOVING_ACTIONS = frozenset({"walking", "carrying", "running", "pushing", "driving"})
_VLM_STATIC_ACTIONS = frozenset({"standing", "sitting", "stationary"})


def _vlm_activity_similarity(fp_a: EntityFingerprint, fp_b: EntityFingerprint) -> tuple[float, bool]:
    """Compare observable VLM action & held-object tags (never biometric/appearance re-ID)."""
    va = dict(fp_a.vlm_attributes or {})
    vb = dict(fp_b.vlm_attributes or {})
    act_a = str(va.get("action") or "").strip().lower()
    act_b = str(vb.get("action") or "").strip().lower()
    held_a = str(va.get("held_object") or "").strip().lower()
    held_b = str(vb.get("held_object") or "").strip().lower()
    has_a = bool(act_a and act_a != "other") or bool(held_a)
    has_b = bool(act_b and act_b != "other") or bool(held_b)
    if not (has_a and has_b):
        return 0.0, False

    if act_a and act_a == act_b and act_a != "other":
        act_sim = 1.0
    elif (act_a in _VLM_MOVING_ACTIONS and act_b in _VLM_MOVING_ACTIONS) or (
        act_a in _VLM_STATIC_ACTIONS and act_b in _VLM_STATIC_ACTIONS
    ):
        act_sim = 0.45
    else:
        act_sim = 0.0

    if held_a and held_b:
        if held_a == held_b or held_a in held_b or held_b in held_a:
            held_sim = 1.0
        else:
            ta, tb = set(held_a.split()), set(held_b.split())
            held_sim = len(ta & tb) / max(1, len(ta | tb))
        return round(0.65 * act_sim + 0.35 * held_sim, 4), True
    if held_a or held_b:
        return round(0.75 * act_sim, 4), True
    return round(act_sim, 4), True


def _shared_concept_score(
    fp_a: EntityFingerprint,
    fp_b: EntityFingerprint,
    *,
    include_sensitive: bool = True,
) -> tuple[float, list[dict[str, Any]]]:
    def _cmap(fp: EntityFingerprint) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for cs in fp.concept_scores or []:
            if not include_sensitive and cs.get("sensitivity") == "sensitive":
                continue
            cid = str(cs.get("concept_id", ""))
            if cid:
                out[cid] = cs
        return out

    ca = _cmap(fp_a)
    cb = _cmap(fp_b)
    if not ca or not cb:
        return 0.0, []
    shared_ids = sorted(set(ca.keys()) & set(cb.keys()))
    union_ids = sorted(set(ca.keys()) | set(cb.keys()))
    if not shared_ids:
        return 0.0, []
    num = sum(min(float(ca[k].get("confidence", 0.0)), float(cb[k].get("confidence", 0.0))) for k in shared_ids)
    den = sum(max(float(ca.get(k, {}).get("confidence", 0.0)), float(cb.get(k, {}).get("confidence", 0.0))) for k in union_ids)
    score = round(min(1.0, num / max(den, 1e-6)), 4)
    shared_details = [
        {
            "concept_id": k,
            "concept_name": str(ca[k].get("concept_name", k)),
            "confidence_a": round(float(ca[k].get("confidence", 0.0)), 3),
            "confidence_b": round(float(cb[k].get("confidence", 0.0)), 3),
            "sensitivity": str(ca[k].get("sensitivity", "standard")),
            "badge_text": str(ca[k].get("badge_text", "")),
        }
        for k in shared_ids
    ]
    return score, shared_details


def _choose_relation_and_basis(
    fp_a: EntityFingerprint,
    fp_b: EntityFingerprint,
    run_a_name: str,
    run_b_name: str,
    comps: dict[str, float],
    shared_details: list[dict[str, Any]],
    *,
    includes_vlm_signal: bool = False,
) -> tuple[str, str]:
    cls_a = fp_a.refined_label or fp_a.entity_class
    cls_b = fp_b.refined_label or fp_b.entity_class
    c_score = comps["shared_concept"]
    m_score = comps["motion_sim"]
    a_score = comps["attribute_sim"]
    v_score = comps["visual_cosine"]

    if shared_details and c_score >= 0.45:
        rel_type = "SHARES_CONCEPT"
    elif m_score >= max(a_score, 0.58):
        rel_type = "SIMILAR_MOTION"
    elif a_score >= 0.60 or v_score >= 0.70:
        rel_type = "SIMILAR_APPEARANCE_ATTRIBUTES"
    elif comps["class_match"] >= 0.45:
        rel_type = "SAME_CLASS"
    else:
        rel_type = "SIMILAR_MOTION"

    parts: list[str] = []
    if cls_a == cls_b:
        parts.append(f"both: {cls_a}")
    else:
        parts.append(f"classes: {cls_a} vs {cls_b}")

    dir_a = str((fp_a.motion or {}).get("dominant_dir", "stationary"))
    dir_b = str((fp_b.motion or {}).get("dominant_dir", "stationary"))
    if dir_a == dir_b and dir_a not in {"", "stationary"}:
        parts.append(f"moving {dir_a.replace('_', ' ')}")
    elif m_score >= 0.55:
        parts.append(f"motion {m_score:.2f}")

    if shared_details:
        names = ", ".join(d["concept_name"] for d in shared_details[:2])
        parts.append(f"shared: {names}")

    if v_score > 0.0:
        parts.append(f"visual {v_score:.2f}")
    if a_score > 0.0:
        parts.append(f"attributes {a_score:.2f}")
    if includes_vlm_signal and comps.get("vlm_activity", 0.0) > 0.0:
        act_a = str((fp_a.vlm_attributes or {}).get("action") or "").strip()
        act_b = str((fp_b.vlm_attributes or {}).get("action") or "").strip()
        parts.append(f"vlm_activity {comps['vlm_activity']:.2f} ({act_a}/{act_b}, includes VLM-derived signal)")
    parts.append(f"({run_a_name} <-> {run_b_name})")
    basis = "; ".join(parts)
    _assert_safe_relation(rel_type, basis)
    return rel_type, basis


def compute_entity_pair_similarity(
    fp_a: EntityFingerprint,
    fp_b: EntityFingerprint,
    run_a_name: str,
    run_b_name: str,
    visual_cos: float,
    both_have_visual: bool,
    weights_cfg: dict[str, Any],
    *,
    include_sensitive: bool = True,
    include_vlm_signal: bool = True,
) -> dict[str, Any]:
    """Compute transparent fused similarity + per-component scores for a cross-run entity pair."""
    w = weights_cfg["entity_similarity_weights"]
    c_match = _class_similarity(fp_a, fp_b)
    m_sim = _motion_similarity(fp_a, fp_b)
    r_sim = _relation_similarity(fp_a, fp_b)
    a_sim = _attribute_similarity(fp_a, fp_b)
    sc_sim, shared_details = _shared_concept_score(fp_a, fp_b, include_sensitive=include_sensitive)
    v_cos = round(float(max(0.0, min(1.0, visual_cos))), 4) if both_have_visual else 0.0
    vlm_act_sim, both_vlm = _vlm_activity_similarity(fp_a, fp_b)
    vlm_w = float(w.get("vlm_activity", 0.0))
    vlm_active = bool(include_vlm_signal and vlm_w > 0.0 and both_vlm)
    includes_vlm = bool(vlm_active and vlm_act_sim > 0.0)

    comps = {
        "class_match": round(c_match, 4),
        "visual_cosine": v_cos,
        "motion_sim": round(m_sim, 4),
        "relation_sim": round(r_sim, 4),
        "attribute_sim": round(a_sim, 4),
        "shared_concept": round(sc_sim, 4),
        "vlm_activity": round(vlm_act_sim if vlm_active else 0.0, 4),
    }

    comp_keys = (
        "class_match",
        "visual_cosine",
        "motion_sim",
        "relation_sim",
        "attribute_sim",
        "shared_concept",
        *(("vlm_activity",) if vlm_w > 0.0 else ()),
    )
    w_sum = sum(float(w.get(k, 0.0)) for k in comp_keys)
    active_w = w_sum
    if not both_have_visual:
        active_w -= float(w.get("visual_cosine", 0.0))
    if vlm_w > 0.0 and not vlm_active:
        active_w -= vlm_w
    active_w = max(1e-6, active_w)

    raw_dot = sum(float(w.get(k, 0.0)) * comps[k] for k in comp_keys)
    fused = round(min(1.0, max(0.0, raw_dot / active_w)), 4)

    rel_type, basis = _choose_relation_and_basis(
        fp_a,
        fp_b,
        run_a_name,
        run_b_name,
        comps,
        shared_details,
        includes_vlm_signal=includes_vlm,
    )
    breakdown = [
        {
            "component": k,
            "weight": float(w.get(k, 0.0)),
            "score": comps[k],
            "weighted_contribution": round((float(w.get(k, 0.0)) * comps[k]) / active_w, 4),
            "active": (
                both_have_visual if k == "visual_cosine" else (vlm_active if k == "vlm_activity" else True)
            ),
        }
        for k in comp_keys
    ]
    return {
        "confidence": fused,
        "rel_type": rel_type,
        "basis": basis,
        "components": comps,
        "component_breakdown": breakdown,
        "shared_concepts": shared_details,
        "visual_renormalized": not both_have_visual,
        "includes_vlm_signal": includes_vlm,
    }


def _build_video_node(run_rec: AnalysisRunRecord, rfp: RunFingerprint) -> dict[str, Any]:
    clip_uri = run_rec.annotated_clip_uri or run_rec.raw_clip_uri or ""
    return {
        "node_id": f"cm:video:{rfp.run_id}",
        "run_id": rfp.run_id,
        "node_kind": "Video",
        "entity_type": rfp.domain_id or "video",
        "label": rfp.source_name or rfp.run_id,
        "feed_id": run_rec.feed_id,
        "site_id": run_rec.site_id,
        "track_id": None,
        "confidence": 1.0,
        "source_agent": "context_map.v1",
        "properties": {
            "source_name": rfp.source_name,
            "domain_id": rfp.domain_id,
            "domain_name": rfp.domain_name,
            "sub_type": rfp.sub_type,
            "sub_type_name": rfp.sub_type_name,
            "environment": rfp.environment,
            "lighting": rfp.lighting,
            "is_grayscale_ir": rfp.is_grayscale_ir,
            "duration_sec": rfp.duration_sec,
            "entity_count": rfp.entity_count,
            "class_counts": rfp.class_counts,
            "clip_uri": clip_uri,
            "run_concepts": rfp.run_concepts,
        },
    }


def _build_entity_node(run_rec: AnalysisRunRecord, fp: EntityFingerprint, source_name: str) -> dict[str, Any]:
    clip_uri = run_rec.annotated_clip_uri or run_rec.raw_clip_uri or ""
    return {
        "node_id": fp.node_id,
        "run_id": fp.run_id,
        "node_kind": "Entity",
        "entity_type": fp.refined_label or fp.entity_class,
        "label": f"{fp.track_id} ({source_name})" if source_name else fp.track_id,
        "feed_id": fp.feed_id,
        "site_id": run_rec.site_id,
        "track_id": fp.track_id,
        "confidence": max([0.75] + [float(c.get("confidence", 0.0)) for c in fp.concept_scores]),
        "source_agent": fp.label_provenance or "fingerprints.v1",
        "properties": {
            "short_label": fp.track_id,
            "source_name": source_name,
            "domain_id": run_rec.domain_id,
            "class": fp.entity_class,
            "refined_label": fp.refined_label,
            "motion": fp.motion,
            "posture": fp.posture,
            "appearance": fp.appearance,
            "relations": fp.relations,
            "first_seen_sec": fp.first_seen_sec,
            "last_seen_sec": fp.last_seen_sec,
            "duration_sec": fp.duration_sec,
            "best_frame_index": fp.best_frame_index,
            "thumbnail_uri": fp.thumbnail_uri,
            "clip_uri": clip_uri,
            "offset_ms": int(max(0.0, fp.first_seen_sec) * 1000.0),
            "concept_scores": fp.concept_scores,
        },
    }


def _build_scene_similarity_edges(
    run_fps: list[RunFingerprint],
    run_recs: dict[str, AnalysisRunRecord],
    weights_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    sw = weights_cfg["scene_similarity_weights"]
    min_sc = float(weights_cfg["thresholds"]["min_scene_confidence"])
    vecs = [decode_f16_b64(rfp.scene_embedding_f16_b64, rfp.embedding_dim) for rfp in run_fps]
    dims = [v.shape[0] for v in vecs if v is not None]
    dim = max(dims) if dims else 0
    vis_mat, vis_valid = _vec_cosine_matrix([v if v is not None else np.zeros(0, dtype=np.float32) for v in vecs], dim)

    edges: list[dict[str, Any]] = []
    n = len(run_fps)
    for i in range(n):
        for j in range(i + 1, n):
            ra, rb = run_fps[i], run_fps[j]
            d_match = 1.0 if (ra.domain_id and ra.domain_id == rb.domain_id) else 0.0
            s_match = 1.0 if (ra.sub_type and ra.sub_type == rb.sub_type) else 0.0
            both_vis = bool(vis_valid[i] and vis_valid[j])
            vis_cos = float(vis_mat[i, j]) if both_vis else 0.0

            ca = {str(c.get("concept_id", "")): float(c.get("confidence", 0.0)) for c in ra.run_concepts}
            cb = {str(c.get("concept_id", "")): float(c.get("confidence", 0.0)) for c in rb.run_concepts}
            inter = set(ca) & set(cb)
            union = set(ca) | set(cb)
            sc_sim = (
                sum(min(ca[k], cb[k]) for k in inter) / max(1e-6, sum(max(ca.get(k, 0.0), cb.get(k, 0.0)) for k in union))
                if inter
                else 0.0
            )
            comps = {
                "domain_match": d_match,
                "sub_type_match": s_match,
                "scene_embedding_cosine": round(vis_cos, 4),
                "shared_run_concepts": round(sc_sim, 4),
            }
            w_sum = sum(float(sw[k]) for k in comps)
            active_w = w_sum if both_vis else max(1e-6, w_sum - float(sw["scene_embedding_cosine"]))
            fused = round(sum(float(sw[k]) * comps[k] for k in comps) / active_w, 4)
            if fused < min_sc:
                continue

            parts = []
            if d_match > 0:
                parts.append(f"domain: {ra.domain_name or ra.domain_id}")
            if s_match > 0:
                parts.append(f"sub-type: {ra.sub_type_name or ra.sub_type}")
            if both_vis:
                parts.append(f"scene visual {vis_cos:.2f}")
            if sc_sim > 0:
                parts.append(f"shared scene concepts {sc_sim:.2f}")
            basis = "; ".join(parts) or f"scene similarity {fused:.2f}"
            _assert_safe_relation("SIMILAR_SCENE", basis)

            rec_a = run_recs[ra.run_id]
            rec_b = run_recs[rb.run_id]
            edges.append(
                {
                    "edge_id": f"cm:scene:{ra.run_id}:{rb.run_id}",
                    "src_id": f"cm:video:{ra.run_id}",
                    "dst_id": f"cm:video:{rb.run_id}",
                    "rel_type": "SIMILAR_SCENE",
                    "relation": "similar_scene",
                    "confidence": fused,
                    "observed_or_inferred": "inferred",
                    "basis_type": "semantic",
                    "basis": basis,
                    "source_system": "context_map.scene_similarity",
                    "is_cross_run": True,
                    "run_id_a": ra.run_id,
                    "run_id_b": rb.run_id,
                    "clip_uri": rec_a.annotated_clip_uri or rec_a.raw_clip_uri or "",
                    "evidence": {
                        "run_id_a": ra.run_id,
                        "run_id_b": rb.run_id,
                        "source_name_a": ra.source_name,
                        "source_name_b": rb.source_name,
                        "clip_uri_a": rec_a.annotated_clip_uri or rec_a.raw_clip_uri or "",
                        "clip_uri_b": rec_b.annotated_clip_uri or rec_b.raw_clip_uri or "",
                        "offset_ms_a": 0,
                        "offset_ms_b": 0,
                        "thumbnail_uri_a": "",
                        "thumbnail_uri_b": "",
                        "entity_label_a": ra.source_name,
                        "entity_label_b": rb.source_name,
                        "components": comps,
                        "component_breakdown": [
                            {
                                "component": k,
                                "weight": float(sw[k]),
                                "score": comps[k],
                                "weighted_contribution": round((float(sw[k]) * comps[k]) / active_w, 4),
                                "active": (k != "scene_embedding_cosine" or both_vis),
                            }
                            for k in ("domain_match", "sub_type_match", "scene_embedding_cosine", "shared_run_concepts")
                        ],
                        "fused_confidence": fused,
                        "basis": basis,
                        "visual_renormalized": not both_vis,
                    },
                }
            )
    return edges


def build_context_map(
    store: StateStore,
    graph_store: GraphStore,
    object_store: ObjectStore,
    run_ids: list[str],
    name: str | None = None,
    weights_path: Path | None = None,
    models_cache_dir: Path | None = None,
    include_sensitive: bool = True,
    include_vlm_signal: bool = True,
) -> ContextMapRecord:
    """Build and persist a Cross-Video Context Map over 2+ selected analysis runs."""
    t0 = time.perf_counter()
    tracemalloc.start()
    weights_cfg = load_context_map_weights(weights_path)
    thresholds = weights_cfg["thresholds"]

    ordered_ids: list[str] = []
    for rid in run_ids:
        if rid and rid not in ordered_ids:
            ordered_ids.append(rid)
    if len(ordered_ids) < 2:
        tracemalloc.stop()
        raise ValueError("Select at least 2 distinct analysis runs to build a Context Map.")

    run_recs: dict[str, AnalysisRunRecord] = {}
    run_fps: list[RunFingerprint] = []
    all_entities: list[EntityFingerprint] = []

    for rid in ordered_ids:
        rec = store.get_analysis_run(rid)
        if rec is None:
            tracemalloc.stop()
            raise KeyError(f"Analysis run '{rid}' not found")
        run_recs[rid] = rec
        rfp, efps = ensure_run_fingerprints(store, graph_store, object_store, rec, models_cache_dir=models_cache_dir)
        run_fps.append(rfp)
        all_entities.extend(efps)

    run_name_by_id = {rfp.run_id: (rfp.source_name or rfp.run_id) for rfp in run_fps}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    # 1. Video nodes
    for rfp in run_fps:
        nodes.append(_build_video_node(run_recs[rfp.run_id], rfp))

    # 2. Entity nodes + structural APPEARED_IN links to their source Video node
    for fp in all_entities:
        sname = run_name_by_id.get(fp.run_id, fp.run_id)
        nodes.append(_build_entity_node(run_recs[fp.run_id], fp, sname))
        edges.append(
            {
                "edge_id": f"cm:in:{fp.run_id}:{fp.track_id}",
                "src_id": fp.node_id,
                "dst_id": f"cm:video:{fp.run_id}",
                "rel_type": "APPEARED_IN",
                "relation": "appeared_in",
                "confidence": 1.0,
                "observed_or_inferred": "observed",
                "basis_type": "temporal",
                "basis": f"tracked in {sname} ({fp.first_seen_sec:.1f}s-{fp.last_seen_sec:.1f}s)",
                "source_system": "tracker.bytetrack",
                "is_cross_run": False,
                "run_id_a": fp.run_id,
                "run_id_b": fp.run_id,
                "clip_uri": run_recs[fp.run_id].annotated_clip_uri or run_recs[fp.run_id].raw_clip_uri or "",
            }
        )

    # 3. Concept nodes + Concept->Entity / Concept->Video links
    concepts_meta: dict[str, dict[str, Any]] = {}
    concept_runs: dict[str, set[str]] = {}
    concept_members: dict[str, list[dict[str, Any]]] = {}

    def _register_concept_link(
        cid: str,
        cs: dict[str, Any],
        member_node_id: str,
        member_label: str,
        run_id: str,
        thumbnail_uri: str,
        offset_ms: int,
    ) -> None:
        if not include_sensitive and cs.get("sensitivity") == "sensitive":
            return
        meta = concepts_meta.setdefault(
            cid,
            {
                "concept_id": cid,
                "concept_name": str(cs.get("concept_name", cid)),
                "concept_type": str(cs.get("concept_type", "activity")),
                "sensitivity": str(cs.get("sensitivity", "standard")),
                "badge_text": str(cs.get("badge_text", "")),
                "max_confidence": 0.0,
            },
        )
        conf = float(cs.get("confidence", 0.0))
        meta["max_confidence"] = max(meta["max_confidence"], conf)
        concept_runs.setdefault(cid, set()).add(run_id)
        concept_members.setdefault(cid, []).append(
            {
                "node_id": member_node_id,
                "label": member_label,
                "run_id": run_id,
                "source_name": run_name_by_id.get(run_id, run_id),
                "confidence": round(conf, 3),
                "basis": str(cs.get("basis", "")),
                "badge_text": str(cs.get("badge_text", "")),
                "sensitivity": str(cs.get("sensitivity", "standard")),
                "thumbnail_uri": thumbnail_uri,
                "clip_uri": run_recs[run_id].annotated_clip_uri or run_recs[run_id].raw_clip_uri or "",
                "offset_ms": offset_ms,
            }
        )
        edges.append(
            {
                "edge_id": f"cm:cpt:{cid}:{member_node_id}",
                "src_id": member_node_id,
                "dst_id": f"cm:concept:{cid}",
                "rel_type": "SHARES_CONCEPT",
                "relation": "shares_concept",
                "confidence": round(conf, 4),
                "observed_or_inferred": "inferred",
                "basis_type": "semantic",
                "basis": str(cs.get("basis", f"matched concept {meta['concept_name']}")),
                "source_system": "concepts.v1",
                "is_cross_run": False,
                "run_id_a": run_id,
                "run_id_b": run_id,
                "sensitivity": meta["sensitivity"],
                "badge_text": meta["badge_text"],
                "clip_uri": run_recs[run_id].annotated_clip_uri or run_recs[run_id].raw_clip_uri or "",
            }
        )

    for rfp in run_fps:
        for cs in rfp.run_concepts or []:
            _register_concept_link(
                str(cs.get("concept_id", "")),
                cs,
                f"cm:video:{rfp.run_id}",
                rfp.source_name,
                rfp.run_id,
                "",
                0,
            )

    for fp in all_entities:
        for cs in fp.concept_scores or []:
            _register_concept_link(
                str(cs.get("concept_id", "")),
                cs,
                fp.node_id,
                f"{fp.track_id} ({run_name_by_id.get(fp.run_id, fp.run_id)})",
                fp.run_id,
                fp.thumbnail_uri,
                int(max(0.0, fp.first_seen_sec) * 1000.0),
            )

    for cid, meta in sorted(concepts_meta.items()):
        runs_with = sorted(concept_runs.get(cid, set()))
        members = sorted(concept_members.get(cid, []), key=lambda m: -float(m["confidence"]))
        nodes.append(
            {
                "node_id": f"cm:concept:{cid}",
                "run_id": None,
                "node_kind": "Concept",
                "entity_type": meta["concept_type"],
                "label": meta["concept_name"],
                "feed_id": "context_map",
                "site_id": "local",
                "track_id": None,
                "confidence": round(float(meta["max_confidence"]), 4),
                "source_agent": "concepts.v1",
                "properties": {
                    "concept_id": cid,
                    "concept_name": meta["concept_name"],
                    "concept_type": meta["concept_type"],
                    "sensitivity": meta["sensitivity"],
                    "badge_text": meta["badge_text"],
                    "member_count": len(members),
                    "run_count": len(runs_with),
                    "cross_run": len(runs_with) >= 2,
                    "members": members,
                },
            }
        )

    # 4. Vectorized cross-run Entity<->Entity similarity + top-k pruning
    n_ent = len(all_entities)
    build_floor = float(thresholds["build_min_confidence"])
    top_k = int(thresholds["top_k_per_entity"])
    max_cross_edges = int(thresholds["max_cross_edges"])
    max_runs_full = int(thresholds["max_runs_full_pair"])
    per_run_pair_cap = int(thresholds["max_per_run_pair_when_capped"])
    apply_run_pair_cap = len(ordered_ids) > max_runs_full

    decoded = [decode_f16_b64(fp.embedding_f16_b64, fp.embedding_dim) for fp in all_entities]
    dims = [v.shape[0] for v in decoded if v is not None]
    v_dim = max(dims) if dims else 0
    vis_mat, vis_valid = _vec_cosine_matrix(
        [v if v is not None else np.zeros(0, dtype=np.float32) for v in decoded],
        v_dim,
    )

    candidate_pairs: list[tuple[float, int, int, dict[str, Any]]] = []
    total_cross_pairs_evaluated = 0
    for i in range(n_ent):
        fp_a = all_entities[i]
        per_i_candidates: list[tuple[float, int, int, dict[str, Any]]] = []
        for j in range(i + 1, n_ent):
            fp_b = all_entities[j]
            if fp_a.run_id == fp_b.run_id:
                continue  # Strict cross-run-only invariant
            total_cross_pairs_evaluated += 1
            both_vis = bool(vis_valid[i] and vis_valid[j])
            vis_cos = float(vis_mat[i, j]) if both_vis else 0.0
            sim = compute_entity_pair_similarity(
                fp_a,
                fp_b,
                run_name_by_id[fp_a.run_id],
                run_name_by_id[fp_b.run_id],
                vis_cos,
                both_vis,
                weights_cfg,
                include_sensitive=include_sensitive,
                include_vlm_signal=include_vlm_signal,
            )
            if sim["confidence"] >= build_floor:
                per_i_candidates.append((sim["confidence"], i, j, sim))
        per_i_candidates.sort(key=lambda item: -item[0])
        candidate_pairs.extend(per_i_candidates[:top_k])

    # Sort globally and enforce bidirectional top-k degree bound & total cap
    candidate_pairs.sort(key=lambda item: -item[0])
    degree_count: dict[str, int] = {}
    run_pair_count: dict[tuple[str, str], int] = {}
    selected_cross_edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for conf, i, j, sim in candidate_pairs:
        fp_a, fp_b = all_entities[i], all_entities[j]
        pair_key = (min(fp_a.node_id, fp_b.node_id), max(fp_a.node_id, fp_b.node_id))
        if pair_key in seen_pairs:
            continue
        if degree_count.get(fp_a.node_id, 0) >= top_k and degree_count.get(fp_b.node_id, 0) >= top_k:
            continue
        rp_key = (min(fp_a.run_id, fp_b.run_id), max(fp_a.run_id, fp_b.run_id))
        if apply_run_pair_cap and run_pair_count.get(rp_key, 0) >= per_run_pair_cap:
            continue
        if len(selected_cross_edges) >= max_cross_edges:
            break

        seen_pairs.add(pair_key)
        degree_count[fp_a.node_id] = degree_count.get(fp_a.node_id, 0) + 1
        degree_count[fp_b.node_id] = degree_count.get(fp_b.node_id, 0) + 1
        run_pair_count[rp_key] = run_pair_count.get(rp_key, 0) + 1

        rec_a = run_recs[fp_a.run_id]
        rec_b = run_recs[fp_b.run_id]
        selected_cross_edges.append(
            {
                "edge_id": f"cm:ent:{fp_a.run_id}:{fp_a.track_id}__{fp_b.run_id}:{fp_b.track_id}",
                "src_id": fp_a.node_id,
                "dst_id": fp_b.node_id,
                "rel_type": sim["rel_type"],
                "relation": sim["rel_type"].lower(),
                "confidence": conf,
                "observed_or_inferred": "inferred",
                "basis_type": "semantic",
                "basis": sim["basis"],
                "source_system": "context_map.similarity",
                "is_cross_run": True,
                "includes_vlm_signal": bool(sim.get("includes_vlm_signal", False)),
                "badge_text": "includes VLM-derived signal" if sim.get("includes_vlm_signal") else "",
                "run_id_a": fp_a.run_id,
                "run_id_b": fp_b.run_id,
                "clip_uri": rec_a.annotated_clip_uri or rec_a.raw_clip_uri or "",
                "evidence": {
                    "run_id_a": fp_a.run_id,
                    "run_id_b": fp_b.run_id,
                    "source_name_a": run_name_by_id[fp_a.run_id],
                    "source_name_b": run_name_by_id[fp_b.run_id],
                    "clip_uri_a": rec_a.annotated_clip_uri or rec_a.raw_clip_uri or "",
                    "clip_uri_b": rec_b.annotated_clip_uri or rec_b.raw_clip_uri or "",
                    "offset_ms_a": int(max(0.0, fp_a.first_seen_sec) * 1000.0),
                    "offset_ms_b": int(max(0.0, fp_b.first_seen_sec) * 1000.0),
                    "window_a": [round(fp_a.first_seen_sec, 2), round(fp_a.last_seen_sec, 2)],
                    "window_b": [round(fp_b.first_seen_sec, 2), round(fp_b.last_seen_sec, 2)],
                    "thumbnail_uri_a": fp_a.thumbnail_uri,
                    "thumbnail_uri_b": fp_b.thumbnail_uri,
                    "entity_label_a": fp_a.track_id,
                    "entity_label_b": fp_b.track_id,
                    "entity_class_a": fp_a.refined_label or fp_a.entity_class,
                    "entity_class_b": fp_b.refined_label or fp_b.entity_class,
                    "components": sim["components"],
                    "component_breakdown": sim["component_breakdown"],
                    "shared_concepts": sim["shared_concepts"],
                    "fused_confidence": conf,
                    "basis": sim["basis"],
                    "visual_renormalized": sim["visual_renormalized"],
                    "includes_vlm_signal": bool(sim.get("includes_vlm_signal", False)),
                },
            }
        )

    scene_edges = _build_scene_similarity_edges(run_fps, run_recs, weights_cfg)
    edges.extend(selected_cross_edges)
    edges.extend(scene_edges)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    map_id = f"cm-{uuid4().hex[:10]}"
    label_names = ", ".join(run_name_by_id[rid] for rid in ordered_ids[:3])
    if len(ordered_ids) > 3:
        label_names += f" (+{len(ordered_ids) - 3})"
    map_name = name.strip() if (name and name.strip()) else f"Context Map: {label_names}"

    stats = {
        "runs_count": len(ordered_ids),
        "video_nodes": len(run_fps),
        "entity_nodes": len(all_entities),
        "concept_nodes": len(concepts_meta),
        "shared_concept_nodes": sum(1 for c in concept_runs.values() if len(c) >= 2),
        "cross_entity_edges": len(selected_cross_edges),
        "scene_edges": len(scene_edges),
        "candidate_pairs_above_floor": len(candidate_pairs),
        "total_cross_pairs_evaluated": total_cross_pairs_evaluated,
        "truncated": len(candidate_pairs) > len(selected_cross_edges),
        "default_min_confidence": float(thresholds["default_min_confidence"]),
        "build_min_confidence": build_floor,
        "build_ms": elapsed_ms,
        "peak_ram_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
    }

    cm_record = ContextMapRecord(
        context_map_id=map_id,
        name=map_name,
        run_ids=ordered_ids,
        config_version=str(thresholds.get("config_version", "1.0")),
        weights_version=str(weights_cfg.get("weights_version", "1.0")),
        status="ready",
        nodes=nodes,
        edges=edges,
        stats=stats,
    )
    store.upsert_context_map(cm_record)
    return cm_record


def filter_context_map_graph(
    cm: ContextMapRecord,
    *,
    min_confidence: float = 0.0,
    include_sensitive: bool = True,
    include_vlm_signal: bool = True,
    concept_types: set[str] | None = None,
    run_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Filter Context Map nodes/edges for display and enrich with Louvain communities."""
    from services.query_service.router import enrich_subgraph_louvain

    kept_nodes: list[dict[str, Any]] = []
    kept_node_ids: set[str] = set()

    for n in cm.nodes:
        kind = str(n.get("node_kind", ""))
        props = n.get("properties") or {}
        if kind == "Concept":
            if not include_sensitive and props.get("sensitivity") == "sensitive":
                continue
            if concept_types and str(props.get("concept_type", "")) not in concept_types:
                continue
        elif kind in {"Video", "Entity"} and run_filter and str(n.get("run_id", "")) not in run_filter:
            continue
        n_copy = dict(n)
        kept_nodes.append(n_copy)
        kept_node_ids.add(str(n_copy["node_id"]))

    kept_edges: list[dict[str, Any]] = []
    for e in cm.edges:
        if e.get("src_id") not in kept_node_ids or e.get("dst_id") not in kept_node_ids:
            continue
        if not include_sensitive and e.get("sensitivity") == "sensitive":
            continue
        e_copy = dict(e)
        ev = dict(e_copy.get("evidence") or {})
        breakdown = [dict(row) for row in ev.get("component_breakdown", [])]
        if not include_vlm_signal and breakdown and any(
            row.get("component") == "vlm_activity" and row.get("active") for row in breakdown
        ):
            rem_rows = [row for row in breakdown if row.get("component") != "vlm_activity" and row.get("active")]
            rem_w = max(1e-6, sum(float(row.get("weight", 0.0)) for row in rem_rows))
            new_dot = sum(float(row.get("weight", 0.0)) * float(row.get("score", 0.0)) for row in rem_rows)
            new_conf = round(min(1.0, max(0.0, new_dot / rem_w)), 4)
            new_bd = []
            for row in breakdown:
                r = dict(row)
                if r.get("component") == "vlm_activity":
                    r["active"] = False
                    r["score"] = 0.0
                    r["weighted_contribution"] = 0.0
                elif r.get("active"):
                    r["weighted_contribution"] = round((float(r.get("weight", 0.0)) * float(r.get("score", 0.0))) / rem_w, 4)
                new_bd.append(r)
            ev["component_breakdown"] = new_bd
            ev["fused_confidence"] = new_conf
            ev["includes_vlm_signal"] = False
            e_copy["evidence"] = ev
            e_copy["confidence"] = new_conf
            e_copy["includes_vlm_signal"] = False
            if e_copy.get("badge_text") == "includes VLM-derived signal":
                e_copy["badge_text"] = ""
            basis_parts = [p.strip() for p in str(e_copy.get("basis", "")).split(";") if "includes vlm-derived signal" not in p.lower()]
            e_copy["basis"] = "; ".join(basis_parts)
            ev["basis"] = e_copy["basis"]
        if e_copy.get("is_cross_run") and float(e_copy.get("confidence", 0.0)) < min_confidence:
            continue
        kept_edges.append(e_copy)

    sub = enrich_subgraph_louvain({"nodes": kept_nodes, "edges": kept_edges})
    return {
        "context_map_id": cm.context_map_id,
        "name": cm.name,
        "run_ids": cm.run_ids,
        "status": cm.status,
        "invalidated_reason": cm.invalidated_reason,
        "weights_version": cm.weights_version,
        "created_at": cm.created_at.isoformat(),
        "stats": cm.stats,
        **sub,
    }


def benchmark_context_map_scale(
    store: StateStore,
    graph_store: GraphStore,
    object_store: ObjectStore,
    max_runs: int = 20,
    entities_per_run: int = 25,
) -> dict[str, Any]:
    """Benchmark Context Map build latency vs total entity count up to 10s wall-clock."""
    import base64
    from datetime import UTC, datetime

    rng = np.random.default_rng(42)
    now = datetime.now(UTC)
    run_ids: list[str] = []
    results: list[dict[str, Any]] = []

    for r_idx in range(max_runs):
        rid = f"bench-run-{r_idx:03d}"
        run_ids.append(rid)
        store.upsert_analysis_run(
            AnalysisRunRecord(
                run_id=rid,
                feed_id=f"bench-feed-{r_idx}",
                site_id="bench",
                source_name=f"bench_{r_idx:03d}.mp4",
                duration_sec=10.0,
                fps=5.0,
                frames_analyzed=50,
                summary_text="Benchmark clip",
                entity_count=entities_per_run,
                edge_count=0,
                domain_id="traffic_road",
                domain_name="Traffic & Road",
                sub_type="highway",
                sub_type_name="highway",
                raw_clip_uri=f"s3://local/bench/{rid}.mp4",
            )
        )
        scene_v = rng.normal(size=768).astype(np.float16)
        store.upsert_run_fingerprint(
            RunFingerprint(
                run_id=rid,
                source_name=f"bench_{r_idx:03d}.mp4",
                domain_id="traffic_road",
                domain_name="Traffic & Road",
                sub_type="highway",
                sub_type_name="highway",
                duration_sec=10.0,
                entity_count=entities_per_run,
                class_counts={"car": entities_per_run},
                scene_embedding_f16_b64=base64.b64encode(scene_v.tobytes()).decode("ascii"),
                embedding_dim=768,
            )
        )
        efps: list[EntityFingerprint] = []
        for e_idx in range(entities_per_run):
            ev = rng.normal(size=768).astype(np.float16)
            tid = f"Car-{e_idx + 1}"
            efps.append(
                EntityFingerprint(
                    fingerprint_id=f"{rid}:track:{tid}",
                    run_id=rid,
                    feed_id=f"bench-feed-{r_idx}",
                    track_id=tid,
                    node_id=f"{rid}:track:{tid}",
                    entity_class="car",
                    refined_label="car",
                    first_seen_sec=float(e_idx % 8),
                    last_seen_sec=float((e_idx % 8) + 2),
                    duration_sec=2.0,
                    motion={
                        "mean_speed": 0.12,
                        "dir_hist_8bin": [0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        "stationary_ratio": 0.1,
                        "dominant_dir": "left_to_right",
                    },
                    appearance={"upper_hsv_hist": [0.5] + [0.0] * 11, "lower_hsv_hist": [0.5] + [0.0] * 11},
                    embedding_f16_b64=base64.b64encode(ev.tobytes()).decode("ascii"),
                    embedding_dim=768,
                    concept_scores=[
                        {
                            "concept_id": "vehicle_passing",
                            "concept_name": "Vehicle Passing",
                            "concept_type": "activity",
                            "confidence": 0.85,
                            "sensitivity": "standard",
                            "badge_text": "",
                            "basis": "bench",
                        }
                    ],
                )
            )
        store.upsert_entity_fingerprints(rid, efps)

        if len(run_ids) >= 2 and (len(run_ids) in {2, 4, 8, 12, 16, 20} or r_idx == max_runs - 1):
            cm = build_context_map(store, graph_store, object_store, run_ids)
            total_ent = len(run_ids) * entities_per_run
            entry = {
                "runs": len(run_ids),
                "total_entities": total_ent,
                "build_ms": cm.stats["build_ms"],
                "peak_ram_mb": cm.stats["peak_ram_mb"],
                "cross_edges": cm.stats["cross_entity_edges"],
            }
            results.append(entry)
            if float(cm.stats["build_ms"]) > 10000.0:
                break

    under_10s = [r for r in results if float(r["build_ms"]) <= 10000.0]
    max_under_10s = max((int(r["total_entities"]) for r in under_10s), default=0)
    return {
        "max_entities_under_10s": max_under_10s,
        "measurements": results,
        "timestamp": now.isoformat(),
    }
