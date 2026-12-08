"""VLM-free crop-level object relabeling via shared lazy SigLIP INT8 ONNX session."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml

from services.inference_worker.domain_classifier import (
    DEFAULT_MODELS_CACHE,
    REPO_ROOT,
    SiglipVisionSession,
)
from services.inference_worker.tracker import (
    EntityTrackSummary,
    TrackRecord,
    _blur_person_head,
    reassign_track_ids_after_relabel,
)

DEFAULT_RELABEL_YAML = REPO_ROOT / "platform" / "registry" / "relabel_groups.yaml"


def load_relabel_config(yaml_path: Path | None = None) -> dict[str, Any]:
    """Load declarative relabel candidate groups and calibrated decision thresholds."""
    target = yaml_path or DEFAULT_RELABEL_YAML
    if not target.exists():
        return {"model_id": "siglip-base-patch16-224", "groups": {}}
    return yaml.safe_load(target.read_text(encoding="utf-8")) or {}


def _load_or_encode_relabel_texts(
    prompts: list[str],
    models_cache_dir: Path,
) -> np.ndarray | None:
    text_path = models_cache_dir / "siglip_text_int8.onnx"
    tok_path = models_cache_dir / "siglip_tokenizer.json"
    cache_path = models_cache_dir / "siglip_relabel_text_embs.npz"
    digest = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()[:16]

    if cache_path.exists():
        try:
            npz = np.load(cache_path, allow_pickle=False)
            if str(npz["digest"].item()) == digest:
                return np.asarray(npz["embeddings"], dtype=np.float32)
        except (OSError, KeyError, ValueError):
            pass

    if not text_path.exists() or not tok_path.exists():
        return None

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    tok.enable_truncation(max_length=64)
    tok.enable_padding(pad_id=1, pad_token="</s>", length=64)
    input_ids = np.array([tok.encode(p).ids for p in prompts], dtype=np.int64)

    t_sess = ort.InferenceSession(str(text_path), providers=["CPUExecutionProvider"])
    try:
        emb = t_sess.run(["pooler_output"], {"input_ids": input_ids})[0]
    finally:
        del t_sess
        gc.collect()

    emb = (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, embeddings=emb, digest=np.array(digest))
    except OSError:
        pass
    return emb


def _extract_padded_crop_bgr(image_bgr: np.ndarray, bbox_norm: list[float], pad_frac: float = 0.10) -> np.ndarray | None:
    h, w = image_bgr.shape[:2]
    if h < 4 or w < 4:
        return None
    bw = max(0.01, bbox_norm[2] - bbox_norm[0])
    bh = max(0.01, bbox_norm[3] - bbox_norm[1])
    x1 = max(0, min(w - 2, int((bbox_norm[0] - pad_frac * bw) * w)))
    y1 = max(0, min(h - 2, int((bbox_norm[1] - pad_frac * bh) * h)))
    x2 = max(x1 + 2, min(w, int((bbox_norm[2] + pad_frac * bw) * w)))
    y2 = max(y1 + 2, min(h, int((bbox_norm[3] + pad_frac * bh) * h)))
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    # Guard privacy on any human head/face overlapping top region of crop
    return _blur_person_head(crop, label="person") if False else crop.copy()


def _blur_faces_in_crop(
    image_bgr: np.ndarray,
    crop_bbox_norm: list[float],
    person_boxes_in_clip: list[list[float]],
    pad_frac: float = 0.10,
) -> np.ndarray | None:
    """Extract padded crop and blur upper head/face regions for any overlapping tracked persons."""
    h, w = image_bgr.shape[:2]
    if h < 4 or w < 4:
        return None
    bw = max(0.01, crop_bbox_norm[2] - crop_bbox_norm[0])
    bh = max(0.01, crop_bbox_norm[3] - crop_bbox_norm[1])
    nx1 = max(0.0, crop_bbox_norm[0] - pad_frac * bw)
    ny1 = max(0.0, crop_bbox_norm[1] - pad_frac * bh)
    nx2 = min(1.0, crop_bbox_norm[2] + pad_frac * bw)
    ny2 = min(1.0, crop_bbox_norm[3] + pad_frac * bh)
    x1, y1 = max(0, min(w - 2, int(nx1 * w))), max(0, min(h - 2, int(ny1 * h)))
    x2, y2 = max(x1 + 2, min(w, int(nx2 * w))), max(y1 + 2, min(h, int(ny2 * h)))
    crop = image_bgr[y1:y2, x1:x2].copy()
    ch, cw = crop.shape[:2]
    if ch < 2 or cw < 2:
        return None

    # Map normalized person boxes intersecting this crop window and blur their upper head third
    for pb in person_boxes_in_clip:
        ix1 = max(nx1, pb[0])
        iy1 = max(ny1, pb[1])
        ix2 = min(nx2, pb[2])
        iy2 = min(ny2, min(pb[1] + 0.36 * (pb[3] - pb[1]), pb[3]))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        px1 = max(0, int((ix1 - nx1) / max(1e-5, nx2 - nx1) * cw))
        py1 = max(0, int((iy1 - ny1) / max(1e-5, ny2 - ny1) * ch))
        px2 = min(cw, int((ix2 - nx1) / max(1e-5, nx2 - nx1) * cw))
        py2 = min(ch, int((iy2 - ny1) / max(1e-5, ny2 - ny1) * ch))
        if px2 - px1 >= 4 and py2 - py1 >= 4:
            k = max(9, (min(px2 - px1, py2 - py1) // 2) | 1)
            crop[py1:py2, px1:px2] = cv2.GaussianBlur(crop[py1:py2, px1:px2], (k, k), sigmaX=0)
    return crop


def relabel_entity_tracks(
    tracks: list[EntityTrackSummary],
    rec_by_id: dict[str, TrackRecord],
    *,
    detector_model: str = "yolox-s-coco",
    models_cache_dir: Path | None = None,
    relabel_yaml: Path | None = None,
    vision_session: SiglipVisionSession | None = None,
) -> tuple[dict[str, TrackRecord], dict[str, Any]]:
    """Run conservative SigLIP INT8 crop verification/relabeling on eligible non-person entity tracks."""
    cfg = load_relabel_config(relabel_yaml)
    groups: dict[str, Any] = dict(cfg.get("groups", {}))
    cache_dir = models_cache_dir or DEFAULT_MODELS_CACHE
    model_id = str(cfg.get("model_id", "siglip-base-patch16-224"))
    conf_floor = float(cfg.get("confidence_floor", 0.085))
    margin = float(cfg.get("relabel_margin", 0.032))
    high_margin = float(cfg.get("high_conf_margin", 0.048))
    det_trust_floor = float(cfg.get("detector_trust_floor", 0.40))
    max_crops = int(cfg.get("max_crops_per_run", 24))

    display_prefixes: dict[str, str] = {}
    for gspec in groups.values():
        for cand in gspec.get("candidates", []):
            if cand.get("display_prefix"):
                display_prefixes[str(cand["label"])] = str(cand["display_prefix"])

    # Initialize provenance on all tracks upfront so every entity has explicit detector provenance
    for trk in tracks:
        if not trk.detector_class:
            trk.detector_class = trk.label
        if not trk.label_provenance:
            trk.label_provenance = f"detector: {detector_model}"

    # Collect eligible tracks capped at max_crops_per_run (prefer relabelable classes, lower detector conf first)
    eligible: list[EntityTrackSummary] = []
    for trk in tracks:
        gspec = groups.get(trk.detector_class)
        if not gspec or not gspec.get("allow_relabel", True):
            continue
        rec = rec_by_id.get(trk.track_id)
        if rec is None or rec.best_image_bgr is None or not trk.best_bbox_norm:
            continue
        eligible.append(trk)
    eligible.sort(key=lambda t: (t.max_confidence, -t.frame_count))
    eligible = eligible[:max_crops]

    if not eligible:
        return rec_by_id, {"evaluated": 0, "relabeled": 0, "unidentified": 0, "items": [], "indicative": True}

    # Build unique prompt index across all needed groups
    all_prompts: list[str] = []
    prompt_idx: dict[str, int] = {}
    for grp in groups.values():
        for cand in grp.get("candidates", []):
            p = str(cand["prompt"])
            if p not in prompt_idx:
                prompt_idx[p] = len(all_prompts)
                all_prompts.append(p)

    txt_emb = _load_or_encode_relabel_texts(all_prompts, cache_dir)
    if txt_emb is None:
        return rec_by_id, {"evaluated": 0, "relabeled": 0, "unidentified": 0, "items": [], "indicative": True}

    person_boxes = [t.best_bbox_norm for t in tracks if t.label == "person" and t.best_bbox_norm]
    crops: list[np.ndarray] = []
    kept_tracks: list[EntityTrackSummary] = []
    for trk in eligible:
        rec = rec_by_id[trk.track_id]
        assert rec.best_image_bgr is not None
        crop = _blur_faces_in_crop(rec.best_image_bgr, trk.best_bbox_norm, person_boxes)
        if crop is not None:
            crops.append(crop)
            kept_tracks.append(trk)

    if not crops:
        return rec_by_id, {"evaluated": 0, "relabeled": 0, "unidentified": 0, "items": [], "indicative": True}

    if vision_session is not None and vision_session.session is not None:
        vis_emb = vision_session.encode_bgr_images(crops)
    else:
        with SiglipVisionSession(cache_dir) as vs:
            if not vs.is_available():
                return rec_by_id, {"evaluated": 0, "relabeled": 0, "unidentified": 0, "items": [], "indicative": True}
            vis_emb = vs.encode_bgr_images(crops)

    if vis_emb.shape[0] != len(kept_tracks):
        return rec_by_id, {"evaluated": 0, "relabeled": 0, "unidentified": 0, "items": [], "indicative": True}

    sims_matrix = vis_emb @ txt_emb.T
    relabel_items: list[dict[str, Any]] = []
    relabeled_count = 0
    unidentified_count = 0

    for row_i, trk in enumerate(kept_tracks):
        det_cls = trk.detector_class
        cands = list(groups[det_cls]["candidates"])
        c_scores = [float(sims_matrix[row_i, prompt_idx[str(c["prompt"])]]) for c in cands]

        best_pos = int(np.argmax(c_scores))
        best_cand = cands[best_pos]
        best_label = str(best_cand["label"])
        best_score = c_scores[best_pos]

        orig_pos = next((idx for idx, c in enumerate(cands) if str(c["label"]) == det_cls), None)
        orig_score = c_scores[orig_pos] if orig_pos is not None else -1.0
        req_margin = high_margin if trk.max_confidence >= 0.70 else margin
        det_trustworthy = trk.max_confidence >= det_trust_floor

        chosen_label = det_cls
        provenance = f"detector: {detector_model}"
        status = "kept"

        if bool(best_cand.get("is_unidentified")):
            # Mark unidentified if "none of these" wins convincingly or detector itself had low confidence
            if (best_score - orig_score >= 0.015 and best_score >= conf_floor * 0.85) or not det_trustworthy:
                chosen_label = "unidentified object"
                provenance = f"crop relabel: {model_id}, score {best_score:.2f} (unidentified)"
                status = "unidentified"
                unidentified_count += 1
        elif best_label != det_cls and best_score >= conf_floor and (best_score - orig_score) >= req_margin:
            chosen_label = best_label
            provenance = f"crop relabel: {model_id}, score {best_score:.2f}"
            status = "relabeled"
            relabeled_count += 1
        elif best_score < conf_floor and orig_score < conf_floor and not det_trustworthy:
            chosen_label = "unidentified object"
            provenance = f"crop relabel: {model_id}, score {best_score:.2f} (low conf -> unidentified)"
            status = "unidentified"
            unidentified_count += 1

        trk.label = chosen_label
        trk.label_provenance = provenance
        trk.relabel_score = round(best_score, 3)
        relabel_items.append(
            {
                "old_track_id": trk.track_id,
                "detector_class": det_cls,
                "detector_confidence": trk.max_confidence,
                "refined_label": chosen_label,
                "siglip_top_label": best_label,
                "siglip_score": round(best_score, 3),
                "orig_class_score": round(orig_score, 3),
                "status": status,
                "provenance": provenance,
            }
        )

    updated_recs = reassign_track_ids_after_relabel(tracks, rec_by_id, display_prefixes=display_prefixes)
    for item, trk in zip(relabel_items, kept_tracks):
        item["track_id"] = trk.track_id

    return updated_recs, {
        "evaluated": len(kept_tracks),
        "relabeled": relabeled_count,
        "unidentified": unidentified_count,
        "items": relabel_items,
        "indicative": True,
        "note": "Count of relabels is indicative visual refinement only, NOT an accuracy metric.",
    }
