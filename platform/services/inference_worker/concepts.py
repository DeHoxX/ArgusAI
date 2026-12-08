"""Declarative concept registry loader and rule + SigLIP probe scorer."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from argus_common.onnx_utils import create_cpu_session
from argus_common.schemas import EntityFingerprint, GraphEdge, RunFingerprint

from services.inference_worker.domain_classifier import DEFAULT_MODELS_CACHE, REPO_ROOT

DEFAULT_CONCEPTS_YAML = REPO_ROOT / "platform" / "registry" / "concepts.yaml"


def load_concept_registry(yaml_path: Path | None = None) -> dict[str, Any]:
    """Load declarative concept registry, calibration parameters, and floors from YAML."""
    target = yaml_path or DEFAULT_CONCEPTS_YAML
    if not target.exists():
        return {
            "schema_version": "1.0",
            "confidence_calibration": {
                "raw_low": 0.04,
                "raw_high": 0.22,
                "min_conf": 0.10,
                "max_conf": 0.95,
            },
            "concepts": [],
        }
    return yaml.safe_load(target.read_text(encoding="utf-8")) or {}


def calibrate_siglip_score(raw_sim: float, cal_cfg: dict[str, Any]) -> float:
    """Monotonic linear mapping from raw SigLIP cosine into similarity confidence [min_conf..max_conf]."""
    raw_lo = float(cal_cfg.get("raw_low", 0.04))
    raw_hi = float(cal_cfg.get("raw_high", 0.22))
    c_min = float(cal_cfg.get("min_conf", 0.10))
    c_max = float(cal_cfg.get("max_conf", 0.95))
    t = (float(raw_sim) - raw_lo) / max(1e-6, raw_hi - raw_lo)
    t_clamped = max(0.0, min(1.0, t))
    return round(c_min + t_clamped * (c_max - c_min), 4)


def _load_or_encode_concept_texts(
    prompts: list[str],
    models_cache_dir: Path,
) -> np.ndarray | None:
    if not prompts:
        return None
    text_path = models_cache_dir / "siglip_text_int8.onnx"
    tok_path = models_cache_dir / "siglip_tokenizer.json"
    cache_path = models_cache_dir / "siglip_concept_text_embs.npz"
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

    t_sess = create_cpu_session(text_path)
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


def _evaluate_entity_rule(
    concept: dict[str, Any],
    ef: EntityFingerprint,
    edges: list[GraphEdge],
) -> tuple[float, str] | None:
    """Evaluate deterministic rule on an entity's motion, class, and relation graph."""
    rule = dict(concept.get("rule") or {})
    kind = str(rule.get("kind", ""))
    if not kind:
        return None
    cid = str(concept["id"])
    classes = {str(c).lower() for c in rule.get("classes", [])}
    lbl = ef.refined_label.lower()
    det = ef.entity_class.lower()
    if classes and lbl not in classes and det not in classes:
        return None

    motion = ef.motion or {}
    rel_counts = (ef.relations or {}).get("counts", {})
    partner_classes = (ef.relations or {}).get("partner_classes", {})
    base_conf = float(rule.get("confidence", 0.75))

    if kind == "class_match":
        return base_conf, f"rule: {cid}, class={ef.refined_label}"

    if kind == "motion_threshold":
        spd = float(motion.get("mean_speed", 0.0))
        max_spd = float(motion.get("max_speed", 0.0))
        min_s = float(rule.get("min_speed", 0.02))
        max_s = float(rule.get("max_speed", 9.9))
        eff_spd = max(spd, max_spd * 0.5)
        if min_s <= eff_spd <= max_s and float(motion.get("stationary_ratio", 1.0)) < 0.85:
            return base_conf, f"rule: {cid}, speed={spd:.3f} in [{min_s},{max_s}]"
        return None

    if kind == "stationary_threshold":
        spd = float(motion.get("mean_speed", 0.0))
        stat_r = float(motion.get("stationary_ratio", 0.0))
        if stat_r >= float(rule.get("min_stationary_ratio", 0.7)) and spd <= float(rule.get("max_speed", 0.03)):
            return base_conf, f"rule: {cid}, stationary_ratio={stat_r:.2f}, speed={spd:.3f}"
        return None

    if kind == "dwell_threshold":
        dwell = float(motion.get("dwell_sec", 0.0))
        stat_r = float(motion.get("stationary_ratio", 0.0))
        if dwell >= float(rule.get("min_dwell_sec", 4.5)) and stat_r >= float(rule.get("min_stationary_ratio", 0.65)):
            return base_conf, f"rule: {cid}, dwell={dwell:.1f}s, stationary={stat_r:.2f}"
        return None

    if kind == "person_with_partner_class":
        partners = [str(p).lower() for p in rule.get("partner_classes", [])]
        matched = [p for p in partners if partner_classes.get(p, 0) > 0]
        if matched:
            return base_conf, f"rule: {cid}, partner={','.join(matched)}"
        return None

    if kind == "person_near_small_handheld_or_upper_crop":
        near_cls = [str(p).lower() for p in rule.get("near_classes", [])]
        matched = [p for p in near_cls if partner_classes.get(p, 0) > 0]
        if matched:
            return base_conf, f"rule: {cid}, near_object={','.join(matched)}"
        # Also allow geometry agreement if a person bbox has wide hand-extension aspect or overlapping edge
        if rel_counts.get("OVERLAPS", 0) > 0:
            return base_conf * 0.9, f"rule: {cid}, overlap_count={rel_counts['OVERLAPS']}"
        return None

    if kind == "relation_match":
        rtypes = [str(r) for r in rule.get("relation_types", [])]
        hits = [r for r in rtypes if rel_counts.get(r, 0) > 0]
        if hits:
            return base_conf, f"rule: {cid}, relations={','.join(hits)}"
        return None

    if kind == "relation_partner":
        rtypes = {str(r) for r in rule.get("relation_types", [])}
        partners = {str(p).lower() for p in rule.get("partner_classes", [])}
        for e in edges:
            if e.rel_type not in rtypes:
                continue
            if e.src_id == ef.node_id or e.dst_id == ef.node_id:
                for p in partners:
                    if partner_classes.get(f"{e.rel_type}:{p}", 0) > 0:
                        return base_conf, f"rule: {cid}, {e.rel_type}:{p}"
        return None

    return None


def _evaluate_run_scene_rule(concept: dict[str, Any], run_fp: RunFingerprint) -> tuple[float, str] | None:
    rule = dict(concept.get("rule") or {})
    kind = str(rule.get("kind", ""))
    cid = str(concept["id"])
    base_conf = float(rule.get("confidence", 0.75))
    if kind == "domain_match":
        doms = {str(d) for d in rule.get("domains", [])}
        if run_fp.domain_id in doms:
            return base_conf, f"rule: {cid}, domain={run_fp.domain_id}"
        # Secondary traffic cue: moving vehicles in general fallback
        if "traffic_road" in doms:
            veh = sum(run_fp.class_counts.get(c, 0) for c in ("car", "truck", "bus", "motorcycle", "bicycle"))
            if veh >= 2:
                return round(base_conf * 0.85, 3), f"rule: {cid}, vehicle_count={veh}"
    elif kind == "domain_sub_match":
        subs = {str(s) for s in rule.get("sub_types", [])}
        if run_fp.sub_type in subs:
            return base_conf, f"rule: {cid}, sub_type={run_fp.sub_type}"
    return None


def score_entity_and_run_concepts(
    *,
    run_fp: RunFingerprint,
    entity_fps: list[EntityFingerprint],
    tracks: list[Any],
    edges: list[GraphEdge],
    entity_emb_map: dict[str, np.ndarray],
    scene_embedding: np.ndarray | None,
    models_cache_dir: Path | None = None,
    concepts_yaml: Path | None = None,
) -> None:
    """Populate concept_scores on each EntityFingerprint and run_concepts on RunFingerprint."""
    del tracks
    reg = load_concept_registry(concepts_yaml)
    cal_cfg = dict(reg.get("confidence_calibration", {}))
    concepts: list[dict[str, Any]] = list(reg.get("concepts", []))
    if not concepts:
        return

    cache_dir = models_cache_dir or DEFAULT_MODELS_CACHE

    # Encode all concept prompts once (cached in .npz)
    all_prompts: list[str] = []
    prompt_idx: dict[str, int] = {}
    for c in concepts:
        for p in list(c.get("positive_prompts", [])) + list(c.get("negative_prompts", [])):
            ps = str(p)
            if ps not in prompt_idx:
                prompt_idx[ps] = len(all_prompts)
                all_prompts.append(ps)

    txt_emb = _load_or_encode_concept_texts(all_prompts, cache_dir) if (entity_emb_map or scene_embedding is not None) else None

    # Precompute entity SigLIP similarities in a single matrix multiply
    ent_sim_by_tid: dict[str, np.ndarray] = {}
    if txt_emb is not None and entity_emb_map:
        tids = [ef.track_id for ef in entity_fps if ef.track_id in entity_emb_map]
        if tids:
            mat = np.stack([entity_emb_map[tid] for tid in tids], axis=0).astype(np.float32)
            sims = mat @ txt_emb.T
            for i, tid in enumerate(tids):
                ent_sim_by_tid[tid] = sims[i]

    for ef in entity_fps:
        scored: list[dict[str, Any]] = []
        sim_row = ent_sim_by_tid.get(ef.track_id)

        for c in concepts:
            ctype = str(c["type"])
            if ctype == "scene":
                continue

            cid = str(c["id"])
            sens = str(c.get("sensitivity", "standard"))
            floor = float(c.get("min_confidence_floor", 0.45))
            margin_req = float(c.get("margin_vs_negative", 0.015))
            req_geom = bool(c.get("require_geometry_agreement", False)) or sens == "sensitive"

            rule_hit = _evaluate_entity_rule(c, ef, edges)
            rule_conf = float(rule_hit[0]) if rule_hit else 0.0
            rule_basis = rule_hit[1] if rule_hit else ""

            sig_conf = 0.0
            sig_pass = False
            sig_basis = ""
            if sim_row is not None:
                pos_s = max(float(sim_row[prompt_idx[str(p)]]) for p in c.get("positive_prompts", []))
                neg_s = max(float(sim_row[prompt_idx[str(p)]]) for p in c.get("negative_prompts", []))
                cal = calibrate_siglip_score(pos_s, cal_cfg)
                if (pos_s - neg_s) >= margin_req and cal >= floor:
                    sig_conf = cal
                    sig_pass = True
                    sig_basis = f"siglip-base-patch16-224 score {cal:.2f} (raw={pos_s:.3f}, margin={pos_s - neg_s:.3f})"

            if req_geom:
                # Sensitive probes require BOTH SigLIP margin AND geometry agreement, never confirmed
                if not (sig_pass and rule_hit is not None):
                    continue
                final_conf = round(min(0.89, 0.65 * sig_conf + 0.35 * rule_conf), 3)
                basis = f"{sig_basis} + {rule_basis} [possible, unverified]"
            else:
                if rule_hit is None and not sig_pass:
                    continue
                if rule_hit is not None and sig_pass:
                    final_conf = round(max(rule_conf, 0.55 * rule_conf + 0.45 * sig_conf), 3)
                    basis = f"{rule_basis}; {sig_basis}"
                elif rule_hit is not None:
                    if rule_conf < floor:
                        continue
                    final_conf = round(rule_conf, 3)
                    basis = rule_basis
                else:
                    # Pure SigLIP hit for non-rule visual probes
                    final_conf = round(sig_conf, 3)
                    basis = sig_basis

            scored.append(
                {
                    "concept_id": cid,
                    "concept_name": str(c["display_name"]),
                    "concept_type": ctype,
                    "confidence": final_conf,
                    "sensitivity": sens,
                    "badge_text": str(c.get("badge_text", "possible, unverified" if sens == "sensitive" else "")),
                    "basis": basis,
                    "matched_rule": rule_hit is not None,
                    "matched_siglip": sig_pass,
                    "evidence_frame_sec": round(0.5 * (ef.first_seen_sec + ef.last_seen_sec), 2),
                }
            )

        scored.sort(key=lambda x: -float(x["confidence"]))
        ef.concept_scores = scored

    # Scene-level concepts attached to RunFingerprint
    scene_row = (scene_embedding.reshape(1, -1) @ txt_emb.T)[0] if (txt_emb is not None and scene_embedding is not None) else None
    run_scored: list[dict[str, Any]] = []
    for c in concepts:
        if str(c["type"]) != "scene":
            continue
        cid = str(c["id"])
        floor = float(c.get("min_confidence_floor", 0.45))
        margin_req = float(c.get("margin_vs_negative", 0.02))
        rule_hit = _evaluate_run_scene_rule(c, run_fp)
        sig_pass = False
        sig_conf = 0.0
        sig_basis = ""
        if scene_row is not None:
            pos_s = max(float(scene_row[prompt_idx[str(p)]]) for p in c.get("positive_prompts", []))
            neg_s = max(float(scene_row[prompt_idx[str(p)]]) for p in c.get("negative_prompts", []))
            cal = calibrate_siglip_score(pos_s, cal_cfg)
            if (pos_s - neg_s) >= margin_req and cal >= floor:
                sig_pass = True
                sig_conf = cal
                sig_basis = f"siglip scene {cal:.2f} (margin={pos_s - neg_s:.3f})"
        if rule_hit is None and not sig_pass:
            continue
        if rule_hit is not None and sig_pass:
            conf = round(max(rule_hit[0], 0.5 * rule_hit[0] + 0.5 * sig_conf), 3)
            basis = f"{rule_hit[1]}; {sig_basis}"
        elif rule_hit is not None:
            conf = round(rule_hit[0], 3)
            basis = rule_hit[1]
        else:
            conf = round(sig_conf, 3)
            basis = sig_basis
        run_scored.append(
            {
                "concept_id": cid,
                "concept_name": str(c["display_name"]),
                "concept_type": "scene",
                "confidence": conf,
                "sensitivity": "standard",
                "badge_text": "",
                "basis": basis,
                "matched_rule": rule_hit is not None,
                "matched_siglip": sig_pass,
            }
        )
    run_scored.sort(key=lambda x: -float(x["confidence"]))
    run_fp.run_concepts = run_scored
