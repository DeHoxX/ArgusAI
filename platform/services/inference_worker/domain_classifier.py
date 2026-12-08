"""Level 1 (Domain) & Level 2 (Sub-type) hierarchical classifier using CPU SigLIP ONNX + detector stats + scene cues."""

from __future__ import annotations

import gc
import hashlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import cv2
import numpy as np
import onnxruntime as ort
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DOMAINS_YAML = REPO_ROOT / "platform" / "registry" / "domains.yaml"
DEFAULT_MODELS_CACHE = REPO_ROOT / "models_cache"

OOD_DISTRACTOR_PROMPTS: tuple[str, ...] = (
    "this is a photo of natural foliage sky water or weather with no buildings or vehicles",
    "this is a photo of an isolated everyday object on a plain studio background",
    "this is a photo of dark sky light patterns pyrotechnics or celebration with no floor",
    "this is a photo of a blank wall or abstract solid color texture",
)
ENV_POLARITY_PROMPTS: tuple[tuple[str, str], ...] = (
    ("indoor", "this is an indoor interior room building ceiling walls hallway"),
    ("outdoor", "this is an outdoor exterior street sky yard parking lot"),
)

# Normalized COCO-80 domain affinities (positive evidence weights, capped transparently per domain)
DOMAIN_AFFINITY_THRESHOLD = 0.35
TOP2_AMBIGUITY_MARGIN = 0.04

INDOOR_DOMAINS = {
    "hospital_healthcare",
    "manufacturing_industrial",
    "warehouse_logistics",
    "retail_store",
    "office_corporate",
    "banking_atm",
    "education_campus",
    "hospitality",
}
OUTDOOR_DOMAINS = {
    "traffic_road",
    "construction_site",
    "parking_lot",
    "perimeter_infrastructure",
    "home_residential",
}


@dataclass
class SceneCues:
    lighting: str  # day_color | low_light_night | night_ir_grayscale
    camera_motion: str  # static_camera | moving_camera
    environment: str  # indoor | outdoor | mixed
    mean_luma: float
    mean_saturation: float
    bg_flow_px: float
    frames_sampled: int


@dataclass
class DomainCandidate:
    domain_id: str
    domain_name: str
    sub_type: str
    sub_type_name: str
    score: float
    visual_score: float
    detector_score: float
    scene_score: float
    vlm_score: float
    raw_siglip: float


@dataclass
class DomainClassificationResult:
    domain_id: str
    domain_name: str
    sub_type: str
    sub_type_name: str
    confidence: float
    fallback_used: bool
    fallback_reason: str
    top_domains: list[dict[str, Any]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    scene_cues: dict[str, Any] = field(default_factory=dict)
    detector_class_counts: dict[str, int] = field(default_factory=dict)
    siglip_used: bool = False
    vlm_refined: bool = False
    manual_override: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_domain_registry(domains_yaml: Path | None = None) -> list[dict[str, Any]]:
    path = domains_yaml or DEFAULT_DOMAINS_YAML
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(doc.get("domains", []))


def sample_evenly_spaced(items: list[Any], max_items: int = 8) -> list[Any]:
    """Select evenly spaced keyframes across the entire clip [0 .. len-1]."""
    if not items:
        return []
    n = len(items)
    if n <= max_items:
        return list(items)
    idxs = np.linspace(0, n - 1, num=max_items, dtype=int)
    seen: set[int] = set()
    selected: list[Any] = []
    for idx in idxs:
        i = int(idx)
        if i not in seen:
            seen.add(i)
            selected.append(items[i])
    return selected


def extract_scene_cues(
    frames_bgr: list[np.ndarray],
    is_ir_hint: bool | None = None,
    siglip_env_scores: dict[str, float] | None = None,
) -> SceneCues:
    """Measure brightness, color saturation, camera ego-motion, and indoor/outdoor polarity."""
    sampled = sample_evenly_spaced(frames_bgr, max_items=8)
    if not sampled:
        return SceneCues(
            lighting="day_color",
            camera_motion="static_camera",
            environment="mixed",
            mean_luma=128.0,
            mean_saturation=0.0,
            bg_flow_px=0.0,
            frames_sampled=0,
        )

    lumas: list[float] = []
    sats: list[float] = []
    sky_bright: list[float] = []
    grays: list[np.ndarray] = []

    for img in sampled:
        if img.ndim == 2:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            bgr = img
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lumas.append(float(np.mean(hsv[:, :, 2])))
        sats.append(float(np.mean(hsv[:, :, 1])))
        top_h = max(8, bgr.shape[0] // 4)
        top_hsv = hsv[:top_h]
        # High value & blue hue (~95..135) or bright outdoor upper strip
        sky_px = np.logical_and(top_hsv[:, :, 2] > 140, np.logical_and(top_hsv[:, :, 0] >= 88, top_hsv[:, :, 0] <= 138))
        sky_bright.append(float(np.mean(sky_px)))
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        grays.append(small)

    mean_luma = round(float(np.mean(lumas)), 1)
    mean_sat = round(float(np.mean(sats)), 1)

    if is_ir_hint or mean_sat <= 6.5:
        lighting = "night_ir_grayscale"
    elif mean_luma < 72.0:
        lighting = "low_light_night"
    else:
        lighting = "day_color"

    displacements: list[float] = []
    for i in range(len(grays) - 1):
        g0, g1 = grays[i], grays[i + 1]
        pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=60, qualityLevel=0.03, minDistance=12)
        if pts0 is None or len(pts0) < 6:
            continue
        pts1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, winSize=(15, 15), maxLevel=2)
        if pts1 is None or st is None:
            continue
        valid = st.flatten() == 1
        if np.count_nonzero(valid) < 5:
            continue
        deltas = np.linalg.norm(pts1[valid] - pts0[valid], axis=2).flatten()
        displacements.append(float(np.median(deltas)))

    bg_flow_px = round(float(np.median(displacements)) if displacements else 0.0, 2)
    camera_motion = "moving_camera" if bg_flow_px >= 6.0 else "static_camera"

    environment = "mixed"
    if siglip_env_scores and "indoor" in siglip_env_scores and "outdoor" in siglip_env_scores:
        diff = siglip_env_scores["indoor"] - siglip_env_scores["outdoor"]
        if diff >= 0.015:
            environment = "indoor"
        elif diff <= -0.015:
            environment = "outdoor"
    if environment == "mixed" and float(np.mean(sky_bright)) > 0.12:
        environment = "outdoor"

    return SceneCues(
        lighting=lighting,
        camera_motion=camera_motion,
        environment=environment,
        mean_luma=mean_luma,
        mean_saturation=mean_sat,
        bg_flow_px=bg_flow_px,
        frames_sampled=len(sampled),
    )


class SiglipVisionSession:
    """Context-managed lazy Apache-2.0 SigLIP Base INT8 vision ONNX session (<150 MB delta RAM)."""

    def __init__(self, models_cache_dir: Path | None = None) -> None:
        self.models_cache_dir = models_cache_dir or DEFAULT_MODELS_CACHE
        self.vision_path = self.models_cache_dir / "siglip_vision_int8.onnx"
        self.session: ort.InferenceSession | None = None

    def is_available(self) -> bool:
        return self.vision_path.exists()

    def __enter__(self) -> Self:
        if self.vision_path.exists():
            self.session = ort.InferenceSession(str(self.vision_path), providers=["CPUExecutionProvider"])
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.session is not None:
            del self.session
            self.session = None
        gc.collect()

    def encode_bgr_images(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        """Encode BGR images as L2-normalized SigLIP visual embeddings."""
        if not images_bgr or self.session is None:
            return np.zeros((0, 768), dtype=np.float32)
        batch_imgs: list[np.ndarray] = []
        for frame in images_bgr:
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rsz = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            batch_imgs.append(((rsz / 127.5) - 1.0).transpose(2, 0, 1))
        batch = np.stack(batch_imgs, axis=0)
        vis = self.session.run(["pooler_output"], {"pixel_values": batch})[0]
        return (vis / (np.linalg.norm(vis, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


class SiglipZeroShotClassifier:
    """Lazy-loading Apache-2.0 SigLIP Base INT8 visual/text zero-shot scorer (<150 MB delta RAM)."""

    def __init__(self, models_cache_dir: Path | None = None, domains: list[dict[str, Any]] | None = None) -> None:
        self.models_cache_dir = models_cache_dir or DEFAULT_MODELS_CACHE
        self.vision_path = self.models_cache_dir / "siglip_vision_int8.onnx"
        self.text_path = self.models_cache_dir / "siglip_text_int8.onnx"
        self.tokenizer_path = self.models_cache_dir / "siglip_tokenizer.json"
        self.emb_cache_path = self.models_cache_dir / "siglip_domain_text_embs.npz"
        self.domains = domains or load_domain_registry()

    def is_available(self) -> bool:
        return self.vision_path.exists() and (self.emb_cache_path.exists() or (self.text_path.exists() and self.tokenizer_path.exists()))

    def _build_prompt_catalog(self) -> tuple[list[str], list[tuple[str, str, str]], str]:
        prompts: list[str] = []
        meta: list[tuple[str, str, str]] = []  # (kind, domain_or_tag, sub_type_id)
        for d in self.domains:
            did = str(d["id"])
            for st in d.get("sub_types", []):
                sid = str(st["id"])
                for cue in st.get("scene_cues", []):
                    prompts.append(f"this is a photo of {str(cue).lower()}")
                    meta.append(("domain", did, sid))
        for p in OOD_DISTRACTOR_PROMPTS:
            prompts.append(p)
            meta.append(("ood", "ood_distractor", "general_scene"))
        for env_tag, env_prompt in ENV_POLARITY_PROMPTS:
            prompts.append(env_prompt)
            meta.append(("env", env_tag, env_tag))
        digest = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()[:16]
        return prompts, meta, digest

    def _load_or_encode_text(self) -> tuple[np.ndarray, list[tuple[str, str, str]]]:
        prompts, meta, digest = self._build_prompt_catalog()
        if self.emb_cache_path.exists():
            try:
                npz = np.load(self.emb_cache_path, allow_pickle=False)
                if str(npz["digest"].item()) == digest:
                    return npz["embeddings"], meta
            except (OSError, KeyError, ValueError):
                pass

        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self.tokenizer_path))
        tok.enable_truncation(max_length=64)
        tok.enable_padding(pad_id=1, pad_token="</s>", length=64)
        input_ids = np.array([tok.encode(p).ids for p in prompts], dtype=np.int64)

        t_sess = ort.InferenceSession(str(self.text_path), providers=["CPUExecutionProvider"])
        try:
            txt_emb = t_sess.run(["pooler_output"], {"input_ids": input_ids})[0]
        finally:
            del t_sess
            gc.collect()

        norms = np.linalg.norm(txt_emb, axis=1, keepdims=True) + 1e-9
        txt_emb = (txt_emb / norms).astype(np.float32)
        try:
            self.emb_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.emb_cache_path, embeddings=txt_emb, digest=np.array(digest))
        except OSError:
            pass
        return txt_emb, meta

    def score_frames(
        self,
        frames_bgr: list[np.ndarray],
        *,
        vision_session: SiglipVisionSession | None = None,
    ) -> dict[str, Any]:
        """Encode evenly-spaced keyframes via lazy or shared ONNX session, score domains & sub-types."""
        if not self.is_available() or not frames_bgr:
            return {"available": False, "domain_scores": {}, "subtype_scores": {}, "ood_max": 0.0, "env_scores": {}}

        txt_emb, meta = self._load_or_encode_text()
        sampled = sample_evenly_spaced(frames_bgr, max_items=6)
        if vision_session is not None and vision_session.session is not None:
            vis = vision_session.encode_bgr_images(sampled)
        else:
            with SiglipVisionSession(self.models_cache_dir) as vs:
                vis = vs.encode_bgr_images(sampled)
        mean_vis = vis.mean(axis=0, keepdims=True)
        mean_vis = mean_vis / (np.linalg.norm(mean_vis, axis=1, keepdims=True) + 1e-9)

        # Blend clip-mean visual similarity (75%) + peak frame visual similarity (25%)
        per_frame_sims = vis @ txt_emb.T  # [K, M]
        mean_sims = (mean_vis @ txt_emb.T)[0]  # [M]
        max_frame_sims = per_frame_sims.max(axis=0)
        blended = 0.75 * mean_sims + 0.25 * max_frame_sims

        domain_best: dict[str, float] = {}
        subtype_best: dict[tuple[str, str], float] = {}
        ood_max = -1.0
        env_scores: dict[str, float] = {}

        for sim_val, (kind, dom_tag, st_id) in zip(blended, meta):
            s = float(sim_val)
            if kind == "domain":
                if dom_tag not in domain_best or s > domain_best[dom_tag]:
                    domain_best[dom_tag] = s
                key = (dom_tag, st_id)
                if key not in subtype_best or s > subtype_best[key]:
                    subtype_best[key] = s
            elif kind == "ood":
                ood_max = max(ood_max, s)
            elif kind == "env":
                env_scores[dom_tag] = s

        return {
            "available": True,
            "frames_scored": len(sampled),
            "domain_scores": domain_best,
            "subtype_scores": subtype_best,
            "ood_max": float(ood_max),
            "env_scores": env_scores,
        }


def compute_detector_affinities(
    class_counts: dict[str, int],
    moving_counts: dict[str, int],
    static_counts: dict[str, int],
    lighting: str,
) -> tuple[dict[str, float], dict[str, str]]:
    """Compute transparent [0..0.32] detector affinity scores + human-readable reason notes per domain."""
    scores: dict[str, float] = {}
    notes: dict[str, str] = {}

    def _add(did: str, delta: float, reason: str) -> None:
        scores[did] = min(0.32, scores.get(did, 0.0) + delta)
        if reason:
            notes[did] = f"{notes[did]}; {reason}" if did in notes else reason

    persons = class_counts.get("person", 0)
    cars = class_counts.get("car", 0)
    trucks = class_counts.get("truck", 0)
    buses = class_counts.get("bus", 0)
    bikes = class_counts.get("bicycle", 0) + class_counts.get("motorcycle", 0)
    vehicles = cars + trucks + buses + bikes
    moving_vehicles = (
        moving_counts.get("car", 0)
        + moving_counts.get("truck", 0)
        + moving_counts.get("bus", 0)
        + moving_counts.get("bicycle", 0)
        + moving_counts.get("motorcycle", 0)
    )
    static_vehicles = static_counts.get("car", 0) + static_counts.get("truck", 0) + static_counts.get("bus", 0)

    if class_counts.get("sports ball", 0) or class_counts.get("tennis racket", 0) or class_counts.get("baseball bat", 0):
        _add("sports", 0.30, "sports ball/equipment + tracked players")
    elif persons >= 6 and vehicles == 0 and class_counts.get("chair", 0) == 0:
        _add("sports", 0.08, f"{persons} active people without indoor desks/vehicles")

    if class_counts.get("bed", 0) >= 1:
        _add("hospital_healthcare", 0.28, f"{class_counts['bed']} bed(s) detected")
        if class_counts.get("couch", 0) >= 1:
            _add("home_residential", 0.14, "bed + residential couch")

    if class_counts.get("traffic light", 0) >= 1 or class_counts.get("stop sign", 0) >= 1:
        _add("traffic_road", 0.26, "traffic signal/sign + road objects")
    if moving_vehicles >= 2:
        _add("traffic_road", 0.22, f"{moving_vehicles} moving vehicle(s)")
    elif vehicles >= 2 and moving_vehicles >= 1 and static_vehicles <= moving_vehicles:
        _add("traffic_road", 0.16, f"{moving_vehicles} moving / {vehicles} total vehicle(s)")

    if static_vehicles >= 1 and moving_vehicles <= static_vehicles:
        if static_vehicles >= 2:
            _add("parking_lot", 0.22, f"{static_vehicles} stationary parked vehicle(s)")
        elif persons <= 2 and lighting in ("night_ir_grayscale", "low_light_night"):
            _add("home_residential", 0.16, f"parked vehicle + {persons} person in {lighting} lighting")
            _add("parking_lot", 0.10, "1 stationary vehicle")
    elif vehicles >= 2 and moving_vehicles == 0 and static_vehicles == 0:
        _add("parking_lot", 0.16, f"{vehicles} un-tracked vehicle detections")
        _add("traffic_road", 0.16, f"{vehicles} un-tracked vehicle detections")

    if trucks >= 2 and persons >= 1 and moving_vehicles <= 1:
        _add("warehouse_logistics", 0.18, f"{trucks} freight/vehicle detections + {persons} worker(s)")
        _add("manufacturing_industrial", 0.14, f"{trucks} equipment/truck boxes + {persons} worker(s)")
        _add("construction_site", 0.10, f"{trucks} heavy vehicles + {persons} person(s)")

    chairs = class_counts.get("chair", 0)
    tables = class_counts.get("dining table", 0)
    laptops = class_counts.get("laptop", 0)
    tvs = class_counts.get("tv", 0)
    if chairs >= 2 and (laptops >= 1 or tvs >= 1):
        _add("office_corporate", 0.22, f"{chairs} chairs + workstation electronics")
        _add("education_campus", 0.14, f"{chairs} chairs + screens/tables")
    elif chairs >= 3 and tables >= 1:
        _add("education_campus", 0.18, f"{chairs} chairs + {tables} table(s)")
        _add("office_corporate", 0.16, f"{chairs} chairs + {tables} table(s)")
        _add("hospitality", 0.12, f"{tables} dining table(s) + {chairs} chairs")
    elif chairs >= 3:
        _add("office_corporate", 0.14, f"{chairs} seated workstations/chairs")

    if class_counts.get("couch", 0) >= 1 or class_counts.get("dog", 0) >= 1 or class_counts.get("cat", 0) >= 1:
        _add("home_residential", 0.22, "residential furniture/pet detected")

    suitcases = class_counts.get("suitcase", 0)
    if buses >= 1 or class_counts.get("train", 0) >= 1 or suitcases >= 2:
        _add("public_transport", 0.22, "transit vehicle or multiple luggage items detected")
        if suitcases >= 1:
            _add("hospitality", 0.10, "luggage item co-occurring with person")
    elif suitcases == 1 and persons <= 2:
        _add("hospitality", 0.10, "single luggage item with guest/person")

    if class_counts.get("oven", 0) >= 1 or class_counts.get("sink", 0) >= 1 or class_counts.get("refrigerator", 0) >= 1:
        _add("hospitality", 0.24, "kitchen appliances detected")

    if (class_counts.get("handbag", 0) >= 1 or class_counts.get("bottle", 0) >= 2) and persons >= 3:
        _add("retail_store", 0.12, f"{persons} shoppers/people with retail items")

    return scores, notes


def classify_clip_domain(
    frames_bgr: list[np.ndarray],
    tracks: list[Any] | None = None,
    raw_class_counts: dict[str, int] | None = None,
    is_ir_hint: bool | None = None,
    vlm_captions: list[str] | None = None,
    vlm_active: bool = False,
    domains_yaml: Path | None = None,
    models_cache_dir: Path | None = None,
    siglip_classifier: SiglipZeroShotClassifier | None = None,
    siglip_vision_session: SiglipVisionSession | None = None,
    precomputed_siglip: dict[str, Any] | None = None,
) -> DomainClassificationResult:
    """Run transparent Level 1 + Level 2 domain classification with General fallback."""
    domains = load_domain_registry(domains_yaml)
    by_id = {str(d["id"]): d for d in domains}

    # Aggregate detector stats strictly from real tracks or observed detections (preserving fleeting ball/racket signals)
    class_counts: dict[str, int] = dict(raw_class_counts or {})
    moving_counts: dict[str, int] = {}
    static_counts: dict[str, int] = {}
    if tracks:
        track_counts: dict[str, int] = {}
        for tr in tracks:
            lbl = str(getattr(tr, "label", "object"))
            track_counts[lbl] = track_counts.get(lbl, 0) + 1
            if bool(getattr(tr, "is_moving", False)):
                moving_counts[lbl] = moving_counts.get(lbl, 0) + 1
            else:
                static_counts[lbl] = static_counts.get(lbl, 0) + 1
        for fleeting in ("sports ball", "tennis racket", "baseball bat", "traffic light", "stop sign"):
            if class_counts.get(fleeting, 0) > track_counts.get(fleeting, 0):
                track_counts[fleeting] = class_counts[fleeting]
        class_counts = track_counts

    # Signal (a): Lazy SigLIP visual-text zero-shot matching across evenly spaced frames
    if precomputed_siglip is not None:
        sig_out = precomputed_siglip
    else:
        clf = siglip_classifier or SiglipZeroShotClassifier(models_cache_dir=models_cache_dir, domains=domains)
        sig_out = clf.score_frames(frames_bgr, vision_session=siglip_vision_session)

    sig_available = bool(sig_out.get("available"))
    sig_dom_scores: dict[str, float] = dict(sig_out.get("domain_scores", {}))
    sig_sub_scores: dict[tuple[str, str], float] = dict(sig_out.get("subtype_scores", {}))
    ood_max = float(sig_out.get("ood_max", -1.0))

    # Signal (c): Scene cues (brightness, IR/night, static vs moving camera, indoor vs outdoor)
    cues = extract_scene_cues(frames_bgr, is_ir_hint=is_ir_hint, siglip_env_scores=sig_out.get("env_scores"))

    # Signal (b): Detector class + motion affinities
    det_scores, det_notes = compute_detector_affinities(class_counts, moving_counts, static_counts, cues.lighting)

    # Signal (d): Optional real VLM caption keyword refinement (only when real VLM produced text)
    vlm_text = " ".join(c.lower() for c in (vlm_captions or []) if isinstance(c, str)) if vlm_active else ""

    specializations = [d for d in domains if str(d["id"]) != "general"]

    # Softmax visual contrast among specializations to combine cleanly with calibrated SigLIP magnitude
    if sig_available and specializations:
        raw_vals = np.array([sig_dom_scores.get(str(d["id"]), -0.2) for d in specializations], dtype=np.float64)
        logits = (raw_vals - np.max(raw_vals)) * 26.0
        exp_l = np.exp(logits)
        vis_probs = exp_l / (np.sum(exp_l) + 1e-9)
    else:
        raw_vals = np.zeros(len(specializations), dtype=np.float64)
        vis_probs = np.zeros(len(specializations), dtype=np.float64)

    candidates: list[DomainCandidate] = []
    for idx, d in enumerate(specializations):
        did = str(d["id"])
        raw_s = float(raw_vals[idx])
        # Visual component [0..0.60]: combines calibrated magnitude + inter-domain softmax share
        if sig_available:
            mag = 1.0 / (1.0 + math.exp(-(raw_s - 0.02) * 20.0))
            vis_score = round(0.32 * mag + 0.28 * float(vis_probs[idx]), 4)
        else:
            vis_score = 0.0

        det_score = round(float(det_scores.get(did, 0.0)), 4)

        # Scene cue compatibility adjustment [0..0.10]
        sc_score = 0.02
        if cues.environment == "indoor" and did in INDOOR_DOMAINS or cues.environment == "outdoor" and did in OUTDOOR_DOMAINS:
            sc_score += 0.04
        if cues.camera_motion == "moving_camera" and did == "traffic_road":
            sc_score += 0.04
        if cues.lighting in ("night_ir_grayscale", "low_light_night") and did in {
            "home_residential",
            "parking_lot",
            "perimeter_infrastructure",
        }:
            sc_score += 0.04

        vlm_bonus = 0.0
        if vlm_text:
            dom_words = [w for w in did.replace("_", " ").split() if len(w) > 3]
            if any(w in vlm_text for w in dom_words):
                vlm_bonus = 0.06

        total = round(min(0.99, vis_score + det_score + sc_score + vlm_bonus), 4)

        # Pick best sub-type within this domain using SigLIP sub-type cue similarity (+ motion tie-breaker)
        sub_types = list(d.get("sub_types", []))
        best_st = sub_types[0]
        if sig_available and sub_types:
            best_st = max(sub_types, key=lambda s: sig_sub_scores.get((did, str(s["id"])), -1.0))
        if (
            did == "traffic_road"
            and cues.camera_motion == "moving_camera"
            and "highway" in {s["id"] for s in sub_types}
            and sig_sub_scores.get((did, "highway"), -1.0) >= sig_sub_scores.get((did, str(best_st["id"])), -1.0) - 0.01
        ):
            best_st = next(s for s in sub_types if s["id"] == "highway")

        candidates.append(
            DomainCandidate(
                domain_id=did,
                domain_name=str(d["name"]),
                sub_type=str(best_st["id"]),
                sub_type_name=str(best_st["name"]),
                score=total,
                visual_score=vis_score,
                detector_score=det_score,
                scene_score=round(sc_score, 4),
                vlm_score=vlm_bonus,
                raw_siglip=round(raw_s, 4),
            )
        )

    candidates.sort(key=lambda c: (-c.score, -c.raw_siglip, c.domain_id))
    top1 = candidates[0]
    top2 = candidates[1] if len(candidates) > 1 else candidates[0]
    margin = round(top1.score - top2.score, 4)

    # Honest General fallback evaluation
    fallback_used = False
    fallback_reason = ""
    if sig_available and (ood_max - top1.raw_siglip) > 0.02 and top1.detector_score < 0.14:
        fallback_used = True
        fallback_reason = (
            f"Scene resembles generic/out-of-domain imagery more strongly than specialized facilities "
            f"(ood_siglip={ood_max:.3f} > top_domain={top1.raw_siglip:.3f}) with weak domain-specific objects."
        )
    elif top1.score < DOMAIN_AFFINITY_THRESHOLD:
        fallback_used = True
        fallback_reason = (
            f"Top domain score ({top1.score:.2f} for {top1.domain_id}) fell below threshold ({DOMAIN_AFFINITY_THRESHOLD:.2f})."
        )
    elif margin < TOP2_AMBIGUITY_MARGIN:
        fallback_used = True
        fallback_reason = (
            f"Top-2 domains too close ({top1.domain_id}={top1.score:.2f} vs {top2.domain_id}={top2.score:.2f}, "
            f"margin={margin:.2f} < {TOP2_AMBIGUITY_MARGIN:.2f})."
        )

    if fallback_used:
        gen_dom = by_id["general"]
        gen_sub_id = "general_scene"
        if cues.environment == "outdoor":
            gen_sub_id = "outdoor_open"
        elif cues.environment == "indoor":
            gen_sub_id = "indoor_mixed"
        gen_sub = next((s for s in gen_dom["sub_types"] if s["id"] == gen_sub_id), gen_dom["sub_types"][0])
        chosen_domain_id = "general"
        chosen_domain_name = str(gen_dom["name"])
        chosen_sub_id = str(gen_sub["id"])
        chosen_sub_name = str(gen_sub["name"])
        # Honest confidence for general path
        chosen_conf = round(max(0.42, min(0.85, 0.72 - 0.5 * top1.score)) if top1.score < DOMAIN_AFFINITY_THRESHOLD else 0.5, 3)
    else:
        chosen_domain_id = top1.domain_id
        chosen_domain_name = top1.domain_name
        chosen_sub_id = top1.sub_type
        chosen_sub_name = top1.sub_type_name
        chosen_conf = round(min(0.98, top1.score), 3)

    # Plain-language data-built reasons
    reasons: list[str] = []
    if sig_available:
        reasons.append(
            f"Visual SigLIP ONNX match over {sig_out.get('frames_scored', 0)} frames: "
            f"{top1.domain_id} ({top1.raw_siglip:.3f} cosine -> {top1.visual_score:.2f} score) "
            f"vs #{2} {top2.domain_id} ({top2.raw_siglip:.3f} cosine -> {top2.visual_score:.2f})"
        )
    else:
        reasons.append("SigLIP ONNX visual encoder unavailable; classified from detector statistics and scene cues")

    if class_counts:
        top_cls = ", ".join(f"{cnt} {lbl}" for lbl, cnt in sorted(class_counts.items(), key=lambda kv: -kv[1])[:5])
        aff_note = det_notes.get(top1.domain_id, "")
        reasons.append(f"Detector classes across clip: {top_cls}" + (f" ({aff_note})" if aff_note else ""))
    else:
        reasons.append("Detector observed 0 tracked objects above threshold")

    reasons.append(
        f"Scene cues: {cues.camera_motion.replace('_', ' ')}, {cues.environment}, "
        f"{cues.lighting.replace('_', ' ')} (luma={cues.mean_luma}, sat={cues.mean_saturation}, flow={cues.bg_flow_px}px)"
    )
    if vlm_text:
        reasons.append("Real VLM caption alignment checked")
    if fallback_used:
        reasons.append(f"Fallback to General: {fallback_reason}")

    top_payload = [
        {
            "domain_id": c.domain_id,
            "domain_name": c.domain_name,
            "sub_type": c.sub_type,
            "sub_type_name": c.sub_type_name,
            "confidence": round(c.score, 3),
            "raw_siglip": c.raw_siglip,
            "visual_score": c.visual_score,
            "detector_score": c.detector_score,
            "scene_score": c.scene_score,
            "vlm_score": c.vlm_score,
        }
        for c in candidates[:3]
    ]

    return DomainClassificationResult(
        domain_id=chosen_domain_id,
        domain_name=chosen_domain_name,
        sub_type=chosen_sub_id,
        sub_type_name=chosen_sub_name,
        confidence=chosen_conf,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        top_domains=top_payload,
        reasons=reasons,
        scene_cues=asdict(cues),
        detector_class_counts=class_counts,
        siglip_used=sig_available,
        vlm_refined=bool(vlm_text),
    )
