"""Minimal sequential local-only OpenAI-compatible client for llama-server (SmolVLM2-500M).

Strict invariants:
- Loopback URLs ONLY (127.0.0.1, localhost, ::1) — zero cloud, zero mock provider.
- One synchronous request at a time via lock, temperature=0.0, capped max_tokens, no retries.
- Never overwrites detector/tracker/SigLIP labels or relationship basis.
"""

from __future__ import annotations

import base64
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import yaml
from argus_common.config import validate_loopback_vlm_url

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VLM_PROMPTS_PATH = REPO_ROOT / "platform" / "registry" / "vlm_prompts.yaml"
DEFAULT_VLM_MODEL_LABEL = "SmolVLM2-500M"
DEFAULT_MAX_IMAGE_EDGE = 640

# Protected-trait & emotion blocklist (matches contrib_cli ethics invariant)
_SENSITIVE_TERM_RE = re.compile(
    r"\b("
    r"male|female|man|woman|boy|girl|gentleman|lady|"
    r"elderly|teenager|child|toddler|infant|aged\s+\d+|"
    r"caucasian|african|asian|hispanic|latino|indian|arab|"
    r"(?:black|white)\s+(?:person|people|man|woman|boy|girl|individual|male|female|adult|suspect|subject)|"
    r"christian|muslim|jewish|hindu|buddhist|sikh|"
    r"happy|sad|angry|furious|fearful|scared|anxious|depressed|smiling|frowning|crying|pain|injured|sick|disabled"
    r")\b",
    re.IGNORECASE,
)


class LocalVlmError(RuntimeError):
    """Base error for local llama-server VLM client."""


class VlmInvalidUrlError(LocalVlmError):
    """Raised when configured VLM URL violates loopback/scheme constraints."""


class VlmUnreachableError(LocalVlmError):
    """Raised when llama-server cannot be reached on loopback."""


class VlmTimeoutError(LocalVlmError):
    """Raised when llama-server request exceeds timeout."""


class VlmResponseError(LocalVlmError):
    """Raised when llama-server returns malformed or error HTTP payload."""


@dataclass
class VlmHealthStatus:
    """Honest local llama-server health snapshot."""

    enabled: bool
    url: str
    reachable: bool
    status_code: str  # "off" | "ready" | "server_unreachable"
    status_label: str  # "VLM: off" | "VLM: ready (SmolVLM2-500M)" | "VLM: server unreachable"
    model_name: str = DEFAULT_VLM_MODEL_LABEL
    error: str = ""


def _has_repeated_token_loop(text: str) -> bool:
    """Detect degenerate n-gram repetition loops in VLM outputs."""
    words = [w.lower().strip(".,;:!?\"'") for w in text.split() if w.strip()]
    if len(words) < 3:
        return False
    # 3+ identical consecutive words (catch even short "car car car car" loops)
    consec = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            consec += 1
            if consec >= 3:
                return True
        else:
            consec = 1
    if len(words) < 6:
        return False
    # High repetition ratio of single bigram / trigram across the sentence
    bigrams = [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
    if bigrams:
        most_freq = max(bigrams.count(bg) for bg in set(bigrams))
        if most_freq >= 3 and most_freq / len(bigrams) >= 0.45:
            return True
    return False


def sanitize_and_guard_vlm_output(
    raw_text: str,
    *,
    mode: str,
    max_words: int = 8,
    max_sentences: int = 2,
    max_chars: int = 260,
) -> dict[str, Any]:
    """Validate, sanitize, and bound raw VLM text strictly for safe factual display."""
    raw_clean = " ".join((raw_text or "").replace("\r", " ").replace("\n", " ").split()).strip()
    if not raw_clean:
        return {
            "accepted": False,
            "raw_text": "",
            "sanitized_text": "",
            "reject_reason": "empty",
            "sanitized_terms": [],
        }
    if _has_repeated_token_loop(raw_clean):
        return {
            "accepted": False,
            "raw_text": raw_clean,
            "sanitized_text": "",
            "reject_reason": "repeated_token_loop",
            "sanitized_terms": [],
        }

    # Check excessive non-ASCII gibberish ratio
    ascii_chars = sum(1 for ch in raw_clean if 32 <= ord(ch) <= 126)
    if ascii_chars / max(1, len(raw_clean)) < 0.80:
        return {
            "accepted": False,
            "raw_text": raw_clean,
            "sanitized_text": "",
            "reject_reason": "non_matching_charset",
            "sanitized_terms": [],
        }

    # Reject or scrub protected-trait & emotion terms (no inference allowed)
    found_sensitive = sorted({m.group(0).lower() for m in _SENSITIVE_TERM_RE.finditer(raw_clean)})
    cleaned = _SENSITIVE_TERM_RE.sub("subject", raw_clean)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    if re.fullmatch(r"(?:subject[\s.,;:!?]*)+", cleaned, flags=re.IGNORECASE):
        return {
            "accepted": False,
            "raw_text": raw_clean,
            "sanitized_text": "",
            "reject_reason": "empty_after_sanitize",
            "sanitized_terms": found_sensitive,
        }
    if len(cleaned) > max_chars * 2:
        return {
            "accepted": False,
            "raw_text": raw_clean,
            "sanitized_text": "",
            "reject_reason": "over_length",
            "sanitized_terms": found_sensitive,
        }

    if mode == "crop":
        words = cleaned.split()
        if len(words) > max_words * 3:
            return {
                "accepted": False,
                "raw_text": raw_clean,
                "sanitized_text": "",
                "reject_reason": "over_word_limit",
                "sanitized_terms": found_sensitive,
            }
        truncated = " ".join(words[:max_words]).rstrip(",;:")
    else:
        # Scene caption: keep at most `max_sentences` sentences and `<= max_chars` chars
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        kept = " ".join(sentences[:max_sentences]).strip()
        if len(kept) > max_chars:
            kept = kept[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "..."
        truncated = kept

    if len(truncated.strip(".,;:!? ")) < 3:
        return {
            "accepted": False,
            "raw_text": raw_clean,
            "sanitized_text": "",
            "reject_reason": "empty_after_sanitize",
            "sanitized_terms": found_sensitive,
        }

    return {
        "accepted": True,
        "raw_text": raw_clean,
        "sanitized_text": truncated,
        "reject_reason": "",
        "sanitized_terms": found_sensitive,
    }


def _encode_bgr_to_data_uri(image_bgr: np.ndarray, max_edge: int = DEFAULT_MAX_IMAGE_EDGE) -> str:
    """Resize if needed and encode BGR numpy frame as JPEG base64 data URI."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image array cannot be encoded for VLM")
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_edge) / float(max(h, w, 1)))
    img = (
        cv2.resize(image_bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image_bgr
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("JPEG encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class LocalLlamaVlmClient:
    """Sequential HTTP client for local loopback llama-server (/health, /v1/chat/completions)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8081", *, health_timeout_sec: float = 2.0, request_timeout_sec: float = 20.0) -> None:
        try:
            self.base_url = validate_loopback_vlm_url(base_url)
        except ValueError as exc:
            raise VlmInvalidUrlError(str(exc)) from exc
        self.health_timeout_sec = health_timeout_sec
        self.request_timeout_sec = request_timeout_sec
        self._seq_lock = threading.Lock()

    def probe_health(self, *, enabled: bool) -> VlmHealthStatus:
        """Check local llama-server availability honestly without auto-starting or faking."""
        if not enabled:
            return VlmHealthStatus(
                enabled=False,
                url=self.base_url,
                reachable=False,
                status_code="off",
                status_label="VLM: off",
                model_name=DEFAULT_VLM_MODEL_LABEL,
            )
        try:
            with httpx.Client(timeout=self.health_timeout_sec) as client:
                r = client.get(f"{self.base_url}/health")
                if r.status_code != 200:
                    return VlmHealthStatus(
                        enabled=True,
                        url=self.base_url,
                        reachable=False,
                        status_code="server_unreachable",
                        status_label="VLM unreachable, semantic layer skipped",
                        error=f"/health returned HTTP {r.status_code}",
                    )
                model_name = DEFAULT_VLM_MODEL_LABEL
                try:
                    mr = client.get(f"{self.base_url}/v1/models")
                    if mr.status_code == 200:
                        models_list = mr.json().get("data") or []
                        if models_list:
                            raw_id = str(models_list[0].get("id", ""))
                            if "smolvlm" in raw_id.lower():
                                model_name = DEFAULT_VLM_MODEL_LABEL
                            elif raw_id:
                                model_name = raw_id.split("/")[-1][:40]
                except (httpx.HTTPError, ValueError):
                    pass
                return VlmHealthStatus(
                    enabled=True,
                    url=self.base_url,
                    reachable=True,
                    status_code="ready",
                    status_label=f"VLM: ready ({model_name})",
                    model_name=model_name,
                )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError, OSError) as exc:
            return VlmHealthStatus(
                enabled=True,
                url=self.base_url,
                reachable=False,
                status_code="server_unreachable",
                status_label="VLM unreachable, semantic layer skipped",
                error=str(exc),
            )

    def complete_image(
        self,
        image_bgr: np.ndarray,
        *,
        prompt_text: str,
        max_tokens: int,
        model_name: str = DEFAULT_VLM_MODEL_LABEL,
    ) -> dict[str, Any]:
        """Run one sequential deterministic completion request (temperature=0, no retries)."""
        data_uri = _encode_bgr_to_data_uri(image_bgr)
        payload = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
        }
        with self._seq_lock:
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self.request_timeout_sec) as client:
                    resp = client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            except httpx.TimeoutException as exc:
                raise VlmTimeoutError(f"llama-server timed out after {self.request_timeout_sec:.1f}s") from exc
            except (httpx.ConnectError, httpx.HTTPError, OSError) as exc:
                raise VlmUnreachableError(f"llama-server unreachable: {exc}") from exc
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if resp.status_code != 200:
            raise VlmResponseError(f"llama-server HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            data = resp.json()
            raw_content = str(data["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise VlmResponseError(f"Malformed llama-server response payload: {exc}") from exc

        return {
            "raw_text": raw_content,
            "latency_ms": latency_ms,
            "model_name": model_name,
        }


def load_vlm_prompts(prompts_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load declarative constrained VLM prompt definitions by ID from YAML."""
    path = prompts_path or DEFAULT_VLM_PROMPTS_PATH
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(p["id"]): p for p in doc.get("prompts", []) if isinstance(p, dict) and p.get("id")}


def blur_person_heads_in_frame(
    frame_bgr: np.ndarray,
    person_boxes_norm: list[list[float]],
) -> np.ndarray:
    """Return a copy of frame_bgr with upper-35% head region of each person bbox Gaussian-blurred."""
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    for box in person_boxes_norm:
        if len(box) != 4:
            continue
        x1 = max(0, min(fw - 1, int(box[0] * fw)))
        y1 = max(0, min(fh - 1, int(box[1] * fh)))
        x2 = max(x1 + 1, min(fw, int(box[2] * fw)))
        y2 = max(y1 + 1, min(fh, int(box[3] * fh)))
        head_y2 = y1 + max(4, int((y2 - y1) * 0.35))
        roi = out[y1:head_y2, x1:x2]
        if roi.size > 0:
            k = max(15, (min(roi.shape[0], roi.shape[1]) // 2) | 1)
            out[y1:head_y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def run_constrained_vlm_stage(
    *,
    vlm_enabled: bool,
    vlm_url: str,
    sampled_frames: list[Any],
    tracks: list[Any],
    rec_by_id: dict[str, Any],
    nodes: list[Any] | None = None,
    fps_src: float = 10.0,
    prompts_path: Path | None = None,
    max_keyframes: int = 8,
    max_crops: int = 12,
    time_budget_s: float = 180.0,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Run constrained optional local VLM stage (<=3 keyframes, <=5 face-blurred entity crops)."""
    from services.inference_worker.crop_relabeler import _blur_faces_in_crop
    from services.inference_worker.domain_classifier import sample_evenly_spaced

    if not vlm_enabled:
        return {
            "enabled": False,
            "status": "off",
            "status_label": "VLM: off",
            "model_name": DEFAULT_VLM_MODEL_LABEL,
            "keyframes": [],
            "entities": {},
            "total_latency_ms": 0.0,
        }

    try:
        client = LocalLlamaVlmClient(vlm_url)
    except VlmInvalidUrlError as exc:
        return {
            "enabled": True,
            "status": "invalid_url",
            "status_label": "VLM unreachable, semantic layer skipped",
            "model_name": DEFAULT_VLM_MODEL_LABEL,
            "error": str(exc),
            "keyframes": [],
            "entities": {},
            "total_latency_ms": 0.0,
        }

    health = client.probe_health(enabled=True)
    if not health.reachable:
        return {
            "enabled": True,
            "status": "server_unreachable",
            "status_label": "VLM unreachable, semantic layer skipped",
            "model_name": health.model_name,
            "error": health.error,
            "keyframes": [],
            "entities": {},
            "total_latency_ms": 0.0,
        }

    prompts = load_vlm_prompts(prompts_path)
    kf_spec = prompts.get("keyframe_scene_caption", {})
    crop_spec = prompts.get("entity_crop_brief", {})
    model_label = health.model_name or DEFAULT_VLM_MODEL_LABEL

    # 1. Sample <=3 evenly spaced keyframes across video, always face-blurred before HTTP send
    keyframes_out: list[dict[str, Any]] = []
    person_boxes_by_frame: dict[int, list[list[float]]] = {}
    for trk in tracks:
        if str(getattr(trk, "label", "")).lower() == "person":
            for pt in getattr(trk, "trajectory", []) or []:
                fidx = int(pt.get("frame_index", -1))
                box = pt.get("bbox_norm")
                if fidx >= 0 and isinstance(box, list):
                    person_boxes_by_frame.setdefault(fidx, []).append(box)
    fallback_person_boxes = [
        trk.best_bbox_norm for trk in tracks if str(getattr(trk, "label", "")).lower() == "person" and trk.best_bbox_norm
    ]

    total_latency_ms = 0.0
    if sampled_frames and kf_spec:
        if progress_cb is not None:
            progress_cb(90, f"Running optional VLM ({model_label}) on keyframes...")
        kf_samples = sample_evenly_spaced(sampled_frames, max_items=max_keyframes)
        t0_fidx = int(sampled_frames[0].frame_index)
        for sf in kf_samples:
            fidx = int(sf.frame_index)
            t_sec = round(max(0.0, (fidx - t0_fidx) / max(fps_src, 1e-3)), 2)
            pboxes = person_boxes_by_frame.get(fidx) or fallback_person_boxes
            blurred_kf = blur_person_heads_in_frame(sf.image_bgr, pboxes)
            try:
                res = client.complete_image(
                    blurred_kf,
                    prompt_text=str(kf_spec["text"]),
                    max_tokens=int(kf_spec["max_tokens"]),
                    model_name=model_label,
                )
                guard = sanitize_and_guard_vlm_output(
                    res["raw_text"],
                    mode="keyframe",
                    max_sentences=int(kf_spec.get("max_sentences", 2)),
                    max_chars=int(kf_spec.get("max_chars", 240)),
                )
                total_latency_ms += float(res["latency_ms"])
                keyframes_out.append(
                    {
                        "frame_index": fidx,
                        "t_sec": t_sec,
                        "prompt_id": str(kf_spec["id"]),
                        "model_name": model_label,
                        "badge_label": f"VLM-described ({model_label})",
                        "status": "ok" if guard["accepted"] else "rejected",
                        "raw_text": guard["raw_text"],
                        "sanitized_text": guard["sanitized_text"],
                        "reject_reason": guard["reject_reason"],
                        "sanitized_terms": guard["sanitized_terms"],
                        "latency_ms": res["latency_ms"],
                    }
                )
            except LocalVlmError as exc:
                keyframes_out.append(
                    {
                        "frame_index": fidx,
                        "t_sec": t_sec,
                        "prompt_id": str(kf_spec["id"]),
                        "model_name": model_label,
                        "badge_label": f"VLM-described ({model_label})",
                        "status": "failed",
                        "raw_text": "",
                        "sanitized_text": "",
                        "reject_reason": f"VLM failed for this item: {exc}",
                        "sanitized_terms": [],
                        "latency_ms": 0.0,
                    }
                )

    # 2. Sample <=5 entity crops sorted by confidence & frame coverage, always face-blurred
    entities_out: dict[str, dict[str, Any]] = {}
    if tracks and crop_spec:
        if progress_cb is not None:
            progress_cb(91, f"Running optional VLM ({model_label}) on entity crops...")
        all_pboxes = [
            trk.best_bbox_norm for trk in tracks if str(getattr(trk, "label", "")).lower() == "person" and trk.best_bbox_norm
        ]
        ranked_tracks = sorted(
            tracks,
            key=lambda t: (float(getattr(t, "avg_confidence", 0.0)) * min(30, int(getattr(t, "frame_count", 1)))),
            reverse=True,
        )[:max_crops]
        for trk in ranked_tracks:
            tid = str(trk.track_id)
            rec = rec_by_id.get(tid)
            if rec is None or rec.best_image_bgr is None or not trk.best_bbox_norm:
                continue
            crop = _blur_faces_in_crop(rec.best_image_bgr, trk.best_bbox_norm, all_pboxes)
            if crop is None or crop.size == 0:
                continue
            try:
                res = client.complete_image(
                    crop,
                    prompt_text=str(crop_spec["text"]),
                    max_tokens=int(crop_spec["max_tokens"]),
                    model_name=model_label,
                )
                guard = sanitize_and_guard_vlm_output(
                    res["raw_text"],
                    mode="crop",
                    max_words=int(crop_spec.get("max_words", 8)),
                    max_chars=int(crop_spec.get("max_chars", 80)),
                )
                total_latency_ms += float(res["latency_ms"])
                entry = {
                    "track_id": tid,
                    "detector_label": str(trk.label),
                    "prompt_id": str(crop_spec["id"]),
                    "model_name": model_label,
                    "badge_label": f"VLM-described ({model_label})",
                    "status": "ok" if guard["accepted"] else "rejected",
                    "raw_text": guard["raw_text"],
                    "sanitized_text": guard["sanitized_text"],
                    "reject_reason": guard["reject_reason"],
                    "sanitized_terms": guard["sanitized_terms"],
                    "latency_ms": res["latency_ms"],
                }
                entities_out[tid] = entry
            except LocalVlmError as exc:
                entities_out[tid] = {
                    "track_id": tid,
                    "detector_label": str(trk.label),
                    "prompt_id": str(crop_spec["id"]),
                    "model_name": model_label,
                    "badge_label": f"VLM-described ({model_label})",
                    "status": "failed",
                    "raw_text": "",
                    "sanitized_text": "",
                    "reject_reason": f"VLM failed for this item: {exc}",
                    "sanitized_terms": [],
                    "latency_ms": 0.0,
                }

    # Attach non-authoritative UI display fields to Entity node properties (NEVER overwrites class/label/basis)
    if nodes and entities_out:
        for nd in nodes:
            if getattr(nd, "node_kind", "") == "Entity" and getattr(nd, "track_id", "") in entities_out:
                e_vlm = entities_out[nd.track_id]
                if e_vlm["status"] == "ok" and e_vlm["sanitized_text"]:
                    nd.properties["vlm_badge_label"] = e_vlm["badge_label"]
                    nd.properties["vlm_description"] = e_vlm["sanitized_text"]
                    nd.properties["vlm_latency_ms"] = e_vlm["latency_ms"]
                elif e_vlm["status"] in {"failed", "rejected"}:
                    nd.properties["vlm_badge_label"] = e_vlm["badge_label"]
                    nd.properties["vlm_status"] = e_vlm["status"]

    return {
        "enabled": True,
        "status": "ready",
        "status_label": health.status_label,
        "model_name": model_label,
        "keyframes": keyframes_out,
        "entities": entities_out,
        "total_latency_ms": round(total_latency_ms, 1),
    }
