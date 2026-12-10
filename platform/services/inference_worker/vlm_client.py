"""Minimal sequential local-only OpenAI-compatible client for llama-server (SmolVLM2-500M).

Strict invariants:
- Loopback URLs ONLY (127.0.0.1, localhost, ::1) — zero cloud, zero mock provider.
- One synchronous request at a time via lock, temperature=0.0, capped max_tokens, no retries.
- Never overwrites detector/tracker/SigLIP labels or relationship basis.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import yaml
from argus_common.config import validate_loopback_vlm_url
from argus_common.schemas import GraphEdge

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


DEFAULT_CLOSED_ACTIONS = (
    "standing",
    "walking",
    "sitting",
    "carrying",
    "holding",
    "pushing",
    "driving",
    "stationary",
    "other",
)
DEFAULT_CLOSED_RELATIONS = (
    "HOLDING",
    "CARRYING",
    "SITTING_ON",
    "STANDING_NEAR",
    "WALKING_WITH",
    "FOLLOWING",
    "LOADING",
    "OPERATING",
    "FACING",
    "OTHER_NONE",
)
_LABEL_SYNONYMS: dict[str, set[str]] = {
    "person": {"person", "people", "pedestrian", "worker", "player", "student", "human", "individual", "figure", "someone", "subject"},
    "car": {"car", "sedan", "suv", "vehicle", "automobile", "coupe", "hatchback", "van"},
    "truck": {"truck", "van", "lorry", "pickup", "semi", "vehicle", "delivery"},
    "bus": {"bus", "coach", "shuttle", "transit", "vehicle"},
    "motorcycle": {"motorcycle", "motorbike", "scooter", "bike"},
    "bicycle": {"bicycle", "bike", "cyclist"},
    "chair": {"chair", "seat", "armchair", "stool", "bench", "sofa", "couch"},
    "suitcase": {"suitcase", "luggage", "bag", "box", "package", "crate", "carton"},
    "cardboard box": {"box", "cardboard", "carton", "package", "crate", "container", "pallet"},
    "stack of boxes": {"box", "boxes", "cardboard", "carton", "stack", "pallet", "package"},
    "bottle": {"bottle", "flask", "container", "jar", "drink"},
    "laptop": {"laptop", "computer", "notebook", "screen", "monitor"},
    "sports ball": {"ball", "basketball", "soccer", "football", "volleyball"},
    "potted plant": {"plant", "tree", "bush", "foliage", "leaves"},
    "handbag": {"bag", "handbag", "purse", "backpack", "tote"},
    "backpack": {"backpack", "bag", "pack", "rucksack"},
}


def _strip_json_fences(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _sanitize_short_field(text: str, *, max_words: int = 4, max_chars: int = 48) -> tuple[str, list[str]]:
    if not text:
        return "", []
    g = sanitize_and_guard_vlm_output(text, mode="crop", max_words=max_words, max_chars=max_chars)
    if not g["accepted"]:
        return "", list(g["sanitized_terms"])
    val = g["sanitized_text"].strip()
    if val.lower() in {"none", "n/a", "na", "nothing", "unknown", "null", "-"}:
        return "", list(g["sanitized_terms"])
    return val, list(g["sanitized_terms"])


def parse_entity_structured_response(
    raw_text: str,
    *,
    closed_actions: list[str] | tuple[str, ...] = DEFAULT_CLOSED_ACTIONS,
    max_words: int = 14,
    max_chars: int = 120,
) -> dict[str, Any]:
    """Parse structured entity JSON (or clean text fallback) with closed action vocabulary & guards."""
    raw_clean = " ".join((raw_text or "").replace("\r", " ").replace("\n", " ").split()).strip()
    if not raw_clean:
        return {
            "accepted": False,
            "raw_text": "",
            "sanitized_text": "",
            "object": "",
            "action": "other",
            "held_object": "",
            "clothing_color": "",
            "reject_reason": "empty",
            "sanitized_terms": [],
            "parsed_json": False,
        }
    if _has_repeated_token_loop(raw_clean):
        return {
            "accepted": False,
            "raw_text": raw_clean,
            "sanitized_text": "",
            "object": "",
            "action": "other",
            "held_object": "",
            "clothing_color": "",
            "reject_reason": "repeated_token_loop",
            "sanitized_terms": [],
            "parsed_json": False,
        }

    allowed_actions = [a.lower().strip() for a in closed_actions] or list(DEFAULT_CLOSED_ACTIONS)
    stripped = _strip_json_fences(raw_clean)
    parsed_dict: dict[str, Any] | None = None
    m_obj = re.search(r"\{.*\}", stripped)
    if m_obj:
        try:
            cand = json.loads(m_obj.group(0))
            if isinstance(cand, dict):
                parsed_dict = cand
        except ValueError:
            parsed_dict = None

    all_terms: list[str] = []
    if parsed_dict is not None:
        obj_val, t1 = _sanitize_short_field(str(parsed_dict.get("object", "")), max_words=5, max_chars=48)
        raw_act = str(parsed_dict.get("action", "other")).strip().lower()
        act_val = raw_act if raw_act in allowed_actions else "other"
        held_val, t2 = _sanitize_short_field(str(parsed_dict.get("held_object", "")), max_words=3, max_chars=36)
        col_val, t3 = _sanitize_short_field(str(parsed_dict.get("clothing_color", "")), max_words=3, max_chars=32)
        all_terms = sorted(set(t1 + t2 + t3))
        parts = [p for p in (obj_val, act_val if act_val != "other" or not obj_val else "") if p]
        if act_val != "other" and obj_val:
            parts = [f"{obj_val} ({act_val})"]
        elif obj_val:
            parts = [obj_val]
        if held_val:
            parts.append(f"holding {held_val}")
        if col_val:
            parts.append(f"{col_val} clothing")
        summary = ", ".join(parts).strip()
        if not summary:
            return {
                "accepted": False,
                "raw_text": raw_clean,
                "sanitized_text": "",
                "object": "",
                "action": "other",
                "held_object": "",
                "clothing_color": "",
                "reject_reason": "empty_after_sanitize",
                "sanitized_terms": all_terms,
                "parsed_json": True,
            }
        return {
            "accepted": True,
            "raw_text": raw_clean,
            "sanitized_text": summary,
            "object": obj_val,
            "action": act_val,
            "held_object": held_val,
            "clothing_color": col_val,
            "reject_reason": "",
            "sanitized_terms": all_terms,
            "parsed_json": True,
        }

    # Plain-text extraction when a small VLM outputs concise prose instead of JSON braces
    guard = sanitize_and_guard_vlm_output(raw_clean, mode="crop", max_words=max_words, max_chars=max_chars)
    if not guard["accepted"]:
        return {
            "accepted": False,
            "raw_text": raw_clean,
            "sanitized_text": "",
            "object": "",
            "action": "other",
            "held_object": "",
            "clothing_color": "",
            "reject_reason": guard["reject_reason"],
            "sanitized_terms": guard["sanitized_terms"],
            "parsed_json": False,
        }
    stext = guard["sanitized_text"]
    low = stext.lower()
    action_aliases = {
        "parked": "stationary",
        "still": "stationary",
        "standing": "standing",
        "stands": "standing",
        "walking": "walking",
        "walks": "walking",
        "sitting": "sitting",
        "seated": "sitting",
        "sits": "sitting",
        "carrying": "carrying",
        "carries": "carrying",
        "holding": "holding",
        "holds": "holding",
        "pushing": "pushing",
        "pushes": "pushing",
        "driving": "driving",
        "drives": "driving",
    }
    inferred_act = next((a for a in allowed_actions if a != "other" and re.search(rf"\b{re.escape(a)}\b", low)), "")
    if not inferred_act:
        for kw, canon in action_aliases.items():
            if canon in allowed_actions and re.search(rf"\b{re.escape(kw)}\b", low):
                inferred_act = canon
                break
    inferred_act = inferred_act or "other"

    held_val = ""
    m_held = re.search(r"\b(?:holding|carrying)\s+(?:a|an|the)?\s*([a-z0-9][a-z0-9 -]{1,24})", low)
    if m_held:
        held_cand = re.split(r"[.,;]|\b(?:wearing|near|in|on|at)\b", m_held.group(1))[0].strip()
        if held_cand and held_cand not in {"nothing", "none", "object", "item"}:
            held_val = " ".join(held_cand.split()[:3])

    col_val = ""
    m_col = re.search(
        r"\b(black|white|red|blue|green|yellow|orange|gray|grey|dark|brown|pink|purple)\s+(?:jacket|shirt|coat|hoodie|top|pants|jeans|dress|sweater|clothing)\b",
        low,
    )
    if m_col:
        col_val = m_col.group(1)

    cleaned_obj = re.sub(
        r"^(?:the\s+(?:image|photo)\s+shows\s+(?:a|an|the)?|the\s+main\s+object\s+is\s+(?:a|an|the)?|there\s+is\s+(?:a|an|the)?|this\s+is\s+(?:a|an|the)?|a|an|the)\s+",
        "",
        stext,
        flags=re.IGNORECASE,
    ).strip()
    obj_short = " ".join(cleaned_obj.split()[:5]).rstrip(".,;:")
    return {
        "accepted": True,
        "raw_text": raw_clean,
        "sanitized_text": stext,
        "object": obj_short,
        "action": inferred_act,
        "held_object": held_val,
        "clothing_color": col_val,
        "reject_reason": "",
        "sanitized_terms": guard["sanitized_terms"],
        "parsed_json": False,
    }


def check_entity_label_disagreement(detector_label: str, vlm_object: str) -> bool:
    """Return True when VLM object text conflicts cleanly with the system detector/SigLIP label."""
    if not (vlm_object or "").strip():
        return False
    base = re.sub(r"-\d+$", "", (detector_label or "").strip().lower()).replace("_", " ")
    if not base or base == "object (unidentified)":
        return False
    v_tokens = set(re.findall(r"[a-z]+", vlm_object.lower()))
    if not v_tokens:
        return False
    expected = _LABEL_SYNONYMS.get(base, set(re.findall(r"[a-z]+", base)))
    return not bool(v_tokens & expected)


def select_keyframes_and_scene_changes(sampled_frames: list[Any], max_keyframes: int = 8) -> list[Any]:
    """Select evenly spaced keyframes combined with scene-change luminance peaks up to max_keyframes."""
    from services.inference_worker.domain_classifier import sample_evenly_spaced

    n = len(sampled_frames)
    if n <= max_keyframes:
        return list(sampled_frames)
    even = sample_evenly_spaced(sampled_frames, max_items=max(2, max_keyframes // 2))
    chosen_idxs = {sampled_frames.index(sf) for sf in even}

    # Add top L1 gray-thumbnail frame difference peaks cleanly
    diffs: list[tuple[float, int]] = []
    prev_small = None
    for idx, sf in enumerate(sampled_frames):
        small = cv2.resize(cv2.cvtColor(sf.image_bgr, cv2.COLOR_BGR2GRAY), (64, 36))
        if prev_small is not None:
            mad = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
            diffs.append((mad, idx))
        prev_small = small
    diffs.sort(key=lambda x: x[0], reverse=True)
    for _score, idx in diffs:
        if len(chosen_idxs) >= max_keyframes:
            break
        if all(abs(idx - existing) >= max(2, n // (max_keyframes * 2)) for existing in chosen_idxs):
            chosen_idxs.add(idx)

    # Fill any remaining budget evenly if scene-change separation left slots
    if len(chosen_idxs) < max_keyframes:
        for sf in sample_evenly_spaced(sampled_frames, max_items=max_keyframes):
            chosen_idxs.add(sampled_frames.index(sf))
            if len(chosen_idxs) >= max_keyframes:
                break
    return [sampled_frames[i] for i in sorted(chosen_idxs)[:max_keyframes]]


def _draw_labeled_boxes_for_relation(
    frame_bgr: np.ndarray,
    frame_entities: list[dict[str, Any]],
) -> np.ndarray:
    """Draw tracked boxes and ID labels over a head-blurred copy so VLM sees exact allowed IDs."""
    person_boxes = [e["bbox_norm"] for e in frame_entities if str(e.get("label", "")).lower() == "person"]
    img = blur_person_heads_in_frame(frame_bgr, person_boxes)
    fh, fw = img.shape[:2]
    for ent in frame_entities:
        box = ent.get("bbox_norm") or []
        if len(box) != 4:
            continue
        x1 = max(0, min(fw - 1, int(box[0] * fw)))
        y1 = max(0, min(fh - 1, int(box[1] * fh)))
        x2 = max(x1 + 2, min(fw, int(box[2] * fw)))
        y2 = max(y1 + 2, min(fh, int(box[3] * fh)))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(
            img,
            str(ent["track_id"]),
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            2,
        )
    return img


def parse_relation_json_response(
    raw_text: str,
    *,
    allowed_ids: set[str],
    closed_relations: list[str] | tuple[str, ...] = DEFAULT_CLOSED_RELATIONS,
) -> dict[str, Any]:
    """Strictly parse and validate closed-vocabulary VLM JSON relation proposals."""
    stripped = _strip_json_fences(raw_text)
    if not stripped:
        return {"parsed_ok": False, "accepted": [], "rejected": [{"reason": "empty", "raw": ""}]}

    parsed_payload: Any = None
    # Try direct load, array substring, or object substring
    for candidate in (
        stripped,
        *(m.group(0) for m in [re.search(r"\[.*\]", stripped, flags=re.DOTALL)] if m),
        *(m.group(0) for m in [re.search(r"\{.*\}", stripped, flags=re.DOTALL)] if m),
    ):
        try:
            parsed_payload = json.loads(candidate)
            break
        except ValueError:
            continue

    if parsed_payload is None:
        return {
            "parsed_ok": False,
            "accepted": [],
            "rejected": [{"reason": "unparseable_json", "raw": stripped[:160]}],
        }

    if isinstance(parsed_payload, dict):
        items = parsed_payload.get("relations", parsed_payload.get("edges", [parsed_payload]))
    elif isinstance(parsed_payload, list):
        items = parsed_payload
    else:
        return {
            "parsed_ok": False,
            "accepted": [],
            "rejected": [{"reason": "unparseable_type", "raw": stripped[:160]}],
        }

    allowed_rel_set = {str(r).strip().upper() for r in closed_relations}
    id_lookup = {aid.lower(): aid for aid in allowed_ids}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for entry in items:
        if not isinstance(entry, dict):
            rejected.append({"reason": "invalid_entry_type", "entry": str(entry)[:80]})
            continue
        src_raw = str(entry.get("src", "")).strip()
        dst_raw = str(entry.get("dst", "")).strip()
        rel_raw = str(entry.get("relation", "")).strip().upper()
        claim_raw = str(entry.get("claim", "")).strip()

        src_id = id_lookup.get(src_raw.lower())
        dst_id = id_lookup.get(dst_raw.lower())
        if not src_id or not dst_id:
            rejected.append({"reason": "unknown_track_id", "src": src_raw, "dst": dst_raw, "relation": rel_raw})
            continue
        if src_id == dst_id:
            rejected.append({"reason": "self_edge", "src": src_id, "dst": dst_id, "relation": rel_raw})
            continue
        if rel_raw not in allowed_rel_set:
            rejected.append({"reason": "unknown_relation", "src": src_id, "dst": dst_id, "relation": rel_raw})
            continue
        if rel_raw == "OTHER_NONE":
            rejected.append({"reason": "other_none", "src": src_id, "dst": dst_id})
            continue

        claim_guard = sanitize_and_guard_vlm_output(
            claim_raw or f"{src_id} {rel_raw.lower().replace('_', ' ')} {dst_id}",
            mode="crop",
            max_words=12,
            max_chars=120,
        )
        claim_txt = (
            claim_guard["sanitized_text"]
            if claim_guard["accepted"]
            else f"{src_id} {rel_raw.lower().replace('_', ' ')} {dst_id}"
        )
        accepted.append({"src": src_id, "relation": rel_raw, "dst": dst_id, "claim": claim_txt})

    return {"parsed_ok": True, "accepted": accepted, "rejected": rejected}


def verify_vlm_edge_geometry(
    src_box: list[float] | None,
    dst_box: list[float] | None,
    *,
    max_edge_gap: float = 0.14,
    max_center_dist: float = 0.28,
) -> tuple[bool, str, float]:
    """Rule-based verification comparing box proximity/overlap in the cited frame."""
    if not src_box or not dst_box or len(src_box) != 4 or len(dst_box) != 4:
        return False, "missing_frame_boxes", 1.0

    ax1, ay1, ax2, ay2 = [float(v) for v in src_box]
    bx1, by1, bx2, by2 = [float(v) for v in dst_box]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    iou = inter / (area_a + area_b - inter + 1e-6)

    dx_gap = max(0.0, bx1 - ax2, ax1 - bx2)
    dy_gap = max(0.0, by1 - ay2, ay1 - by2)
    edge_gap = math.hypot(dx_gap, dy_gap)
    center_dist = math.hypot(((ax1 + ax2) - (bx1 + bx2)) * 0.5, ((ay1 + ay2) - (by1 + by2)) * 0.5)
    consistent = (iou > 0.0) or (edge_gap <= max_edge_gap) or (center_dist <= max_center_dist)
    detail = f"edge_gap={edge_gap:.3f}, center_dist={center_dist:.3f}, iou={iou:.3f} (thresholds: gap<={max_edge_gap}, dist<={max_center_dist})"
    return consistent, detail, round(edge_gap, 4)


def _fmt_mm_ss(sec: float) -> str:
    s = max(0, round(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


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
    max_relation_frames: int = 4,
    time_budget_s: float = 180.0,
    run_id: str = "",
    feed_id: str = "",
    site_id: str = "",
    clip_uri: str = "clip://local",
    video_start_ts: datetime | None = None,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Run budgeted sequential VLM passes (entity crop, keyframe narrative, closed-vocab relations)."""
    from services.inference_worker.crop_relabeler import _blur_faces_in_crop

    if not vlm_enabled:
        return {
            "enabled": False,
            "status": "off",
            "status_label": "VLM: off",
            "model_name": DEFAULT_VLM_MODEL_LABEL,
            "keyframes": [],
            "entities": {},
            "proposed_relations": [],
            "rejected_relations": [],
            "proposed_edges": [],
            "budget_exhausted": False,
            "time_budget_s": float(time_budget_s),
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
            "proposed_relations": [],
            "rejected_relations": [],
            "proposed_edges": [],
            "budget_exhausted": False,
            "time_budget_s": float(time_budget_s),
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
            "proposed_relations": [],
            "rejected_relations": [],
            "proposed_edges": [],
            "budget_exhausted": False,
            "time_budget_s": float(time_budget_s),
            "total_latency_ms": 0.0,
        }

    prompts = load_vlm_prompts(prompts_path)
    kf_spec = prompts.get("keyframe_scene_caption", {})
    crop_spec = prompts.get("entity_crop_brief", {})
    rel_spec = prompts.get("relation_frame_json", {})
    model_label = health.model_name or DEFAULT_VLM_MODEL_LABEL

    closed_actions = list(crop_spec.get("closed_actions") or DEFAULT_CLOSED_ACTIONS)
    closed_relations = list(rel_spec.get("closed_relations") or DEFAULT_CLOSED_RELATIONS)

    person_boxes_by_frame: dict[int, list[list[float]]] = {}
    boxes_by_frame_track: dict[int, list[dict[str, Any]]] = {}
    for trk in tracks:
        tid = str(getattr(trk, "track_id", ""))
        lbl = str(getattr(trk, "label", ""))
        for pt in getattr(trk, "trajectory", []) or []:
            fidx = int(pt.get("frame_index", -1))
            box = pt.get("bbox_norm")
            if fidx >= 0 and isinstance(box, list) and len(box) == 4:
                boxes_by_frame_track.setdefault(fidx, []).append({"track_id": tid, "label": lbl, "bbox_norm": box})
                if lbl.lower() == "person":
                    person_boxes_by_frame.setdefault(fidx, []).append(box)

    fallback_person_boxes = [
        trk.best_bbox_norm for trk in tracks if str(getattr(trk, "label", "")).lower() == "person" and trk.best_bbox_norm
    ]
    all_pboxes = fallback_person_boxes

    # Plan candidate sets upfront so progress reports exact "VLM step: i of n"
    ranked_tracks: list[Any] = []
    if tracks and crop_spec:
        def _track_priority(t: Any) -> float:
            b = getattr(t, "best_bbox_norm", None) or [0.0, 0.0, 0.0, 0.0]
            area = max(0.01, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
            return float(getattr(t, "frame_count", 1)) * (1.0 + 4.0 * area)

        candidates = [
            t
            for t in sorted(tracks, key=_track_priority, reverse=True)
            if (rec_by_id.get(str(t.track_id)) is not None and rec_by_id[str(t.track_id)].best_image_bgr is not None and t.best_bbox_norm)
        ]
        ranked_tracks = candidates[: max(0, int(max_crops))]

    kf_samples = select_keyframes_and_scene_changes(sampled_frames, max_keyframes=max(1, int(max_keyframes))) if (sampled_frames and kf_spec) else []

    rel_candidates: list[tuple[Any, list[dict[str, Any]]]] = []
    if rel_spec and sampled_frames:
        multi_frames = [
            sf
            for sf in sampled_frames
            if len(boxes_by_frame_track.get(int(sf.frame_index), [])) >= 2
        ]
        rel_samples = select_keyframes_and_scene_changes(multi_frames, max_keyframes=max(1, int(max_relation_frames))) if multi_frames else []
        for sf in rel_samples:
            f_ents = boxes_by_frame_track.get(int(sf.frame_index), [])[:8]
            if len(f_ents) >= 2:
                rel_candidates.append((sf, f_ents))

    n_total = len(ranked_tracks) + len(kf_samples) + len(rel_candidates)
    step_idx = 0
    stage_t0 = time.perf_counter()
    budget_exhausted = False
    total_latency_ms = 0.0

    def _emit_step(kind: str) -> None:
        nonlocal step_idx
        step_idx += 1
        if progress_cb is not None and n_total > 0:
            pct = 86 + min(7, int(7 * step_idx / max(1, n_total)))
            progress_cb(pct, f"VLM step: {step_idx} of {n_total} ({kind})")

    def _budget_remaining() -> bool:
        return (time.perf_counter() - stage_t0) < float(time_budget_s)

    # Pass (a): Sequential Entity Crop Pass (structured action, object, held_object, color)
    entities_out: dict[str, dict[str, Any]] = {}
    for trk in ranked_tracks:
        tid = str(trk.track_id)
        if not _budget_remaining():
            budget_exhausted = True
            entities_out[tid] = {
                "track_id": tid,
                "detector_label": str(trk.label),
                "prompt_id": str(crop_spec["id"]),
                "model_name": model_label,
                "badge_label": f"VLM-described ({model_label})",
                "status": "not_processed",
                "raw_text": "",
                "sanitized_text": "",
                "object": "",
                "action": "other",
                "held_object": "",
                "clothing_color": "",
                "disagrees": False,
                "reject_reason": "not processed (time budget exhausted)",
                "sanitized_terms": [],
                "latency_ms": 0.0,
            }
            continue

        _emit_step(f"entity {tid}")
        rec = rec_by_id[tid]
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
            total_latency_ms += float(res["latency_ms"])
            parsed = parse_entity_structured_response(
                res["raw_text"],
                closed_actions=closed_actions,
                max_words=int(crop_spec.get("max_words", 14)),
                max_chars=int(crop_spec.get("max_chars", 120)),
            )
            disagrees = check_entity_label_disagreement(str(trk.label), parsed["object"]) if parsed["accepted"] else False
            entities_out[tid] = {
                "track_id": tid,
                "detector_label": str(trk.label),
                "prompt_id": str(crop_spec["id"]),
                "model_name": model_label,
                "badge_label": f"VLM-described ({model_label})",
                "status": "ok" if parsed["accepted"] else "rejected",
                "raw_text": parsed["raw_text"],
                "sanitized_text": parsed["sanitized_text"],
                "object": parsed["object"],
                "action": parsed["action"],
                "held_object": parsed["held_object"],
                "clothing_color": parsed["clothing_color"],
                "disagrees": disagrees,
                "reject_reason": parsed["reject_reason"],
                "sanitized_terms": parsed["sanitized_terms"],
                "latency_ms": res["latency_ms"],
            }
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
                "object": "",
                "action": "other",
                "held_object": "",
                "clothing_color": "",
                "disagrees": False,
                "reject_reason": f"VLM failed for this item: {exc}",
                "sanitized_terms": [],
                "latency_ms": 0.0,
            }

    # Pass (b): Keyframe Narrative Pass (evenly spaced + scene changes)
    keyframes_out: list[dict[str, Any]] = []
    t0_fidx = int(sampled_frames[0].frame_index) if sampled_frames else 0
    for sf in kf_samples:
        fidx = int(sf.frame_index)
        t_sec = round(max(0.0, (fidx - t0_fidx) / max(fps_src, 1e-3)), 2)
        if not _budget_remaining():
            budget_exhausted = True
            keyframes_out.append({
                "frame_index": fidx,
                "t_sec": t_sec,
                "prompt_id": str(kf_spec["id"]),
                "model_name": model_label,
                "badge_label": f"VLM-described ({model_label})",
                "status": "not_processed",
                "raw_text": "",
                "sanitized_text": "",
                "reject_reason": "not processed (time budget exhausted)",
                "sanitized_terms": [],
                "latency_ms": 0.0,
            })
            continue

        _emit_step(f"keyframe {_fmt_mm_ss(t_sec)}")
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
            keyframes_out.append({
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
            })
        except LocalVlmError as exc:
            keyframes_out.append({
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
            })

    # Pass (c): Relationship Proposal Pass on Labeled-Box Keyframes
    node_id_by_track: dict[str, str] = {}
    if nodes:
        for nd in nodes:
            if getattr(nd, "node_kind", "") == "Entity" and getattr(nd, "track_id", None):
                node_id_by_track[str(nd.track_id)] = str(nd.node_id)

    raw_relation_proposals: list[dict[str, Any]] = []
    rejected_relations: list[dict[str, Any]] = []
    for sf, f_ents in rel_candidates:
        fidx = int(sf.frame_index)
        t_sec = round(max(0.0, (fidx - t0_fidx) / max(fps_src, 1e-3)), 2)
        if not _budget_remaining():
            budget_exhausted = True
            rejected_relations.append({
                "frame_index": fidx,
                "t_sec": t_sec,
                "reason": "not processed (time budget exhausted)",
            })
            continue

        _emit_step(f"relations {_fmt_mm_ss(t_sec)}")
        labeled_img = _draw_labeled_boxes_for_relation(sf.image_bgr, f_ents)
        allowed_ids = {str(e["track_id"]) for e in f_ents}
        box_lookup = {str(e["track_id"]): e["bbox_norm"] for e in f_ents}
        prompt_txt = str(rel_spec["text"]).replace("{allowed_ids}", ", ".join(sorted(allowed_ids)))
        try:
            res = client.complete_image(
                labeled_img,
                prompt_text=prompt_txt,
                max_tokens=int(rel_spec["max_tokens"]),
                model_name=model_label,
            )
            total_latency_ms += float(res["latency_ms"])
            parsed_rels = parse_relation_json_response(
                res["raw_text"],
                allowed_ids=allowed_ids,
                closed_relations=closed_relations,
            )
            for rej in parsed_rels["rejected"]:
                rejected_relations.append({"frame_index": fidx, "t_sec": t_sec, **rej})
            for acc in parsed_rels["accepted"]:
                src_box = box_lookup.get(acc["src"])
                dst_box = box_lookup.get(acc["dst"])
                consistent, vdetail, gap_val = verify_vlm_edge_geometry(src_box, dst_box)
                raw_relation_proposals.append({
                    "frame_index": fidx,
                    "t_sec": t_sec,
                    "mm_ss": _fmt_mm_ss(t_sec),
                    "src_track_id": acc["src"],
                    "dst_track_id": acc["dst"],
                    "relation": acc["relation"],
                    "claim": acc["claim"],
                    "geometry_consistent": consistent,
                    "verification_detail": vdetail,
                    "edge_gap": gap_val,
                    "latency_ms": res["latency_ms"],
                })
        except LocalVlmError as exc:
            rejected_relations.append({
                "frame_index": fidx,
                "t_sec": t_sec,
                "reason": f"VLM failed for this item: {exc}",
            })

    # Merge multi-frame proposals by (src, relation, dst), computing deterministic system basis + rule confidence
    proposed_edges: list[GraphEdge] = []
    proposed_summary: list[dict[str, Any]] = []
    grouped_rels: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for prop in raw_relation_proposals:
        grouped_rels.setdefault((prop["src_track_id"], prop["relation"], prop["dst_track_id"]), []).append(prop)

    base_ts = video_start_ts or datetime.now(UTC)
    prompt_rel_id = str(rel_spec.get("id", "relation_frame_json"))
    for (src_tid, rel_name, dst_tid), hits in sorted(grouped_rels.items()):
        hits.sort(key=lambda h: h["t_sec"])
        any_consistent = any(bool(h["geometry_consistent"]) for h in hits)
        first_hit = hits[0]
        min_gap = min(float(h["edge_gap"]) for h in hits)
        support_frames = len({h["frame_index"] for h in hits})
        base_conf = 0.48 if any_consistent else 0.18
        rule_conf = round(min(0.85, base_conf + min(0.32, 0.16 * max(0, support_frames - 1))), 3)
        sys_basis = f"vlm:{model_label}:{prompt_rel_id}:frame@{first_hit['mm_ss']}"
        if support_frames > 1:
            sys_basis += f" (+{support_frames - 1} frame(s), consistent={any_consistent})"

        src_nid = node_id_by_track.get(src_tid, src_tid)
        dst_nid = node_id_by_track.get(dst_tid, dst_tid)
        eid_hash = hashlib.sha1(f"{run_id}|vlm|{src_nid}|{rel_name}|{dst_nid}".encode()).hexdigest()[:12]
        t_first = float(hits[0]["t_sec"])
        t_last = float(hits[-1]["t_sec"])

        edge = GraphEdge(
            edge_id=f"edge-vlm-{eid_hash}",
            run_id=run_id or None,
            src_id=src_nid,
            dst_id=dst_nid,
            rel_type=rel_name,
            relation=rel_name,
            t_start=base_ts + timedelta(seconds=t_first),
            t_end=base_ts + timedelta(seconds=t_last),
            duration_sec=round(max(0.1, t_last - t_first), 2),
            observation_count=len(hits),
            time_ranges=[[round(t_first, 2), round(max(t_first + 0.2, t_last), 2)]],
            min_distance=min_gap,
            confidence=rule_conf,
            observed_or_inferred="inferred",
            basis_type="semantic",
            basis=sys_basis,
            source_system=f"vlm:{model_label}",
            clip_uri=clip_uri or "clip://local",
            frame_offset_ms=max(0, round(t_first * 1000)),
            edge_source="vlm_proposed",
            claim=str(first_hit["claim"]),
            geometry_consistent=any_consistent,
            geometry_verification_detail=str(first_hit["verification_detail"]),
        )
        proposed_edges.append(edge)
        proposed_summary.append({
            "edge_id": edge.edge_id,
            "src_track_id": src_tid,
            "dst_track_id": dst_tid,
            "relation": rel_name,
            "claim": edge.claim,
            "basis": edge.basis,
            "confidence": edge.confidence,
            "geometry_consistent": any_consistent,
            "verification_detail": edge.geometry_verification_detail,
            "frame_index": first_hit["frame_index"],
            "t_sec": t_first,
            "supporting_frames": support_frames,
        })

    # Attach non-authoritative UI display fields to Entity node properties (NEVER overwrites class/label/basis)
    if nodes and entities_out:
        for nd in nodes:
            if getattr(nd, "node_kind", "") == "Entity" and getattr(nd, "track_id", "") in entities_out:
                e_vlm = entities_out[nd.track_id]
                if e_vlm["status"] == "ok" and e_vlm["sanitized_text"]:
                    nd.properties["vlm_badge_label"] = e_vlm["badge_label"]
                    nd.properties["vlm_description"] = e_vlm["sanitized_text"]
                    nd.properties["vlm_object"] = e_vlm.get("object", "")
                    nd.properties["vlm_action"] = e_vlm.get("action", "other")
                    nd.properties["vlm_held_object"] = e_vlm.get("held_object", "")
                    nd.properties["vlm_clothing_color"] = e_vlm.get("clothing_color", "")
                    nd.properties["vlm_disagrees"] = bool(e_vlm.get("disagrees", False))
                    nd.properties["vlm_latency_ms"] = e_vlm["latency_ms"]
                elif e_vlm["status"] in {"failed", "rejected", "not_processed"}:
                    nd.properties["vlm_badge_label"] = e_vlm["badge_label"]
                    nd.properties["vlm_status"] = e_vlm["status"]

    return {
        "enabled": True,
        "status": "budget_exhausted" if budget_exhausted else "ready",
        "status_label": (
            f"VLM: ready ({model_label}) · partial (time budget {int(time_budget_s)}s)"
            if budget_exhausted
            else health.status_label
        ),
        "model_name": model_label,
        "keyframes": keyframes_out,
        "entities": entities_out,
        "proposed_relations": proposed_summary,
        "rejected_relations": rejected_relations,
        "proposed_edges": proposed_edges,
        "budget_exhausted": budget_exhausted,
        "time_budget_s": float(time_budget_s),
        "total_latency_ms": round(total_latency_ms, 1),
    }
