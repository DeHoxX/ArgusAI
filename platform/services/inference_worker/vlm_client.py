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
from typing import Any

import cv2
import httpx
import numpy as np
from argus_common.config import validate_loopback_vlm_url

DEFAULT_VLM_MODEL_LABEL = "SmolVLM2-500M"
DEFAULT_MAX_IMAGE_EDGE = 640

# Protected-trait & emotion blocklist (matches contrib_cli ethics invariant)
_SENSITIVE_TERM_RE = re.compile(
    r"\b("
    r"male|female|man|woman|boy|girl|gentleman|lady|"
    r"elderly|teenager|child|toddler|infant|aged\s+\d+|"
    r"caucasian|african|asian|hispanic|latino|indian|arab|black|white|"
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
    if len(words) < 6:
        return False
    # 3+ identical consecutive words
    consec = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            consec += 1
            if consec >= 3:
                return True
        else:
            consec = 1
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
                        status_label="VLM: server unreachable",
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
                status_label="VLM: server unreachable",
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
