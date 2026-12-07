"""Configurable local-first VLM provider interface, hardware recommender, and resilient fallback."""

from __future__ import annotations

import base64
import json
import platform
import re
import shutil
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, ClassVar
from urllib.parse import urlparse

import httpx
import psutil
from argus_common.observability import get_logger

logger = get_logger("argus.vlm")


@dataclass
class HardwareVLMProfile:
    """Detected host compute specs and conservative local VLM recommendation."""

    cpu_desc: str
    physical_cores: int
    logical_cpus: int
    ram_total_gb: float
    ram_available_gb: float
    ollama_path: str | None
    llama_server_path: str | None
    ollama_running: bool
    ollama_models: list[str]
    recommended_model: str | None
    recommended_license_spdx: str | None
    recommended_min_free_gb: float
    fits_with_headroom: bool
    recommendation_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_BLOCKED_TRAIT_RE = re.compile(
    r"\b(?:caucasian|hispanic|latino|asian|african|indian|arab|race|ethnicity|ethnic|"
    r"male|female|man|woman|boy|girl|gender|elderly|teenager|middle-aged|"
    r"happy|sad|angry|furious|fearful|anxious|scared|nervous|smiling|crying|emotion)\b",
    flags=re.IGNORECASE,
)


def sanitize_vlm_text(text: str) -> str:
    """Enforce observable-only VLM output by neutralizing protected-trait, age, gender, or emotion terms."""
    cleaned = _BLOCKED_TRAIT_RE.sub("person", str(text or "")).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned[:280]


def blur_person_heads_jpeg(image_bgr: Any, bboxes_norm: list[list[float]] | None = None, *, max_dim: int = 640) -> bytes:
    """Blur upper head regions of detected people before JPEG encoding for local or cloud VLM calls."""
    import cv2

    img = image_bgr.copy()
    h, w = img.shape[:2]
    for bb in bboxes_norm or []:
        if len(bb) != 4:
            continue
        x1 = max(0, min(w - 1, int(bb[0] * w)))
        y1 = max(0, min(h - 1, int(bb[1] * h)))
        x2 = max(x1 + 2, min(w, int(bb[2] * w)))
        y2 = max(y1 + 2, min(h, int(bb[3] * h)))
        head_y2 = min(y2, y1 + max(8, int((y2 - y1) * 0.28)))
        roi = img[y1:head_y2, x1:x2]
        if roi.size > 0:
            k = max(9, (min(roi.shape[0], roi.shape[1]) // 2) | 1)
            img[y1:head_y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 10)
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok else b""


def probe_local_ollama_models(base_url: str = "http://127.0.0.1:11434") -> tuple[bool, list[str]]:
    """Probe local Ollama HTTP server for installed models without modifying system state."""
    root = base_url.rstrip("/")
    root = root.removesuffix("/v1")
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(f"{root}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            names = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
            return True, names
    except (httpx.HTTPError, ValueError):
        return False, []


def detect_hardware_and_recommend_vlm() -> HardwareVLMProfile:
    """Inspect CPU/RAM without modifying system state and recommend a VLM that fits with headroom."""
    vm = psutil.virtual_memory()
    total_gb = round(vm.total / (1024**3), 2)
    avail_gb = round(vm.available / (1024**3), 2)
    phys = psutil.cpu_count(logical=False) or 1
    logi = psutil.cpu_count(logical=True) or phys
    ollama_bin = shutil.which("ollama")
    llama_bin = shutil.which("llama-server")
    ollama_ok, ollama_models = probe_local_ollama_models()

    # Verified Apache-2.0 OpenAI-compatible local vision models:
    # - qwen2.5vl:3b (~3.2 GB Q4_K_M, needs ~6.0 GB free RAM)
    # - moondream:v2 (~1.7 GB weight, needs ~2.8 GB free RAM with context headroom)
    if total_gb >= 12.0 and avail_gb >= 6.0:
        rec_model: str | None = "qwen2.5vl:3b"
        min_free = 6.0
        fits = True
        reason = f"Host has {total_gb} GB total / {avail_gb} GB free RAM; qwen2.5vl:3b (Apache-2.0) fits with headroom."
    elif total_gb >= 7.5 and avail_gb >= 2.8:
        rec_model = "moondream:v2"
        min_free = 2.8
        fits = True
        reason = f"Host has {total_gb} GB total / {avail_gb} GB free RAM; moondream:v2 (Apache-2.0, ~1.7 GB) fits with headroom."
    else:
        rec_model = "moondream:v2"
        min_free = 2.8
        fits = False
        reason = (
            f"Only {avail_gb} GB RAM currently free ({total_gb} GB total); local moondream:v2 (~1.7 GB) requires "
            ">= 2.8 GB free RAM to run safely. Close heavy apps to free RAM, or configure an explicit cloud API key."
        )

    return HardwareVLMProfile(
        cpu_desc=platform.processor() or platform.machine(),
        physical_cores=phys,
        logical_cpus=logi,
        ram_total_gb=total_gb,
        ram_available_gb=avail_gb,
        ollama_path=ollama_bin,
        llama_server_path=llama_bin,
        ollama_running=ollama_ok,
        ollama_models=ollama_models,
        recommended_model=rec_model,
        recommended_license_spdx="Apache-2.0" if rec_model else None,
        recommended_min_free_gb=min_free,
        fits_with_headroom=fits,
        recommendation_reason=reason,
    )


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    """Best-effort parse of strict JSON or fenced JSON block from LLM response text."""
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class VLMProvider(ABC):
    """Abstract interface for Tier 2 VLM, Site Profiler, and NL Query calls."""

    model_id: str

    def status(self) -> dict[str, Any]:
        """Return machine-readable status metadata for API/UI flags."""
        return {
            "mode": "mock",
            "model_id": self.model_id,
            "endpoint": "in-process",
            "healthy": True,
            "fallback_active": False,
            "last_latency_ms": 0.0,
            "reason": "MockVLMProvider",
        }

    def health_check(self) -> tuple[bool, float, str]:
        """Check provider availability and return (healthy, latency_ms, detail)."""
        return True, 0.0, "ok"

    @abstractmethod
    def classify_site_feed(
        self,
        feed_name: str,
        available_industries: list[dict[str, Any]],
        frame_jpegs: list[bytes],
    ) -> dict[str, Any]:
        """Infer industry_id, feed_type, confidence, and reasoning."""

    @abstractmethod
    def verify_incident(
        self,
        prompt_text: str,
        frame_jpegs: list[bytes],
        trigger_event_type: str,
        trigger_confidence: float,
    ) -> dict[str, Any]:
        """Verify a triggered Tier 1 incident clip."""

    def answer_nl_query(
        self,
        question: str,
        detections: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        graph_edges: list[dict[str, Any]],
    ) -> str:
        """Synthesize a grounded answer from cited detections, predictions, and graph edges."""
        del question, detections, predictions, graph_edges
        return ""

    def describe_scene_keyframe(
        self,
        frame_jpeg: bytes,
        timestamp_sec: float,
        feed_name: str,
    ) -> dict[str, Any] | None:
        """Describe observable scene context from a face-blurred keyframe."""
        del frame_jpeg, timestamp_sec, feed_name
        return None

    def describe_entity_crop(
        self,
        crop_jpeg_blurred: bytes,
        label: str,
        track_id: str,
        time_range_sec: str,
    ) -> dict[str, Any] | None:
        """Describe observable clothing/objects/action from a face-blurred entity crop."""
        del crop_jpeg_blurred, label, track_id, time_range_sec
        return None

    def unload_model(self) -> None:
        """Best-effort hook to unload local VLM weights from RAM after sequential jobs."""
        return


class DisabledVLMProvider(VLMProvider):
    """Explicit no-VLM provider used by default analysis-only mode (no mock or stub invention)."""

    model_id = "none"

    def status(self) -> dict[str, Any]:
        return {
            "mode": "none",
            "configured_mode": "none",
            "model_id": "none",
            "reason": "No VLM configured; running pure ONNX detector + tracker + geometry.",
        }

    def classify_site_feed(
        self, feed_name: str, available_industries: list[dict[str, Any]], frame_jpegs: list[bytes]
    ) -> dict[str, Any]:
        del feed_name, available_industries, frame_jpegs
        return {"industry_id": "none", "feed_type": "none", "feed_type_confidence": 0.0, "confidence": 0.0, "reasoning": "No VLM active."}

    def verify_incident(
        self, prompt_text: str, frame_jpegs: list[bytes], trigger_event_type: str, trigger_confidence: float
    ) -> dict[str, Any]:
        del prompt_text, frame_jpegs, trigger_event_type, trigger_confidence
        return {"confirmed": False, "verification_status": "no VLM", "claim_kind": "detection", "confidence": 0.0, "observed_summary": "No VLM active.", "observable_indicators": []}

    def answer_nl_query(
        self, question: str, detections: list[dict[str, Any]], predictions: list[dict[str, Any]], graph_edges: list[dict[str, Any]]
    ) -> str:
        del predictions
        return f"Query '{question}': {len(graph_edges)} relationship edge(s) and {len(detections)} record(s) matched from geometry & tracker data (no VLM)."


class MockVLMProvider(VLMProvider):
    """Deterministic CPU stub behind the real VLMProvider interface."""

    def __init__(self, model_id: str = "mock-vlm-phase1") -> None:
        self.model_id = model_id

    def classify_site_feed(
        self,
        feed_name: str,
        available_industries: list[dict[str, Any]],
        frame_jpegs: list[bytes],
    ) -> dict[str, Any]:
        del available_industries
        name_l = feed_name.lower()
        if not frame_jpegs and "unknown" in name_l:
            return {
                "industry_id": "generic-fallback",
                "feed_type": "unknown",
                "feed_type_confidence": 0.35,
                "confidence": 0.35,
                "reasoning": "MockVLM: insufficient visual signal; falling back to generic safe agents.",
            }
        if any(k in name_l for k in ("dock", "warehouse", "forklift", "aisle", "pallet")):
            return {
                "industry_id": "warehousing-logistics",
                "feed_type": "loading-dock" if "dock" in name_l else "warehouse-aisle",
                "feed_type_confidence": 0.88,
                "confidence": 0.89,
                "reasoning": "MockVLM: detected warehouse loading-dock/aisle cues and industrial geometry.",
            }
        if any(k in name_l for k in ("retail", "shop", "checkout")):
            return {
                "industry_id": "retail",
                "feed_type": "retail-aisle",
                "feed_type_confidence": 0.82,
                "confidence": 0.83,
                "reasoning": "MockVLM: retail store aisle and queue indicators observed.",
            }
        return {
            "industry_id": "generic-fallback",
            "feed_type": "general-zone",
            "feed_type_confidence": 0.55,
            "confidence": 0.55,
            "reasoning": "MockVLM: low domain certainty; defaulting to generic-fallback.",
        }

    def verify_incident(
        self,
        prompt_text: str,
        frame_jpegs: list[bytes],
        trigger_event_type: str,
        trigger_confidence: float,
    ) -> dict[str, Any]:
        del prompt_text
        return {
            "confirmed": False,
            "verification_status": "unverified (mock VLM)",
            "claim_kind": "detection",
            "confidence": round(min(0.85, max(trigger_confidence, 0.50)), 3),
            "observed_summary": (
                f"unverified (mock VLM): {trigger_event_type} observed across {len(frame_jpegs)} keyframe(s); "
                "real vision-language verification is offline."
            ),
            "observable_indicators": [trigger_event_type],
        }

    def answer_nl_query(
        self,
        question: str,
        detections: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        graph_edges: list[dict[str, Any]],
    ) -> str:
        parts = [
            f"Query '{question}': matched {len(detections)} observed detection(s) and {len(graph_edges)} graph relationship(s)."
        ]
        if detections:
            top = detections[0]
            parts.append(
                f"Top detection: {top['event_type']} on {top['feed_id']} (event_id={top['event_id']}, conf={top['confidence']})."
            )
        if predictions:
            parts.append(
                f"[PREDICTION — Unverified Forecast]: {len(predictions)} predicted event(s) kept separate from observed detections."
            )
        return " ".join(parts)


class HttpVLMProvider(VLMProvider):
    """Local-first OpenAI-compatible HTTP VLM client (Ollama/llama.cpp; cloud URLs blocked unless opted in)."""

    LOCAL_HOSTS: ClassVar[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})

    def __init__(
        self,
        endpoint: str,
        model_id: str = "moondream:v2",
        allow_cloud_vlm: bool = False,
        api_key: str = "",
        timeout_sec: float = 20.0,
        is_cloud: bool | None = None,
    ) -> None:
        parsed = urlparse(endpoint)
        host = (parsed.hostname or "").lower()
        if host not in self.LOCAL_HOSTS and not allow_cloud_vlm:
            raise PermissionError(
                f"Cloud VLM endpoint '{endpoint}' blocked because ARGUS_ALLOW_CLOUD_VLM=false."
            )
        self.endpoint = endpoint.rstrip("/")
        self.model_id = model_id
        self.allow_cloud_vlm = allow_cloud_vlm
        self.is_local = (not is_cloud) if is_cloud is not None else (host in self.LOCAL_HOSTS and not allow_cloud_vlm)
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.last_latency_ms = 0.0

    def status(self) -> dict[str, Any]:
        ok, lat, detail = self.health_check()
        return {
            "mode": "real" if ok else "none",
            "model_id": self.model_id if ok else "none",
            "configured_model": self.model_id,
            "is_cloud": not self.is_local,
            "endpoint": self.endpoint,
            "healthy": ok,
            "fallback_active": not ok,
            "last_latency_ms": lat,
            "reason": detail,
        }

    def health_check(self) -> tuple[bool, float, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.perf_counter()
        if not self.is_local and not (self.allow_cloud_vlm and self.api_key.strip()):
            return False, 0.0, "Cloud VLM requires explicit opt-in and a valid API key."
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{self.endpoint}/models", headers=headers)
                resp.raise_for_status()
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_latency_ms = lat
            return True, lat, f"Connected to {self.endpoint}"
        except (httpx.HTTPError, ValueError) as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_latency_ms = lat
            return False, lat, f"Endpoint unavailable: {exc}"

    def _chat(self, prompt_text: str, frame_jpegs: list[bytes]) -> str:
        if self.is_local:
            avail_gb = psutil.virtual_memory().available / (1024**3)
            min_gb = 2.6 if "3b" in self.model_id.lower() else 1.5
            if avail_gb < min_gb:
                raise RuntimeError(
                    f"Insufficient free RAM ({avail_gb:.2f} GB free, need >= {min_gb:.1f} GB) to load {self.model_id}."
                )
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for jpg in frame_jpegs[:4]:
            if not jpg:
                continue
            b64 = base64.b64encode(jpg).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        payload = {
            "model": self.model_id,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": content}],
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.endpoint}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if body.get("choices"):
            msg = body["choices"][0].get("message", {})
            return str(msg.get("content", ""))
        return json.dumps(body)

    def unload_model(self) -> None:
        """Ask local Ollama runtime to unload model weights immediately after sequential VLM jobs."""
        if not self.is_local:
            return
        root = self.endpoint.removesuffix("/v1")
        try:
            with httpx.Client(timeout=1.5) as client:
                client.post(f"{root}/api/generate", json={"model": self.model_id, "keep_alive": 0})
        except (httpx.HTTPError, ValueError):
            pass

    def describe_scene_keyframe(
        self,
        frame_jpeg: bytes,
        timestamp_sec: float,
        feed_name: str,
    ) -> dict[str, Any] | None:
        prompt = (
            f"Describe only observable scene details in this video frame from '{feed_name}' at t={timestamp_sec:.1f}s. "
            "Do NOT guess or mention any person's identity, name, race, ethnicity, age, gender, or emotion. "
            "Faces are blurred. Respond strictly in JSON: "
            "{\"caption\": \"short plain description\", \"confidence\": 0.0-1.0}."
        )
        raw = self._chat(prompt, [frame_jpeg])
        parsed = _extract_json_dict(raw)
        if parsed and parsed.get("caption"):
            return {
                "timestamp_sec": round(timestamp_sec, 2),
                "caption": sanitize_vlm_text(str(parsed["caption"])),
                "confidence": round(min(1.0, max(0.0, float(parsed.get("confidence", 0.75)))), 3),
                "model_id": self.model_id,
            }
        text = sanitize_vlm_text(raw)
        return (
            {
                "timestamp_sec": round(timestamp_sec, 2),
                "caption": text,
                "confidence": 0.65,
                "model_id": self.model_id,
            }
            if text
            else None
        )

    def describe_entity_crop(
        self,
        crop_jpeg_blurred: bytes,
        label: str,
        track_id: str,
        time_range_sec: str,
    ) -> dict[str, Any] | None:
        prompt = (
            f"Inspect this privacy-blurred crop for tracked {label} '{track_id}' ({time_range_sec}). "
            "Describe ONLY observable attributes (clothing colors/type, objects carried, vehicle color/type) and plain action "
            "(walking, standing, entering vehicle, carrying object, stationary). "
            "STRICT GUARDRAIL: Do NOT mention identity, name, race, ethnicity, age, gender, or emotion. "
            "Respond strictly in JSON: "
            "{\"description\": \"...\", \"action_label\": \"walking|standing|...\", "
            "\"relationships\": [{\"target_hint\": \"bag|car|...\", \"rel_type\": \"CARRYING|OPENING_DOOR|NEAR\", \"confidence\": 0.0-1.0}], "
            "\"confidence\": 0.0-1.0}."
        )
        raw = self._chat(prompt, [crop_jpeg_blurred])
        parsed = _extract_json_dict(raw)
        if parsed:
            rels = []
            for r in parsed.get("relationships", []) or []:
                if isinstance(r, dict) and r.get("rel_type"):
                    rels.append(
                        {
                            "target_hint": sanitize_vlm_text(str(r.get("target_hint", ""))),
                            "rel_type": re.sub(r"[^A-Z0-9_]", "_", str(r["rel_type"]).upper())[:32],
                            "confidence": round(min(1.0, max(0.0, float(r.get("confidence", 0.7)))), 3),
                        }
                    )
            return {
                "track_id": track_id,
                "description": sanitize_vlm_text(str(parsed.get("description", ""))),
                "action_label": sanitize_vlm_text(str(parsed.get("action_label", ""))),
                "relationships": rels,
                "confidence": round(min(1.0, max(0.0, float(parsed.get("confidence", 0.75)))), 3),
                "model_id": self.model_id,
            }
        text = sanitize_vlm_text(raw)
        if not text:
            return None
        return {
            "track_id": track_id,
            "description": text,
            "action_label": "",
            "relationships": [],
            "confidence": 0.65,
            "model_id": self.model_id,
        }

    def classify_site_feed(
        self,
        feed_name: str,
        available_industries: list[dict[str, Any]],
        frame_jpegs: list[bytes],
    ) -> dict[str, Any]:
        ind_ids = [i["industry_id"] for i in available_industries]
        prompt = (
            f"Classify camera feed '{feed_name}' into one of {ind_ids}. "
            "Respond strictly in JSON with keys: industry_id, feed_type, feed_type_confidence (0-1), "
            "confidence (0-1), reasoning."
        )
        raw = self._chat(prompt, frame_jpegs)
        parsed = _extract_json_dict(raw)
        if parsed and "industry_id" in parsed:
            return parsed
        return {
            "industry_id": "generic-fallback",
            "feed_type": "unknown",
            "feed_type_confidence": 0.4,
            "confidence": 0.4,
            "reasoning": raw[:240] or "Unstructured VLM classification response",
        }

    def verify_incident(
        self,
        prompt_text: str,
        frame_jpegs: list[bytes],
        trigger_event_type: str,
        trigger_confidence: float,
    ) -> dict[str, Any]:
        full_prompt = (
            f"{prompt_text}\nTrigger: {trigger_event_type} (conf={trigger_confidence:.2f}). "
            "Respond strictly in JSON with keys: confirmed (bool), claim_kind ('detection'), "
            "confidence (0-1), observed_summary (string), observable_indicators (list of strings)."
        )
        raw = self._chat(full_prompt, frame_jpegs)
        parsed = _extract_json_dict(raw)
        if parsed and "confirmed" in parsed:
            return parsed
        return {
            "confirmed": trigger_confidence >= 0.65,
            "claim_kind": "detection",
            "confidence": round(trigger_confidence, 3),
            "observed_summary": raw[:300] or f"HttpVLM response for {trigger_event_type}",
            "observable_indicators": [trigger_event_type],
        }

    def answer_nl_query(
        self,
        question: str,
        detections: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        graph_edges: list[dict[str, Any]],
    ) -> str:
        prompt = (
            f"Question: {question}\n"
            f"Detections (verified observations): {json.dumps(detections[:8])}\n"
            f"Predictions (unverified forecasts, keep clearly labeled): {json.dumps(predictions[:5])}\n"
            f"Graph edges: {json.dumps(graph_edges[:10])}\n"
            "Summarize concisely, citing exact event_ids and clip_uris, and keep predictions separate."
        )
        return self._chat(prompt, [])


class ResilientVLMProvider(VLMProvider):
    """Wraps a real local/cloud VLM with automatic health check and MockVLMProvider fallback."""

    def __init__(
        self,
        primary: HttpVLMProvider | None,
        fallback: VLMProvider | None = None,
        configured_mode: str = "none",
    ) -> None:
        self.primary = primary
        self.fallback: VLMProvider = fallback or DisabledVLMProvider()
        self.configured_mode = configured_mode
        self._fallback_active = primary is None
        self._last_error = "" if primary is not None else f"ARGUS_VLM_PROVIDER={configured_mode}"
        self.model_id = primary.model_id if primary is not None else self.fallback.model_id

    def health_check(self) -> tuple[bool, float, str]:
        if self.primary is None:
            self._fallback_active = True
            return False, 0.0, self._last_error or self.fallback.status().get("reason", "VLM disabled")
        ok, lat, detail = self.primary.health_check()
        self._fallback_active = not ok
        self._last_error = "" if ok else detail
        return ok, lat, detail

    def status(self) -> dict[str, Any]:
        fb_status = self.fallback.status()
        fb_mode = str(fb_status.get("mode", "none"))
        if self.primary is None:
            return {
                "mode": fb_mode,
                "configured_provider": self.configured_mode,
                "model_id": self.fallback.model_id,
                "configured_model": self.fallback.model_id,
                "endpoint": "in-process",
                "healthy": fb_mode != "none",
                "fallback_active": False,
                "last_latency_ms": 0.0,
                "reason": self._last_error or fb_status.get("reason", "No VLM configured"),
            }
        ok, lat, detail = self.primary.health_check()
        self._fallback_active = not ok
        self._last_error = "" if ok else detail
        return {
            "mode": "real" if ok else fb_mode,
            "configured_provider": self.configured_mode,
            "model_id": self.primary.model_id if ok else self.fallback.model_id,
            "configured_model": self.primary.model_id,
            "is_cloud": self.primary.is_local is False,
            "endpoint": self.primary.endpoint,
            "healthy": ok,
            "fallback_active": not ok,
            "last_latency_ms": lat,
            "reason": detail,
        }

    def describe_scene_keyframe(
        self, frame_jpeg: bytes, timestamp_sec: float, feed_name: str
    ) -> dict[str, Any] | None:
        if self.primary is not None:
            try:
                res = self.primary.describe_scene_keyframe(frame_jpeg, timestamp_sec, feed_name)
                self._fallback_active = False
                self._last_error = ""
                return res
            except (httpx.HTTPError, RuntimeError, ValueError, TimeoutError) as exc:
                self._fallback_active = True
                self._last_error = f"VLM keyframe job skipped: {exc}"
                logger.warning(self._last_error)
        return None

    def describe_entity_crop(
        self, crop_jpeg_blurred: bytes, label: str, track_id: str, time_range_sec: str
    ) -> dict[str, Any] | None:
        if self.primary is not None:
            try:
                res = self.primary.describe_entity_crop(crop_jpeg_blurred, label, track_id, time_range_sec)
                self._fallback_active = False
                self._last_error = ""
                return res
            except (httpx.HTTPError, RuntimeError, ValueError, TimeoutError) as exc:
                self._fallback_active = True
                self._last_error = f"VLM entity crop job skipped: {exc}"
                logger.warning(self._last_error)
        return None

    def unload_model(self) -> None:
        if self.primary is not None:
            self.primary.unload_model()

    def classify_site_feed(
        self,
        feed_name: str,
        available_industries: list[dict[str, Any]],
        frame_jpegs: list[bytes],
    ) -> dict[str, Any]:
        if self.primary is not None:
            try:
                res = self.primary.classify_site_feed(feed_name, available_industries, frame_jpegs)
                self._fallback_active = False
                self._last_error = ""
                return res
            except (httpx.HTTPError, ValueError, TimeoutError) as exc:
                self._fallback_active = True
                self._last_error = f"Fallback to mock after HttpVLM error: {exc}"
                logger.warning(self._last_error)
        return self.fallback.classify_site_feed(feed_name, available_industries, frame_jpegs)

    def verify_incident(
        self,
        prompt_text: str,
        frame_jpegs: list[bytes],
        trigger_event_type: str,
        trigger_confidence: float,
    ) -> dict[str, Any]:
        if self.primary is not None:
            try:
                res = self.primary.verify_incident(prompt_text, frame_jpegs, trigger_event_type, trigger_confidence)
                self._fallback_active = False
                self._last_error = ""
                return res
            except (httpx.HTTPError, ValueError, TimeoutError) as exc:
                self._fallback_active = True
                self._last_error = f"Fallback to mock after HttpVLM error: {exc}"
                logger.warning(self._last_error)
        return self.fallback.verify_incident(prompt_text, frame_jpegs, trigger_event_type, trigger_confidence)

    def answer_nl_query(
        self,
        question: str,
        detections: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        graph_edges: list[dict[str, Any]],
    ) -> str:
        if self.primary is not None:
            try:
                res = self.primary.answer_nl_query(question, detections, predictions, graph_edges)
                if res:
                    self._fallback_active = False
                    self._last_error = ""
                    return res
            except (httpx.HTTPError, ValueError, TimeoutError) as exc:
                self._fallback_active = True
                self._last_error = f"Fallback to mock after HttpVLM error: {exc}"
                logger.warning(self._last_error)
        return self.fallback.answer_nl_query(question, detections, predictions, graph_edges)
