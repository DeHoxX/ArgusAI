"""Configurable local-first VLM provider interface and Phase 1 mock/HTTP implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from urllib.parse import urlparse

import httpx
from argus_common.observability import get_logger

logger = get_logger("argus.vlm")


class VLMProvider(ABC):
    """Abstract interface for Tier 2 VLM and Site Profiler calls."""

    model_id: str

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


class MockVLMProvider(VLMProvider):
    """Deterministic Phase 1 CPU stub behind the real VLMProvider interface."""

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
        confirmed = trigger_confidence >= 0.55 or len(frame_jpegs) > 0
        return {
            "confirmed": confirmed,
            "claim_kind": "detection",
            "confidence": round(min(0.96, max(trigger_confidence, 0.78)), 3),
            "observed_summary": f"MockVLM verified observable {trigger_event_type} across {len(frame_jpegs)} keyframe(s).",
            "observable_indicators": [trigger_event_type, "motion_trajectory"],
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
    """Local-first OpenAI-compatible HTTP VLM client (cloud URLs blocked unless opted in)."""

    LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

    def __init__(
        self,
        endpoint: str,
        model_id: str = "qwen2.5-vl-7b",
        allow_cloud_vlm: bool = False,
        api_key: str = "",
    ) -> None:
        parsed = urlparse(endpoint)
        host = (parsed.hostname or "").lower()
        if host not in self.LOCAL_HOSTS and not allow_cloud_vlm:
            raise PermissionError(
                f"Cloud VLM endpoint '{endpoint}' blocked because ARGUS_ALLOW_CLOUD_VLM=false."
            )
        self.endpoint = endpoint.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key

    def classify_site_feed(
        self,
        feed_name: str,
        available_industries: list[dict[str, Any]],
        frame_jpegs: list[bytes],
    ) -> dict[str, Any]:
        del frame_jpegs
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": f"Classify feed {feed_name} into {[i['industry_id'] for i in available_industries]}",
                }
            ],
        }
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(f"{self.endpoint}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()

    def verify_incident(
        self,
        prompt_text: str,
        frame_jpegs: list[bytes],
        trigger_event_type: str,
        trigger_confidence: float,
    ) -> dict[str, Any]:
        del frame_jpegs, trigger_event_type, trigger_confidence
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {"model": self.model_id, "messages": [{"role": "user", "content": prompt_text}]}
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(f"{self.endpoint}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()
