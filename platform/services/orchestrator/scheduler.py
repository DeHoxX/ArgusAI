"""Orchestrator service: Agent Resolver and Compute-Aware Scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from argus_common.observability import SCHEDULER_DEGRADE_LEVEL, get_logger
from argus_common.schemas import FeedConfig, SiteConfig

logger = get_logger("argus.orchestrator")


@dataclass
class ScheduledAgentPlan:
    """Resolved and scheduled agent configuration for a single feed."""

    agent_id: str
    tier: int
    priority: int
    effective_fps: float
    model_id: str
    spec: dict[str, Any]


@dataclass
class SchedulerState:
    """Tracks current resource load and degrade level (0..4)."""

    degrade_level: int = 0
    queue_lag_ms: float = 0.0
    cpu_util_pct: float = 20.0
    vram_free_mb: int = 0
    active_models: list[str] = field(default_factory=list)


class AgentResolver:
    """Resolves compatible agents for a feed from site industry, feed type, and fallback rules."""

    FALLBACK_AGENT_IDS = frozenset(
        {
            "fire-smoke-detector",
            "person-tracker-core",
            "intrusion-zone-breach",
            "person-fall-posture",
        }
    )

    def resolve_for_feed(
        self,
        site: SiteConfig,
        feed: FeedConfig,
        approved_agents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Select compatible approved agents sorted by priority (safety-first)."""
        industry = site.inferred_industry_id or "generic-fallback"
        selected: list[dict[str, Any]] = []

        for spec in approved_agents:
            agent_id = spec["metadata"]["agent_id"]
            compat = spec.get("compatibility", {})
            industries = compat.get("supported_industries", [])
            feed_types = compat.get("feed_types", ["*"])

            if industry == "generic-fallback":
                if agent_id in self.FALLBACK_AGENT_IDS or "*" in industries:
                    selected.append(spec)
                continue

            ind_match = "*" in industries or industry in industries
            ft_match = "*" in feed_types or feed.feed_type in feed_types or feed.feed_type == "unknown"
            if ind_match and ft_match:
                selected.append(spec)

        # Ensure safety fallback agents are always included if approved
        selected_ids = {s["metadata"]["agent_id"] for s in selected}
        for spec in approved_agents:
            if spec["metadata"]["agent_id"] in self.FALLBACK_AGENT_IDS and spec["metadata"]["agent_id"] not in selected_ids:
                selected.append(spec)

        selected.sort(key=lambda s: int(s["execution"]["priority"]))
        return selected


class ComputeScheduler:
    """Basic Phase 1 CPU/GPU-aware scheduler implementing priority bands and FPS-first degrade ladder."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.state = SchedulerState()

    def update_load(self, queue_lag_ms: float, cpu_util_pct: float = 25.0) -> int:
        """Adjust degrade level (0-4) based on observed queue lag."""
        self.state.queue_lag_ms = queue_lag_ms
        self.state.cpu_util_pct = cpu_util_pct
        if queue_lag_ms >= 1500:
            self.state.degrade_level = 4
        elif queue_lag_ms >= 900:
            self.state.degrade_level = 3
        elif queue_lag_ms >= 400:
            self.state.degrade_level = 2
        elif queue_lag_ms >= 150:
            self.state.degrade_level = 1
        else:
            self.state.degrade_level = 0
        SCHEDULER_DEGRADE_LEVEL.set(self.state.degrade_level)
        return self.state.degrade_level

    def build_execution_plan(
        self, feed: FeedConfig, agents: list[dict[str, Any]]
    ) -> list[ScheduledAgentPlan]:
        """Compute effective FPS and model binding (CPU fallback when device == 'cpu')."""
        plan: list[ScheduledAgentPlan] = []
        lvl = self.state.degrade_level

        for spec in agents:
            exec_cfg = spec["execution"]
            prio = int(exec_cfg["priority"])
            tier = int(exec_cfg["tier"])
            base_fps = float(exec_cfg.get("target_fps", feed.target_fps))
            min_fps = float(exec_cfg.get("min_degraded_fps", 1.0))

            # Shed non-P0 Tier 2 at level >= 3, and pause P3/P4 Tier 1 at level >= 4
            if lvl >= 3 and tier == 2 and prio > 10:
                continue
            if lvl >= 4 and prio > 50:
                continue

            if lvl == 0 or prio <= 10:
                eff_fps = base_fps if lvl < 2 else max(min_fps, base_fps * 0.75)
            elif lvl == 1:
                eff_fps = base_fps * 0.5 if prio > 30 else base_fps
            else:
                eff_fps = min_fps

            binding = spec["model_binding"]
            model_id = (
                binding["fallback_cpu_model_id"]
                if self.device == "cpu" and binding.get("fallback_cpu_model_id")
                else binding["primary_model_id"]
            )
            plan.append(
                ScheduledAgentPlan(
                    agent_id=spec["metadata"]["agent_id"],
                    tier=tier,
                    priority=prio,
                    effective_fps=round(eff_fps, 2),
                    model_id=model_id,
                    spec=spec,
                )
            )
        return plan
