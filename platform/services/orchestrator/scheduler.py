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
        capability_skills: list[dict[str, Any]] | None = None,
        selected_skill_ids: list[str] | None = None,
        selected_category_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve compatible approved agents via industry, category, or capability skills (deduplicated)."""
        industry = site.inferred_industry_id or "generic-fallback"
        by_id = {s["metadata"]["agent_id"]: s for s in approved_agents}
        selected_map: dict[str, dict[str, Any]] = {}

        def _is_compatible(spec: dict[str, Any]) -> bool:
            compat = spec.get("compatibility", {})
            industries = compat.get("supported_industries", [])
            feed_types = compat.get("feed_types", ["*"])
            if industry == "generic-fallback":
                return spec["metadata"]["agent_id"] in self.FALLBACK_AGENT_IDS or "*" in industries
            ind_match = "*" in industries or industry in industries
            ft_match = "*" in feed_types or feed.feed_type in feed_types or feed.feed_type == "unknown"
            return ind_match and ft_match

        if selected_skill_ids and capability_skills:
            skills_by_id = {sk["skill_id"]: sk for sk in capability_skills}
            for sid in selected_skill_ids:
                sk = skills_by_id.get(sid)
                if not sk:
                    continue
                for a_ref in sk.get("agents", []):
                    aid = a_ref["agent_id"]
                    spec = by_id.get(aid)
                    if spec and (a_ref.get("required", False) or _is_compatible(spec)):
                        selected_map[aid] = spec

        if selected_category_ids:
            cats = set(selected_category_ids)
            for aid, spec in by_id.items():
                if spec["metadata"]["category_id"] in cats and _is_compatible(spec):
                    selected_map[aid] = spec

        if not selected_skill_ids and not selected_category_ids:
            for aid, spec in by_id.items():
                if _is_compatible(spec):
                    selected_map[aid] = spec

        # Always protect safety fallback baseline
        for aid in self.FALLBACK_AGENT_IDS:
            if aid in by_id:
                selected_map[aid] = by_id[aid]

        selected = list(selected_map.values())
        selected.sort(key=lambda s: int(s["execution"]["priority"]))
        return selected


class CapabilitySkillCoordinator:
    """Executes capability skill workflow DAGs, merging Tier 1 and Tier 2 outputs and alert rules."""

    def evaluate_workflow(
        self,
        skill_spec: dict[str, Any],
        tier1_events: list[Any],
        tier2_events: list[Any],
    ) -> dict[str, Any]:
        """Merge Tier 1 detection events and Tier 2 verification events per skill workflow."""
        member_ids = {a["agent_id"] for a in skill_spec.get("agents", [])}
        t1 = [e for e in tier1_events if e.agent_id in member_ids]
        t2 = [e for e in tier2_events if e.agent_id in member_ids]

        steps = skill_spec.get("workflow", {}).get("steps", [])
        merge_strategy = "corroborate_or_downgrade"
        for st in steps:
            if st.get("merge_strategy"):
                merge_strategy = str(st["merge_strategy"])

        best_t1 = max((e.confidence for e in t1), default=0.0)
        confirmed_t2 = any(e.event_type == "incident_verified" for e in t2)
        dismissed_t2 = any(e.event_type == "incident_dismissed" for e in t2)

        merged_conf = best_t1
        if merge_strategy == "corroborate_or_downgrade":
            if confirmed_t2:
                merged_conf = min(0.99, round(max(best_t1, 0.85), 3))
            elif dismissed_t2:
                merged_conf = round(best_t1 * 0.5, 3)

        triggered_rules: list[dict[str, Any]] = []
        for rule in skill_spec.get("alert_rules", []):
            if t1 and (confirmed_t2 or merged_conf >= 0.65):
                triggered_rules.append(
                    {
                        "rule_name": rule["name"],
                        "severity": rule["severity"],
                        "cooldown_sec": rule["cooldown_sec"],
                        "merged_confidence": merged_conf,
                    }
                )

        return {
            "skill_id": skill_spec["skill_id"],
            "tier1_count": len(t1),
            "tier2_count": len(t2),
            "merge_strategy": merge_strategy,
            "merged_confidence": merged_conf,
            "triggered_rules": triggered_rules,
        }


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
