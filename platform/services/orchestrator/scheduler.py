"""Orchestrator service: Agent Resolver, Capability Skill DAG Coordinator, and Hardened Scheduler."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

from argus_common.observability import (
    INFERENCE_BATCH_SIZE,
    MODEL_EVICTIONS_TOTAL,
    SCHEDULER_DEGRADE_LEVEL,
    SCHEDULER_QUEUE_DEPTH,
    SCHEDULER_RAM_USED_MB,
    get_logger,
)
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
class LoadedModelEntry:
    """Tracks a resident model inside the worker RAM budget."""

    model_id: str
    ram_mb: int
    pinned: bool
    loaded_at: float
    last_used_at: float


@dataclass
class InferenceJob:
    """Single queued frame inference task for cross-feed batching."""

    feed_id: str
    model_id: str
    tier: int
    priority: int
    payload: Any


@dataclass
class SchedulerState:
    """Tracks current resource load, RAM residency, and degrade level (0..4)."""

    degrade_level: int = 0
    queue_lag_ms: float = 0.0
    cpu_util_pct: float = 20.0
    ram_budget_mb: int = 2048
    ram_used_mb: int = 0
    active_models: list[str] = field(default_factory=list)
    evictions_count: int = 0


class ModelResidencyManager:
    """Manages resident models with P0 pinning, RAM budget enforcement, and LRU eviction."""

    def __init__(self, ram_budget_mb: int = 2048, cooldown_sec: float = 10.0) -> None:
        self.ram_budget_mb = max(128, ram_budget_mb)
        self.cooldown_sec = cooldown_sec
        self._resident: dict[str, LoadedModelEntry] = {}
        self._last_evicted_at: dict[str, float] = {}

    @property
    def ram_used_mb(self) -> int:
        return sum(m.ram_mb for m in self._resident.values())

    def ensure_loaded(
        self, model_id: str, ram_mb: int, pinned: bool = False, now: float | None = None
    ) -> list[str]:
        """Ensure model_id is resident, evicting LRU unpinned models if over RAM budget."""
        ts = now if now is not None else time.monotonic()
        if model_id in self._resident:
            entry = self._resident[model_id]
            entry.last_used_at = ts
            entry.pinned = entry.pinned or pinned
            SCHEDULER_RAM_USED_MB.set(self.ram_used_mb)
            return []

        evicted: list[str] = []
        while self.ram_used_mb + ram_mb > self.ram_budget_mb:
            candidates = [
                m for m in self._resident.values() if not m.pinned and m.model_id != model_id
            ]
            if not candidates:
                break
            candidates.sort(key=lambda m: m.last_used_at)
            victim = candidates[0]
            del self._resident[victim.model_id]
            self._last_evicted_at[victim.model_id] = ts
            evicted.append(victim.model_id)
            MODEL_EVICTIONS_TOTAL.labels(model_id=victim.model_id).inc()

        self._resident[model_id] = LoadedModelEntry(
            model_id=model_id,
            ram_mb=ram_mb,
            pinned=pinned,
            loaded_at=ts,
            last_used_at=ts,
        )
        SCHEDULER_RAM_USED_MB.set(self.ram_used_mb)
        return evicted

    def resident_model_ids(self) -> list[str]:
        return sorted(self._resident.keys())


class AgentResolver:
    """Resolves compatible agents for a feed from site industry, feed type, and fallback rules."""

    FALLBACK_AGENT_IDS: ClassVar[frozenset[str]] = frozenset(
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
        include_experimental: bool = False,
    ) -> list[dict[str, Any]]:
        """Resolve compatible approved agents via industry, category, or capability skills (deduplicated)."""
        industry = site.inferred_industry_id or "generic-fallback"
        by_id = {s["metadata"]["agent_id"]: s for s in approved_agents}
        selected_map: dict[str, dict[str, Any]] = {}

        def _is_enabled(spec: dict[str, Any]) -> bool:
            if include_experimental:
                return True
            if spec.get("maturity") == "experimental":
                return False
            return bool(spec.get("execution", {}).get("enabled_by_default", True))

        def _is_compatible(spec: dict[str, Any]) -> bool:
            if not _is_enabled(spec):
                return False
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
                    if spec and _is_enabled(spec) and (a_ref.get("required", False) or _is_compatible(spec)):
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
    """Hardened CPU/RAM-aware scheduler: LRU residency, cross-feed batching, priority bands, and degrade ladder."""

    def __init__(
        self,
        device: str = "cpu",
        ram_budget_mb: int = 2048,
        max_batch_size: int = 16,
    ) -> None:
        self.device = device
        self.max_batch_size = max_batch_size
        self.residency = ModelResidencyManager(ram_budget_mb=ram_budget_mb)
        self.state = SchedulerState(ram_budget_mb=ram_budget_mb)

    def update_load(
        self,
        queue_lag_ms: float,
        cpu_util_pct: float = 25.0,
        queue_depth_t1: int = 0,
        queue_depth_t2: int = 0,
    ) -> int:
        """Adjust degrade level (0-4) using lag, CPU %, and RAM residency pressure."""
        self.state.queue_lag_ms = queue_lag_ms
        self.state.cpu_util_pct = cpu_util_pct
        self.state.ram_used_mb = self.residency.ram_used_mb
        self.state.active_models = self.residency.resident_model_ids()

        SCHEDULER_QUEUE_DEPTH.labels(tier="1").set(queue_depth_t1)
        SCHEDULER_QUEUE_DEPTH.labels(tier="2").set(queue_depth_t2)

        ram_pct = (self.state.ram_used_mb / max(self.state.ram_budget_mb, 1)) * 100.0
        if queue_lag_ms >= 1500 or cpu_util_pct >= 96.0:
            target = 4
        elif queue_lag_ms >= 900 or cpu_util_pct >= 90.0 or ram_pct >= 95.0:
            target = 3
        elif queue_lag_ms >= 400 or cpu_util_pct >= 82.0 or ram_pct >= 85.0:
            target = 2
        elif queue_lag_ms >= 150 or cpu_util_pct >= 72.0:
            target = 1
        else:
            target = 0

        # Immediate step-up on pressure, step-down 1 level at a time (hysteresis)
        if target > self.state.degrade_level:
            self.state.degrade_level = target
        elif target < self.state.degrade_level:
            self.state.degrade_level = max(0, self.state.degrade_level - 1)

        SCHEDULER_DEGRADE_LEVEL.set(self.state.degrade_level)
        return self.state.degrade_level

    def build_cross_feed_batches(self, jobs: list[InferenceJob]) -> list[list[InferenceJob]]:
        """Group queued jobs by (model_id, tier) up to max_batch_size, highest priority first."""
        ordered = sorted(jobs, key=lambda j: (j.priority, j.tier, j.feed_id))
        grouped: dict[tuple[str, int], list[InferenceJob]] = {}
        for job in ordered:
            grouped.setdefault((job.model_id, job.tier), []).append(job)

        batches: list[list[InferenceJob]] = []
        for (model_id, _tier), items in grouped.items():
            for i in range(0, len(items), self.max_batch_size):
                chunk = items[i : i + self.max_batch_size]
                batches.append(chunk)
                INFERENCE_BATCH_SIZE.labels(model_id=model_id).observe(len(chunk))
        return batches

    def ensure_model_resident(
        self, model_id: str, ram_mb: int, priority: int
    ) -> list[str]:
        """Load model into residency tracker; P0 safety models (priority <= 10) are pinned."""
        evicted = self.residency.ensure_loaded(
            model_id=model_id, ram_mb=ram_mb, pinned=(priority <= 10)
        )
        self.state.evictions_count += len(evicted)
        self.state.ram_used_mb = self.residency.ram_used_mb
        self.state.active_models = self.residency.resident_model_ids()
        return evicted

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
