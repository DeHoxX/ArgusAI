"""Declarative catalog validator, guardrail enforcer, and registry loader."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema
import yaml
from argus_common.observability import get_logger
from argus_common.schemas import AuditLogRecord
from argus_common.security import verify_catalog_manifest
from argus_common.storage import StateStore

logger = get_logger("argus.registry_sync")

PROHIBITED_TRAIT_PATTERNS = [
    re.compile(r"\b(race|racial|ethnicity|ethnic|nationality|religion|religious|caste)\b", re.IGNORECASE),
    re.compile(r"\b(skin[_\s-]?tone|sexual[_\s-]?orientation|facial[_\s-]?recognition|face[_\s-]?id)\b", re.IGNORECASE),
    re.compile(r"\b(biometric[_\s-]?identity|disability[_\s-]?guess|gender[_\s-]?guess)\b", re.IGNORECASE),
]

HIGH_RISK_EMOTION_PATTERNS = [
    re.compile(r"\b(emotion|emotional[_\s-]?state|facial[_\s-]?expression|sentiment[_\s-]?face|micro[_\s-]?expression|mood[_\s-]?detector)\b", re.IGNORECASE),
]

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*override", re.IGNORECASE),
    re.compile(r"\{\{.*(__class__|__mro__|__subclasses__|import|eval|exec).*\}\}", re.IGNORECASE),
]


@dataclass
class ValidationResult:
    """Outcome of validating a single declarative agent YAML."""

    agent_id: str
    valid: bool
    guardrail_status: str  # approved | quarantined | rejected
    risk_level: str  # standard | high_risk_flagged
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sha256: str = ""
    spec: dict[str, Any] = field(default_factory=dict)


def _scan_text_fields(spec: dict[str, Any]) -> str:
    """Flatten untrusted YAML text fields for guardrail scanning."""
    parts = [
        str(spec.get("metadata", {}).get("agent_id", "")),
        str(spec.get("metadata", {}).get("display_name", "")),
        str(spec.get("metadata", {}).get("description", "")),
        " ".join(str(x) for x in spec.get("io", {}).get("emitted_event_types", [])),
    ]
    return "\n".join(parts)


def validate_prompt_file(prompt_path: Path) -> list[str]:
    """Scan prompt template text for injection patterns or dangerous Jinja syntax."""
    if not prompt_path.exists():
        return [f"Missing prompt template: {prompt_path}"]
    text = prompt_path.read_text(encoding="utf-8")
    errors: list[str] = []
    for pat in PROMPT_INJECTION_PATTERNS:
        if pat.search(text):
            errors.append(f"Prompt security check failed ({pat.pattern}) in {prompt_path.name}")
    for pat in PROHIBITED_TRAIT_PATTERNS:
        if pat.search(text):
            errors.append(f"Prompt prohibited-trait reference ({pat.pattern}) in {prompt_path.name}")
    return errors


def validate_agent_dict(
    spec: dict[str, Any],
    agent_schema: dict[str, Any],
    models_by_id: dict[str, dict[str, Any]],
    prompts_dir: Path,
    license_policy: str = "permissive_or_copyleft",
    raw_bytes: bytes | None = None,
) -> ValidationResult:
    """Validate an untrusted declarative agent dictionary against schema, guardrails, and licenses."""
    agent_id = str(spec.get("metadata", {}).get("agent_id", "unknown"))
    digest = hashlib.sha256(
        raw_bytes if raw_bytes is not None else json.dumps(spec, sort_keys=True).encode("utf-8")
    ).hexdigest()
    errors: list[str] = []
    warnings: list[str] = []
    risk_level = str(spec.get("guardrails", {}).get("risk_level", "standard"))

    # 1. JSON Schema validation
    try:
        jsonschema.validate(instance=spec, schema=agent_schema)
    except jsonschema.ValidationError as exc:
        errors.append(f"Schema error: {exc.message}")

    # 2. Prohibited protected traits check
    combined_text = _scan_text_fields(spec)
    for pat in PROHIBITED_TRAIT_PATTERNS:
        if pat.search(combined_text):
            errors.append(f"Guardrail violation: prohibited protected-trait inference ({pat.pattern})")

    # 3. High-risk emotion / facial-expression flagging & rejection
    emotion_hit = any(pat.search(combined_text) for pat in HIGH_RISK_EMOTION_PATTERNS)
    if emotion_hit or risk_level == "high_risk_flagged":
        risk_level = "high_risk_flagged"
        errors.append(
            "High-risk emotion/facial-expression agent flagged and rejected. "
            "Use observable alternatives: clothing, uniform, PPE, vehicle type, group size, posture, or actions."
        )

    # 4. Model registry & SPDX license validation
    binding = spec.get("model_binding", {})
    primary_model = binding.get("primary_model_id", "")
    fallback_model = binding.get("fallback_cpu_model_id", "")
    if primary_model not in models_by_id:
        errors.append(f"Unknown primary_model_id '{primary_model}' in models.yaml")
    else:
        m = models_by_id[primary_model]
        if m.get("license_spdx") != binding.get("license_spdx"):
            errors.append(
                f"License mismatch for '{primary_model}': agent declares "
                f"{binding.get('license_spdx')} vs registry {m.get('license_spdx')}"
            )
        if not m.get("enabled_by_default", True) and license_policy != "allow_agpl_opt_in":
            errors.append(
                f"Model '{primary_model}' ({m.get('license_spdx')}) is disabled by default due to copyleft/non-commercial license."
            )
        if license_policy == "commercial_only" and not m.get("commercial_use_allowed", False):
            # Allow if fallback CPU model is commercial_only compliant in CPU mode
            fb = models_by_id.get(fallback_model, {})
            if not fb.get("commercial_use_allowed", False):
                errors.append(
                    f"Model '{primary_model}' ({m.get('license_spdx')}) violates commercial_only policy"
                )
            else:
                warnings.append(
                    f"Primary model '{primary_model}' is non-commercial; CPU fallback '{fallback_model}' will be used."
                )

    if fallback_model not in models_by_id:
        errors.append(f"Unknown fallback_cpu_model_id '{fallback_model}' in models.yaml")

    # 5. Prompt template validation
    prompt_cfg = spec.get("prompt", {})
    pid = prompt_cfg.get("prompt_id")
    pver = prompt_cfg.get("prompt_version")
    if pid:
        p_path = prompts_dir / pid / f"v{pver}.md"
        errors.extend(validate_prompt_file(p_path))

    if errors:
        status = "quarantined" if risk_level == "high_risk_flagged" else "rejected"
        return ValidationResult(
            agent_id=agent_id,
            valid=False,
            guardrail_status=status,
            risk_level=risk_level,
            errors=errors,
            warnings=warnings,
            sha256=digest,
            spec=spec,
        )

    return ValidationResult(
        agent_id=agent_id,
        valid=True,
        guardrail_status="approved",
        risk_level=risk_level,
        errors=[],
        warnings=warnings,
        sha256=digest,
        spec=spec,
    )


def sync_catalog(
    catalog_dir: Path,
    store: StateStore,
    license_policy: str = "permissive_or_copyleft",
    actor_id: str = "system:registry-sync",
    signed_manifest: dict[str, Any] | None = None,
    signing_key: bytes | None = None,
) -> dict[str, Any]:
    """Load industries, models, and agents from catalog/ into StateStore after optional signature verification."""
    if signed_manifest is not None and signing_key is not None:
        ok, sig_errors = verify_catalog_manifest(catalog_dir, signed_manifest, signing_key)
        if not ok:
            store.append_audit_log(
                AuditLogRecord(
                    actor_id=actor_id,
                    action="catalog_signature_rejected",
                    resource_type="catalog",
                    resource_id="default",
                    details={"errors": sig_errors},
                )
            )
            raise ValueError(f"Catalog signature verification failed: {sig_errors}")

    schema_path = catalog_dir / "schemas" / "agent.schema.json"
    agent_schema = json.loads(schema_path.read_text(encoding="utf-8"))

    # Industries
    industries_doc = yaml.safe_load((catalog_dir / "industries" / "industries.yaml").read_text("utf-8"))
    for ind in industries_doc.get("industries", []):
        store.upsert_industry(
            ind["industry_id"], ind["display_name"], ind["description"], ind["origin"]
        )

    # Models
    models_doc = yaml.safe_load((catalog_dir / "models" / "models.yaml").read_text("utf-8"))
    models_by_id: dict[str, dict[str, Any]] = {}
    for m in models_doc.get("models", []):
        models_by_id[m["model_id"]] = m
        store.upsert_model(m["model_id"], m)

    # Agents
    prompts_dir = catalog_dir / "prompts"
    agents_dir = catalog_dir / "agents"
    approved: list[str] = []
    rejected: list[dict[str, Any]] = []

    for yaml_path in sorted(agents_dir.rglob("*.yaml")):
        raw = yaml_path.read_bytes()
        spec = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(spec, dict):
            rejected.append({"file": str(yaml_path), "errors": ["YAML root is not a mapping"]})
            continue
        res = validate_agent_dict(
            spec=spec,
            agent_schema=agent_schema,
            models_by_id=models_by_id,
            prompts_dir=prompts_dir,
            license_policy=license_policy,
            raw_bytes=raw,
        )
        if res.valid:
            store.upsert_agent(
                agent_id=res.agent_id,
                version=spec["metadata"]["version"],
                category_id=spec["metadata"]["category_id"],
                tier=int(spec["execution"]["tier"]),
                priority=int(spec["execution"]["priority"]),
                risk_level=res.risk_level,
                guardrail_status=res.guardrail_status,
                spec=spec,
                sha256=res.sha256,
            )
            approved.append(res.agent_id)
        else:
            rejected.append(
                {
                    "agent_id": res.agent_id,
                    "file": str(yaml_path),
                    "status": res.guardrail_status,
                    "errors": res.errors,
                }
            )
            logger.warning(
                "Agent rejected during registry sync",
                extra={"extra_fields": {"agent_id": res.agent_id, "errors": res.errors}},
            )

    # Capability skills
    skill_schema = json.loads(
        (catalog_dir / "schemas" / "capability-skill.schema.json").read_text(encoding="utf-8")
    )
    skills_dir = catalog_dir / "capability-skills"
    approved_skills: list[str] = []
    rejected_skills: list[dict[str, Any]] = []
    approved_agent_set = set(approved)

    if skills_dir.exists():
        for spath in sorted(skills_dir.glob("*.yaml")):
            sspec = yaml.safe_load(spath.read_text(encoding="utf-8"))
            skill_id = str(sspec.get("skill_id", spath.stem)) if isinstance(sspec, dict) else spath.stem
            errs: list[str] = []
            try:
                jsonschema.validate(instance=sspec, schema=skill_schema)
            except jsonschema.ValidationError as exc:
                errs.append(f"Schema error: {exc.message}")
            if isinstance(sspec, dict):
                for a_ref in sspec.get("agents", []):
                    aid = a_ref.get("agent_id", "")
                    if aid not in approved_agent_set:
                        errs.append(f"References unapproved/missing agent '{aid}'")
            if errs:
                rejected_skills.append({"skill_id": skill_id, "errors": errs})
            else:
                store.upsert_capability_skill(skill_id, sspec["display_name"], sspec)
                approved_skills.append(skill_id)

    store.append_audit_log(
        AuditLogRecord(
            actor_id=actor_id,
            action="catalog_sync",
            resource_type="catalog",
            resource_id="default",
            details={
                "approved_count": len(approved),
                "rejected": rejected,
                "approved_skills_count": len(approved_skills),
                "rejected_skills": rejected_skills,
            },
        )
    )
    return {
        "approved": approved,
        "rejected": rejected,
        "approved_skills": approved_skills,
        "rejected_skills": rejected_skills,
        "models_count": len(models_by_id),
    }
