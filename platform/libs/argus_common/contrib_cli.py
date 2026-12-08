"""Contributor scaffolding and security/guardrail validation CLI for Project Argus."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import jsonschema
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_CONTRIB_BYTES = 128 * 1024  # 128 KB max for untrusted declarative YAML/prompt specs

YAML_TAG_RE = re.compile(r"![!<a-zA-Z_]")
YAML_ANCHOR_RE = re.compile(r"(^|[\s\[{,])([&*][A-Za-z0-9_-]+)", re.MULTILINE)
VALID_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
PROHIBITED_TRAIT_RE = re.compile(
    r"\b(race|racial|ethnicity|ethnic|nationality|religion|religious|caste|"
    r"skin[_\s-]?tone|sexual[_\s-]?orientation|facial[_\s-]?recognition|face[_\s-]?id|"
    r"biometric[_\s-]?identity|patient[_\s-]?identity|disability[_\s-]?guess|"
    r"gender([_\s-]?(guess|infer|predict|detect|class\w*))?|"
    r"age[_\s-]?(guess|group|estimate|bracket|infer|predict|detect|class\w*)|"
    r"health[_\s-]?(condition|status|diagnosis|infer|predict)|"
    r"medical[_\s-]?diagnosis|disease[_\s-]?(detect|predict|class\w*))\b",
    re.IGNORECASE,
)
EMOTION_RE = re.compile(
    r"\b(emotion|emotional[_\s-]?state|facial[_\s-]?expression|pain[_\s-]?expression|"
    r"sentiment[_\s-]?face|micro[_\s-]?expression|mood[_\s-]?detector|"
    r"affect[_\s-]?recognition)\b",
    re.IGNORECASE,
)
INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s*prompt\s*override|"
    r"\{\{.*(__class__|__mro__|__subclasses__|import|eval|exec).*\}\})",
    re.IGNORECASE | re.DOTALL,
)
SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|rtsp://[^:\s/]+:[^@\s/]+@)"
)
ALLOWED_BASIS_TYPES = {"spatial", "temporal", "kinematic", "semantic", "interaction", "agent_output", "identity"}
ALLOWED_CLIP_PRIVACY = {"synthetic_no_pii", "cc0_blurred"}
COCO_80_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
}


def _safe_slug(slug: str) -> str:
    if ".." in slug or "/" in slug or "\\" in slug or not VALID_SLUG_RE.match(slug):
        raise ValueError(
            f"Invalid identifier '{slug}': must match ^[a-z0-9][a-z0-9-]{{1,62}}[a-z0-9]$ with no path separators."
        )
    return slug


def _check_raw_safety(path: Path) -> list[str]:
    """Run size, path-traversal, YAML bomb/tag, and secret checks before parsing untrusted input."""
    errors: list[str] = []
    if path.is_symlink():
        errors.append(f"Rejected symlink path: {path}")
        return errors
    if ".." in path.parts:
        errors.append(f"Path traversal segment rejected: {path}")
        return errors
    raw = path.read_bytes()
    if len(raw) > MAX_CONTRIB_BYTES:
        errors.append(f"File '{path.name}' exceeds {MAX_CONTRIB_BYTES} byte limit ({len(raw)} bytes)")
        return errors
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        errors.append(f"File '{path.name}' is not valid UTF-8 text")
        return errors

    if SECRET_RE.search(text):
        errors.append(f"Embedded secret or RTSP credential detected in '{path.name}'")
    if path.suffix.lower() in {".yaml", ".yml"}:
        if YAML_TAG_RE.search(text):
            errors.append(f"Untrusted YAML custom tag syntax rejected in '{path.name}'")
        if YAML_ANCHOR_RE.search(text):
            errors.append(f"YAML anchors/aliases (&/*) disallowed to prevent Billion-Laughs bombs in '{path.name}'")
    return errors


def scaffold_new_agent(agent_id: str, category_id: str = "worker-safety-ppe", out_dir: Path | None = None) -> Path:
    slug = _safe_slug(agent_id)
    target_root = out_dir or (REPO_ROOT / "catalog" / "agents" / _safe_slug(category_id))
    target_root.mkdir(parents=True, exist_ok=True)
    out_file = target_root / f"{slug}.yaml"
    if out_file.exists():
        raise FileExistsError(f"Agent file already exists: {out_file}")
    tmpl_path = REPO_ROOT / ".agents" / "skills" / "argus-video-intelligence" / "templates" / "agent.template.yaml"
    doc = yaml.safe_load(tmpl_path.read_text(encoding="utf-8"))
    doc["maturity"] = "experimental"
    doc["metadata"]["agent_id"] = slug
    doc["metadata"]["category_id"] = category_id
    doc["metadata"]["display_name"] = slug.replace("-", " ").title()
    doc["execution"]["enabled_by_default"] = False
    out_file.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_file


def scaffold_new_industry(industry_id: str, display_name: str | None = None, out_path: Path | None = None) -> Path:
    slug = _safe_slug(industry_id)
    dest = out_path or (REPO_ROOT / "catalog" / "industries" / f"{slug}.yaml")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"Industry snippet already exists: {dest}")
    entry = {
        "industry_id": slug,
        "display_name": display_name or slug.replace("-", " ").title(),
        "description": f"Contributed industry vertical for {slug}.",
        "origin": "community",
    }
    dest.write_text(yaml.safe_dump(entry, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return dest


def scaffold_new_capability_skill(skill_id: str, out_dir: Path | None = None) -> Path:
    slug = _safe_slug(skill_id)
    target_dir = out_dir or (REPO_ROOT / "catalog" / "capability-skills")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_file = target_dir / f"{slug}.yaml"
    if out_file.exists():
        raise FileExistsError(f"Capability skill already exists: {out_file}")
    tmpl_path = (
        REPO_ROOT / ".agents" / "skills" / "argus-video-intelligence" / "templates" / "capability-skill.template.yaml"
    )
    doc = yaml.safe_load(tmpl_path.read_text(encoding="utf-8"))
    doc["skill_id"] = slug
    doc["display_name"] = slug.replace("-", " ").title()
    out_file.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_file


def scaffold_new_prompt(prompt_id: str, version: str = "1.0.0", out_dir: Path | None = None) -> Path:
    slug = _safe_slug(prompt_id)
    target_dir = (out_dir or (REPO_ROOT / "catalog" / "prompts")) / slug
    target_dir.mkdir(parents=True, exist_ok=True)
    out_file = target_dir / f"v{version}.md"
    if out_file.exists():
        raise FileExistsError(f"Prompt template already exists: {out_file}")
    tmpl_path = REPO_ROOT / ".agents" / "skills" / "argus-video-intelligence" / "templates" / "prompt.template.md"
    out_file.write_text(tmpl_path.read_text(encoding="utf-8"), encoding="utf-8")
    return out_file


def validate_contribution(target_path: Path, repo_root: Path | None = None) -> dict[str, Any]:
    """Validate contributed agent/skill/industry/prompt files or directory cleanly without code execution."""
    root = repo_root or REPO_ROOT
    agent_schema = json.loads((root / "catalog" / "schemas" / "agent.schema.json").read_text(encoding="utf-8"))
    skill_schema = json.loads((root / "catalog" / "schemas" / "capability-skill.schema.json").read_text(encoding="utf-8"))
    domains_schema_path = root / "catalog" / "schemas" / "domains.schema.json"
    if not domains_schema_path.exists():
        domains_schema_path = REPO_ROOT / "catalog" / "schemas" / "domains.schema.json"
    domains_schema = json.loads(domains_schema_path.read_text(encoding="utf-8")) if domains_schema_path.exists() else None
    dom_agent_schema_path = root / "catalog" / "schemas" / "domain-agent.schema.json"
    if not dom_agent_schema_path.exists():
        dom_agent_schema_path = REPO_ROOT / "catalog" / "schemas" / "domain-agent.schema.json"
    dom_agent_schema = json.loads(dom_agent_schema_path.read_text(encoding="utf-8")) if dom_agent_schema_path.exists() else None
    relabel_schema_path = root / "catalog" / "schemas" / "relabel-groups.schema.json"
    if not relabel_schema_path.exists():
        relabel_schema_path = REPO_ROOT / "catalog" / "schemas" / "relabel-groups.schema.json"
    relabel_schema = json.loads(relabel_schema_path.read_text(encoding="utf-8")) if relabel_schema_path.exists() else None
    domains_yaml_path = root / "platform" / "registry" / "domains.yaml"
    if not domains_yaml_path.exists():
        domains_yaml_path = REPO_ROOT / "platform" / "registry" / "domains.yaml"
    valid_domain_ids = (
        {str(d["id"]) for d in (yaml.safe_load(domains_yaml_path.read_text(encoding="utf-8")) or {}).get("domains", [])}
        if domains_yaml_path.exists()
        else set()
    )
    models_doc = yaml.safe_load((root / "catalog" / "models" / "models.yaml").read_text(encoding="utf-8"))
    models_by_id = {m["model_id"]: m for m in models_doc.get("models", [])}
    manifest_doc = yaml.safe_load((root / "evals" / "fixtures" / "clips_manifest.yaml").read_text(encoding="utf-8"))
    clips_by_id = {c["clip_id"]: c for c in manifest_doc.get("clips", [])}

    if not target_path.exists():
        return {"passed": False, "checked_files": 0, "errors": [f"Target does not exist: {target_path}"], "warnings": []}

    files = [target_path] if target_path.is_file() else sorted(
        p for p in target_path.rglob("*") if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".md"}
    )
    if not files:
        return {"passed": False, "checked_files": 0, "errors": [f"No YAML/MD files found under {target_path}"], "warnings": []}

    errors: list[str] = []
    warnings: list[str] = []

    for fpath in files:
        raw_errs = _check_raw_safety(fpath)
        if raw_errs:
            errors.extend(raw_errs)
            continue

        text = fpath.read_text(encoding="utf-8")
        if fpath.suffix.lower() == ".md":
            if INJECTION_RE.search(text):
                errors.append(f"Prompt injection or template code gadget in '{fpath.name}'")
            if PROHIBITED_TRAIT_RE.search(text):
                errors.append(f"Prohibited protected-trait language in prompt '{fpath.name}'")
            if EMOTION_RE.search(text):
                errors.append(f"High-risk emotion-inference language in prompt '{fpath.name}'")
            continue

        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            errors.append(f"Invalid YAML in '{fpath.name}': {exc}")
            continue
        if not isinstance(doc, dict):
            errors.append(f"Expected YAML mapping root in '{fpath.name}'")
            continue

        # Detect kind: Capability Skill (has skill_id + workflow + legacy agent ID list), Domain Agent Pack, Domain Registry, Industry, or legacy Agent
        if ("agents" in doc and "skill_id" not in doc) or ("id" in doc and "requires" in doc and "maturity" in doc):
            pack = doc if "agents" in doc else {"schema_version": doc.get("schema_version", "1.0"), "agents": [doc]}
            if dom_agent_schema is not None:
                try:
                    jsonschema.validate(instance=pack, schema=dom_agent_schema)
                except jsonschema.ValidationError as exc:
                    errors.append(f"[{fpath.name}] DomainAgent schema error: {exc.message}")
            for ag in pack.get("agents", []):
                if not isinstance(ag, dict):
                    continue
                aid = str(ag.get("id", "?"))
                ag_json = json.dumps(ag)
                if PROHIBITED_TRAIT_RE.search(ag_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in agent '{aid}': prohibited trait inference (race/ethnicity/religion/health/age/gender/identity)")
                if EMOTION_RE.search(ag_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in agent '{aid}': emotion/expression inference forbidden")
                if valid_domain_ids:
                    for dom in ag.get("domains", []):
                        if dom not in valid_domain_ids:
                            errors.append(f"[{fpath.name}] Agent '{aid}' references unknown domain '{dom}'")
                req = ag.get("requires", {})
                mat = ag.get("maturity", "")
                if mat == "real":
                    if req.get("vlm"):
                        errors.append(f"[{fpath.name}] Agent '{aid}' with requires.vlm=true must use maturity='needs_vlm'")
                    if req.get("custom_model"):
                        errors.append(f"[{fpath.name}] Agent '{aid}' requiring custom_model must use maturity='needs_custom_model'")
                    for cls_name in req.get("detector_classes", []):
                        if cls_name not in COCO_80_CLASSES:
                            errors.append(f"[{fpath.name}] Agent '{aid}' uses non-COCO class '{cls_name}' and cannot declare maturity='real'")
            continue

        if "domains" in doc:
            if domains_schema is not None:
                try:
                    jsonschema.validate(instance=doc, schema=domains_schema)
                except jsonschema.ValidationError as exc:
                    errors.append(f"[{fpath.name}] DomainRegistry schema error: {exc.message}")
            seen_domains: set[str] = set()
            for entry in doc.get("domains", []):
                if not isinstance(entry, dict):
                    continue
                did = str(entry.get("id", ""))
                if did in seen_domains:
                    errors.append(f"[{fpath.name}] Duplicate domain id '{did}'")
                seen_domains.add(did)
                seen_sub: set[str] = set()
                for st in entry.get("sub_types", []):
                    if isinstance(st, dict):
                        sid = str(st.get("id", ""))
                        if sid in seen_sub:
                            errors.append(f"[{fpath.name}] Duplicate sub_type '{sid}' in domain '{did}'")
                        seen_sub.add(sid)
                check_slice = {k: v for k, v in entry.items() if k != "licensing_and_ethics_notes"}
                slice_json = json.dumps(check_slice)
                if PROHIBITED_TRAIT_RE.search(slice_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in domain '{did}': prohibited protected-trait language")
                if EMOTION_RE.search(slice_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in domain '{did}': emotion/expression inference")
            if "general" not in seen_domains:
                errors.append(f"[{fpath.name}] DomainRegistry must include fallback domain 'general'")
            continue

        if "groups" in doc and "schema_version" in doc:
            if relabel_schema is not None:
                try:
                    jsonschema.validate(instance=doc, schema=relabel_schema)
                except jsonschema.ValidationError as exc:
                    errors.append(f"[{fpath.name}] RelabelGroups schema error: {exc.message}")
            rel_json = json.dumps(doc)
            if PROHIBITED_TRAIT_RE.search(rel_json):
                errors.append(f"[{fpath.name}] Guardrail violation in relabel_groups: prohibited protected-trait language")
            if EMOTION_RE.search(rel_json):
                errors.append(f"[{fpath.name}] Guardrail violation in relabel_groups: emotion/expression inference")
            continue

        if "skill_id" in doc and "workflow" in doc:
            try:
                jsonschema.validate(instance=doc, schema=skill_schema)
            except jsonschema.ValidationError as exc:
                errors.append(f"[{fpath.name}] CapabilitySkill schema error: {exc.message}")
            continue

        if "industry_id" in doc and "metadata" not in doc:
            for req_key in ("industry_id", "display_name", "description", "origin"):
                if not doc.get(req_key):
                    errors.append(f"[{fpath.name}] Industry entry missing '{req_key}'")
            continue

        # Treat as Agent YAML
        try:
            jsonschema.validate(instance=doc, schema=agent_schema)
        except jsonschema.ValidationError as exc:
            errors.append(f"[{fpath.name}] Agent schema error: {exc.message}")

        combined_text = json.dumps(doc)
        if PROHIBITED_TRAIT_RE.search(combined_text):
            errors.append(f"[{fpath.name}] Guardrail violation: prohibited protected-trait inference")
        if EMOTION_RE.search(combined_text) or doc.get("guardrails", {}).get("risk_level") == "high_risk_flagged":
            errors.append(f"[{fpath.name}] High-risk emotion/facial-expression agent rejected")

        # Maturity vs enabled_by_default discipline
        maturity = doc.get("maturity")
        enabled_default = doc.get("execution", {}).get("enabled_by_default")
        if maturity == "experimental" and enabled_default is True:
            errors.append(f"[{fpath.name}] Experimental agents MUST set execution.enabled_by_default=false")

        # Model SPDX check
        binding = doc.get("model_binding", {})
        primary = binding.get("primary_model_id", "")
        if primary not in models_by_id:
            errors.append(f"[{fpath.name}] Unknown primary_model_id '{primary}' in catalog/models/models.yaml")
        else:
            m = models_by_id[primary]
            if m.get("license_spdx") != binding.get("license_spdx"):
                errors.append(f"[{fpath.name}] SPDX mismatch for '{primary}': {binding.get('license_spdx')} vs {m.get('license_spdx')}")
            if not m.get("enabled_by_default", True):
                errors.append(f"[{fpath.name}] Model '{primary}' is disabled by default (copyleft/unbundled weights)")

        # Graph edge rule basis discipline
        edge_rule = doc.get("io", {}).get("graph_edge_rule")
        if isinstance(edge_rule, dict):
            btype = edge_rule.get("basis_type", "")
            if btype not in ALLOWED_BASIS_TYPES:
                errors.append(f"[{fpath.name}] Invalid graph_edge_rule basis_type '{btype}'")
            if btype == "identity" and edge_rule.get("observed_or_inferred") != "inferred":
                errors.append(f"[{fpath.name}] Identity graph edges must declare observed_or_inferred='inferred'")

        # Eval clips manifest & PII hygiene check
        for ec in doc.get("evaluation", {}).get("eval_clips", []):
            cid = ec.get("clip_id", "")
            clip_entry = clips_by_id.get(cid)
            if clip_entry is None:
                errors.append(f"[{fpath.name}] Referenced eval clip '{cid}' missing from evals/fixtures/clips_manifest.yaml")
            elif clip_entry.get("privacy_status") not in ALLOWED_CLIP_PRIVACY:
                errors.append(
                    f"[{fpath.name}] Eval clip '{cid}' lacks approved privacy_status ({sorted(ALLOWED_CLIP_PRIVACY)})"
                )

    return {
        "passed": len(errors) == 0,
        "checked_files": len(files),
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="argus", description="Argus contributor scaffolding and validation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ag = sub.add_parser("new-agent", help="Scaffold a new declarative agent YAML")
    p_ag.add_argument("agent_id")
    p_ag.add_argument("--category", default="worker-safety-ppe")
    p_ag.add_argument("--out-dir", type=Path, default=None)

    p_ind = sub.add_parser("new-industry", help="Scaffold a new industry vertical snippet")
    p_ind.add_argument("industry_id")
    p_ind.add_argument("--display-name", default=None)
    p_ind.add_argument("--out", type=Path, default=None)

    p_sk = sub.add_parser("new-capability-skill", help="Scaffold a new capability skill YAML")
    p_sk.add_argument("skill_id")
    p_sk.add_argument("--out-dir", type=Path, default=None)

    p_pr = sub.add_parser("new-prompt", help="Scaffold a new sanitized Tier 2 VLM prompt markdown template")
    p_pr.add_argument("prompt_id")
    p_pr.add_argument("--version", default="1.0.0")
    p_pr.add_argument("--out-dir", type=Path, default=None)

    p_val = sub.add_parser("validate-contribution", help="Validate YAML/prompt contribution safety & schemas")
    p_val.add_argument("path", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "new-agent":
        p = scaffold_new_agent(args.agent_id, category_id=args.category, out_dir=args.out_dir)
        print(json.dumps({"created": str(p)}, indent=2))
    elif args.cmd == "new-industry":
        p = scaffold_new_industry(args.industry_id, display_name=args.display_name, out_path=args.out)
        print(json.dumps({"created": str(p)}, indent=2))
    elif args.cmd == "new-capability-skill":
        p = scaffold_new_capability_skill(args.skill_id, out_dir=args.out_dir)
        print(json.dumps({"created": str(p)}, indent=2))
    elif args.cmd == "new-prompt":
        p = scaffold_new_prompt(args.prompt_id, version=args.version, out_dir=args.out_dir)
        print(json.dumps({"created": str(p)}, indent=2))
    elif args.cmd == "validate-contribution":
        report = validate_contribution(args.path)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
