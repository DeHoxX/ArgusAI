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


def validate_contribution(target_path: Path, repo_root: Path | None = None) -> dict[str, Any]:
    """Validate contributed domain/agent/relabel YAML specs cleanly without code execution."""
    root = repo_root or REPO_ROOT
    def _load_schema(filename: str) -> dict[str, Any] | None:
        p = root / "catalog" / "schemas" / filename
        if not p.exists():
            p = REPO_ROOT / "catalog" / "schemas" / filename
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    domains_schema = _load_schema("domains.schema.json")
    dom_agent_schema = _load_schema("domain-agent.schema.json")
    relabel_schema = _load_schema("relabel-groups.schema.json")
    concepts_schema = _load_schema("concepts.schema.json")
    cm_weights_schema = _load_schema("context-map-weights.schema.json")
    vlm_prompts_schema = _load_schema("vlm-prompts.schema.json")
    domains_yaml_path = root / "platform" / "registry" / "domains.yaml"
    if not domains_yaml_path.exists():
        domains_yaml_path = REPO_ROOT / "platform" / "registry" / "domains.yaml"
    valid_domain_ids = (
        {str(d["id"]) for d in (yaml.safe_load(domains_yaml_path.read_text(encoding="utf-8")) or {}).get("domains", [])}
        if domains_yaml_path.exists()
        else set()
    )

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

        # Domain Agent Pack or standalone DomainAgent spec
        if "agents" in doc or ("id" in doc and "requires" in doc and "maturity" in doc):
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

        if "concepts" in doc and "schema_version" in doc:
            if concepts_schema is not None:
                try:
                    jsonschema.validate(instance=doc, schema=concepts_schema)
                except jsonschema.ValidationError as exc:
                    errors.append(f"[{fpath.name}] ConceptRegistry schema error: {exc.message}")
            seen_concepts: set[str] = set()
            for entry in doc.get("concepts", []):
                if not isinstance(entry, dict):
                    continue
                cid = str(entry.get("id", ""))
                if cid in seen_concepts:
                    errors.append(f"[{fpath.name}] Duplicate concept id '{cid}'")
                seen_concepts.add(cid)
                entry_json = json.dumps({k: v for k, v in entry.items() if k != "notes"})
                if PROHIBITED_TRAIT_RE.search(entry_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in concept '{cid}': prohibited protected-trait language")
                if EMOTION_RE.search(entry_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in concept '{cid}': emotion/expression inference forbidden")
                spdx = str(entry.get("license_spdx", "Apache-2.0")).upper()
                if "AGPL" in spdx or "GPL" in spdx:
                    errors.append(f"[{fpath.name}] Concept '{cid}' specifies disallowed copyleft license '{spdx}'")
                if entry.get("sensitivity") == "sensitive":
                    if float(entry.get("min_confidence_floor", 0.0)) < 0.50:
                        errors.append(f"[{fpath.name}] Sensitive concept '{cid}' must enforce min_confidence_floor >= 0.50")
                    if str(entry.get("badge_text", "")) != "possible, unverified":
                        errors.append(f"[{fpath.name}] Sensitive concept '{cid}' must set badge_text='possible, unverified'")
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

        if "weights_version" in doc and "entity_similarity_weights" in doc:
            if cm_weights_schema is not None:
                try:
                    jsonschema.validate(instance=doc, schema=cm_weights_schema)
                except jsonschema.ValidationError as exc:
                    errors.append(f"[{fpath.name}] ContextMapWeights schema error: {exc.message}")
            continue

        if "prompts" in doc and "schema_version" in doc:
            if vlm_prompts_schema is not None:
                try:
                    jsonschema.validate(instance=doc, schema=vlm_prompts_schema)
                except jsonschema.ValidationError as exc:
                    errors.append(f"[{fpath.name}] VlmPrompts schema error: {exc.message}")
            seen_prompts: set[str] = set()
            for pr in doc.get("prompts", []):
                if not isinstance(pr, dict):
                    continue
                pid = str(pr.get("id", "?"))
                if pid in seen_prompts:
                    errors.append(f"[{fpath.name}] Duplicate prompt id '{pid}'")
                seen_prompts.add(pid)
                pr_json = json.dumps({k: v for k, v in pr.items() if k != "notes"})
                if INJECTION_RE.search(pr_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in VLM prompt '{pid}': prompt injection")
                if PROHIBITED_TRAIT_RE.search(pr_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in VLM prompt '{pid}': prohibited protected-trait language")
                if EMOTION_RE.search(pr_json):
                    errors.append(f"[{fpath.name}] Guardrail violation in VLM prompt '{pid}': emotion/expression inference forbidden")
            continue

        else:
            errors.append(f"[{fpath.name}] Unrecognized specification schema (expected DomainAgent, DomainRegistry, ConceptRegistry, ContextMapWeights, VlmPrompts, or RelabelGroups)")

    return {
        "passed": len(errors) == 0,
        "checked_files": len(files),
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="argus", description="Argus contribution validation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-contribution", help="Validate YAML specification safety & schemas")
    p_val.add_argument("path", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "validate-contribution":
        report = validate_contribution(args.path)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
