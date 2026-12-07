from __future__ import annotations

from pathlib import Path
import yaml

from argus_common.contrib_cli import validate_contribution


REQUIRED_DOMAINS = {
    "sports",
    "hospital_healthcare",
    "traffic_road",
    "manufacturing_industrial",
    "warehouse_logistics",
    "retail_store",
    "office_corporate",
    "home_residential",
    "construction_site",
    "banking_atm",
    "education_campus",
    "hospitality",
    "public_transport",
    "parking_lot",
    "perimeter_infrastructure",
    "general",
}


def test_domain_registry_validates_with_contrib_cli() -> None:
    reg_path = Path(__file__).resolve().parents[2] / "platform" / "registry" / "domains.yaml"
    assert reg_path.exists()
    res = validate_contribution(reg_path)
    assert res["passed"] is True, res["errors"]
    assert res["checked_files"] == 1

    data = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    domains = {d["id"]: d for d in data["domains"]}
    assert REQUIRED_DOMAINS.issubset(domains.keys())
    assert len(domains) == 16
    assert domains["general"].get("is_fallback") is True
    assert len([st["id"] for st in domains["sports"]["sub_types"]]) == 6
    assert len([st["id"] for st in domains["hospital_healthcare"]["sub_types"]]) == 5


def test_domain_registry_rejects_missing_fields_and_forbidden_traits(tmp_path: Path) -> None:
    reg_path = Path(__file__).resolve().parents[2] / "platform" / "registry" / "domains.yaml"
    doc = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    doc["domains"][0]["typical_scene_cues"].append("infer athlete age group and emotion")
    bad_file = tmp_path / "bad_domains.yaml"
    bad_file.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    res = validate_contribution(bad_file)
    assert res["passed"] is False
    assert any("Guardrail violation" in e for e in res["errors"])

    # Also test schema error when sub_types is empty
    doc2 = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    doc2["domains"][1]["sub_types"] = []
    bad_schema_file = tmp_path / "bad_schema_domains.yaml"
    bad_schema_file.write_text(yaml.safe_dump(doc2, sort_keys=False), encoding="utf-8")
    res2 = validate_contribution(bad_schema_file)
    assert res2["passed"] is False
    assert any("schema error" in e.lower() for e in res2["errors"])
