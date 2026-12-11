"""Deterministic, model-free summary builder for Cross-Video Context Maps.

Generates human-readable plain text and structured clickable sections purely from
stored Context Map nodes, edges, and active UI filters using fixed templates.
No VLM, no LLM, and no identity inference are ever involved.
"""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Any

from argus_common.schemas import ContextMapRecord

BANNED_SUMMARY_PHRASES: tuple[str, ...] = (
    "same person",
    "same vehicle",
    "match of individuals",
    "identity",
)

_UPLOAD_HEX_SUFFIX_RE = re.compile(r"_[0-9a-fA-F]{6,12}(\.[A-Za-z0-9]{2,5})?$")
_STRUCTURAL_REL_TYPES: frozenset[str] = frozenset({"APPEARED_IN", "GROUP_MEMBER"})
_MAX_OVERVIEW_RUNS = 4
_MAX_UNIQUE_ITEMS_PER_VIDEO = 4
_MAX_VIDEOS_PER_CONCEPT = 4


def clean_video_name(raw_name: str | None) -> str:
    """Strip directory prefix and upload random hex suffixes (e.g. `_a1b2c3d4`)."""
    raw = str(raw_name or "").strip()
    if not raw:
        return "untitled"
    # Normalize Windows/POSIX slashes before extracting basename
    base = PurePath(raw.replace("\\", "/")).name or raw
    cleaned = _UPLOAD_HEX_SUFFIX_RE.sub(r"\1", base)
    return cleaned or base


def _parse_filter_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip() for part in value]
    else:
        items = [str(value).strip()]
    seen: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen


def _title_class(cls: str) -> str:
    norm = cls.strip()
    if not norm:
        return "Object"
    if norm.lower() in {"object (unidentified)", "unidentified object"}:
        return "Object (unidentified)"
    return " ".join(part.capitalize() for part in re.split(r"[\s_]+", norm) if part) or "Object"


def _inspect_entity_label(node: dict[str, Any]) -> dict[str, Any]:
    """Return canonical class, display class, relabelled flag, and unidentified flag."""
    props = node.get("properties") or {}
    prov = str(props.get("label_provenance") or node.get("source_agent") or "").strip()
    prov_lower = prov.lower()
    raw_class = str(props.get("class") or node.get("entity_type") or "object").strip()
    canonical_class = raw_class.lower() or "object"
    refined_raw = str(props.get("refined_label") or node.get("entity_type") or raw_class or "object").strip()
    det_class = str(props.get("detector_class") or raw_class).strip()
    short_label = str(props.get("short_label") or node.get("track_id") or "").strip()

    is_unidentified = (
        "unidentified" in refined_raw.lower()
        or "object (unidentified)" in short_label.lower()
        or "unidentified" in prov_lower
    )
    is_relabelled = (not is_unidentified) and (
        "crop relabel:" in prov_lower
        or (bool(refined_raw) and bool(det_class) and refined_raw.lower() != det_class.lower())
    )
    if is_unidentified:
        display_class = "Object (unidentified)"
        canonical_for_group = "object (unidentified)" if canonical_class == "object (unidentified)" else canonical_class
    else:
        display_class = _title_class(refined_raw)
        canonical_for_group = canonical_class
    return {
        "canonical_class": canonical_for_group,
        "display_class": display_class,
        "is_relabelled": is_relabelled,
        "is_unidentified": is_unidentified,
        "provenance": prov or "detector",
        "short_label": short_label or str(node.get("node_id", "")),
    }


def _recompute_edge_without_vlm(edge: dict[str, Any]) -> dict[str, Any]:
    """Mirror `filter_context_map_graph` renormalization when `include_vlm` is False."""
    e_copy = dict(edge)
    ev = dict(e_copy.get("evidence") or {})
    breakdown = [dict(row) for row in ev.get("component_breakdown", [])]
    if breakdown and any(row.get("component") == "vlm_activity" and row.get("active") for row in breakdown):
        rem_rows = [row for row in breakdown if row.get("component") != "vlm_activity" and row.get("active")]
        rem_w = max(1e-6, sum(float(row.get("weight", 0.0)) for row in rem_rows))
        new_dot = sum(float(row.get("weight", 0.0)) * float(row.get("score", 0.0)) for row in rem_rows)
        new_conf = round(min(1.0, max(0.0, new_dot / rem_w)), 4)
        new_bd = []
        for row in breakdown:
            r = dict(row)
            if r.get("component") == "vlm_activity":
                r["active"] = False
                r["score"] = 0.0
                r["weighted_contribution"] = 0.0
            elif r.get("active"):
                r["weighted_contribution"] = round((float(r.get("weight", 0.0)) * float(r.get("score", 0.0))) / rem_w, 4)
            new_bd.append(r)
        ev["component_breakdown"] = new_bd
        ev["fused_confidence"] = new_conf
        ev["includes_vlm_signal"] = False
        e_copy["evidence"] = ev
        e_copy["confidence"] = new_conf
        e_copy["includes_vlm_signal"] = False
        if e_copy.get("badge_text") == "includes VLM-derived signal":
            e_copy["badge_text"] = ""
        basis_parts = [
            part.strip()
            for part in str(e_copy.get("basis", "")).split(";")
            if "includes vlm-derived signal" not in part.lower()
        ]
        e_copy["basis"] = "; ".join(p for p in basis_parts if p)
        ev["basis"] = e_copy["basis"]
    return e_copy


def _assert_no_banned_phrases(text: str) -> None:
    lower = text.lower()
    for phrase in BANNED_SUMMARY_PHRASES:
        if phrase in lower:
            raise ValueError(f"Generated Context Map summary violated anti-identity guardrail ('{phrase}')")


def build_context_map_summary(
    map_record: ContextMapRecord,
    edges: list[dict[str, Any]],
    nodes: list[dict[str, Any]],
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic template summary of the filtered Context Map.

    Args:
        map_record: Stored `ContextMapRecord` (must reference >= 2 runs).
        edges: Full or filtered edge dicts belonging to the map.
        nodes: Full or filtered node dicts belonging to the map.
        filters: Active filter state (`min_strength`, `include_possible`,
            `include_vlm`, `concept_filter`, `run_filter`).
    """
    distinct_runs = [rid for rid in dict.fromkeys(map_record.run_ids or []) if rid]
    if len(distinct_runs) < 2:
        raise ValueError("Context Map summary requires at least 2 distinct analysis runs.")

    flt = filters or {}
    min_strength = float(flt.get("min_strength", 0.0) or 0.0)
    min_strength = max(0.0, min(1.0, min_strength))
    include_possible = bool(flt.get("include_possible", True))
    include_vlm = bool(flt.get("include_vlm", True))
    concept_tokens = _parse_filter_tokens(flt.get("concept_filter"))
    concept_tokens_lower = {tok.lower() for tok in concept_tokens}
    run_tokens = _parse_filter_tokens(flt.get("run_filter"))
    run_tokens_set = set(run_tokens)

    # 1. Filter nodes deterministically
    kept_nodes: list[dict[str, Any]] = []
    kept_node_by_id: dict[str, dict[str, Any]] = {}
    removed_sensitive_concept_ids: set[str] = set()

    for node in nodes:
        nid = str(node.get("node_id", ""))
        kind = str(node.get("node_kind", ""))
        props = node.get("properties") or {}
        if kind == "Concept":
            sensitivity = str(props.get("sensitivity", "standard")).lower()
            if not include_possible and sensitivity == "sensitive":
                removed_sensitive_concept_ids.add(nid)
                continue
            if concept_tokens_lower:
                cid = str(props.get("concept_id") or nid.replace("cm:concept:", "")).lower()
                ctype = str(props.get("concept_type") or node.get("entity_type") or "").lower()
                clabel = str(node.get("label") or "").lower()
                if not ({cid, ctype, clabel} & concept_tokens_lower):
                    continue
        elif kind in {"Video", "Entity"}:
            rid = str(node.get("run_id") or "")
            if run_tokens_set and rid not in run_tokens_set:
                continue
        kept_nodes.append(node)
        kept_node_by_id[nid] = node

    # 2. Filter edges deterministically under active slider & toggles
    non_structural_edges = [
        e for e in edges if str(e.get("rel_type", "")) not in _STRUCTURAL_REL_TYPES
    ]
    active_edges: list[dict[str, Any]] = []
    for edge in non_structural_edges:
        src_id = str(edge.get("src_id", ""))
        dst_id = str(edge.get("dst_id", ""))
        if src_id not in kept_node_by_id or dst_id not in kept_node_by_id:
            continue
        if not include_possible and (
            str(edge.get("sensitivity", "")).lower() == "sensitive"
            or src_id in removed_sensitive_concept_ids
            or dst_id in removed_sensitive_concept_ids
        ):
            continue
        src_sys = str(edge.get("source_system", ""))
        if not include_vlm and (edge.get("edge_source") == "vlm_proposed" or src_sys.startswith("vlm:")):
            continue
        e_norm = _recompute_edge_without_vlm(edge) if not include_vlm else dict(edge)
        conf = float(e_norm.get("confidence", 0.0) or 0.0)
        if conf < min_strength:
            continue
        active_edges.append(e_norm)

    # 3. Collect per-video metadata and entity groupings
    video_nodes = [n for n in kept_nodes if str(n.get("node_kind", "")) == "Video"]
    entity_nodes = [n for n in kept_nodes if str(n.get("node_kind", "")) == "Entity"]

    entities_by_run: dict[str, list[dict[str, Any]]] = {}
    entity_info_by_id: dict[str, dict[str, Any]] = {}
    relabelled_total = 0
    unidentified_total = 0

    for enode in entity_nodes:
        rid = str(enode.get("run_id") or "")
        info = _inspect_entity_label(enode)
        info["run_id"] = rid
        info["node_id"] = str(enode.get("node_id", ""))
        entity_info_by_id[info["node_id"]] = info
        entities_by_run.setdefault(rid, []).append(info)
        if info["is_relabelled"]:
            relabelled_total += 1
        if info["is_unidentified"]:
            unidentified_total += 1

    # Include run IDs from map_record if Video nodes are filtered ONLY when run_filter is empty;
    # otherwise reflect filtered videos cleanly.
    video_entries: list[dict[str, Any]] = []
    run_clean_name: dict[str, str] = {}
    seen_rids: set[str] = set()
    for vnode in video_nodes:
        rid = str(vnode.get("run_id") or str(vnode.get("node_id", "")).replace("cm:video:", ""))
        seen_rids.add(rid)
        props = vnode.get("properties") or {}
        cname = clean_video_name(str(props.get("source_name") or vnode.get("label") or rid))
        run_clean_name[rid] = cname
        dur = float(props.get("duration_sec", 0.0) or 0.0)
        domain_label = str(props.get("domain_name") or props.get("domain_id") or "General")
        sub_label = str(props.get("sub_type_name") or props.get("sub_type") or "").strip()
        if sub_label and sub_label.lower() not in {"general", "general_scene", "general scene", domain_label.lower()}:
            domain_display = f"{domain_label} ({sub_label})"
        else:
            domain_display = domain_label

        run_ents = sorted(entities_by_run.get(rid, []), key=lambda item: (item["canonical_class"], item["node_id"]))
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for info in run_ents:
            key = (
                ("__unidentified__", "Object (unidentified)")
                if info["is_unidentified"]
                else (info["canonical_class"], info["display_class"])
            )
            bucket = grouped.setdefault(
                key,
                {
                    "canonical_class": info["canonical_class"],
                    "display_class": info["display_class"],
                    "count": 0,
                    "relabelled_count": 0,
                    "unidentified_count": 0,
                },
            )
            bucket["canonical_class"] = min(bucket["canonical_class"], info["canonical_class"])
            bucket["count"] += 1
            if info["is_relabelled"]:
                bucket["relabelled_count"] += 1
            if info["is_unidentified"]:
                bucket["unidentified_count"] += 1

        group_chips: list[dict[str, Any]] = []
        group_texts: list[str] = []
        for (_ccls, dcls), bucket in sorted(
            grouped.items(),
            key=lambda kv: (-int(kv[1]["count"]), kv[0][1].lower(), kv[0][0]),
        ):
            cnt = int(bucket["count"])
            target_gid = f"cm:group:{rid}:{bucket['canonical_class']}"
            if bucket["unidentified_count"] > 0 or dcls == "Object (unidentified)":
                lbl = f"Object (unidentified) x{cnt}"
            elif bucket["relabelled_count"] > 0:
                lbl = f"{dcls} x{cnt} (relabelled)"
            else:
                lbl = f"{dcls} x{cnt}"
            group_texts.append(lbl)
            group_chips.append(
                {
                    "kind": "group",
                    "node_id": target_gid,
                    "run_id": rid,
                    "label": lbl,
                    "count": cnt,
                    "relabelled": bucket["relabelled_count"] > 0,
                    "unidentified": bucket["unidentified_count"] > 0,
                }
            )

        class_summary = ", ".join(group_texts) if group_texts else "0 tracked entities"
        line = f"{cname} ({dur:.1f}s, {domain_display}): {len(run_ents)} {'entity' if len(run_ents) == 1 else 'entities'} — {class_summary}"
        video_entries.append(
            {
                "run_id": rid,
                "video_node_id": str(vnode.get("node_id", f"cm:video:{rid}")),
                "clean_name": cname,
                "duration_sec": round(dur, 2),
                "domain": domain_display,
                "entity_count": len(run_ents),
                "group_chips": group_chips,
                "line": line,
            }
        )

    for rid in distinct_runs:
        if rid not in run_clean_name:
            run_clean_name[rid] = rid

    video_entries.sort(key=lambda item: (item["clean_name"].lower(), item["run_id"]))

    # 4. Build sections (skip empty sections except Overview, Shared concepts edge-case notice, Notes)
    sections: list[dict[str, Any]] = []

    # --- Section 1: Overview ---
    displayed_videos = video_entries[:_MAX_OVERVIEW_RUNS] if len(video_entries) >= 5 else video_entries
    overflow_videos = max(0, len(video_entries) - len(displayed_videos))
    overview_items: list[dict[str, Any]] = [
        {
            "text": v["line"],
            "node_id": v["video_node_id"],
            "run_id": v["run_id"],
            "chips": v["group_chips"],
        }
        for v in displayed_videos
    ]
    if overflow_videos > 0:
        overview_items.append({"text": f"+{overflow_videos} more videos ({len(video_entries)} total)"})
    sections.append(
        {
            "key": "overview",
            "heading": "Overview",
            "items": overview_items,
        }
    )

    # --- Analyze Concept membership from active SHARES_CONCEPT edges ---
    concept_nodes_by_id: dict[str, dict[str, Any]] = {
        str(n.get("node_id", "")): n for n in kept_nodes if str(n.get("node_kind", "")) == "Concept"
    }
    concept_edges: dict[str, list[dict[str, Any]]] = {}
    for edge in active_edges:
        if str(edge.get("rel_type", "")) != "SHARES_CONCEPT":
            continue
        src_id = str(edge.get("src_id", ""))
        dst_id = str(edge.get("dst_id", ""))
        cid = dst_id if dst_id.startswith("cm:concept:") else src_id
        if cid in concept_nodes_by_id:
            concept_edges.setdefault(cid, []).append(edge)

    shared_concepts: list[dict[str, Any]] = []
    single_run_concepts: list[dict[str, Any]] = []

    for cid, cnode in concept_nodes_by_id.items():
        c_edges = concept_edges.get(cid, [])
        if not c_edges:
            continue
        props = cnode.get("properties") or {}
        cname = str(cnode.get("label") or props.get("concept_name") or cid)
        sensitivity = str(props.get("sensitivity", "standard")).lower()
        is_sensitive = sensitivity == "sensitive"
        max_conf = max(float(e.get("confidence", 0.0) or 0.0) for e in c_edges)
        runs_set: set[str] = set()
        entity_ids: set[str] = set()
        for e in c_edges:
            src_id = str(e.get("src_id", ""))
            dst_id = str(e.get("dst_id", ""))
            member_id = dst_id if src_id == cid else src_id
            if member_id.startswith("cm:video:"):
                rid = member_id[len("cm:video:") :]
                if rid:
                    runs_set.add(rid)
            else:
                info = entity_info_by_id.get(member_id)
                if info and info.get("run_id"):
                    runs_set.add(str(info["run_id"]))
                    entity_ids.add(member_id)
                else:
                    ra = str(e.get("run_id_a") or "")
                    if ra:
                        runs_set.add(ra)
                    entity_ids.add(member_id)

        run_names_sorted = sorted(
            ((run_clean_name.get(rid, rid), rid) for rid in runs_set),
            key=lambda pair: (pair[0].lower(), pair[1]),
        )
        display_title = f"{cname} [possible, unverified]" if is_sensitive else cname
        if len(runs_set) >= 2:
            if len(run_names_sorted) >= 5:
                vid_list_str = ", ".join(p[0] for p in run_names_sorted[:_MAX_VIDEOS_PER_CONCEPT]) + f", +{len(run_names_sorted) - _MAX_VIDEOS_PER_CONCEPT} more"
            else:
                vid_list_str = ", ".join(p[0] for p in run_names_sorted)
            ent_cnt = len(entity_ids)
            ent_phrase = f"{ent_cnt} {'entity' if ent_cnt == 1 else 'entities'}" if ent_cnt > 0 else f"{len(runs_set)} videos (scene-level)"
            pct = round(max_conf * 100)
            shared_concepts.append(
                {
                    "concept_node_id": cid,
                    "concept_name": display_title,
                    "confidence": round(max_conf, 4),
                    "confidence_pct": pct,
                    "videos": [p[0] for p in run_names_sorted],
                    "run_ids": [p[1] for p in run_names_sorted],
                    "entity_count": ent_cnt,
                    "is_sensitive": is_sensitive,
                    "text": f"{display_title} ({pct}% similarity confidence): across {vid_list_str} — {ent_phrase} linked",
                }
            )
        elif len(runs_set) == 1:
            only_rid = next(iter(runs_set))
            single_run_concepts.append(
                {
                    "run_id": only_rid,
                    "clean_name": run_clean_name.get(only_rid, only_rid),
                    "concept_node_id": cid,
                    "label": display_title,
                    "confidence": round(max_conf, 4),
                }
            )

    shared_concepts.sort(
        key=lambda sc: (-sc["confidence"], -len(sc["videos"]), -sc["entity_count"], sc["concept_name"].lower(), sc["concept_node_id"])
    )

    # --- Section 2: Shared concepts ---
    if shared_concepts:
        sc_display = shared_concepts[:6] if len(video_entries) >= 5 and len(shared_concepts) > 6 else shared_concepts
        sc_items: list[dict[str, Any]] = [
            {
                "text": sc["text"],
                "chips": [
                    {
                        "kind": "concept",
                        "node_id": sc["concept_node_id"],
                        "label": sc["concept_name"],
                        "confidence_pct": sc["confidence_pct"],
                        "sensitive": sc["is_sensitive"],
                    }
                ],
            }
            for sc in sc_display
        ]
        if len(shared_concepts) > len(sc_display):
            sc_items.append({"text": f"+{len(shared_concepts) - len(sc_display)} more shared concepts"})
    else:
        sc_items = [{"text": "No shared concepts above the current threshold."}]

    sections.append(
        {
            "key": "shared_concepts",
            "heading": "Shared concepts",
            "items": sc_items,
        }
    )

    # --- Section 3: Strongest cross-video links (top 3 by fused score) ---
    cross_edges = [e for e in active_edges if bool(e.get("is_cross_run"))]
    cross_edges.sort(
        key=lambda e: (
            -round(float(e.get("confidence", 0.0) or 0.0), 4),
            str(e.get("rel_type", "")),
            str(e.get("src_id", "")),
            str(e.get("dst_id", "")),
        )
    )
    if cross_edges:
        link_items: list[dict[str, Any]] = []
        for edge in cross_edges[:3]:
            src_id = str(edge.get("src_id", ""))
            dst_id = str(edge.get("dst_id", ""))
            rel_type = str(edge.get("rel_type", "SIMILAR_MOTION"))
            conf = float(edge.get("confidence", 0.0) or 0.0)
            pct = round(conf * 100)
            basis_verbatim = str(edge.get("basis", "")).strip()

            def _endpoint_desc(nid: str) -> tuple[str, dict[str, Any] | None]:
                node = kept_node_by_id.get(nid, {})
                nkind = str(node.get("node_kind", ""))
                if nkind == "Video":
                    rid = str(node.get("run_id") or nid.replace("cm:video:", ""))
                    vname = run_clean_name.get(rid, clean_video_name(str(node.get("label") or rid)))
                    return f"Scene ({vname})", None
                info = entity_info_by_id.get(nid)
                if info:
                    rid = info["run_id"]
                    vname = run_clean_name.get(rid, rid)
                    suffix = " (relabelled)" if info["is_relabelled"] else ""
                    lbl_cls = f"{info['display_class']}{suffix}"
                    gid = f"cm:group:{rid}:{info['canonical_class']}"
                    return f"{lbl_cls} ({vname})", {"kind": "group", "node_id": gid, "run_id": rid, "label": f"{lbl_cls} · {vname}"}
                return str(node.get("label") or nid), None

            desc_a, chip_a = _endpoint_desc(src_id)
            desc_b, chip_b = _endpoint_desc(dst_id)
            chips = [c for c in (chip_a, chip_b) if c is not None]
            link_items.append(
                {
                    "text": f"{rel_type} ({pct}%): {desc_a} <-> {desc_b} — basis: {basis_verbatim}",
                    "edge_id": str(edge.get("edge_id", "")),
                    "rel_type": rel_type,
                    "confidence_pct": pct,
                    "basis": basis_verbatim,
                    "chips": chips,
                }
            )
        sections.append(
            {
                "key": "strongest_links",
                "heading": "Strongest cross-video links",
                "items": link_items,
            }
        )

    # --- Section 4: Only in one video ---
    if len(video_entries) >= 2:
        runs_by_display_class: dict[str, set[str]] = {}
        class_group_info: dict[tuple[str, str], str] = {}
        for info in sorted(entity_info_by_id.values(), key=lambda x: (x["canonical_class"], x["node_id"])):
            dcls = info["display_class"]
            rid = info["run_id"]
            runs_by_display_class.setdefault(dcls, set()).add(rid)
            class_group_info.setdefault((rid, dcls), f"cm:group:{rid}:{info['canonical_class']}")

        unique_per_run: dict[str, dict[str, Any]] = {}
        for dcls, rids in sorted(runs_by_display_class.items(), key=lambda kv: kv[0].lower()):
            if len(rids) == 1:
                only_rid = next(iter(rids))
                entry = unique_per_run.setdefault(
                    only_rid,
                    {"run_id": only_rid, "clean_name": run_clean_name.get(only_rid, only_rid), "classes": [], "concepts": []},
                )
                entry["classes"].append(
                    {
                        "label": dcls,
                        "node_id": class_group_info.get((only_rid, dcls), f"cm:video:{only_rid}"),
                    }
                )

        for sc_one in sorted(single_run_concepts, key=lambda x: (x["clean_name"].lower(), x["label"].lower(), x["concept_node_id"])):
            rid = sc_one["run_id"]
            entry = unique_per_run.setdefault(
                rid,
                {"run_id": rid, "clean_name": sc_one["clean_name"], "classes": [], "concepts": []},
            )
            entry["concepts"].append({"label": sc_one["label"], "node_id": sc_one["concept_node_id"]})

        if unique_per_run:
            uniq_items: list[dict[str, Any]] = []
            ordered_unique = sorted(unique_per_run.values(), key=lambda u: (u["clean_name"].lower(), u["run_id"]))
            for u in ordered_unique[:_MAX_OVERVIEW_RUNS] if len(ordered_unique) >= 5 else ordered_unique:
                parts: list[str] = []
                chips: list[dict[str, Any]] = []
                if u["classes"]:
                    cls_shown = u["classes"][:_MAX_UNIQUE_ITEMS_PER_VIDEO]
                    cls_str = ", ".join(c["label"] for c in cls_shown)
                    if len(u["classes"]) > len(cls_shown):
                        cls_str += f", +{len(u['classes']) - len(cls_shown)} more"
                    parts.append(f"classes: {cls_str}")
                    for c in cls_shown:
                        chips.append({"kind": "group", "node_id": c["node_id"], "run_id": u["run_id"], "label": c["label"]})
                if u["concepts"]:
                    cpt_shown = u["concepts"][:_MAX_UNIQUE_ITEMS_PER_VIDEO]
                    cpt_str = ", ".join(c["label"] for c in cpt_shown)
                    if len(u["concepts"]) > len(cpt_shown):
                        cpt_str += f", +{len(u['concepts']) - len(cpt_shown)} more"
                    parts.append(f"concepts: {cpt_str}")
                    for c in cpt_shown:
                        chips.append({"kind": "concept", "node_id": c["node_id"], "label": c["label"]})
                uniq_items.append(
                    {
                        "text": f"Only in {u['clean_name']}: {'; '.join(parts)}",
                        "run_id": u["run_id"],
                        "chips": chips,
                    }
                )
            if len(ordered_unique) >= 5 and len(ordered_unique) > _MAX_OVERVIEW_RUNS:
                uniq_items.append({"text": f"+{len(ordered_unique) - _MAX_OVERVIEW_RUNS} more videos with unique items"})
            sections.append(
                {
                    "key": "unique_to_one_video",
                    "heading": "Only in one video",
                    "items": uniq_items,
                }
            )

    # --- Section 5: Notes ---
    note_items: list[dict[str, Any]] = [
        {
            "text": "Confidence values represent cross-video similarity or rule strength, not accuracy.",
        }
    ]
    if relabelled_total > 0 or unidentified_total > 0:
        lbl_parts: list[str] = []
        if relabelled_total > 0:
            lbl_parts.append(f"{relabelled_total} crop-relabelled entity label(s)")
        if unidentified_total > 0:
            lbl_parts.append(f"{unidentified_total} marked Object (unidentified)")
        note_items.append(
            {
                "text": f"Label provenance notice: {' and '.join(lbl_parts)} present; none are human-verified ground truth.",
            }
        )
    if str(map_record.status).lower() == "outdated":
        reason = str(map_record.invalidated_reason or "One or more source videos were deleted.")
        note_items.append(
            {
                "text": f"Outdated Context Map: {reason} Rebuild the Context Map to refresh.",
            }
        )
    if len(entity_nodes) == 0:
        note_items.append(
            {
                "text": "Zero tracked entities present across the selected runs under active filters.",
            }
        )
    sections.append(
        {
            "key": "notes",
            "heading": "Notes",
            "items": note_items,
        }
    )

    min_pct = round(min_strength * 100)
    based_on_line = (
        f"Based on: {len(active_edges)} edges at min strength {min_pct}%, "
        f"possible/unverified: {'ON' if include_possible else 'OFF'}, "
        f"VLM signal: {'ON' if include_vlm else 'OFF'}"
    )
    based_on = {
        "edge_count": len(active_edges),
        "total_edge_count": len(non_structural_edges),
        "min_strength": round(min_strength, 4),
        "min_strength_pct": min_pct,
        "include_possible": include_possible,
        "include_vlm": include_vlm,
        "concept_filter": concept_tokens,
        "run_filter": run_tokens,
        "line": based_on_line,
    }

    lines: list[str] = [
        f"{map_record.name} — Summary",
        "Built from map data, no model. Confidence is similarity, not accuracy.",
        based_on_line,
    ]
    for sec in sections:
        lines.append("")
        lines.append(f"{sec['heading']}:")
        for item in sec["items"]:
            lines.append(f"- {item['text']}")
    full_text = "\n".join(lines).strip()
    _assert_no_banned_phrases(full_text)

    return {
        "context_map_id": map_record.context_map_id,
        "name": map_record.name,
        "status": map_record.status,
        "invalidated_reason": map_record.invalidated_reason,
        "built_notice": "Built from map data, no model",
        "similarity_notice": "Confidence values represent similarity scores, not accuracy.",
        "text": full_text,
        "sections": sections,
        "based_on": based_on,
    }
