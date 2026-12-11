"""Unit tests verifying TypeScript Context Map aggregation, <=40 edge cap, short labels, and deterministic layout."""

from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = ROOT / "platform" / "ui"


def _esbuild_bin() -> Path:
    candidates = [
        UI_DIR / "node_modules" / ".bin" / "esbuild.cmd",
        UI_DIR / "node_modules" / ".bin" / "esbuild",
    ]
    for c in candidates:
        if c.exists():
            return c
    pytest.skip("esbuild not installed in platform/ui/node_modules")
    raise AssertionError("unreachable")


def _run_ts_layout_harness(js_body: str) -> dict:
    esbuild = _esbuild_bin()
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("Node.js runtime not installed")

    work_dir = UI_DIR / f".tmp-layout-test-{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        out_js = work_dir / "contextMapLayout.mjs"
        subprocess.run(
            [
                str(esbuild),
                str(UI_DIR / "src" / "components" / "contextMapLayout.ts"),
                f"--outfile={out_js}",
                "--bundle",
                "--format=esm",
                "--platform=node",
                "--packages=external",
            ],
            cwd=str(UI_DIR),
            check=True,
            capture_output=True,
            text=True,
        )
        runner = work_dir / "run_checks.mjs"
        runner.write_text(js_body.replace("./contextMapLayout.js", "./contextMapLayout.mjs"), encoding="utf-8")
        proc = subprocess.run(
            [node_exe, str(runner)],
            cwd=str(UI_DIR),
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip())
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_context_map_aggregation_default_edge_cap_and_determinism() -> None:
    harness = r"""
import assert from "node:assert/strict";
import {
  aggregateSharesConceptEdges,
  buildContextMapDisplayGraph,
  computeDefaultMinStrength,
  computeStructuredContextMapLayout,
  formatShortEntityLabel,
  formatShortVideoLabel,
  resolveVisibleLabels,
} from "./contextMapLayout.js";

// 1) Short label formatting
assert.equal(formatShortEntityLabel({ node_id: "e1", node_kind: "Entity", label: "Car-3 (highway-traffic.webm)", feed_id: "f", confidence: 0.9, source_agent: "det" }), "Car-3");
assert.equal(formatShortVideoLabel({ node_id: "cm:video:r1", node_kind: "Video", label: "highway-traffic_b4456b7e.webm", feed_id: "f", confidence: 1, source_agent: "s" }), "highway-traffic");

// 2) SHARES_CONCEPT count conservation (collapsed vs partially expanded)
const nodes = [
  { node_id: "cm:video:r1", run_id: "r1", node_kind: "Video", label: "clipA_12345678.mp4", feed_id: "f1", confidence: 1, source_agent: "cm", properties: { entity_count: 12, duration_sec: 10 } },
  { node_id: "cm:video:r2", run_id: "r2", node_kind: "Video", label: "clipB_87654321.mp4", feed_id: "f2", confidence: 1, source_agent: "cm", properties: { entity_count: 5, duration_sec: 10 } },
  { node_id: "cm:concept:vp", run_id: null, node_kind: "Concept", entity_type: "activity", label: "Vehicle Passing", feed_id: "cm", confidence: 0.9, source_agent: "c", properties: { cross_run: true, run_count: 2, member_count: 17, sensitivity: "standard" } },
];
const edges = [
  { edge_id: "vc:r1", src_id: "cm:video:r1", dst_id: "cm:concept:vp", rel_type: "SHARES_CONCEPT", relation: "shares_concept", t_start: "", t_end: "", confidence: 0.91, observed_or_inferred: "inferred", basis_type: "semantic", basis: "road scene", source_system: "concepts.v1", clip_uri: "", frame_offset_ms: 0, is_cross_run: false },
];
const runByEnt = new Map();
for (let i = 1; i <= 12; i++) {
  const id = `r1:car:${i}`;
  nodes.push({ node_id: id, run_id: "r1", node_kind: "Entity", entity_type: "car", label: `Car-${i} (clipA.mp4)`, feed_id: "f1", confidence: 0.85, source_agent: "det", properties: { class: "car", track_id: `Car-${i}` } });
  runByEnt.set(id, "r1");
  edges.push({ edge_id: `app:${id}`, src_id: id, dst_id: "cm:video:r1", rel_type: "APPEARED_IN", relation: "appeared_in", t_start: "", t_end: "", confidence: 1, observed_or_inferred: "observed", basis_type: "geometry", basis: "appeared", source_system: "cm", clip_uri: "", frame_offset_ms: 0, is_cross_run: false });
  edges.push({ edge_id: `sc:${id}`, src_id: id, dst_id: "cm:concept:vp", rel_type: "SHARES_CONCEPT", relation: "shares_concept", t_start: "", t_end: "", confidence: 0.88, observed_or_inferred: "inferred", basis_type: "semantic", basis: "moving", source_system: "concepts.v1", clip_uri: "", frame_offset_ms: 0, is_cross_run: false });
}
for (let i = 1; i <= 5; i++) {
  const id = `r2:car:${i}`;
  nodes.push({ node_id: id, run_id: "r2", node_kind: "Entity", entity_type: "car", label: `Car-${i} (clipB.mp4)`, feed_id: "f2", confidence: 0.85, source_agent: "det", properties: { class: "car", track_id: `Car-${i}` } });
  runByEnt.set(id, "r2");
  edges.push({ edge_id: `app:${id}`, src_id: id, dst_id: "cm:video:r2", rel_type: "APPEARED_IN", relation: "appeared_in", t_start: "", t_end: "", confidence: 1, observed_or_inferred: "observed", basis_type: "geometry", basis: "appeared", source_system: "cm", clip_uri: "", frame_offset_ms: 0, is_cross_run: false });
  edges.push({ edge_id: `sc:${id}`, src_id: id, dst_id: "cm:concept:vp", rel_type: "SHARES_CONCEPT", relation: "shares_concept", t_start: "", t_end: "", confidence: 0.84, observed_or_inferred: "inferred", basis_type: "semantic", basis: "moving", source_system: "concepts.v1", clip_uri: "", frame_offset_ms: 0, is_cross_run: false });
}

const underlyingSharesCount = edges.filter((e) => e.rel_type === "SHARES_CONCEPT").length;
assert.equal(underlyingSharesCount, 18);

const videoIdByRun = new Map([["r1", "cm:video:r1"], ["r2", "cm:video:r2"]]);
const collapsedAgg = aggregateSharesConceptEdges({ edges, videoIdByRun, runByEntityId: runByEnt, expandedEntityIds: new Set() });
assert.equal(collapsedAgg.length, 2);
assert.equal(collapsedAgg.reduce((s, e) => s + (e.observation_count || 1), 0), underlyingSharesCount);

const partialAgg = aggregateSharesConceptEdges({ edges, videoIdByRun, runByEntityId: runByEnt, expandedEntityIds: new Set(["r2:car:1", "r2:car:2"]) });
assert.equal(partialAgg.reduce((s, e) => s + (e.observation_count || 1), 0), underlyingSharesCount);

// 3) Class-group collapsing & APPEARED_IN omission
const dispCollapsed = buildContextMapDisplayGraph({
  nodes,
  edges,
  expandedGroupIds: new Set(),
  expandAllEntities: false,
  selectedNodeId: null,
  minStrength: 0.58,
  aggregateByPair: true,
  showSensitiveConcepts: false,
  hiddenConceptTypes: {},
  hiddenRunIds: {},
  hiddenRelTypes: {},
  activeCategories: { person: true, vehicle: true, object: true, zone: true, scene: true, video: true, concept: true },
  edgeSourceFilter: "all",
  showVlmInconsistent: false,
  maxDefaultEdges: 40,
  enforceDefaultCap: true,
});
assert.equal(dispCollapsed.edges.some((e) => e.rel_type === "APPEARED_IN"), false);
assert.equal(dispCollapsed.nodes.filter((n) => n.properties?.is_group_node).length, 2);
assert.equal(dispCollapsed.edges.length <= 40, true);

// 4) Default-edge-count <= 40 rule on noisy 90 cross-run edges
const noisyEdges = [...edges];
for (let k = 0; k < 90; k++) {
  const conf = 0.50 + (k / 90) * 0.46; // 0.50 .. 0.96
  noisyEdges.push({
    edge_id: `cross:${k}`,
    src_id: `cm:group:n${k}`,
    dst_id: `cm:group:m${k}`,
    rel_type: "SIMILAR_APPEARANCE_ATTRIBUTES",
    relation: "similar_appearance_attributes",
    t_start: "",
    t_end: "",
    confidence: conf,
    observed_or_inferred: "inferred",
    basis_type: "cosine",
    basis: "test",
    source_system: "context_map",
    clip_uri: "",
    frame_offset_ms: 0,
    is_cross_run: true,
  });
}
const autoMin = computeDefaultMinStrength(noisyEdges, 40, 0.58);
assert.ok(autoMin > 0.58, `expected auto threshold > 0.58 on 90 cross edges, got ${autoMin}`);

// Build many synthetic distinct group pairs to verify enforceDefaultCap <= 40
const manyNodes = [nodes[0], nodes[1]];
const manyEdges = [];
for (let i = 0; i < 65; i++) {
  const a = `r1:cls${i}:1`;
  const b = `r2:cls${i}:1`;
  manyNodes.push({ node_id: a, run_id: "r1", node_kind: "Entity", entity_type: `cls${i}`, label: `Obj-${i}`, feed_id: "f1", confidence: 0.9, source_agent: "det", properties: { class: `cls${i}`, track_id: `Obj-${i}` } });
  manyNodes.push({ node_id: b, run_id: "r2", node_kind: "Entity", entity_type: `cls${i}`, label: `Obj-${i}`, feed_id: "f2", confidence: 0.9, source_agent: "det", properties: { class: `cls${i}`, track_id: `Obj-${i}` } });
  manyEdges.push({ edge_id: `me:${i}`, src_id: a, dst_id: b, rel_type: "SIMILAR_MOTION", relation: "similar_motion", t_start: "", t_end: "", confidence: 0.96, observed_or_inferred: "inferred", basis_type: "rule", basis: "speed", source_system: "cm", clip_uri: "", frame_offset_ms: 0, is_cross_run: true });
}
const cappedDisp = buildContextMapDisplayGraph({
  nodes: manyNodes,
  edges: manyEdges,
  expandedGroupIds: new Set(),
  expandAllEntities: false,
  selectedNodeId: null,
  minStrength: 0.95,
  aggregateByPair: true,
  showSensitiveConcepts: false,
  hiddenConceptTypes: {},
  hiddenRunIds: {},
  hiddenRelTypes: {},
  activeCategories: { person: true, vehicle: true, object: true, zone: true, scene: true, video: true, concept: true },
  edgeSourceFilter: "all",
  showVlmInconsistent: false,
  maxDefaultEdges: 40,
  enforceDefaultCap: true,
});
assert.ok(cappedDisp.edges.length <= 40, `expected <= 40 edges, got ${cappedDisp.edges.length}`);

// 5) Deterministic seeded layout & zoom-gated entity label visibility
const lay1 = computeStructuredContextMapLayout({ nodes: dispCollapsed.nodes, edges: dispCollapsed.edges, viewportWidth: 1200, viewportHeight: 620, layoutMode: "clustered", runIndexById: dispCollapsed.runIndexById });
const lay2 = computeStructuredContextMapLayout({ nodes: dispCollapsed.nodes, edges: dispCollapsed.edges, viewportWidth: 1200, viewportHeight: 620, layoutMode: "clustered", runIndexById: dispCollapsed.runIndexById });
assert.deepEqual(lay1.simNodes.map((n) => [n.node_id, n.x, n.y]), lay2.simNodes.map((n) => [n.node_id, n.x, n.y]));

const dispExpanded = buildContextMapDisplayGraph({
  nodes,
  edges,
  expandedGroupIds: new Set(["cm:group:r1:car"]),
  expandAllEntities: false,
  selectedNodeId: null,
  minStrength: 0.58,
  aggregateByPair: true,
  showSensitiveConcepts: false,
  hiddenConceptTypes: {},
  hiddenRunIds: {},
  hiddenRelTypes: {},
  activeCategories: { person: true, vehicle: true, object: true, zone: true, scene: true, video: true, concept: true },
  edgeSourceFilter: "all",
  showVlmInconsistent: false,
  maxDefaultEdges: 40,
  enforceDefaultCap: false,
});
const layExp = computeStructuredContextMapLayout({ nodes: dispExpanded.nodes, edges: dispExpanded.edges, viewportWidth: 1200, viewportHeight: 620, layoutMode: "clustered", runIndexById: dispExpanded.runIndexById });
const lblZoomOut = resolveVisibleLabels({ nodes: layExp.simNodes, transform: { x: 0, y: 0, k: 0.8 }, selectedNodeId: null, hoveredNodeId: null });
assert.equal(lblZoomOut.has("r1:car:1"), false);
const lblHovered = resolveVisibleLabels({ nodes: layExp.simNodes, transform: { x: 0, y: 0, k: 0.8 }, selectedNodeId: null, hoveredNodeId: "r1:car:1" });
assert.equal(lblHovered.has("r1:car:1"), true);

console.log(JSON.stringify({
  ok: true,
  underlyingSharesCount,
  autoMin,
  cappedEdgeCount: cappedDisp.edges.length,
}));
"""
    res = _run_ts_layout_harness(harness)
    assert res["ok"] is True
    assert res["underlyingSharesCount"] == 18
    assert res["cappedEdgeCount"] <= 40
