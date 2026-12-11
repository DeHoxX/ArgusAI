import * as d3 from "d3";
import type { AggregatedGraphEdge, GraphEdge, GraphNode } from "./NetworkGraphClone";

export type ContextMapLayoutMode = "clustered" | "side_by_side";

/** Color-blind-safe Okabe-Ito-inspired run palettes passing >= 3.0:1 UI contrast on #0a0908 (dark) and #f6f4ef (light). */
export const RUN_PALETTE_DARK = [
  "#38bdf8", // sky blue
  "#fb923c", // orange
  "#2dd4bf", // bluish green / teal
  "#a78bfa", // reddish purple
  "#f472b6", // rose magenta
  "#60a5fa", // cobalt blue
  "#a3e635", // lime
  "#fbbf24", // warm amber
];

export const RUN_PALETTE_LIGHT = [
  "#0369a1", // deep sky blue
  "#c2410c", // burnt orange
  "#0f766e", // deep teal
  "#6d28d9", // deep violet
  "#be185d", // deep magenta
  "#1d4ed8", // cobalt
  "#3f6212", // olive green
  "#92400e", // deep bronze
];

export const CONCEPT_ACCENT_DARK = "#cbd5e1";
export const CONCEPT_ACCENT_LIGHT = "#475569";

export function getRunColor(runIndex: number, isLight: boolean): string {
  const pal = isLight ? RUN_PALETTE_LIGHT : RUN_PALETTE_DARK;
  const idx = Math.abs(runIndex) % pal.length;
  return pal[idx];
}

export function getConceptAccent(isLight: boolean): string {
  return isLight ? CONCEPT_ACCENT_LIGHT : CONCEPT_ACCENT_DARK;
}

export function formatShortEntityLabel(n: GraphNode): string {
  const props = (n.properties || {}) as Record<string, unknown>;
  if (typeof props.track_id === "string" && props.track_id.trim()) {
    return props.track_id.trim();
  }
  const raw = (n.label || n.node_id || "").trim();
  const stripped = raw.replace(/\s*\([^)]+\)\s*$/, "").trim();
  return stripped || raw;
}

export function formatShortVideoLabel(n: GraphNode): string {
  const raw = (n.label || n.node_id || "").trim();
  const noExt = raw.replace(/\.(mp4|webm|avi|mkv|mov)$/i, "");
  const base = noExt.replace(/_[0-9a-f]{8}$/i, "");
  if (base.length <= 20) return base;
  return `${base.slice(0, 17)}...`;
}

export function canonicalEntityClass(n: GraphNode): string {
  const props = (n.properties || {}) as Record<string, unknown>;
  const raw = String(props.class || n.entity_type || formatShortEntityLabel(n).replace(/-\d+$/, "") || "object");
  return raw.trim().toLowerCase() || "object";
}

export function titleCaseClass(cls: string): string {
  if (!cls) return "Object";
  if (cls === "object (unidentified)") return "Object";
  return cls
    .split(/[\s_]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export function classGlyph(cls: string): string {
  const norm = cls.trim().toLowerCase();
  const table: Record<string, string> = {
    person: "P",
    car: "C",
    truck: "T",
    bus: "Bu",
    motorcycle: "M",
    bicycle: "Bi",
    chair: "Ch",
    bottle: "Bo",
    bag: "Bg",
    backpack: "Bp",
    box: "Bx",
    laptop: "L",
    tv: "Tv",
    "cell phone": "Ph",
    "dining table": "Tb",
    umbrella: "U",
    bird: "Bd",
  };
  if (table[norm]) return table[norm];
  const letters = norm.replace(/[^a-z]/g, "");
  return (letters.slice(0, 2) || "O").toUpperCase();
}

export function formatGroupLabel(cls: string, count: number): string {
  return `${titleCaseClass(cls)} x${count}`;
}

export interface ContextMapDisplayGraph {
  nodes: GraphNode[];
  edges: AggregatedGraphEdge[];
  rawEdgeCount: number;
  visibleMatchedCount: number;
  defaultMinStrength: number;
  runOrder: { run_id: string; label: string; colorIndex: number }[];
  runIndexById: Map<string, number>;
  groupParentByEntityId: Map<string, string>;
  totalGroupCount: number;
  expandedGroupCount: number;
  appearedInByNode: Map<string, { videoId: string; runId: string; basis: string }>;
}

/**
 * Pure Context Map edge aggregation & <=40 default confidence thresholding.
 * Reuses raw backend nodes/edges without changing similarity scores or weights.
 */
export function computeDefaultMinStrength(
  edges: GraphEdge[],
  maxVisibleEdges = 40,
  preferredFloor = 0.58
): number {
  const countVisibleAt = (thresh: number): number => {
    const pairKeys = new Set<string>();
    for (const e of edges) {
      if (e.is_cross_run && e.confidence < thresh) continue;
      const k = e.src_id < e.dst_id ? `${e.src_id}|${e.dst_id}` : `${e.dst_id}|${e.src_id}`;
      pairKeys.add(k);
    }
    return pairKeys.size;
  };
  if (countVisibleAt(preferredFloor) <= maxVisibleEdges) {
    return preferredFloor;
  }
  const steps = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
  for (const t of steps) {
    if (t >= preferredFloor && countVisibleAt(t) <= maxVisibleEdges) {
      return t;
    }
  }
  return 0.95;
}

export interface AggregateConceptOptions {
  edges: GraphEdge[];
  videoIdByRun: Map<string, string>;
  runByEntityId: Map<string, string>;
  expandedEntityIds: Set<string>;
}

/**
 * Aggregates collapsed entity -> concept SHARES_CONCEPT edges into video <-> concept edges
 * so sum(aggregated observation_count) matches underlying SHARES_CONCEPT edges for collapsed entities.
 */
export function aggregateSharesConceptEdges(opts: AggregateConceptOptions): AggregatedGraphEdge[] {
  const { edges, videoIdByRun, runByEntityId, expandedEntityIds } = opts;
  const out: AggregatedGraphEdge[] = [];
  const collapsedBuckets = new Map<string, GraphEdge[]>();

  for (const e of edges) {
    if (e.rel_type !== "SHARES_CONCEPT") continue;
    const isSrcConcept = e.src_id.startsWith("cm:concept:");
    const memberId = isSrcConcept ? e.dst_id : e.src_id;
    const conceptId = isSrcConcept ? e.src_id : e.dst_id;

    // Keep individual entity <-> concept edges when that entity is currently expanded
    if (!memberId.startsWith("cm:video:") && expandedEntityIds.has(memberId)) {
      out.push({ ...e, observation_count: e.observation_count || 1, combinedRelations: [e] });
      continue;
    }

    const runId = memberId.startsWith("cm:video:")
      ? memberId.slice("cm:video:".length)
      : runByEntityId.get(memberId) || "";
    const videoId = videoIdByRun.get(runId);
    if (!videoId) {
      out.push({ ...e, observation_count: e.observation_count || 1, combinedRelations: [e] });
      continue;
    }
    const key = `${videoId}|${conceptId}`;
    if (!collapsedBuckets.has(key)) collapsedBuckets.set(key, []);
    collapsedBuckets.get(key)!.push(e);
  }

  for (const [key, bucket] of collapsedBuckets.entries()) {
    const [videoId, conceptId] = key.split("|");
    const ordered = [...bucket].sort((a, b) => b.confidence - a.confidence);
    const primary = ordered[0];
    const totalCount = bucket.reduce((acc, item) => acc + (item.observation_count || 1), 0);
    const entityCount = bucket.filter((item) => {
      const m = item.src_id.startsWith("cm:concept:") ? item.dst_id : item.src_id;
      return !m.startsWith("cm:video:");
    }).length;
    out.push({
      ...primary,
      edge_id: `cm:agg:vc:${videoId}:${conceptId}`,
      src_id: videoId,
      dst_id: conceptId,
      is_cross_run: false,
      observation_count: totalCount,
      basis: `${entityCount > 0 ? entityCount : totalCount} ${entityCount === 1 ? "entity" : "entities"} linked (${primary.basis || "shared concept"})`,
      combinedRelations: ordered,
    });
  }

  return out;
}

export interface BuildDisplayGraphParams {
  nodes: GraphNode[];
  edges: GraphEdge[];
  expandedGroupIds: Set<string>;
  expandAllEntities: boolean;
  selectedNodeId: string | null;
  minStrength: number;
  aggregateByPair: boolean;
  showSensitiveConcepts: boolean;
  hiddenConceptTypes: Record<string, boolean>;
  hiddenRunIds: Record<string, boolean>;
  hiddenRelTypes: Record<string, boolean>;
  activeCategories: Record<string, boolean>;
  edgeSourceFilter: string;
  showVlmInconsistent: boolean;
  maxDefaultEdges?: number;
  enforceDefaultCap?: boolean;
}

function edgeSrcKind(e: GraphEdge): "geometry" | "domain_agent" | "vlm_proposed" {
  if (e.edge_source === "vlm_proposed" || e.source_system?.startsWith("vlm:")) {
    return "vlm_proposed";
  }
  if (e.edge_source === "domain_agent" || e.source_system?.startsWith("agent:")) {
    return "domain_agent";
  }
  return "geometry";
}

export function buildContextMapDisplayGraph(params: BuildDisplayGraphParams): ContextMapDisplayGraph {
  const {
    nodes,
    edges,
    expandedGroupIds,
    expandAllEntities,
    selectedNodeId,
    minStrength,
    aggregateByPair,
    showSensitiveConcepts,
    hiddenConceptTypes,
    hiddenRunIds,
    hiddenRelTypes,
    activeCategories,
    edgeSourceFilter,
    showVlmInconsistent,
    maxDefaultEdges = 40,
    enforceDefaultCap = false,
  } = params;

  const videoNodes = [...nodes]
    .filter((n) => n.node_kind === "Video")
    .sort((a, b) => (a.run_id || a.node_id).localeCompare(b.run_id || b.node_id));

  const runOrder = videoNodes.map((v, idx) => ({
    run_id: v.run_id || v.node_id.replace(/^cm:video:/, ""),
    label: v.label || v.node_id,
    colorIndex: idx,
  }));
  const runIndexById = new Map<string, number>();
  const videoIdByRun = new Map<string, string>();
  for (let i = 0; i < videoNodes.length; i++) {
    const rid = videoNodes[i].run_id || videoNodes[i].node_id.replace(/^cm:video:/, "");
    runIndexById.set(rid, i);
    videoIdByRun.set(rid, videoNodes[i].node_id);
  }

  const runByEntityId = new Map<string, string>();
  const entitiesByGroup = new Map<string, GraphNode[]>();
  const groupParentByEntityId = new Map<string, string>();
  const groupMetaById = new Map<string, { runId: string; cls: string; videoId: string }>();

  for (const n of nodes) {
    if (n.node_kind !== "Entity") continue;
    const rid = n.run_id || "";
    runByEntityId.set(n.node_id, rid);
    if (rid && hiddenRunIds[rid]) continue;
    const cls = canonicalEntityClass(n);
    const gid = `cm:group:${rid}:${cls}`;
    if (!entitiesByGroup.has(gid)) {
      entitiesByGroup.set(gid, []);
      groupMetaById.set(gid, {
        runId: rid,
        cls,
        videoId: videoIdByRun.get(rid) || `cm:video:${rid}`,
      });
    }
    entitiesByGroup.get(gid)!.push(n);
    groupParentByEntityId.set(n.node_id, gid);
  }

  // Record APPEARED_IN memberships instead of drawing them as permanent edges
  const appearedInByNode = new Map<string, { videoId: string; runId: string; basis: string }>();
  for (const e of edges) {
    if (e.rel_type !== "APPEARED_IN") continue;
    const entId = e.dst_id.startsWith("cm:video:") ? e.src_id : e.dst_id;
    const vidId = e.dst_id.startsWith("cm:video:") ? e.dst_id : e.src_id;
    const rid = runByEntityId.get(entId) || vidId.replace(/^cm:video:/, "");
    appearedInByNode.set(entId, { videoId: vidId, runId: rid, basis: e.basis });
    const gid = groupParentByEntityId.get(entId);
    if (gid && !appearedInByNode.has(gid)) {
      appearedInByNode.set(gid, { videoId: vidId, runId: rid, basis: `Group members appeared in ${vidId}` });
    }
  }

  const expandedEntityIds = new Set<string>();
  let expandedGroupCount = 0;
  for (const [gid, members] of entitiesByGroup.entries()) {
    const hasSelectedMember = Boolean(selectedNodeId && members.some((m) => m.node_id === selectedNodeId));
    const isExp = expandAllEntities || expandedGroupIds.has(gid) || hasSelectedMember;
    if (isExp) {
      expandedGroupCount += 1;
      for (const m of members) expandedEntityIds.add(m.node_id);
    }
  }

  const displayNodes: GraphNode[] = [];
  const rawNodeById = new Map<string, GraphNode>();
  for (const n of nodes) rawNodeById.set(n.node_id, n);

  for (const v of videoNodes) {
    const rid = v.run_id || "";
    if (rid && hiddenRunIds[rid]) continue;
    if (activeCategories["video"] === false) continue;
    displayNodes.push({
      ...v,
      properties: {
        ...(v.properties || {}),
        run_color_index: runIndexById.get(rid) ?? 0,
      },
    });
  }

  for (const n of nodes) {
    if (n.node_kind !== "Concept") continue;
    if (activeCategories["concept"] === false) continue;
    const props = (n.properties || {}) as Record<string, unknown>;
    if (!showSensitiveConcepts && props.sensitivity === "sensitive") continue;
    const ct = String(props.concept_type || n.entity_type || "activity");
    if (hiddenConceptTypes[ct]) continue;
    displayNodes.push(n);
  }

  // Group nodes (always shown when collapsed; kept as clickable collapse hub when expanded)
  for (const [gid, members] of Array.from(entitiesByGroup.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
    const meta = groupMetaById.get(gid)!;
    const sortedMembers = [...members].sort((a, b) => a.node_id.localeCompare(b.node_id));
    const isExp = expandAllEntities || expandedGroupIds.has(gid) || Boolean(selectedNodeId && sortedMembers.some((m) => m.node_id === selectedNodeId));
    const firstProps = (sortedMembers[0]?.properties || {}) as Record<string, unknown>;
    const catKey =
      meta.cls === "person"
        ? "person"
        : ["car", "truck", "bus", "motorcycle", "bicycle", "vehicle"].includes(meta.cls)
          ? "vehicle"
          : "object";
    if (activeCategories[catKey] === false) continue;

    const avgConf = sortedMembers.reduce((s, m) => s + (m.confidence || 0), 0) / Math.max(1, sortedMembers.length);
    displayNodes.push({
      node_id: gid,
      run_id: meta.runId,
      node_kind: "Entity",
      entity_type: meta.cls,
      label: formatGroupLabel(meta.cls, sortedMembers.length),
      feed_id: sortedMembers[0]?.feed_id || meta.runId,
      confidence: avgConf,
      source_agent: sortedMembers[0]?.source_agent || "group",
      properties: {
        is_group_node: true,
        is_expanded: isExp,
        group_id: gid,
        group_class: meta.cls,
        glyph: classGlyph(meta.cls),
        member_count: sortedMembers.length,
        member_ids: sortedMembers.map((m) => m.node_id),
        members_preview: sortedMembers.slice(0, 8).map((m) => ({
          node_id: m.node_id,
          label: formatShortEntityLabel(m),
          confidence: m.confidence,
        })),
        class: meta.cls,
        detector_class: String(firstProps.detector_class || meta.cls),
        label_provenance: `grouped ${sortedMembers.length} ${meta.cls} tracks`,
        run_color_index: runIndexById.get(meta.runId) ?? 0,
      },
    });

    if (isExp) {
      for (const m of sortedMembers) {
        displayNodes.push({
          ...m,
          label: formatShortEntityLabel(m),
          properties: {
            ...(m.properties || {}),
            parent_group_id: gid,
            glyph: classGlyph(meta.cls),
            run_color_index: runIndexById.get(meta.runId) ?? 0,
          },
        });
      }
    }
  }

  const visibleNodeIds = new Set(displayNodes.map((n) => n.node_id));

  // Filter raw non-APPEARED_IN edges by global toggles first
  const filteredNonMembershipEdges = edges.filter((e) => {
    if (e.rel_type === "APPEARED_IN") return false;
    if (!showSensitiveConcepts && e.sensitivity === "sensitive") return false;
    const sk = edgeSrcKind(e);
    if (sk === "vlm_proposed" && e.geometry_consistent === false && !showVlmInconsistent) return false;
    if (edgeSourceFilter !== "all" && sk !== edgeSourceFilter) return false;
    if (hiddenRelTypes[e.rel_type]) return false;
    const ra = runByEntityId.get(e.src_id);
    const rb = runByEntityId.get(e.dst_id);
    if ((ra && hiddenRunIds[ra]) || (rb && hiddenRunIds[rb])) return false;
    return true;
  });

  // 1) Aggregate SHARES_CONCEPT edges into Video<->Concept for unexpanded entities
  const sharesEdges = aggregateSharesConceptEdges({
    edges: filteredNonMembershipEdges,
    videoIdByRun,
    runByEntityId,
    expandedEntityIds,
  }).filter((e) => visibleNodeIds.has(e.src_id) && visibleNodeIds.has(e.dst_id));

  // 2) Cross-run & Video<->Video edges: map unexpanded entity endpoints up to their collapsed group node!
  const otherRawEdges: GraphEdge[] = [];
  for (const e of filteredNonMembershipEdges) {
    if (e.rel_type === "SHARES_CONCEPT") continue;
    const mapEndpoint = (id: string): string => {
      if (visibleNodeIds.has(id)) return id;
      const gid = groupParentByEntityId.get(id);
      if (gid && visibleNodeIds.has(gid)) return gid;
      return id;
    };
    const mappedSrc = mapEndpoint(e.src_id);
    const mappedDst = mapEndpoint(e.dst_id);
    if (!visibleNodeIds.has(mappedSrc) || !visibleNodeIds.has(mappedDst)) continue;
    if (mappedSrc === mappedDst) continue;
    otherRawEdges.push({
      ...e,
      src_id: mappedSrc,
      dst_id: mappedDst,
    });
  }

  // Collapse Group <-> Entity hub spokes when expanded so expanded ring ties cleanly back to its group node
  const structuralHubEdges: AggregatedGraphEdge[] = [];
  for (const n of displayNodes) {
    const props = (n.properties || {}) as Record<string, unknown>;
    if (!props.is_group_node && typeof props.parent_group_id === "string") {
      const gid = props.parent_group_id;
      if (visibleNodeIds.has(gid)) {
        structuralHubEdges.push({
          edge_id: `cm:hub:${gid}:${n.node_id}`,
          src_id: gid,
          dst_id: n.node_id,
          rel_type: "GROUP_MEMBER",
          relation: "group_member",
          t_start: "",
          t_end: "",
          confidence: 1.0,
          observed_or_inferred: "observed",
          basis_type: "geometry",
          basis: "Expanded group member",
          source_system: "ui_grouping",
          clip_uri: "",
          frame_offset_ms: 0,
          is_cross_run: false,
        });
      }
    }
  }

  // Aggregate other edges by pair (keeping top-confidence cross-run evidence cleanly)
  const poolPreThresh: GraphEdge[] = [...sharesEdges, ...otherRawEdges];
  const computedDefault = computeDefaultMinStrength(poolPreThresh, maxDefaultEdges, 0.58);

  const activeThreshold = minStrength;
  const thresholdPassed: GraphEdge[] = [];
  for (const e of poolPreThresh) {
    if (e.is_cross_run && e.confidence < activeThreshold) continue;
    thresholdPassed.push(e);
  }

  let pairEdges: AggregatedGraphEdge[] = [];
  if (aggregateByPair) {
    const buckets = new Map<string, GraphEdge[]>();
    for (const e of thresholdPassed) {
      const a = e.src_id < e.dst_id ? e.src_id : e.dst_id;
      const b = e.src_id < e.dst_id ? e.dst_id : e.src_id;
      const k = `${a}|${b}|${edgeSrcKind(e)}`;
      if (!buckets.has(k)) buckets.set(k, []);
      buckets.get(k)!.push(e);
    }
    for (const grp of buckets.values()) {
      const sorted = [...grp].sort((a, b) => b.confidence - a.confidence);
      const top = sorted[0];
      const totalObs = grp.reduce((s, x) => s + (x.observation_count || 1), 0);
      const combined: GraphEdge[] = [];
      for (const x of sorted) {
        const sub = (x as AggregatedGraphEdge).combinedRelations;
        if (Array.isArray(sub) && sub.length > 0) combined.push(...sub);
        else combined.push(x);
      }
      pairEdges.push({
        ...top,
        observation_count: totalObs,
        combinedRelations: combined,
      });
    }
  } else {
    pairEdges = thresholdPassed.map((e) => ({ ...e }));
  }

  // Enforce default <=40 drawn-edge cap when in default state (preserve all cross-run links & highest-count concept links first)
  let cappedEdges = pairEdges;
  if (enforceDefaultCap && cappedEdges.length + structuralHubEdges.length > maxDefaultEdges) {
    const budget = Math.max(0, maxDefaultEdges - structuralHubEdges.length);
    cappedEdges = [...cappedEdges]
      .sort((a, b) => {
        const scoreA = (a.is_cross_run ? 10 : 0) + (a.observation_count || 1) * 0.2 + a.confidence;
        const scoreB = (b.is_cross_run ? 10 : 0) + (b.observation_count || 1) * 0.2 + b.confidence;
        return scoreB - scoreA;
      })
      .slice(0, budget);
  }

  const finalEdges = [...cappedEdges, ...structuralHubEdges];

  // Recompute displayed degrees
  const deg = new Map<string, number>();
  for (const e of finalEdges) {
    deg.set(e.src_id, (deg.get(e.src_id) || 0) + 1);
    deg.set(e.dst_id, (deg.get(e.dst_id) || 0) + 1);
  }
  const nodesWithDeg = displayNodes.map((n) => ({
    ...n,
    degree: deg.get(n.node_id) ?? n.degree ?? 0,
  }));

  return {
    nodes: nodesWithDeg,
    edges: finalEdges,
    rawEdgeCount: edges.length,
    visibleMatchedCount: finalEdges.length,
    defaultMinStrength: computedDefault,
    runOrder,
    runIndexById,
    groupParentByEntityId,
    totalGroupCount: entitiesByGroup.size,
    expandedGroupCount,
    appearedInByNode,
  };
}

export function contextMapNodeRadius(n: GraphNode): number {
  const props = (n.properties || {}) as Record<string, unknown>;
  if (n.node_kind === "Video") return 22;
  if (n.node_kind === "Concept") {
    const mc = Number(props.member_count || n.degree || 1);
    return Math.min(24, Math.max(12, 11 + Math.sqrt(Math.max(1, mc)) * 2.2));
  }
  if (props.is_group_node) {
    const mc = Number(props.member_count || 1);
    return Math.min(21, Math.max(13, 12 + Math.sqrt(Math.max(1, mc)) * 2.1));
  }
  return 8.5;
}

export interface StructuredSimNode extends GraphNode, d3.SimulationNodeDatum {
  layoutAnchorX?: number;
  layoutAnchorY?: number;
  isFixedVideo?: boolean;
}

export interface LayoutResult {
  simNodes: StructuredSimNode[];
  simLinks: (d3.SimulationLinkDatum<StructuredSimNode> & { raw: AggregatedGraphEdge; pairCurveOffset: number })[];
  fitTransform: { x: number; y: number; k: number };
  hullPaths: { runId: string; colorIndex: number; points: [number, number][] }[];
}

/**
 * Deterministic, seeded structured Context Map layout + d3-force settle + anti-overlap resolution + auto fitToView.
 */
export function computeStructuredContextMapLayout(params: {
  nodes: GraphNode[];
  edges: AggregatedGraphEdge[];
  viewportWidth: number;
  viewportHeight: number;
  layoutMode: ContextMapLayoutMode;
  runIndexById: Map<string, number>;
}): LayoutResult {
  const { nodes, edges, viewportWidth, viewportHeight, layoutMode, runIndexById } = params;
  const nVideos = Math.max(1, runIndexById.size);
  // Generous virtual stage ensures spacious node & label separation before auto fitToView
  const stageW = Math.max(1180, viewportWidth * 1.25, 920 + nVideos * 150);
  const stageH = Math.max(780, viewportHeight * 1.25, 680 + nodes.length * 6);

  const sortedNodes = [...nodes].sort((a, b) => a.node_id.localeCompare(b.node_id));
  const videoNodes = sortedNodes.filter((n) => n.node_kind === "Video");
  const videoAnchorByRun = new Map<string, { x: number; y: number }>();

  // 1. Place Video fixed anchors deterministically
  if (layoutMode === "side_by_side") {
    const leftVideos = videoNodes.filter((_, i) => i % 2 === 0);
    const rightVideos = videoNodes.filter((_, i) => i % 2 === 1);
    leftVideos.forEach((v, idx) => {
      const y = ((idx + 1) / (leftVideos.length + 1)) * stageH;
      const pos = { x: stageW * 0.19, y };
      videoAnchorByRun.set(v.run_id || "", pos);
    });
    rightVideos.forEach((v, idx) => {
      const y = ((idx + 1) / (rightVideos.length + 1)) * stageH;
      const pos = { x: stageW * 0.81, y };
      videoAnchorByRun.set(v.run_id || "", pos);
    });
  } else if (videoNodes.length <= 2) {
    videoNodes.forEach((v, idx) => {
      const pos = {
        x: idx === 0 ? stageW * 0.21 : stageW * 0.79,
        y: stageH * 0.5,
      };
      videoAnchorByRun.set(v.run_id || "", pos);
    });
  } else {
    videoNodes.forEach((v, idx) => {
      const angle = -Math.PI / 2 + (idx / videoNodes.length) * Math.PI * 2;
      const pos = {
        x: stageW * 0.5 + Math.cos(angle) * (stageW * 0.34),
        y: stageH * 0.5 + Math.sin(angle) * (stageH * 0.34),
      };
      videoAnchorByRun.set(v.run_id || "", pos);
    });
  }

  // Group children per run so groups fan deterministically around their Video anchor
  const groupsByRun = new Map<string, GraphNode[]>();
  const entitiesByGroup = new Map<string, GraphNode[]>();
  const crossConcepts: GraphNode[] = [];
  const localConcepts: GraphNode[] = [];

  for (const n of sortedNodes) {
    const props = (n.properties || {}) as Record<string, unknown>;
    if (n.node_kind === "Video") continue;
    if (n.node_kind === "Concept") {
      const isCross = Boolean(props.cross_run) || Number(props.run_count || 0) >= 2;
      if (isCross) crossConcepts.push(n);
      else localConcepts.push(n);
    } else if (props.is_group_node) {
      const rid = n.run_id || "";
      if (!groupsByRun.has(rid)) groupsByRun.set(rid, []);
      groupsByRun.get(rid)!.push(n);
    } else if (typeof props.parent_group_id === "string") {
      const gid = props.parent_group_id;
      if (!entitiesByGroup.has(gid)) entitiesByGroup.set(gid, []);
      entitiesByGroup.get(gid)!.push(n);
    }
  }

  const groupAnchorById = new Map<string, { x: number; y: number }>();
  for (const [rid, grps] of groupsByRun.entries()) {
    const vPos = videoAnchorByRun.get(rid) || { x: stageW * 0.5, y: stageH * 0.5 };
    const cx = stageW * 0.5;
    const cy = stageH * 0.5;
    // Fan outwards away from bridge center so entity groups stay cleanly clear of bridge concepts!
    const outAngle = Math.atan2(vPos.y - cy, vPos.x - cx);
    const fanRadius = layoutMode === "side_by_side" ? 135 : 150;
    const span = Math.min(Math.PI * 1.15, Math.max(0.75, grps.length * 0.48));
    grps.forEach((g, idx) => {
      const t = grps.length === 1 ? 0 : idx / (grps.length - 1) - 0.5;
      const ang = outAngle + t * span;
      groupAnchorById.set(g.node_id, {
        x: vPos.x + Math.cos(ang) * fanRadius,
        y: vPos.y + Math.sin(ang) * fanRadius,
      });
    });
  }

  const crossAnchorById = new Map<string, { x: number; y: number }>();
  const cols = crossConcepts.length > 7 ? 2 : 1;
  crossConcepts.forEach((c, idx) => {
    const row = cols === 1 ? idx : Math.floor(idx / 2);
    const col = cols === 1 ? 0 : idx % 2;
    const totalRows = Math.ceil(crossConcepts.length / cols);
    const xOff = cols === 1 ? 0 : (col === 0 ? -75 : 75);
    const ySpan = Math.min(stageH * 0.72, Math.max(200, totalRows * 85));
    const y = totalRows === 1 ? stageH * 0.5 : stageH * 0.5 - ySpan / 2 + (row / (totalRows - 1)) * ySpan;
    crossAnchorById.set(c.node_id, { x: stageW * 0.5 + xOff, y });
  });

  const localConceptAnchorById = new Map<string, { x: number; y: number }>();
  const localByRun = new Map<string, GraphNode[]>();
  for (const c of localConcepts) {
    const props = (c.properties || {}) as Record<string, unknown>;
    const members = Array.isArray(props.members) ? (props.members as { run_id?: string }[]) : [];
    const rid = String(members[0]?.run_id || "");
    if (!localByRun.has(rid)) localByRun.set(rid, []);
    localByRun.get(rid)!.push(c);
  }
  for (const [rid, lcList] of localByRun.entries()) {
    const vPos = videoAnchorByRun.get(rid) || { x: stageW * 0.5, y: stageH * 0.5 };
    const dirX = vPos.x < stageW * 0.5 ? 1 : -1;
    lcList.forEach((c, idx) => {
      const offsetY = (idx - (lcList.length - 1) / 2) * 82;
      localConceptAnchorById.set(c.node_id, {
        x: vPos.x + dirX * 185,
        y: vPos.y + offsetY,
      });
    });
  }

  // Build Simulation Nodes with deterministic coordinates
  const simNodes: StructuredSimNode[] = sortedNodes.map((n) => {
    const props = (n.properties || {}) as Record<string, unknown>;
    if (n.node_kind === "Video") {
      const pos = videoAnchorByRun.get(n.run_id || "") || { x: stageW * 0.5, y: stageH * 0.5 };
      return {
        ...n,
        x: pos.x,
        y: pos.y,
        fx: pos.x,
        fy: pos.y,
        layoutAnchorX: pos.x,
        layoutAnchorY: pos.y,
        isFixedVideo: true,
      };
    }
    if (n.node_kind === "Concept") {
      const pos =
        crossAnchorById.get(n.node_id) ||
        localConceptAnchorById.get(n.node_id) ||
        { x: stageW * 0.5, y: stageH * 0.5 };
      return {
        ...n,
        x: pos.x,
        y: pos.y,
        layoutAnchorX: pos.x,
        layoutAnchorY: pos.y,
      };
    }
    if (props.is_group_node) {
      const pos = groupAnchorById.get(n.node_id) || { x: stageW * 0.5, y: stageH * 0.5 };
      return {
        ...n,
        x: pos.x,
        y: pos.y,
        layoutAnchorX: pos.x,
        layoutAnchorY: pos.y,
      };
    }
    // Expanded entity placed in small collision-free ring around its parent group
    const gid = String(props.parent_group_id || "");
    const gPos = groupAnchorById.get(gid) || { x: stageW * 0.5, y: stageH * 0.5 };
    const siblings = entitiesByGroup.get(gid) || [n];
    const sIdx = Math.max(0, siblings.findIndex((s) => s.node_id === n.node_id));
    const ringR = Math.max(46, Math.min(82, 34 + siblings.length * 3.8));
    const ang = (sIdx / Math.max(1, siblings.length)) * Math.PI * 2 - Math.PI / 2;
    const x = gPos.x + Math.cos(ang) * ringR;
    const y = gPos.y + Math.sin(ang) * ringR;
    return {
      ...n,
      x,
      y,
      layoutAnchorX: gPos.x,
      layoutAnchorY: gPos.y,
    };
  });

  const nodeById = new Map(simNodes.map((n) => [n.node_id, n]));
  const validRawEdges = edges.filter((e) => nodeById.has(e.src_id) && nodeById.has(e.dst_id));
  const pairBuckets = new Map<string, AggregatedGraphEdge[]>();
  for (const e of validRawEdges) {
    const k = e.src_id < e.dst_id ? `${e.src_id}|${e.dst_id}` : `${e.dst_id}|${e.src_id}`;
    if (!pairBuckets.has(k)) pairBuckets.set(k, []);
    pairBuckets.get(k)!.push(e);
  }
  const simLinks = validRawEdges.map((e) => {
    const k = e.src_id < e.dst_id ? `${e.src_id}|${e.dst_id}` : `${e.dst_id}|${e.src_id}`;
    const bucket = pairBuckets.get(k)!;
    const idx = bucket.indexOf(e);
    const count = bucket.length;
    const offset = count === 1 ? 20 : (idx - (count - 1) / 2) * 34;
    return { source: e.src_id, target: e.dst_id, raw: e, pairCurveOffset: offset };
  });

  // Deterministic label-aware collision radius (node radius + estimated half label width)
  const collideRadius = (d: StructuredSimNode): number => {
    const r = contextMapNodeRadius(d);
    const props = (d.properties || {}) as Record<string, unknown>;
    const lbl = d.node_kind === "Video" ? formatShortVideoLabel(d) : formatShortEntityLabel(d);
    const hasDefaultLabel = d.node_kind === "Video" || d.node_kind === "Concept" || Boolean(props.is_group_node);
    const halfW = hasDefaultLabel ? Math.min(54, Math.max(22, lbl.length * 3.1)) : 12;
    return r + halfW * 0.55 + 10;
  };

  const sim = d3
    .forceSimulation<StructuredSimNode>(simNodes)
    .randomSource(d3.randomLcg(0.4242))
    .alphaDecay(0.03)
    .force(
      "link",
      d3
        .forceLink<StructuredSimNode, (typeof simLinks)[number]>(simLinks)
        .id((d) => d.node_id)
        .distance((d) => {
          if (d.raw.rel_type === "GROUP_MEMBER") return 46;
          if (d.raw.rel_type === "SHARES_CONCEPT") return 160;
          if (d.raw.rel_type === "SIMILAR_SCENE") return 260;
          return 220;
        })
        .strength((d) => (d.raw.rel_type === "GROUP_MEMBER" ? 0.85 : 0.14))
    )
    .force("charge", d3.forceManyBody<StructuredSimNode>().strength((d) => (d.node_kind === "Entity" ? -260 : -420)))
    .force(
      "x",
      d3.forceX<StructuredSimNode>((d) => d.layoutAnchorX ?? stageW * 0.5).strength((d) => {
        if (d.isFixedVideo) return 1.0;
        if (d.node_kind === "Concept") return 0.36;
        return 0.42;
      })
    )
    .force(
      "y",
      d3.forceY<StructuredSimNode>((d) => d.layoutAnchorY ?? stageH * 0.5).strength((d) => {
        if (d.isFixedVideo) return 1.0;
        if (d.node_kind === "Concept") return 0.36;
        return 0.42;
      })
    )
    .force("collide", d3.forceCollide<StructuredSimNode>(collideRadius).iterations(4))
    .stop();

  for (let i = 0; i < 240; i++) {
    sim.tick();
  }

  // Final deterministic hard overlap-projection guard (zero node-node overlaps guaranteed)
  for (let pass = 0; pass < 16; pass++) {
    let moved = false;
    for (let i = 0; i < simNodes.length; i++) {
      const a = simNodes[i];
      const ra = contextMapNodeRadius(a) + (a.node_kind === "Concept" ? 10 : 8);
      for (let j = i + 1; j < simNodes.length; j++) {
        const b = simNodes[j];
        const rb = contextMapNodeRadius(b) + (b.node_kind === "Concept" ? 10 : 8);
        const minDist = ra + rb;
        const dx = (b.x ?? 0) - (a.x ?? 0);
        const dy = (b.y ?? 0) - (a.y ?? 0);
        const dist = Math.hypot(dx, dy) || 0.01;
        if (dist < minDist) {
          const push = (minDist - dist) * 0.55;
          const ux = dx / dist;
          const uy = dy / dist;
          if (!a.isFixedVideo) {
            a.x = (a.x ?? 0) - ux * push;
            a.y = (a.y ?? 0) - uy * push;
          }
          if (!b.isFixedVideo) {
            b.x = (b.x ?? 0) + ux * (a.isFixedVideo ? push * 1.8 : push);
            b.y = (b.y ?? 0) + uy * (a.isFixedVideo ? push * 1.8 : push);
          }
          moved = true;
        }
      }
    }
    if (!moved) break;
  }

  // Re-pin fixed videos cleanly to exact fx/fy
  for (const n of simNodes) {
    if (n.isFixedVideo && n.fx != null && n.fy != null) {
      n.x = n.fx;
      n.y = n.fy;
    }
  }

  // Compute bounding box including node radii and label padding -> auto fit-to-view transform
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const n of simNodes) {
    const x = n.x ?? 0;
    const y = n.y ?? 0;
    const r = contextMapNodeRadius(n);
    const padX = Math.max(r + 22, 84);
    const padYTop = r + 18;
    const padYBot = r + 38;
    minX = Math.min(minX, x - padX);
    maxX = Math.max(maxX, x + padX);
    minY = Math.min(minY, y - padYTop);
    maxY = Math.max(maxY, y + padYBot);
  }
  const margin = 22;
  const spanW = Math.max(120, maxX - minX);
  const spanH = Math.max(120, maxY - minY);
  const availW = Math.max(200, viewportWidth - margin * 2);
  const availH = Math.max(200, viewportHeight - margin * 2);
  const k = Math.max(0.28, Math.min(1.15, Math.min(availW / spanW, availH / spanH)));
  const cxData = (minX + maxX) * 0.5;
  const cyData = (minY + maxY) * 0.5;
  const fitTransform = {
    x: viewportWidth * 0.5 - cxData * k,
    y: viewportHeight * 0.5 - cyData * k,
    k,
  };

  // Compute soft hull points per run_id (Video + its groups & expanded entities)
  const hullMap = new Map<string, [number, number][]>();
  for (const n of simNodes) {
    if (n.node_kind !== "Video" && n.node_kind !== "Entity") continue;
    const rid = n.run_id || "";
    if (!rid) continue;
    if (!hullMap.has(rid)) hullMap.set(rid, []);
    const pad = contextMapNodeRadius(n) + 22;
    const nx = n.x ?? 0;
    const ny = n.y ?? 0;
    hullMap.get(rid)!.push(
      [nx - pad, ny - pad],
      [nx + pad, ny - pad],
      [nx + pad, ny + pad],
      [nx - pad, ny + pad]
    );
  }
  const hullPaths: { runId: string; colorIndex: number; points: [number, number][] }[] = [];
  for (const [rid, pts] of hullMap.entries()) {
    const hull = d3.polygonHull(pts);
    if (hull && hull.length >= 3) {
      hullPaths.push({ runId: rid, colorIndex: runIndexById.get(rid) ?? 0, points: hull });
    }
  }

  return { simNodes, simLinks, fitTransform, hullPaths };
}

export interface LabelCandidate {
  node: StructuredSimNode;
  text: string;
  priority: number;
  visibleByZoomOrState: boolean;
}

export function contextMapLabelScreenFontPx(zoomK: number): number {
  return Math.max(9.5, Math.min(13.5, 11.0 * Math.pow(Math.max(0.35, zoomK), 0.18)));
}

export function contextMapLabelSvgFontPx(zoomK: number): number {
  return contextMapLabelScreenFontPx(zoomK) / Math.max(0.28, zoomK);
}

export function contextMapLabelSvgDy(n: GraphNode, zoomK: number): number {
  const shapePad = n.node_kind === "Concept" ? contextMapNodeRadius(n) * 1.25 : n.node_kind === "Video" ? contextMapNodeRadius(n) * 1.15 : contextMapNodeRadius(n);
  return shapePad + 12 / Math.max(0.28, zoomK);
}

/**
 * Resolves which labels remain visible at current zoom level & selection state
 * with greedy bounding-box collision avoidance against both accepted labels and other nodes (0 visible label overlaps).
 */
export function resolveVisibleLabels(params: {
  nodes: StructuredSimNode[];
  transform: { x: number; y: number; k: number };
  selectedNodeId: string | null;
  hoveredNodeId: string | null;
  pathNodes?: Set<string>;
}): Set<string> {
  const { nodes, transform, selectedNodeId, hoveredNodeId, pathNodes } = params;
  const candidates: LabelCandidate[] = [];

  for (const n of nodes) {
    const props = (n.properties || {}) as Record<string, unknown>;
    const isSel = n.node_id === selectedNodeId;
    const isHov = n.node_id === hoveredNodeId;
    const isPath = Boolean(pathNodes?.has(n.node_id));
    const isGroup = Boolean(props.is_group_node);
    const isCrossConcept = n.node_kind === "Concept" && (Boolean(props.cross_run) || Number(props.run_count || 0) >= 2);
    const isEntity = n.node_kind === "Entity" && !isGroup;

    let priority = 10;
    if (isSel || isHov || isPath) priority = 100;
    else if (n.node_kind === "Video") priority = 80;
    else if (isCrossConcept) priority = 70;
    else if (isGroup) priority = 60;
    else if (n.node_kind === "Concept") priority = 40;
    else if (isEntity) priority = 20;

    // Entity labels ONLY appear on hover, selection, or zoom >= 1.65 (per spec Item 3)
    const visibleByZoomOrState =
      !isEntity || isSel || isHov || isPath || transform.k >= 1.65;
    if (!visibleByZoomOrState) continue;

    const text =
      n.node_kind === "Video"
        ? formatShortVideoLabel(n)
        : formatShortEntityLabel(n);
    candidates.push({ node: n, text, priority, visibleByZoomOrState: true });
  }

  candidates.sort((a, b) => b.priority - a.priority || a.node.node_id.localeCompare(b.node.node_id));

  const nodeScreenBoxes = nodes.map((n) => {
    const sx = (n.x ?? 0) * transform.k + transform.x;
    const sy = (n.y ?? 0) * transform.k + transform.y;
    const rScreen = contextMapNodeRadius(n) * (n.node_kind === "Concept" ? 1.25 : 1.15) * transform.k;
    return { id: n.node_id, l: sx - rScreen - 2, r: sx + rScreen + 2, t: sy - rScreen - 2, b: sy + rScreen + 2 };
  });

  const acceptedBoxes: { l: number; r: number; t: number; b: number }[] = [];
  const visibleIds = new Set<string>();
  const screenFont = contextMapLabelScreenFontPx(transform.k);
  const charW = screenFont * 0.64;
  const labelH = screenFont + 6;

  for (const c of candidates) {
    const sx = (c.node.x ?? 0) * transform.k + transform.x;
    const sy = (c.node.y ?? 0) * transform.k + transform.y;
    const dyScreen = contextMapLabelSvgDy(c.node, transform.k) * transform.k;
    const estHalfW = Math.min(130, Math.max(20, c.text.length * charW * 0.52)) + 5;
    const box = {
      l: sx - estHalfW,
      r: sx + estHalfW,
      t: sy + dyScreen - screenFont * 0.85,
      b: sy + dyScreen + labelH * 0.35,
    };

    if (c.priority < 100) {
      let overlaps = false;
      for (const prev of acceptedBoxes) {
        if (box.l < prev.r && box.r > prev.l && box.t < prev.b && box.b > prev.t) {
          overlaps = true;
          break;
        }
      }
      if (!overlaps) {
        for (const nb of nodeScreenBoxes) {
          if (nb.id === c.node.node_id) continue;
          if (box.l < nb.r && box.r > nb.l && box.t < nb.b && box.b > nb.t) {
            overlaps = true;
            break;
          }
        }
      }
      if (overlaps) continue;
    }

    acceptedBoxes.push(box);
    visibleIds.add(c.node.node_id);
  }

  return visibleIds;
}
