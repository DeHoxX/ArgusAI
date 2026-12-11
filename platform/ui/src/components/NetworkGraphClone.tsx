import React, { useEffect, useMemo, useRef, useState } from "react";
import * as d3 from "d3";
import {
  buildContextMapDisplayGraph,
  classGlyph,
  computeDefaultMinStrength,
  computeStructuredContextMapLayout,
  contextMapLabelSvgDy,
  contextMapLabelSvgFontPx,
  contextMapNodeRadius,
  formatShortEntityLabel,
  formatShortVideoLabel,
  getConceptAccent,
  getRunColor,
  resolveVisibleLabels,
  type ContextMapLayoutMode,
  type StructuredSimNode,
} from "./contextMapLayout";
import ContextMapSummaryCard from "./ContextMapSummaryCard";

export interface GraphNode {
  node_id: string;
  run_id?: string | null;
  node_kind: "Entity" | "Zone" | "Scene" | "Event" | "Video" | "Concept";
  entity_type?: string;
  label: string;
  feed_id: string;
  confidence: number;
  source_agent: string;
  community_id?: number;
  degree?: number;
  clip_count?: number;
  properties?: Record<string, unknown>;
}

export interface CrossRunEvidence {
  run_id_a?: string;
  run_id_b?: string;
  source_name_a?: string;
  source_name_b?: string;
  clip_uri_a?: string;
  clip_uri_b?: string;
  offset_ms_a?: number;
  offset_ms_b?: number;
  window_a?: number[];
  window_b?: number[];
  thumbnail_uri_a?: string;
  thumbnail_uri_b?: string;
  entity_label_a?: string;
  entity_label_b?: string;
  entity_class_a?: string;
  entity_class_b?: string;
  components?: Record<string, number>;
  component_breakdown?: {
    component: string;
    weight: number;
    score: number;
    weighted_contribution: number;
    active: boolean;
  }[];
  shared_concepts?: {
    concept_id: string;
    concept_name: string;
    confidence_a: number;
    confidence_b: number;
    sensitivity: string;
    badge_text: string;
  }[];
  fused_confidence?: number;
  basis?: string;
  visual_renormalized?: boolean;
  includes_vlm_signal?: boolean;
}

export interface GraphEdge {
  edge_id: string;
  run_id?: string | null;
  src_id: string;
  dst_id: string;
  rel_type: string;
  relation: string;
  t_start: string;
  t_end: string;
  duration_sec?: number;
  observation_count?: number;
  time_ranges?: number[][];
  min_distance?: number | null;
  confidence: number;
  observed_or_inferred: "observed" | "inferred";
  basis_type: string;
  basis: string;
  source_system: string;
  clip_uri: string;
  frame_offset_ms: number;
  edge_source?: "geometry" | "domain_agent" | "vlm_proposed" | string;
  claim?: string;
  geometry_consistent?: boolean | null;
  geometry_verification_detail?: string;
  is_cross_run?: boolean;
  includes_vlm_signal?: boolean;
  sensitivity?: string;
  badge_text?: string;
  evidence?: CrossRunEvidence;
}

type EdgeSourceKey = "geometry" | "domain_agent" | "vlm_proposed";

function getEdgeSource(e: GraphEdge): EdgeSourceKey {
  if (e.edge_source === "vlm_proposed" || e.source_system?.startsWith("vlm:")) {
    return "vlm_proposed";
  }
  if (e.edge_source === "domain_agent" || e.source_system?.startsWith("agent:")) {
    return "domain_agent";
  }
  return "geometry";
}

export interface AggregatedGraphEdge extends GraphEdge {
  combinedRelations?: GraphEdge[];
}

interface NetworkGraphCloneProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  communities?: { community_id: number; size: number }[];
  feeds?: { feed_id: string; name: string }[];
  compact?: boolean;
  activeTimeSec?: number | null;
  onJumpToVideoTime?: (offsetMs: number) => void;
  mode?: "run" | "context_map";
  contextMapId?: string;
  mapStatus?: string;
  defaultMinStrength?: number;
  showSensitiveConcepts?: boolean;
  onToggleSensitiveConcepts?: (show: boolean) => void;
  includeVlmSignal?: boolean;
  onToggleIncludeVlmSignal?: (include: boolean) => void;
}

type CategoryKey = "person" | "vehicle" | "object" | "zone" | "scene" | "video" | "concept";
type ColorByMode = "category" | "community" | "relationship" | "confidence";
type SimNode = GraphNode & d3.SimulationNodeDatum;
type SimLink = d3.SimulationLinkDatum<SimNode> & { raw: AggregatedGraphEdge; pairCurveOffset: number };

const CATEGORY_META_DARK: Record<CategoryKey, { label: string; color: string }> = {
  person: { label: "Person", color: "#3b82f6" },
  vehicle: { label: "Vehicle", color: "#eab308" },
  object: { label: "Object", color: "#22c55e" },
  zone: { label: "Zone", color: "#d946ef" },
  scene: { label: "Scene / Frame", color: "#a855f7" },
  video: { label: "Video Run", color: "#14b8a6" },
  concept: { label: "Concept", color: "#fb7185" },
};

const CATEGORY_META_LIGHT: Record<CategoryKey, { label: string; color: string }> = {
  person: { label: "Person", color: "#1d4ed8" },
  vehicle: { label: "Vehicle", color: "#8a5205" },
  object: { label: "Object", color: "#15803d" },
  zone: { label: "Zone", color: "#a21caf" },
  scene: { label: "Scene / Frame", color: "#6d28d9" },
  video: { label: "Video Run", color: "#0f766e" },
  concept: { label: "Concept", color: "#be123c" },
};

const CLUSTER_COLORS_DARK = ["#ef4444", "#3b82f6", "#eab308", "#22c55e", "#d946ef", "#14b8a6", "#f97316", "#8b5cf6"];
const CLUSTER_COLORS_LIGHT = ["#b91c1c", "#1d4ed8", "#8a5205", "#15803d", "#a21caf", "#0f766e", "#c2410c", "#6d28d9"];

const REL_COLORS_DARK: Record<string, string> = {
  NEAR: "#d4a64a",
  STAYS_NEAR: "#eab308",
  MOVES_TOWARD: "#3b82f6",
  MOVES_AWAY: "#38bdf8",
  OVERLAPS: "#f97316",
  CROSSES_PATH: "#ec4899",
  ENTERS_FRAME: "#22c55e",
  LEAVES_FRAME: "#94a3b8",
  ENTERED: "#d946ef",
  CO_MOVES_WITH: "#2dd4bf",
  PLAYS_WITH_BALL: "#fb923c",
  PASSES_TO: "#facc15",
  SAME_TEAM: "#60a5fa",
  FOLLOWS: "#38bdf8",
  VRU_NEAR_VEHICLE: "#f87171",
  AT_BED: "#f472b6",
  SEATED_AT: "#34d399",
  OCCUPIES_SEAT: "#34d399",
  USES_WORKSTATION: "#818cf8",
  SHARES_TABLE: "#fbbf24",
  APPROACHES_VEHICLE: "#fb7185",
  WORKS_NEAR_VEHICLE: "#f97316",
  WORKS_NEAR: "#22d3ee",
  WALKS_NEAR_VEHICLE: "#f59e0b",
  ATTENDS_BEDSIDE: "#c084fc",
  CARRIES_LUGGAGE: "#4ade80",
  SHARES_CONCEPT: "#fb7185",
  SIMILAR_MOTION: "#38bdf8",
  SIMILAR_APPEARANCE_ATTRIBUTES: "#a78bfa",
  SAME_CLASS: "#eab308",
  SIMILAR_SCENE: "#2dd4bf",
  APPEARED_IN: "#94a3b8",
};

const REL_COLORS_LIGHT: Record<string, string> = {
  NEAR: "#8a5205",
  STAYS_NEAR: "#a16207",
  MOVES_TOWARD: "#1d4ed8",
  MOVES_AWAY: "#0369a1",
  OVERLAPS: "#c2410c",
  CROSSES_PATH: "#be185d",
  ENTERS_FRAME: "#15803d",
  LEAVES_FRAME: "#475569",
  ENTERED: "#a21caf",
  CO_MOVES_WITH: "#0f766e",
  PLAYS_WITH_BALL: "#c2410c",
  PASSES_TO: "#92400e",
  SAME_TEAM: "#1e40af",
  FOLLOWS: "#0369a1",
  VRU_NEAR_VEHICLE: "#b91c1c",
  AT_BED: "#be185d",
  SEATED_AT: "#047857",
  OCCUPIES_SEAT: "#047857",
  USES_WORKSTATION: "#4338ca",
  SHARES_TABLE: "#92400e",
  APPROACHES_VEHICLE: "#be123c",
  WORKS_NEAR_VEHICLE: "#c2410c",
  WORKS_NEAR: "#0e7490",
  WALKS_NEAR_VEHICLE: "#b45309",
  ATTENDS_BEDSIDE: "#7e22ce",
  CARRIES_LUGGAGE: "#15803d",
  SHARES_CONCEPT: "#be123c",
  SIMILAR_MOTION: "#0369a1",
  SIMILAR_APPEARANCE_ATTRIBUTES: "#6d28d9",
  SAME_CLASS: "#8a5205",
  SIMILAR_SCENE: "#0f766e",
  APPEARED_IN: "#475569",
};

const FALLBACK_REL_PALETTE_DARK = ["#38bdf8", "#a78bfa", "#fb7185", "#34d399", "#fbbf24", "#f472b6"];
const FALLBACK_REL_PALETTE_LIGHT = ["#0369a1", "#6d28d9", "#be123c", "#047857", "#92400e", "#be185d"];

function relTypeColor(relType: string, isLight: boolean): string {
  const relMap = isLight ? REL_COLORS_LIGHT : REL_COLORS_DARK;
  if (relMap[relType]) return relMap[relType];
  const palette = isLight ? FALLBACK_REL_PALETTE_LIGHT : FALLBACK_REL_PALETTE_DARK;
  let hash = 0;
  for (let i = 0; i < relType.length; i++) hash = (hash * 31 + relType.charCodeAt(i)) >>> 0;
  return palette[hash % palette.length];
}

function getThemeGraphColors(isLight: boolean) {
  return {
    gold: isLight ? "#8a5205" : "#d4a64a",
    blue: isLight ? "#1d4ed8" : "#3b82f6",
    warn: isLight ? "#b45309" : "#f59e0b",
    mutedEdge: isLight ? "#475569" : "#94a3b8",
    weakEdge: isLight ? "#64748b" : "#64748b",
    nodeStroke: isLight ? "#ffffff" : "#0a0908",
    labelFill: isLight ? "#1c1917" : "#ede8df",
    labelHalo: isLight ? "#f6f4ef" : "#0a0908",
    clusters: isLight ? CLUSTER_COLORS_LIGHT : CLUSTER_COLORS_DARK,
    categories: isLight ? CATEGORY_META_LIGHT : CATEGORY_META_DARK,
  };
}

function fmtMmSs(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function classifyNode(n: GraphNode): CategoryKey {
  if (n.node_kind === "Video") return "video";
  if (n.node_kind === "Concept") return "concept";
  if (n.node_kind === "Zone") return "zone";
  if (n.node_kind === "Scene") return "scene";
  const t = (n.entity_type || n.label || "").toLowerCase();
  if (t.includes("person")) return "person";
  if (
    t.includes("forklift") ||
    t.includes("car") ||
    t.includes("truck") ||
    t.includes("bus") ||
    t.includes("vehicle") ||
    t.includes("motorcycle") ||
    t.includes("bicycle")
  ) {
    return "vehicle";
  }
  return "object";
}

function strengthTier(conf: number): "strong" | "moderate" | "weak" {
  if (conf >= 0.8) return "strong";
  if (conf >= 0.55) return "moderate";
  return "weak";
}

function edgeStrokeColor(conf: number, isLight: boolean): string {
  const tier = strengthTier(conf);
  const tc = getThemeGraphColors(isLight);
  if (tier === "strong") return tc.gold;
  if (tier === "moderate") return tc.mutedEdge;
  return tc.weakEdge;
}

function shortNodeLabel(n: GraphNode): string {
  const raw = n.label || n.node_id;
  if (raw.length <= 22) return raw;
  return `${raw.slice(0, 19)}...`;
}

export default function NetworkGraphClone({
  nodes,
  edges,
  communities = [],
  compact = false,
  activeTimeSec = null,
  onJumpToVideoTime,
  mode = "run",
  contextMapId,
  mapStatus,
  defaultMinStrength,
  showSensitiveConcepts = false,
  onToggleSensitiveConcepts,
  includeVlmSignal = true,
  onToggleIncludeVlmSignal,
}: NetworkGraphCloneProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const zoomBehaviorRef = useRef<d3.ZoomBehavior<SVGSVGElement, unknown> | null>(null);
  const cmFitTransformRef = useRef<{ x: number; y: number; k: number }>({ x: 0, y: 0, k: 1 });
  const cmCurrentTransformRef = useRef<{ x: number; y: number; k: number }>({ x: 0, y: 0, k: 1 });
  const cmLayoutNodesRef = useRef<StructuredSimNode[]>([]);
  const searchRef = useRef<HTMLInputElement | null>(null);

  const [filtersOpen, setFiltersOpen] = useState(false);
  const [searchText, setSearchText] = useState("");
  const [activeCategories, setActiveCategories] = useState<Record<CategoryKey, boolean>>({
    person: true,
    vehicle: true,
    object: true,
    zone: true,
    scene: true,
    video: true,
    concept: true,
  });
  const [hiddenConceptTypes, setHiddenConceptTypes] = useState<Record<string, boolean>>({});
  const [hiddenRunIds, setHiddenRunIds] = useState<Record<string, boolean>>({});
  const [hiddenRelTypes, setHiddenRelTypes] = useState<Record<string, boolean>>({});
  const [edgeSourceFilter, setEdgeSourceFilter] = useState<"all" | EdgeSourceKey>("all");
  const [showVlmInconsistent, setShowVlmInconsistent] = useState(false);
  const [colorBy, setColorBy] = useState<ColorByMode>("relationship");
  const initialStrength = defaultMinStrength ?? (mode === "context_map" ? 0.58 : edges.length > 100 ? 0.55 : 0.0);
  const [minStrength, setMinStrength] = useState(initialStrength);
  const [minStrengthCustomized, setMinStrengthCustomized] = useState(false);
  const [cmLayout, setCmLayout] = useState<ContextMapLayoutMode>("clustered");
  const [expandedGroupIds, setExpandedGroupIds] = useState<Set<string>>(() => new Set());
  const [expandAllEntities, setExpandAllEntities] = useState(false);
  const [legendOpen, setLegendOpen] = useState(true);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [aggregateByPair, setAggregateByPair] = useState(true);
  const [minConnections, setMinConnections] = useState(0);
  const [egoMode, setEgoMode] = useState(false);
  const [hopDepth, setHopDepth] = useState<1 | 2 | 3>(1);
  const [showAnnotations, setShowAnnotations] = useState(false);
  const [userNotes, setUserNotes] = useState<Record<string, string>>({});
  const [noteDraft, setNoteDraft] = useState("");

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<AggregatedGraphEdge | null>(null);
  const [pathFindingFrom, setPathFindingFrom] = useState<string | null>(null);
  const [pathResult, setPathResult] = useState<{ nodes: Set<string>; edges: Set<string>; chain: string[] } | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ x: number; y: number; title: string; lines: string[] } | null>(null);
  const [isLightTheme, setIsLightTheme] = useState<boolean>(
    () => typeof document !== "undefined" && document.documentElement.getAttribute("data-theme") === "light"
  );

  useEffect(() => {
    const root = document.documentElement;
    const syncTheme = () => setIsLightTheme(root.getAttribute("data-theme") === "light");
    syncTheme();
    const obs = new MutationObserver(syncTheme);
    obs.observe(root, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);

  const categoryMeta = isLightTheme ? CATEGORY_META_LIGHT : CATEGORY_META_DARK;

  const presentCategories = useMemo(() => {
    const present = new Set<CategoryKey>();
    for (const n of nodes) present.add(classifyNode(n));
    return (Object.keys(categoryMeta) as CategoryKey[]).filter((k) => present.has(k));
  }, [nodes, categoryMeta]);

  const presentRelTypes = useMemo(() => {
    const counts = new Map<string, number>();
    for (const e of edges) {
      if (mode === "context_map" && (e.rel_type === "APPEARED_IN" || e.rel_type === "GROUP_MEMBER")) continue;
      counts.set(e.rel_type, (counts.get(e.rel_type) || 0) + 1);
    }
    return Array.from(counts.entries())
      .map(([rel_type, count]) => ({ rel_type, count, color: relTypeColor(rel_type, isLightTheme) }))
      .sort((a, b) => b.count - a.count || a.rel_type.localeCompare(b.rel_type));
  }, [edges, isLightTheme, mode]);

  const presentEdgeSources = useMemo(() => {
    const counts: Record<EdgeSourceKey, number> = { geometry: 0, domain_agent: 0, vlm_proposed: 0 };
    let inconsistentVlm = 0;
    for (const e of edges) {
      const s = getEdgeSource(e);
      counts[s] += 1;
      if (s === "vlm_proposed" && e.geometry_consistent === false) inconsistentVlm += 1;
    }
    return { counts, hasVlm: counts.vlm_proposed > 0, inconsistentVlm };
  }, [edges]);

  useEffect(() => {
    setHiddenRelTypes({});
    setHiddenConceptTypes({});
    setHiddenRunIds({});
    setEdgeSourceFilter("all");
    setShowVlmInconsistent(false);
    setSelectedNodeId(null);
    setSelectedEdge(null);
    setEgoMode(false);
    setPathResult(null);
    setExpandedGroupIds(new Set());
    setExpandAllEntities(false);
    setMinStrengthCustomized(false);
    setHoveredNodeId(null);
    if (mode === "context_map") {
      const preview = buildContextMapDisplayGraph({
        nodes,
        edges,
        expandedGroupIds: new Set(),
        expandAllEntities: false,
        selectedNodeId: null,
        minStrength: defaultMinStrength ?? 0.58,
        aggregateByPair: true,
        showSensitiveConcepts,
        hiddenConceptTypes: {},
        hiddenRunIds: {},
        hiddenRelTypes: {},
        activeCategories: { person: true, vehicle: true, object: true, zone: true, scene: true, video: true, concept: true },
        edgeSourceFilter: "all",
        showVlmInconsistent: false,
        maxDefaultEdges: 40,
        enforceDefaultCap: false,
      });
      setMinStrength(Math.max(defaultMinStrength ?? 0.58, preview.defaultMinStrength));
    } else {
      setMinStrength(defaultMinStrength ?? (edges.length > 100 ? 0.55 : 0.0));
    }
  }, [edges, nodes, defaultMinStrength, mode, showSensitiveConcepts]);

  const presentConceptTypes = useMemo(() => {
    const counts = new Map<string, number>();
    for (const n of nodes) {
      if (n.node_kind !== "Concept") continue;
      const props = (n.properties || {}) as Record<string, unknown>;
      const ct = String(props.concept_type || n.entity_type || "activity");
      counts.set(ct, (counts.get(ct) || 0) + 1);
    }
    return Array.from(counts.entries()).map(([concept_type, count]) => ({ concept_type, count }));
  }, [nodes]);

  const presentRuns = useMemo(() => {
    const map = new Map<string, string>();
    for (const n of nodes) {
      if (n.node_kind !== "Video" || !n.run_id) continue;
      map.set(n.run_id, n.label || n.run_id);
    }
    return Array.from(map.entries()).map(([run_id, label]) => ({ run_id, label }));
  }, [nodes]);

  const conceptFilterParam = useMemo(() => {
    const anyHidden = presentConceptTypes.some((ct) => hiddenConceptTypes[ct.concept_type]);
    if (!anyHidden) return "";
    const active = presentConceptTypes
      .filter((ct) => !hiddenConceptTypes[ct.concept_type])
      .map((ct) => ct.concept_type);
    return active.length > 0 ? active.join(",") : "__none__";
  }, [presentConceptTypes, hiddenConceptTypes]);

  const runFilterParam = useMemo(() => {
    const anyHidden = presentRuns.some((rp) => hiddenRunIds[rp.run_id]);
    if (!anyHidden) return "";
    const active = presentRuns
      .filter((rp) => !hiddenRunIds[rp.run_id])
      .map((rp) => rp.run_id);
    return active.length > 0 ? active.join(",") : "__none__";
  }, [presentRuns, hiddenRunIds]);

  // '/' keyboard shortcut focuses search input cleanly
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "/" && document.activeElement?.tagName !== "INPUT") {
        ev.preventDefault();
        setFiltersOpen(true);
        setTimeout(() => searchRef.current?.focus(), 30);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const cmDisplay = useMemo(() => {
    if (mode !== "context_map") {
      return null;
    }
    return buildContextMapDisplayGraph({
      nodes,
      edges,
      expandedGroupIds,
      expandAllEntities,
      selectedNodeId: egoMode ? selectedNodeId : null,
      minStrength,
      aggregateByPair,
      showSensitiveConcepts,
      hiddenConceptTypes,
      hiddenRunIds,
      hiddenRelTypes,
      activeCategories,
      edgeSourceFilter,
      showVlmInconsistent,
      maxDefaultEdges: 40,
      enforceDefaultCap: !minStrengthCustomized && !expandAllEntities && expandedGroupIds.size === 0,
    });
  }, [
    mode,
    nodes,
    edges,
    expandedGroupIds,
    expandAllEntities,
    egoMode,
    selectedNodeId,
    minStrength,
    minStrengthCustomized,
    aggregateByPair,
    showSensitiveConcepts,
    hiddenConceptTypes,
    hiddenRunIds,
    hiddenRelTypes,
    activeCategories,
    edgeSourceFilter,
    showVlmInconsistent,
  ]);

  // Compute node degree map + filtered subgraph (with default one-edge-per-pair aggregation)
  const { filteredNodes, filteredEdges, rawMatchedCount, maxDegree, adjacency } = useMemo(() => {
    if (mode === "context_map" && cmDisplay) {
      const visibleById = new Map(cmDisplay.nodes.map((n) => [n.node_id, n]));
      const degCount: Record<string, number> = {};
      for (const n of cmDisplay.nodes) degCount[n.node_id] = 0;
      for (const e of cmDisplay.edges) {
        if (e.rel_type === "GROUP_MEMBER") continue;
        degCount[e.src_id] = (degCount[e.src_id] || 0) + 1;
        degCount[e.dst_id] = (degCount[e.dst_id] || 0) + 1;
      }
      const maxDeg = Math.max(1, ...Object.values(degCount));
      let keepIds = new Set(
        cmDisplay.nodes
          .filter((n) => (degCount[n.node_id] || 0) >= minConnections || n.node_kind === "Video")
          .map((n) => n.node_id)
      );
      const adj = new Map<string, { neighborId: string; edge: AggregatedGraphEdge }[]>();
      for (const e of cmDisplay.edges) {
        if (!keepIds.has(e.src_id) || !keepIds.has(e.dst_id)) continue;
        if (!adj.has(e.src_id)) adj.set(e.src_id, []);
        if (!adj.has(e.dst_id)) adj.set(e.dst_id, []);
        adj.get(e.src_id)!.push({ neighborId: e.dst_id, edge: e });
        adj.get(e.dst_id)!.push({ neighborId: e.src_id, edge: e });
      }
      if (egoMode && selectedNodeId && keepIds.has(selectedNodeId)) {
        const bfsKeep = new Set<string>([selectedNodeId]);
        let frontier = [selectedNodeId];
        for (let step = 0; step < hopDepth; step++) {
          const next: string[] = [];
          for (const cur of frontier) {
            for (const link of adj.get(cur) || []) {
              if (!bfsKeep.has(link.neighborId)) {
                bfsKeep.add(link.neighborId);
                next.push(link.neighborId);
              }
            }
          }
          frontier = next;
        }
        keepIds = bfsKeep;
      }
      const finalNodes = Array.from(keepIds)
        .map((id) => visibleById.get(id)!)
        .filter(Boolean);
      const finalEdges = cmDisplay.edges.filter((e) => keepIds.has(e.src_id) && keepIds.has(e.dst_id));
      const drawnSimEdges = finalEdges.filter((e) => e.rel_type !== "GROUP_MEMBER");
      return {
        filteredNodes: finalNodes,
        filteredEdges: finalEdges,
        rawMatchedCount: drawnSimEdges.length,
        maxDegree: maxDeg,
        adjacency: adj,
      };
    }

    const visibleNodesById = new Map<string, GraphNode>();
    for (const n of nodes) {
      const cat = classifyNode(n);
      if (!activeCategories[cat]) continue;
      const props = (n.properties || {}) as Record<string, unknown>;
      if (n.node_kind === "Concept") {
        if (!showSensitiveConcepts && props.sensitivity === "sensitive") continue;
        const ct = String(props.concept_type || n.entity_type || "activity");
        if (hiddenConceptTypes[ct]) continue;
      }
      if ((n.node_kind === "Video" || n.node_kind === "Entity") && n.run_id && hiddenRunIds[n.run_id]) {
        continue;
      }
      visibleNodesById.set(n.node_id, n);
    }

    const baseEdges = edges.filter((e) => {
      if (!visibleNodesById.has(e.src_id) || !visibleNodesById.has(e.dst_id)) return false;
      if (!showSensitiveConcepts && e.sensitivity === "sensitive") return false;
      const srcKind = getEdgeSource(e);
      if (srcKind === "vlm_proposed" && e.geometry_consistent === false && !showVlmInconsistent) return false;
      if (edgeSourceFilter !== "all" && srcKind !== edgeSourceFilter) return false;
      if (hiddenRelTypes[e.rel_type]) return false;
      if (e.confidence < minStrength) return false;
      return true;
    });

    const displayPool: AggregatedGraphEdge[] = [];
    if (aggregateByPair) {
      const byPair = new Map<string, GraphEdge[]>();
      for (const e of baseEdges) {
        const srcBucket = getEdgeSource(e) === "vlm_proposed" ? "vlm" : "sys";
        const key = e.src_id < e.dst_id ? `${e.src_id}|${e.dst_id}|${srcBucket}` : `${e.dst_id}|${e.src_id}|${srcBucket}`;
        if (!byPair.has(key)) byPair.set(key, []);
        byPair.get(key)!.push(e);
      }
      for (const group of byPair.values()) {
        const ordered = [...group].sort((a, b) => b.confidence - a.confidence || a.frame_offset_ms - b.frame_offset_ms);
        const primary = ordered[0];
        displayPool.push({
          ...primary,
          observation_count: group.reduce((sum, g) => sum + (g.observation_count || 1), 0),
          combinedRelations: ordered,
        });
      }
    } else {
      for (const e of baseEdges) displayPool.push(e);
    }

    const degCount: Record<string, number> = {};
    for (const n of visibleNodesById.values()) degCount[n.node_id] = 0;
    for (const e of displayPool) {
      degCount[e.src_id] = (degCount[e.src_id] || 0) + 1;
      degCount[e.dst_id] = (degCount[e.dst_id] || 0) + 1;
    }
    const maxDeg = Math.max(1, ...Object.values(degCount));

    let keepIds = new Set(
      Array.from(visibleNodesById.keys()).filter((id) => (degCount[id] || 0) >= minConnections)
    );

    const adj = new Map<string, { neighborId: string; edge: AggregatedGraphEdge }[]>();
    for (const e of displayPool) {
      if (!keepIds.has(e.src_id) || !keepIds.has(e.dst_id)) continue;
      if (!adj.has(e.src_id)) adj.set(e.src_id, []);
      if (!adj.has(e.dst_id)) adj.set(e.dst_id, []);
      adj.get(e.src_id)!.push({ neighborId: e.dst_id, edge: e });
      adj.get(e.dst_id)!.push({ neighborId: e.src_id, edge: e });
    }

    if (egoMode && selectedNodeId && keepIds.has(selectedNodeId)) {
      const bfsKeep = new Set<string>([selectedNodeId]);
      let frontier = [selectedNodeId];
      for (let step = 0; step < hopDepth; step++) {
        const next: string[] = [];
        for (const cur of frontier) {
          for (const link of adj.get(cur) || []) {
            if (!bfsKeep.has(link.neighborId)) {
              bfsKeep.add(link.neighborId);
              next.push(link.neighborId);
            }
          }
        }
        frontier = next;
      }
      keepIds = bfsKeep;
    }

    const finalNodes = Array.from(keepIds)
      .map((id) => visibleNodesById.get(id)!)
      .filter(Boolean)
      .map((n) => ({ ...n, degree: degCount[n.node_id] ?? n.degree ?? 0 }));
    const finalEdges = displayPool.filter((e) => keepIds.has(e.src_id) && keepIds.has(e.dst_id));

    return {
      filteredNodes: finalNodes,
      filteredEdges: finalEdges,
      rawMatchedCount: baseEdges.length,
      maxDegree: maxDeg,
      adjacency: adj,
    };
  }, [cmDisplay, nodes, edges, activeCategories, hiddenRelTypes, hiddenConceptTypes, hiddenRunIds, showSensitiveConcepts, showVlmInconsistent, edgeSourceFilter, mode, minStrength, aggregateByPair, minConnections, egoMode, selectedNodeId, hopDepth]);

  const selectedNode = useMemo(
    () =>
      filteredNodes.find((n) => n.node_id === selectedNodeId) ||
      cmDisplay?.nodes.find((n) => n.node_id === selectedNodeId) ||
      nodes.find((n) => n.node_id === selectedNodeId) ||
      null,
    [filteredNodes, cmDisplay, nodes, selectedNodeId]
  );

  // Shortest path BFS when user picks target node in Find Path mode
  function computeShortestPath(sourceId: string, targetId: string) {
    if (sourceId === targetId) return;
    const prevNode = new Map<string, { parent: string; edgeId: string }>();
    const queue = [sourceId];
    const visited = new Set([sourceId]);
    let found = false;
    while (queue.length > 0 && !found) {
      const cur = queue.shift()!;
      for (const item of adjacency.get(cur) || []) {
        if (!visited.has(item.neighborId)) {
          visited.add(item.neighborId);
          prevNode.set(item.neighborId, { parent: cur, edgeId: item.edge.edge_id });
          if (item.neighborId === targetId) {
            found = true;
            break;
          }
          queue.push(item.neighborId);
        }
      }
    }
    if (!found) {
      setPathResult({ nodes: new Set([sourceId, targetId]), edges: new Set(), chain: ["No connection path under current filters."] });
      setPathFindingFrom(null);
      return;
    }
    const pathNodes = new Set<string>([targetId]);
    const pathEdges = new Set<string>();
    const labels = [targetId];
    let cursor = targetId;
    while (cursor !== sourceId) {
      const p = prevNode.get(cursor)!;
      pathEdges.add(p.edgeId);
      pathNodes.add(p.parent);
      labels.push(p.parent);
      cursor = p.parent;
    }
    labels.reverse();
    setPathResult({ nodes: pathNodes, edges: pathEdges, chain: labels });
    setPathFindingFrom(null);
  }

  const directNeighbors = useMemo(() => {
    const s = new Set<string>();
    if (selectedNodeId) {
      s.add(selectedNodeId);
      for (const e of filteredEdges) {
        if (e.src_id === selectedNodeId) s.add(e.dst_id);
        if (e.dst_id === selectedNodeId) s.add(e.src_id);
      }
    }
    return s;
  }, [selectedNodeId, filteredEdges]);

  const pathFindingFromRef = useRef<string | null>(null);
  pathFindingFromRef.current = pathFindingFrom;
  const cmSelRef = useRef<string | null>(null);
  cmSelRef.current = selectedNodeId;
  const cmHoverRef = useRef<string | null>(null);
  cmHoverRef.current = hoveredNodeId;

  // D3 Force-Directed Graph Rendering (Per-Run Graph: literal reference clone, unchanged)
  useEffect(() => {
    if (mode !== "run") return;
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    svg.selectAll("*").remove();
    svg.attr("data-layout-settled", "false");

    const width = svgEl.clientWidth || 860;
    const height = svgEl.clientHeight || 560;
    if (filteredNodes.length === 0) return;

    const simNodes: SimNode[] = filteredNodes.map((n) => ({ ...n }));
    const nodeById = new Map(simNodes.map((n) => [n.node_id, n]));
    const validRawEdges = filteredEdges.filter((e) => nodeById.has(e.src_id) && nodeById.has(e.dst_id));
    const pairBuckets = new Map<string, GraphEdge[]>();
    for (const e of validRawEdges) {
      const k = e.src_id < e.dst_id ? `${e.src_id}|${e.dst_id}` : `${e.dst_id}|${e.src_id}`;
      if (!pairBuckets.has(k)) pairBuckets.set(k, []);
      pairBuckets.get(k)!.push(e);
    }
    const simLinks: SimLink[] = validRawEdges.map((e) => {
      const k = e.src_id < e.dst_id ? `${e.src_id}|${e.dst_id}` : `${e.dst_id}|${e.src_id}`;
      const bucket = pairBuckets.get(k)!;
      const idx = bucket.indexOf(e);
      const count = bucket.length;
      const offset = count === 1 ? 22 : (idx - (count - 1) / 2) * 38;
      return { source: e.src_id, target: e.dst_id, raw: e, pairCurveOffset: offset };
    });

    const zoomLayer = svg.append("g").attr("class", "ng-zoom-layer");
    const zoom = d3
      .zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.2, 5])
      .on("zoom", (event) => {
        zoomLayer.attr("transform", event.transform.toString());
      });
    zoomBehaviorRef.current = zoom;
    svg.call(zoom);
    svg.on("dblclick.zoom", null);

    const hullGroup = zoomLayer.append("g").attr("class", "ng-hulls");
    const linkGroup = zoomLayer.append("g").attr("class", "ng-links");
    const nodeGroup = zoomLayer.append("g").attr("class", "ng-nodes");
    const labelGroup = zoomLayer.append("g").attr("class", "ng-labels");
    const annotGroup = zoomLayer.append("g").attr("class", "ng-annotations");

    const q = searchText.trim().toLowerCase();

    function nodeFill(n: GraphNode): string {
      const tc = getThemeGraphColors(isLightTheme);
      if (colorBy === "community") {
        return tc.clusters[(n.community_id ?? 0) % tc.clusters.length];
      }
      if (colorBy === "confidence") {
        const tier = strengthTier(n.confidence);
        return tier === "strong" ? tc.gold : tier === "moderate" ? tc.blue : tc.weakEdge;
      }
      if (colorBy === "relationship") {
        const firstLink = adjacency.get(n.node_id)?.[0]?.edge.rel_type;
        return firstLink ? relTypeColor(firstLink, isLightTheme) : tc.mutedEdge;
      }
      return tc.categories[classifyNode(n)].color;
    }

    function nodeRadius(n: GraphNode): number {
      const deg = n.degree || 0;
      return Math.min(26, 8 + Math.sqrt(deg) * 3.4);
    }

    function isEdgeActiveAtTime(e: GraphEdge): boolean {
      if (activeTimeSec == null) return true;
      if (Array.isArray(e.time_ranges) && e.time_ranges.length > 0) {
        return e.time_ranges.some(([t0, t1]) => activeTimeSec >= t0 - 0.35 && activeTimeSec <= t1 + 0.35);
      }
      const start = (e.frame_offset_ms || 0) / 1000;
      const end = start + Math.max(0.5, e.duration_sec || 0.5);
      return activeTimeSec >= start - 0.35 && activeTimeSec <= end + 0.35;
    }

    function isNodeHighlighted(n: GraphNode): boolean {
      if (pathResult && pathResult.nodes.size > 0) return pathResult.nodes.has(n.node_id);
      if (q) return (n.label + " " + n.node_id).toLowerCase().includes(q);
      if (selectedNodeId) return directNeighbors.has(n.node_id);
      if (activeTimeSec != null && n.properties) {
        const fs = n.properties.first_seen_sec;
        const ls = n.properties.last_seen_sec;
        if (typeof fs === "number" && typeof ls === "number") {
          return activeTimeSec >= fs - 0.35 && activeTimeSec <= ls + 0.35;
        }
      }
      return true;
    }

    const tcInit = getThemeGraphColors(isLightTheme);
    const linkSel = linkGroup
      .selectAll<SVGPathElement, SimLink>("path.ng-link-vis")
      .data(simLinks)
      .join("path")
      .attr("class", "ng-link-vis")
      .attr("fill", "none")
      .attr("pointer-events", "none")
      .attr("stroke", (d) =>
        pathResult?.edges.has(d.raw.edge_id)
          ? tcInit.gold
          : getEdgeSource(d.raw) === "vlm_proposed"
            ? tcInit.warn
            : colorBy === "relationship"
              ? relTypeColor(d.raw.rel_type, isLightTheme)
              : activeTimeSec != null && isEdgeActiveAtTime(d.raw)
                ? tcInit.gold
                : edgeStrokeColor(d.raw.confidence, isLightTheme)
      )
      .attr("stroke-dasharray", (d) => (getEdgeSource(d.raw) === "vlm_proposed" ? "6,4" : null))
      .attr("stroke-width", (d) => {
        if (selectedEdge?.edge_id === d.raw.edge_id || pathResult?.edges.has(d.raw.edge_id)) return 3.8;
        if (activeTimeSec != null && isEdgeActiveAtTime(d.raw)) return 3.0;
        const tier = strengthTier(d.raw.confidence);
        return tier === "strong" ? 2.8 : tier === "moderate" ? 1.6 : 0.9;
      })
      .attr("stroke-opacity", (d) => {
        if (pathResult && pathResult.edges.size > 0) return pathResult.edges.has(d.raw.edge_id) ? 0.95 : 0.12;
        if (selectedNodeId) {
          return d.raw.src_id === selectedNodeId || d.raw.dst_id === selectedNodeId ? 0.9 : 0.14;
        }
        if (activeTimeSec != null) return isEdgeActiveAtTime(d.raw) ? 0.92 : 0.22;
        return strengthTier(d.raw.confidence) === "weak" ? 0.35 : 0.68;
      });

    const linkHitSel = linkGroup
      .selectAll<SVGPathElement, SimLink>("path.ng-link-hit")
      .data(simLinks)
      .join("path")
      .attr("class", "ng-link-hit")
      .attr("fill", "none")
      .attr("stroke", "transparent")
      .attr("stroke-width", 14)
      .attr("pointer-events", "stroke")
      .style("cursor", "pointer")
      .on("mouseenter", (event, d) => {
        const rels = d.raw.combinedRelations && d.raw.combinedRelations.length > 1
          ? d.raw.combinedRelations
          : [d.raw];
        const titleRels = Array.from(new Set(rels.map((r) => r.relation))).join(" + ");
        const isVlm = getEdgeSource(d.raw) === "vlm_proposed";
        const hoverLines = isVlm
          ? [
              `VLM-proposed (${d.raw.geometry_consistent === false ? "geometry-inconsistent" : "geometry-consistent"})`,
              d.raw.claim ? `Model claim: ${d.raw.claim}` : `Relation: ${d.raw.relation}`,
              `Basis: ${d.raw.basis}`,
              `Rule confidence: ${(d.raw.confidence * 100).toFixed(0)}%`,
              "Click line to inspect clip & verification",
            ]
          : [
              `Why: ${d.raw.basis}`,
              rels.length > 1 ? `${rels.length} combined relation types · max conf ${(d.raw.confidence * 100).toFixed(0)}%` : `Confidence: ${(d.raw.confidence * 100).toFixed(0)}%`,
              "Click line to inspect clip evidence",
            ];
        setHoverInfo({
          x: event.clientX + 12,
          y: event.clientY + 12,
          title: `${titleRels} (${strengthTier(d.raw.confidence)})`,
          lines: hoverLines,
        });
      })
      .on("mouseleave", () => setHoverInfo(null))
      .on("click", (event, d) => {
        event.stopPropagation();
        setSelectedEdge(d.raw);
        if (onJumpToVideoTime && d.raw.frame_offset_ms >= 0) {
          onJumpToVideoTime(d.raw.frame_offset_ms);
        }
      });

    const nodeSel = nodeGroup
      .selectAll<SVGGElement, SimNode>("g.ng-node")
      .data(simNodes)
      .join("g")
      .attr("class", "ng-node")
      .attr("data-testid", "graph-node")
      .attr("data-node-id", (d) => d.node_id)
      .attr("data-node-kind", (d) => d.node_kind)
      .attr("opacity", (d) => (isNodeHighlighted(d) ? 0.95 : 0.2))
      .style("cursor", "pointer");

    nodeSel.each(function (d) {
      const g = d3.select(this);
      const r = nodeRadius(d);
      const fill = nodeFill(d);
      const isSel = selectedNodeId === d.node_id || Boolean(pathResult?.nodes.has(d.node_id));
      const stroke = isSel ? tcInit.gold : tcInit.nodeStroke;
      const sw = selectedNodeId === d.node_id ? 3.2 : 1.6;
      const props = (d.properties || {}) as Record<string, unknown>;

      if (d.node_kind === "Video") {
        const s = r * 1.15;
        g.append("rect")
          .attr("class", "ng-node-shape")
          .attr("x", -s)
          .attr("y", -s)
          .attr("width", s * 2)
          .attr("height", s * 2)
          .attr("rx", 4)
          .attr("fill", fill)
          .attr("stroke", stroke)
          .attr("stroke-width", sw);
      } else if (d.node_kind === "Concept") {
        const s = r * 1.35;
        g.append("polygon")
          .attr("class", "ng-node-shape")
          .attr("points", `0,${-s} ${s},0 0,${s} ${-s},0`)
          .attr("fill", fill)
          .attr("stroke", props.sensitivity === "sensitive" ? tcInit.warn : stroke)
          .attr("stroke-dasharray", props.sensitivity === "sensitive" ? "3,2" : null)
          .attr("stroke-width", props.sensitivity === "sensitive" ? 2.4 : sw);
      } else {
        g.append("circle")
          .attr("class", "ng-node-shape")
          .attr("r", r)
          .attr("fill", fill)
          .attr("stroke", stroke)
          .attr("stroke-width", sw);
      }
    });

    nodeSel
      .on("mouseenter", (event, d) => {
        const props = (d.properties || {}) as Record<string, unknown>;
        if (d.node_kind === "Video") {
          setHoverInfo({
            x: event.clientX + 12,
            y: event.clientY + 12,
            title: shortNodeLabel(d),
            lines: [
              `Video · Domain: ${String(props.domain_name || props.domain_id || "general")}`,
              `Sub-type: ${String(props.sub_type_name || props.sub_type || "general")}`,
              `Entities: ${String(props.entity_count ?? 0)} · Duration: ${typeof props.duration_sec === "number" ? `${props.duration_sec.toFixed(1)}s` : "?"}`,
              "Click to inspect clip summary",
            ],
          });
          return;
        }
        if (d.node_kind === "Concept") {
          const badge = String(props.badge_text || "");
          setHoverInfo({
            x: event.clientX + 12,
            y: event.clientY + 12,
            title: shortNodeLabel(d) + (badge ? ` [${badge}]` : ""),
            lines: [
              `Concept · Type: ${String(props.concept_type || d.entity_type || "activity")}`,
              `Linked across ${String(props.run_count ?? 1)} video(s), ${String(props.member_count ?? 0)} entity/entities`,
              "Click to list matching entities & why",
            ],
          });
          return;
        }
        const fs = typeof props.first_seen_sec === "number" ? fmtMmSs(props.first_seen_sec) : "";
        const ls = typeof props.last_seen_sec === "number" ? fmtMmSs(props.last_seen_sec) : "";
        const dur = typeof props.duration_sec === "number" ? `${props.duration_sec.toFixed(1)}s` : "";
        const mot = typeof props.motion_state === "string" ? props.motion_state : "";
        const detCls = typeof props.detector_class === "string" ? props.detector_class : "";
        const prov = typeof props.label_provenance === "string" ? props.label_provenance : `detector: ${d.source_agent}`;
        const clsStr = String(props.class || categoryMeta[classifyNode(d)].label);
        const vlmAct = typeof props.vlm_action === "string" ? props.vlm_action : "";
        const vlmHeld = typeof props.vlm_held_object === "string" ? props.vlm_held_object : "";
        const vlmDis = Boolean(props.vlm_disagrees);
        const entLines = [
          `Class: ${clsStr}${detCls && detCls !== clsStr ? ` (detector: ${detCls})` : ""}${mot ? ` (${mot})` : ""}`,
          `Provenance: ${prov}`,
        ];
        if (vlmAct || vlmHeld) {
          entLines.push(`VLM-described: ${vlmAct || "seen"}${vlmHeld ? `, held: ${vlmHeld}` : ""}${vlmDis ? " [disagrees]" : ""}`);
        }
        entLines.push(
          fs && ls ? `Seen: ${fs}–${ls} (${dur})` : `Connections: ${d.degree ?? 0}`,
          `Connections: ${d.degree ?? 0} | Avg conf: ${Math.round(d.confidence * 100)}%`,
          "Click for details · Double-click to focus network",
        );
        setHoverInfo({
          x: event.clientX + 12,
          y: event.clientY + 12,
          title: shortNodeLabel(d),
          lines: entLines,
        });
      })
      .on("mouseleave", () => setHoverInfo(null))
      .on("click", (event, d) => {
        event.stopPropagation();
        setHoverInfo(null);
        if (pathFindingFrom) {
          computeShortestPath(pathFindingFrom, d.node_id);
          return;
        }
        setPathResult(null);
        setSelectedEdge(null);
        setSelectedNodeId(d.node_id);
      })
      .on("dblclick", (event, d) => {
        event.stopPropagation();
        setSelectedNodeId(d.node_id);
        setEgoMode(true);
      });

    let draggingMoved = false;
    const drag = d3
      .drag<SVGGElement, SimNode>()
      .on("start", (_event, d) => {
        draggingMoved = false;
        d.fx = d.x;
        d.fy = d.y;
      })
      .on("drag", (event, d) => {
        if (!draggingMoved) {
          draggingMoved = true;
          if (!event.active) simulation.alphaTarget(0.25).restart();
        }
        d.fx = event.x;
        d.fy = event.y;
      })
      .on("end", (event, d) => {
        if (draggingMoved && !event.active) simulation.alphaTarget(0);
        draggingMoved = false;
        d.fx = null;
        d.fy = null;
      });
    nodeSel.call(drag);

    const labelSel = labelGroup
      .selectAll<SVGTextElement, SimNode>("text")
      .data(simNodes)
      .join("text")
      .attr("data-testid", "graph-node-label")
      .text((d) => shortNodeLabel(d))
      .attr("font-size", (d) => ((d.degree || 0) >= 4 || d.node_id === selectedNodeId ? 11 : 9.5))
      .attr("fill", tcInit.labelFill)
      .attr("stroke", tcInit.labelHalo)
      .attr("stroke-width", 3)
      .attr("stroke-linejoin", "round")
      .style("paint-order", "stroke fill")
      .attr("text-anchor", "middle")
      .attr("dy", (d) => nodeRadius(d) + 12)
      .attr("opacity", (d) => (isNodeHighlighted(d) ? 0.94 : 0.24))
      .style("pointer-events", "none");

    const isSmallGraph = simNodes.length <= 12;
    let settledEmitted = false;
    const simulation = d3
      .forceSimulation<SimNode>(simNodes)
      .alphaDecay(0.035)
      .force(
        "link",
        d3
          .forceLink<SimNode, SimLink>(simLinks)
          .id((d) => d.node_id)
          .distance((d) => (isSmallGraph ? 170 : strengthTier(d.raw.confidence) === "strong" ? 72 : 112))
          .strength(0.45)
      )
      .force("charge", d3.forceManyBody().strength(isSmallGraph ? -420 : -165))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .force("x", d3.forceX<SimNode>(width / 2).strength(isSmallGraph ? 0.04 : 0.09))
      .force("y", d3.forceY<SimNode>(height / 2).strength(isSmallGraph ? 0.04 : 0.11))
      .force("collide", d3.forceCollide<SimNode>((d) => nodeRadius(d) + (isSmallGraph ? 22 : 9)));

    simulation.on("tick", () => {
      for (const n of simNodes) {
        if (n.fx == null && n.x != null) n.x = Math.max(28, Math.min(width - 28, n.x));
        if (n.fy == null && n.y != null) n.y = Math.max(28, Math.min(height - 38, n.y));
      }
      if (!settledEmitted && simulation.alpha() < 0.015) {
        settledEmitted = true;
        svg.attr("data-layout-settled", "true");
      }
      const linkPath = (d: SimLink) => {
        const s = d.source as SimNode;
        const t = d.target as SimNode;
        const sx = s.x ?? 0;
        const sy = s.y ?? 0;
        const tx = t.x ?? 0;
        const ty = t.y ?? 0;
        const dx = tx - sx;
        const dy = ty - sy;
        const dist = Math.hypot(dx, dy) || 1;
        const nx = -dy / dist;
        const ny = dx / dist;
        const cx = 0.5 * (sx + tx) + nx * d.pairCurveOffset;
        const cy = 0.5 * (sy + ty) + ny * d.pairCurveOffset;
        return `M${sx},${sy}Q${cx},${cy} ${tx},${ty}`;
      };
      linkSel.attr("d", linkPath);
      linkHitSel.attr("d", linkPath);
      nodeSel.attr("transform", (d) => `translate(${d.x ?? 0},${d.y ?? 0})`);
      labelSel.attr("x", (d) => d.x ?? 0).attr("y", (d) => d.y ?? 0);

      // Louvain community convex hulls when Community color mode or Annotations are enabled
      hullGroup.selectAll("*").remove();
      annotGroup.selectAll("*").remove();
      if (colorBy === "community" || showAnnotations) {
        const grouped = new Map<number, [number, number][]>();
        for (const n of simNodes) {
          const cid = n.community_id ?? 0;
          if (!grouped.has(cid)) grouped.set(cid, []);
          grouped.get(cid)!.push([n.x ?? 0, n.y ?? 0]);
        }
        grouped.forEach((pts, cid) => {
          const tcTick = getThemeGraphColors(document.documentElement.getAttribute("data-theme") === "light");
          const col = tcTick.clusters[cid % tcTick.clusters.length];
          if (pts.length >= 3) {
            const hull = d3.polygonHull(pts);
            if (hull) {
              hullGroup
                .append("path")
                .attr("d", `M${hull.map((p) => p.join(",")).join("L")}Z`)
                .attr("fill", col)
                .attr("fill-opacity", 0.08)
                .attr("stroke", col)
                .attr("stroke-opacity", 0.35)
                .attr("stroke-width", 1.5)
                .attr("stroke-linejoin", "round");
            }
          }
          if (showAnnotations && pts.length >= 2) {
            const cx = pts.reduce((a, b) => a + b[0], 0) / pts.length;
            const cy = Math.min(...pts.map((p) => p[1])) - 16;
            annotGroup
              .append("text")
              .attr("x", cx)
              .attr("y", cy)
              .attr("text-anchor", "middle")
              .attr("fill", col)
              .attr("font-size", 10)
              .attr("font-weight", 600)
              .text(`Cluster #${cid + 1} (${pts.length})`);
          }
        });
      }

      if (showAnnotations) {
        for (const n of simNodes) {
          const note = userNotes[n.node_id];
          if (note) {
            annotGroup
              .append("text")
              .attr("x", n.x ?? 0)
              .attr("y", (n.y ?? 0) - nodeRadius(n) - 6)
              .attr("text-anchor", "middle")
              .attr("fill", getThemeGraphColors(document.documentElement.getAttribute("data-theme") === "light").gold)
              .attr("font-size", 10)
              .text(`Note: ${note}`);
          }
        }
      }
    });

    simulation.on("end", () => {
      settledEmitted = true;
      svg.attr("data-layout-settled", "true");
    });

    svg.on("click", () => {
      setSelectedEdge(null);
      if (pathFindingFrom) setPathFindingFrom(null);
    });

    return () => {
      simulation.stop();
    };
  }, [mode, filteredNodes, filteredEdges, colorBy, searchText, selectedNodeId, selectedEdge, pathResult, pathFindingFrom, showAnnotations, userNotes, adjacency, onJumpToVideoTime]);

  // Structured Deterministic Context Map Rendering (cluster + side-by-side layouts, groups, hulls, aggregated edges)
  useEffect(() => {
    if (mode !== "context_map" || !cmDisplay) return;
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    svg.selectAll("*").remove();
    svg.attr("data-layout-settled", "false");

    const width = svgEl.clientWidth || 920;
    const height = svgEl.clientHeight || 560;
    if (filteredNodes.length === 0) {
      svg.attr("data-layout-settled", "true");
      return;
    }

    const layout = computeStructuredContextMapLayout({
      nodes: filteredNodes,
      edges: filteredEdges,
      viewportWidth: width,
      viewportHeight: height,
      layoutMode: cmLayout,
      runIndexById: cmDisplay.runIndexById,
    });
    const { simNodes, simLinks, fitTransform, hullPaths } = layout;
    cmFitTransformRef.current = fitTransform;
    cmLayoutNodesRef.current = simNodes;

    const tc = getThemeGraphColors(isLightTheme);
    const zoomLayer = svg.append("g").attr("class", "ng-zoom-layer");
    const hullGroup = zoomLayer.append("g").attr("class", "ng-hulls");
    const tetherGroup = zoomLayer.append("g").attr("class", "ng-tethers");
    const linkGroup = zoomLayer.append("g").attr("class", "ng-links");
    const nodeGroup = zoomLayer.append("g").attr("class", "ng-nodes");
    const labelGroup = zoomLayer.append("g").attr("class", "ng-labels");
    const annotGroup = zoomLayer.append("g").attr("class", "ng-annotations");

    const linkPath = (d: (typeof simLinks)[number]) => {
      const s = d.source as StructuredSimNode;
      const t = d.target as StructuredSimNode;
      const sx = s.x ?? 0;
      const sy = s.y ?? 0;
      const tx = t.x ?? 0;
      const ty = t.y ?? 0;
      if (d.raw.rel_type === "GROUP_MEMBER") {
        return `M${sx},${sy}L${tx},${ty}`;
      }
      const dx = tx - sx;
      const dy = ty - sy;
      const dist = Math.hypot(dx, dy) || 1;
      const nx = -dy / dist;
      const ny = dx / dist;
      const cx = 0.5 * (sx + tx) + nx * d.pairCurveOffset;
      const cy = 0.5 * (sy + ty) + ny * d.pairCurveOffset;
      return `M${sx},${sy}Q${cx},${cy} ${tx},${ty}`;
    };

    // Draw soft membership hulls per run instead of permanent APPEARED_IN clutter
    const hullLine = d3.line<[number, number]>().curve(d3.curveCatmullRomClosed.alpha(0.5));
    hullGroup
      .selectAll<SVGPathElement, (typeof hullPaths)[number]>("path.ng-cm-hull")
      .data(hullPaths)
      .join("path")
      .attr("class", "ng-cm-hull")
      .attr("data-run-id", (h) => h.runId)
      .attr("d", (h) => hullLine(h.points) || "")
      .attr("fill", (h) => getRunColor(h.colorIndex, isLightTheme))
      .attr("fill-opacity", isLightTheme ? 0.08 : 0.09)
      .attr("stroke", (h) => getRunColor(h.colorIndex, isLightTheme))
      .attr("stroke-opacity", 0.38)
      .attr("stroke-width", 1.5 / Math.max(0.4, fitTransform.k))
      .attr("stroke-dasharray", "6,4")
      .attr("pointer-events", "none");

    linkGroup
      .selectAll<SVGPathElement, (typeof simLinks)[number]>("path.ng-link-vis")
      .data(simLinks)
      .join("path")
      .attr("class", "ng-link-vis")
      .attr("data-rel-type", (d) => d.raw.rel_type)
      .attr("fill", "none")
      .attr("pointer-events", "none")
      .attr("d", linkPath)
      .attr("stroke", (d) =>
        getEdgeSource(d.raw) === "vlm_proposed"
          ? tc.warn
          : d.raw.rel_type === "GROUP_MEMBER"
            ? tc.weakEdge
            : relTypeColor(d.raw.rel_type, isLightTheme)
      )
      .attr("stroke-dasharray", (d) =>
        getEdgeSource(d.raw) === "vlm_proposed" ? "6,4" : d.raw.rel_type === "GROUP_MEMBER" ? "3,3" : null
      )
      .attr("stroke-width", (d) => {
        if (d.raw.rel_type === "GROUP_MEMBER") return 1.1;
        if (d.raw.rel_type === "SHARES_CONCEPT") {
          return Math.min(6.5, 1.8 + Math.sqrt(Math.max(1, d.raw.observation_count || 1)) * 1.05);
        }
        return strengthTier(d.raw.confidence) === "strong" ? 2.6 : 1.7;
      })
      .attr("stroke-opacity", (d) => (d.raw.rel_type === "GROUP_MEMBER" ? 0.34 : 0.46));

    linkGroup
      .selectAll<SVGPathElement, (typeof simLinks)[number]>("path.ng-link-hit")
      .data(simLinks.filter((l) => l.raw.rel_type !== "GROUP_MEMBER"))
      .join("path")
      .attr("class", "ng-link-hit")
      .attr("fill", "none")
      .attr("stroke", "transparent")
      .attr("stroke-width", 14)
      .attr("pointer-events", "stroke")
      .attr("d", linkPath)
      .style("cursor", "pointer")
      .on("mouseenter", (event, d) => {
        const rels = d.raw.combinedRelations && d.raw.combinedRelations.length > 1
          ? d.raw.combinedRelations
          : [d.raw];
        const titleRels = Array.from(new Set(rels.map((r) => r.relation))).join(" + ");
        const lines: string[] = [];
        if (d.raw.rel_type === "SHARES_CONCEPT" && (d.raw.observation_count || 1) > 1) {
          lines.push(`${d.raw.observation_count} entities share concept`);
        }
        lines.push(`Why: ${d.raw.basis}`);
        if (rels.length > 1) {
          lines.push(`${rels.length} combined links · max conf ${(d.raw.confidence * 100).toFixed(0)}%`);
        } else {
          lines.push(`Confidence: ${(d.raw.confidence * 100).toFixed(0)}%`);
        }
        lines.push("Click edge for evidence & scores");
        setHoverInfo({
          x: event.clientX + 12,
          y: event.clientY + 12,
          title: `${titleRels} (${strengthTier(d.raw.confidence)})`,
          lines,
        });
      })
      .on("mouseleave", () => setHoverInfo(null))
      .on("click", (event, d) => {
        event.stopPropagation();
        setSelectedEdge(d.raw);
        if (onJumpToVideoTime && d.raw.frame_offset_ms >= 0) {
          onJumpToVideoTime(d.raw.frame_offset_ms);
        }
      });

    const nodeColor = (n: StructuredSimNode): string => {
      if (n.node_kind === "Concept") return getConceptAccent(isLightTheme);
      const props = (n.properties || {}) as Record<string, unknown>;
      const cIdx = Number(props.run_color_index ?? (n.run_id ? cmDisplay.runIndexById.get(n.run_id) ?? 0 : 0));
      return getRunColor(cIdx, isLightTheme);
    };

    const nodeSel = nodeGroup
      .selectAll<SVGGElement, StructuredSimNode>("g.ng-node")
      .data(simNodes)
      .join("g")
      .attr("class", "ng-node")
      .attr("data-testid", "graph-node")
      .attr("data-node-id", (d) => d.node_id)
      .attr("data-node-kind", (d) => {
        const props = (d.properties || {}) as Record<string, unknown>;
        return props.is_group_node ? "Group" : d.node_kind;
      })
      .attr("transform", (d) => `translate(${d.x ?? 0},${d.y ?? 0})`)
      .style("cursor", "pointer");

    nodeSel.each(function (d) {
      const g = d3.select(this);
      const r = contextMapNodeRadius(d);
      const fill = nodeColor(d);
      const props = (d.properties || {}) as Record<string, unknown>;
      const isGroup = Boolean(props.is_group_node);
      const isExpanded = Boolean(props.is_expanded);

      if (d.node_kind === "Video") {
        const s = r * 1.1;
        g.append("rect")
          .attr("class", "ng-node-shape")
          .attr("x", -s)
          .attr("y", -s)
          .attr("width", s * 2)
          .attr("height", s * 2)
          .attr("rx", 5)
          .attr("fill", fill)
          .attr("stroke", tc.nodeStroke)
          .attr("stroke-width", 2.2);
      } else if (d.node_kind === "Concept") {
        const s = r * 1.25;
        g.append("polygon")
          .attr("class", "ng-node-shape")
          .attr("points", `0,${-s} ${s},0 0,${s} ${-s},0`)
          .attr("fill", fill)
          .attr("stroke", props.sensitivity === "sensitive" ? tc.warn : tc.nodeStroke)
          .attr("stroke-dasharray", props.sensitivity === "sensitive" ? "4,2" : null)
          .attr("stroke-width", props.sensitivity === "sensitive" ? 2.4 : 1.8);
      } else {
        g.append("circle")
          .attr("class", "ng-node-shape")
          .attr("r", r)
          .attr("fill", fill)
          .attr("stroke", isExpanded ? tc.gold : tc.nodeStroke)
          .attr("stroke-dasharray", isExpanded ? "3,2" : null)
          .attr("stroke-width", isGroup ? 2.0 : 1.5);
        if (isGroup) {
          const glyph = String(props.glyph || classGlyph(String(props.group_class || "object")));
          g.append("text")
            .attr("class", "ng-group-glyph")
            .attr("data-class-glyph", glyph)
            .attr("text-anchor", "middle")
            .attr("dy", "0.35em")
            .attr("font-size", Math.max(9.5, Math.min(13, r * 0.68)))
            .attr("font-weight", 700)
            .attr("fill", isLightTheme ? "#ffffff" : "#0a0908")
            .attr("pointer-events", "none")
            .text(glyph);
        }
      }
    });

    nodeSel
      .on("mouseenter", (event, d) => {
        setHoveredNodeId(d.node_id);
        const props = (d.properties || {}) as Record<string, unknown>;
        if (d.node_kind === "Video") {
          setHoverInfo({
            x: event.clientX + 12,
            y: event.clientY + 12,
            title: String(d.label || formatShortVideoLabel(d)),
            lines: [
              `Video · Domain: ${String(props.domain_name || props.domain_id || "general")}`,
              `Sub-type: ${String(props.sub_type_name || props.sub_type || "general")}`,
              `Entities: ${String(props.entity_count ?? 0)} · Duration: ${typeof props.duration_sec === "number" ? `${props.duration_sec.toFixed(1)}s` : "?"}`,
              "Click to inspect video details",
            ],
          });
          return;
        }
        if (props.is_group_node) {
          setHoverInfo({
            x: event.clientX + 12,
            y: event.clientY + 12,
            title: String(d.label),
            lines: [
              `Class group · ${String(props.member_count ?? 0)} tracked entities`,
              `Source clip: ${cmDisplay.runOrder.find((r) => r.run_id === d.run_id)?.label || d.run_id || ""}`,
              props.is_expanded ? "Click to collapse entities" : "Click to expand entities",
            ],
          });
          return;
        }
        if (d.node_kind === "Concept") {
          const badge = String(props.badge_text || "");
          setHoverInfo({
            x: event.clientX + 12,
            y: event.clientY + 12,
            title: String(d.label || d.node_id) + (badge ? ` [${badge}]` : ""),
            lines: [
              `Concept · Type: ${String(props.concept_type || d.entity_type || "activity")}`,
              `Across ${String(props.run_count ?? 1)} video(s), ${String(props.member_count ?? 0)} entity links`,
              "Click to inspect concept members",
            ],
          });
          return;
        }
        const sourceClip = cmDisplay.runOrder.find((r) => r.run_id === d.run_id)?.label || d.run_id || "";
        const prov = typeof props.label_provenance === "string" ? props.label_provenance : `detector: ${d.source_agent}`;
        setHoverInfo({
          x: event.clientX + 12,
          y: event.clientY + 12,
          title: formatShortEntityLabel(d),
          lines: [
            `Class: ${String(props.class || d.entity_type || "object")} · Clip: ${sourceClip}`,
            `Provenance: ${prov}`,
            `Avg conf: ${Math.round(d.confidence * 100)}%`,
            "Click to highlight neighbors & details",
          ],
        });
      })
      .on("mouseleave", () => {
        setHoveredNodeId(null);
        setHoverInfo(null);
      })
      .on("click", (event, d) => {
        event.stopPropagation();
        setHoverInfo(null);
        if (pathFindingFromRef.current) {
          computeShortestPath(pathFindingFromRef.current, d.node_id);
          return;
        }
        setPathResult(null);
        setSelectedEdge(null);
        const props = (d.properties || {}) as Record<string, unknown>;
        if (props.is_group_node) {
          const gid = String(props.group_id || d.node_id);
          setExpandedGroupIds((prev) => {
            const next = new Set(prev);
            if (next.has(gid)) next.delete(gid);
            else next.add(gid);
            return next;
          });
        }
        setSelectedNodeId(d.node_id);
      })
      .on("dblclick", (event, d) => {
        event.stopPropagation();
        const props = (d.properties || {}) as Record<string, unknown>;
        if (props.is_group_node) {
          const gid = String(props.group_id || d.node_id);
          setExpandedGroupIds((prev) => {
            const next = new Set(prev);
            if (next.has(gid)) next.delete(gid);
            else next.add(gid);
            return next;
          });
        }
      });

    const initialSvgFont = contextMapLabelSvgFontPx(fitTransform.k);
    const labelSel = labelGroup
      .selectAll<SVGTextElement, StructuredSimNode>("text")
      .data(simNodes)
      .join("text")
      .attr("data-testid", "graph-node-label")
      .attr("data-node-id", (d) => d.node_id)
      .text((d) => (d.node_kind === "Video" ? formatShortVideoLabel(d) : formatShortEntityLabel(d)))
      .attr("x", (d) => d.x ?? 0)
      .attr("y", (d) => (d.y ?? 0) + contextMapLabelSvgDy(d, fitTransform.k))
      .attr("font-size", initialSvgFont)
      .attr("font-weight", (d) => (d.node_kind === "Video" ? 700 : 500))
      .attr("fill", tc.labelFill)
      .attr("stroke", tc.labelHalo)
      .attr("stroke-width", 3.5 / Math.max(0.35, fitTransform.k))
      .attr("stroke-linejoin", "round")
      .style("paint-order", "stroke fill")
      .attr("text-anchor", "middle")
      .style("pointer-events", "none");

    const applyLabelVisibility = (tf: { x: number; y: number; k: number }, selId: string | null, hovId: string | null) => {
      const visibleIds = resolveVisibleLabels({
        nodes: simNodes,
        transform: tf,
        selectedNodeId: selId,
        hoveredNodeId: hovId,
      });
      const svgFont = contextMapLabelSvgFontPx(tf.k);
      labelSel
        .attr("y", (d) => (d.y ?? 0) + contextMapLabelSvgDy(d, tf.k))
        .attr("font-size", svgFont)
        .attr("stroke-width", 3.5 / Math.max(0.35, tf.k))
        .style("display", (d) => (visibleIds.has(d.node_id) ? null : "none"));
    };

    if (showAnnotations) {
      for (const n of simNodes) {
        const note = userNotes[n.node_id];
        if (note) {
          annotGroup
            .append("text")
            .attr("x", n.x ?? 0)
            .attr("y", (n.y ?? 0) - contextMapNodeRadius(n) - 8 / Math.max(0.4, fitTransform.k))
            .attr("text-anchor", "middle")
            .attr("fill", tc.gold)
            .attr("font-size", contextMapLabelSvgFontPx(fitTransform.k))
            .text(`Note: ${note}`);
        }
      }
    }

    const zoom = d3
      .zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.2, 4.5])
      .on("zoom", (event) => {
        const tf = event.transform;
        cmCurrentTransformRef.current = { x: tf.x, y: tf.y, k: tf.k };
        zoomLayer.attr("transform", tf.toString());
        applyLabelVisibility({ x: tf.x, y: tf.y, k: tf.k }, cmSelRef.current, cmHoverRef.current);
      });
    zoomBehaviorRef.current = zoom;
    svg.call(zoom);
    svg.on("dblclick.zoom", null);

    const initZoomTf = d3.zoomIdentity.translate(fitTransform.x, fitTransform.y).scale(fitTransform.k);
    cmCurrentTransformRef.current = fitTransform;
    svg.call(zoom.transform, initZoomTf);
    applyLabelVisibility(fitTransform, cmSelRef.current, cmHoverRef.current);

    svg.on("click", () => {
      setSelectedEdge(null);
      if (pathFindingFromRef.current) setPathFindingFrom(null);
    });

    svg.attr("data-layout-settled", "true");
    void tetherGroup;
  }, [mode, filteredNodes, filteredEdges, cmLayout, cmDisplay, showAnnotations, userNotes]);

  // Context Map in-place theme repaint (preserves zoom/pan and settled positions)
  useEffect(() => {
    if (mode !== "context_map" || !cmDisplay) return;
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    const tc = getThemeGraphColors(isLightTheme);

    svg.selectAll<SVGPathElement, { runId: string; colorIndex: number }>("path.ng-cm-hull")
      .attr("fill", (h) => getRunColor(h.colorIndex, isLightTheme))
      .attr("fill-opacity", isLightTheme ? 0.08 : 0.09)
      .attr("stroke", (h) => getRunColor(h.colorIndex, isLightTheme));

    svg.selectAll<SVGPathElement, { raw: GraphEdge }>("path.ng-link-vis")
      .attr("stroke", (d) =>
        getEdgeSource(d.raw) === "vlm_proposed"
          ? tc.warn
          : d.raw.rel_type === "GROUP_MEMBER"
            ? tc.weakEdge
            : relTypeColor(d.raw.rel_type, isLightTheme)
      );

    svg.selectAll<SVGGElement, StructuredSimNode>(".ng-nodes g.ng-node").each(function (d) {
      if (!d) return;
      const g = d3.select(this);
      const props = (d.properties || {}) as Record<string, unknown>;
      const cIdx = Number(props.run_color_index ?? (d.run_id ? cmDisplay.runIndexById.get(d.run_id) ?? 0 : 0));
      const fill = d.node_kind === "Concept" ? getConceptAccent(isLightTheme) : getRunColor(cIdx, isLightTheme);
      const isSel = selectedNodeId === d.node_id || Boolean(pathResult?.nodes.has(d.node_id));
      const isSens = d.node_kind === "Concept" && props.sensitivity === "sensitive";
      g.select(".ng-node-shape")
        .attr("fill", fill)
        .attr("stroke", isSel || props.is_expanded ? tc.gold : isSens ? tc.warn : tc.nodeStroke);
      g.select(".ng-group-glyph").attr("fill", isLightTheme ? "#ffffff" : "#0a0908");
    });

    svg.selectAll<SVGTextElement, StructuredSimNode>(".ng-labels text")
      .attr("fill", tc.labelFill)
      .attr("stroke", tc.labelHalo);
    svg.selectAll<SVGTextElement, unknown>(".ng-annotations text").attr("fill", tc.gold);
  }, [mode, cmDisplay, isLightTheme, selectedNodeId, pathResult]);

  // Context Map in-place highlight, ~15% dimming, hover/selected APPEARED_IN tethers, label collision refresh, smooth pan
  useEffect(() => {
    if (mode !== "context_map" || !cmDisplay) return;
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    const tc = getThemeGraphColors(isLightTheme);
    const q = searchText.trim().toLowerCase();
    const simNodes = cmLayoutNodesRef.current;
    const tf = cmCurrentTransformRef.current;

    const isHighlighted = (n: StructuredSimNode): boolean => {
      if (pathResult && pathResult.nodes.size > 0) return pathResult.nodes.has(n.node_id);
      if (q) return `${n.label} ${n.node_id}`.toLowerCase().includes(q);
      if (selectedNodeId) return directNeighbors.has(n.node_id);
      return true;
    };

    svg.selectAll<SVGGElement, StructuredSimNode>(".ng-nodes g.ng-node")
      .attr("opacity", (d) => {
        if (!selectedNodeId && !q && !pathResult) {
          const props = (d.properties || {}) as Record<string, unknown>;
          const isSingleRunConcept = d.node_kind === "Concept" && !props.cross_run && Number(props.run_count || 0) < 2;
          return isSingleRunConcept ? 0.5 : 0.96;
        }
        return isHighlighted(d) ? 0.96 : 0.15;
      })
      .each(function (d) {
        const props = (d.properties || {}) as Record<string, unknown>;
        const isSel = selectedNodeId === d.node_id || Boolean(pathResult?.nodes.has(d.node_id));
        const isSens = d.node_kind === "Concept" && props.sensitivity === "sensitive";
        d3.select(this)
          .select(".ng-node-shape")
          .attr("stroke", isSel || props.is_expanded ? tc.gold : isSens ? tc.warn : tc.nodeStroke);
      });

    svg.selectAll<SVGPathElement, { raw: GraphEdge }>("path.ng-link-vis")
      .attr("stroke-opacity", (d) => {
        if (pathResult && pathResult.edges.size > 0) return pathResult.edges.has(d.raw.edge_id) ? 0.94 : 0.15;
        if (selectedNodeId) {
          return d.raw.src_id === selectedNodeId || d.raw.dst_id === selectedNodeId ? 0.92 : 0.15;
        }
        return d.raw.rel_type === "GROUP_MEMBER" ? 0.34 : 0.46;
      });

    // Draw APPEARED_IN thin dashed tether only for hovered or selected node
    const tetherGroup = svg.select<SVGGElement>(".ng-tethers");
    tetherGroup.selectAll("*").remove();
    const activeFocusId = hoveredNodeId || selectedNodeId;
    if (activeFocusId) {
      const mem = cmDisplay.appearedInByNode.get(activeFocusId);
      const focusNode = simNodes.find((n) => n.node_id === activeFocusId);
      const vidNode = mem ? simNodes.find((n) => n.node_id === mem.videoId) : undefined;
      if (focusNode && vidNode) {
        const rIdx = cmDisplay.runIndexById.get(mem!.runId) ?? 0;
        tetherGroup
          .append("line")
          .attr("data-testid", "cm-appeared-in-tether")
          .attr("x1", focusNode.x ?? 0)
          .attr("y1", focusNode.y ?? 0)
          .attr("x2", vidNode.x ?? 0)
          .attr("y2", vidNode.y ?? 0)
          .attr("stroke", getRunColor(rIdx, isLightTheme))
          .attr("stroke-opacity", 0.65)
          .attr("stroke-width", 1.4 / Math.max(0.4, tf.k))
          .attr("stroke-dasharray", "3,3")
          .attr("pointer-events", "none");
      }
    }

    // Recompute label visibility cleanly (hover/selected always revealed; collision avoided)
    const visibleIds = resolveVisibleLabels({
      nodes: simNodes,
      transform: tf,
      selectedNodeId,
      hoveredNodeId,
      pathNodes: pathResult?.nodes,
    });
    const svgFont = contextMapLabelSvgFontPx(tf.k);
    svg.selectAll<SVGTextElement, StructuredSimNode>(".ng-labels text")
      .attr("y", (d) => (d.y ?? 0) + contextMapLabelSvgDy(d, tf.k))
      .attr("font-size", svgFont)
      .attr("stroke-width", 3.5 / Math.max(0.35, tf.k))
      .style("display", (d) => (visibleIds.has(d.node_id) ? null : "none"))
      .attr("opacity", (d) => {
        if (!selectedNodeId && !q && !pathResult) {
          const props = (d.properties || {}) as Record<string, unknown>;
          const isSingleRunConcept = d.node_kind === "Concept" && !props.cross_run && Number(props.run_count || 0) < 2;
          return isSingleRunConcept ? 0.58 : 0.94;
        }
        return isHighlighted(d) ? 0.96 : 0.15;
      });

    // Gentle smooth pan ONLY if selected node sits near or outside visible bounds
    if (selectedNodeId && zoomBehaviorRef.current) {
      const sel = simNodes.find((n) => n.node_id === selectedNodeId);
      const w = svgEl.clientWidth || 920;
      const h = svgEl.clientHeight || 560;
      if (sel && sel.x != null && sel.y != null) {
        const sx = sel.x * tf.k + tf.x;
        const sy = sel.y * tf.k + tf.y;
        if (sx < 60 || sx > w - 60 || sy < 50 || sy > h - 50) {
          const nextTx = Math.min(w - 90, Math.max(90, sx)) - sel.x * tf.k;
          const nextTy = Math.min(h - 70, Math.max(70, sy)) - sel.y * tf.k;
          const nextZoom = d3.zoomIdentity.translate(nextTx, nextTy).scale(tf.k);
          cmCurrentTransformRef.current = { x: nextTx, y: nextTy, k: tf.k };
          svg.transition().duration(240).call(zoomBehaviorRef.current.transform, nextZoom);
        }
      }
    }
  }, [mode, cmDisplay, filteredNodes, selectedNodeId, hoveredNodeId, directNeighbors, searchText, pathResult, isLightTheme]);

  // Repaint graph SVG tokens in-place on theme switch without resetting node layout (Per-Run)
  useEffect(() => {
    if (mode !== "run") return;
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    const tc = getThemeGraphColors(isLightTheme);

    svg.selectAll<SVGPathElement, SimLink>("path.ng-link-vis")
      .attr("stroke", (d) => {
        if (!d || !d.raw) return tc.mutedEdge;
        if (pathResult?.edges.has(d.raw.edge_id)) return tc.gold;
        if (getEdgeSource(d.raw) === "vlm_proposed") return tc.warn;
        if (colorBy === "relationship") return relTypeColor(d.raw.rel_type, isLightTheme);
        return edgeStrokeColor(d.raw.confidence, isLightTheme);
      });

    svg.selectAll<SVGGElement, SimNode>(".ng-nodes g.ng-node").each(function (d) {
      if (!d) return;
      const g = d3.select(this);
      let fill = tc.categories[classifyNode(d)].color;
      if (colorBy === "community") fill = tc.clusters[(d.community_id ?? 0) % tc.clusters.length];
      else if (colorBy === "confidence") {
        const tier = strengthTier(d.confidence);
        fill = tier === "strong" ? tc.gold : tier === "moderate" ? tc.blue : tc.weakEdge;
      } else if (colorBy === "relationship") {
        const firstLink = adjacency.get(d.node_id)?.[0]?.edge.rel_type;
        fill = firstLink ? relTypeColor(firstLink, isLightTheme) : tc.mutedEdge;
      }
      const isSel = selectedNodeId === d.node_id || Boolean(pathResult?.nodes.has(d.node_id));
      g.select(".ng-node-shape")
        .attr("fill", fill)
        .attr("stroke", isSel ? tc.gold : tc.nodeStroke);
    });

    svg.selectAll<SVGTextElement, SimNode>(".ng-labels text")
      .attr("fill", tc.labelFill)
      .attr("stroke", tc.labelHalo);

    svg.selectAll<SVGTextElement, unknown>(".ng-annotations text")
      .attr("fill", tc.gold);
  }, [isLightTheme, colorBy, pathResult, selectedNodeId, adjacency]);

  // Lightweight time-sync highlight (updates stroke/opacity without restarting D3 force physics)
  useEffect(() => {
    if (mode !== "run") return;
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    const activeEdge = (e: GraphEdge) => {
      if (activeTimeSec == null) return true;
      if (Array.isArray(e.time_ranges) && e.time_ranges.length > 0) {
        return e.time_ranges.some(([t0, t1]) => activeTimeSec >= t0 - 0.35 && activeTimeSec <= t1 + 0.35);
      }
      const start = (e.frame_offset_ms || 0) / 1000;
      const end = start + Math.max(0.5, e.duration_sec || 0.5);
      return activeTimeSec >= start - 0.35 && activeTimeSec <= end + 0.35;
    };
    const activeNode = (n: GraphNode) => {
      if (activeTimeSec == null) return true;
      const props = (n.properties || {}) as Record<string, unknown>;
      const fs = props.first_seen_sec;
      const ls = props.last_seen_sec;
      if (typeof fs === "number" && typeof ls === "number") {
        return activeTimeSec >= fs - 0.35 && activeTimeSec <= ls + 0.35;
      }
      return true;
    };

    svg.selectAll<SVGPathElement, { raw: GraphEdge }>("path.ng-link-vis")
      .attr("stroke-opacity", (d) => {
        if (pathResult && pathResult.edges.size > 0) return pathResult.edges.has(d.raw.edge_id) ? 0.95 : 0.12;
        if (selectedNodeId) return d.raw.src_id === selectedNodeId || d.raw.dst_id === selectedNodeId ? 0.9 : 0.14;
        if (activeTimeSec != null) return activeEdge(d.raw) ? 0.95 : 0.18;
        return strengthTier(d.raw.confidence) === "weak" ? 0.35 : 0.68;
      });
    svg.selectAll<SVGGElement, GraphNode>(".ng-nodes g.ng-node")
      .attr("opacity", (d) =>
        selectedNodeId
          ? (directNeighbors.has(d.node_id) ? 0.96 : 0.22)
          : activeNode(d) ? 0.96 : 0.25
      );
    svg.selectAll<SVGTextElement, GraphNode>(".ng-labels text")
      .attr("opacity", (d) =>
        selectedNodeId
          ? (directNeighbors.has(d.node_id) ? 0.92 : 0.18)
          : activeNode(d) ? 0.92 : 0.2
      );
  }, [activeTimeSec, pathResult, selectedNodeId, directNeighbors]);

  function zoomBy(factor: number) {
    if (!svgRef.current || !zoomBehaviorRef.current) return;
    d3.select(svgRef.current).transition().duration(220).call(zoomBehaviorRef.current.scaleBy, factor);
  }

  function resetZoom() {
    if (!svgRef.current || !zoomBehaviorRef.current) return;
    if (mode === "context_map") {
      const ft = cmFitTransformRef.current;
      const tf = d3.zoomIdentity.translate(ft.x, ft.y).scale(ft.k);
      cmCurrentTransformRef.current = ft;
      d3.select(svgRef.current).transition().duration(260).call(zoomBehaviorRef.current.transform, tf);
      return;
    }
    d3.select(svgRef.current).transition().duration(260).call(zoomBehaviorRef.current.transform, d3.zoomIdentity);
  }

  function exportPng() {
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const w = svgEl.clientWidth || 1200;
    const h = svgEl.clientHeight || 720;
    const clone = svgEl.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(w));
    clone.setAttribute("height", String(h));
    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue("--bg").trim() || "#0a0908";
    const xml = new XMLSerializer().serializeToString(clone);
    const svgBlob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0);
        const a = document.createElement("a");
        a.href = canvas.toDataURL("image/png");
        a.download = "argus-network-graph.png";
        a.click();
      }
      URL.revokeObjectURL(url);
    };
    img.src = url;
  }

  const selectedConnections = useMemo(() => {
    if (!selectedNode) return [];
    return (adjacency.get(selectedNode.node_id) || [])
      .filter((entry) => entry.edge.rel_type !== "GROUP_MEMBER")
      .map((entry) => ({
        neighbor: filteredNodes.find((n) => n.node_id === entry.neighborId) || cmDisplay?.nodes.find((n) => n.node_id === entry.neighborId) || nodes.find((n) => n.node_id === entry.neighborId),
        edge: entry.edge,
      }));
  }, [selectedNode, adjacency, filteredNodes, cmDisplay, nodes]);

  return (
    <div className={`ng-shell ${compact ? "compact" : ""}`} data-testid="network-graph-clone">
      {/* Top Graph Header */}
      <div className="ng-header">
        <div>
          <h2 className="ng-title">{mode === "context_map" ? "Cross-Video Context Map" : "Network Graph"}</h2>
          <div className="ng-sub">
            {mode === "context_map"
              ? "Cross-run links compare appearance, motion, and shared concepts (never identity). Click any link for side-by-side clip evidence."
              : "Click a node or connection line for details. Double-click a node to focus its network. Scroll to zoom."}
          </div>
        </div>

        <div className="ng-toolbar">
          <button
            data-testid="full-network-btn"
            className={`ng-pill-btn ${!egoMode ? "active" : ""}`}
            onClick={() => {
              setEgoMode(false);
              setPathResult(null);
            }}
          >
            {egoMode && selectedNode ? `Reset (${shortNodeLabel(selectedNode)})` : "Show Full Network"}
          </button>

          <div className="ng-seg" role="group" aria-label="Hop depth">
            {([1, 2, 3] as const).map((h) => (
              <button
                key={h}
                disabled={!selectedNodeId}
                title={selectedNodeId ? `Show ${h}-hop neighbors of ${shortNodeLabel(selectedNode || nodes[0])}` : "Select a node first to filter N-hop neighborhood"}
                className={egoMode && hopDepth === h && Boolean(selectedNodeId) ? "active" : ""}
                onClick={() => {
                  if (!selectedNodeId) return;
                  if (egoMode && hopDepth === h) {
                    setEgoMode(false);
                  } else {
                    setHopDepth(h);
                    setEgoMode(true);
                  }
                }}
              >
                {h}-hop
              </button>
            ))}
          </div>

          <button
            data-testid="pair-aggregate-toggle"
            className={`ng-pill-btn ${aggregateByPair ? "active" : ""}`}
            title="Combine multiple relationship types between the same pair into one edge"
            onClick={() => setAggregateByPair((v) => !v)}
          >
            {aggregateByPair ? "One edge/pair" : "All edges"}
          </button>

          {mode === "context_map" && (
            <>
              <div className="ng-seg" role="group" aria-label="Context Map layout">
                <button
                  type="button"
                  data-testid="cm-layout-clustered"
                  className={cmLayout === "clustered" ? "active" : ""}
                  onClick={() => setCmLayout("clustered")}
                >
                  Clustered
                </button>
                <button
                  type="button"
                  data-testid="cm-layout-sidebyside"
                  className={cmLayout === "side_by_side" ? "active" : ""}
                  onClick={() => setCmLayout("side_by_side")}
                >
                  Side by side
                </button>
              </div>

              <button
                type="button"
                data-testid="cm-expand-all-toggle"
                className={`ng-pill-btn ${expandAllEntities ? "active" : ""}`}
                title="Expand or collapse all entity class-groups"
                onClick={() => {
                  setExpandAllEntities((v) => !v);
                  setExpandedGroupIds(new Set());
                }}
              >
                {expandAllEntities ? "Collapse all entities" : "Expand all entities"}
              </button>

              <button
                type="button"
                data-testid="cm-legend-toggle"
                className={`ng-pill-btn ${legendOpen ? "active" : ""}`}
                onClick={() => setLegendOpen((v) => !v)}
              >
                {legendOpen ? "Hide Legend" : "Legend"}
              </button>
            </>
          )}

          <button className="ng-pill-btn" title="Export graph as PNG" onClick={exportPng}>
            PNG
          </button>

          <button
            className={`ng-pill-btn ${showAnnotations ? "active" : ""}`}
            onClick={() => setShowAnnotations((v) => !v)}
          >
            Annotations
          </button>

          {mode === "run" && (
            <div className="ng-legend-inline" aria-label="Edge strength legend">
              <span className="ng-leg-item"><span className="ng-leg-line strong" /> Strong</span>
              <span className="ng-leg-item"><span className="ng-leg-line moderate" /> Moderate</span>
              <span className="ng-leg-item"><span className="ng-leg-line weak" /> Weak</span>
              {presentEdgeSources.hasVlm && (
                <span className="ng-leg-item" data-testid="legend-vlm-edge" title="VLM-proposed edge (dashed amber)">
                  <span style={{ width: 16, borderTop: "2px dashed var(--warn)", display: "inline-block" }} /> VLM-proposed
                </span>
              )}
            </div>
          )}

          {mode === "run" && edges.length > 0 && (
            <div className="ng-seg" data-testid="edge-source-filter-pills" role="group" aria-label="Filter by edge source">
              {(
                [
                  ["all", `All (${edges.length})`],
                  ["geometry", `Geometry (${presentEdgeSources.counts.geometry})`],
                  ...(presentEdgeSources.counts.domain_agent > 0 ? [["domain_agent", `Agents (${presentEdgeSources.counts.domain_agent})`]] : []),
                  ["vlm_proposed", `VLM-proposed (${presentEdgeSources.counts.vlm_proposed})`],
                ] as ["all" | EdgeSourceKey, string][]
              ).map(([srcKey, lbl]) => (
                <button
                  key={srcKey}
                  type="button"
                  data-testid={`edge-source-${srcKey}`}
                  className={edgeSourceFilter === srcKey ? "active" : ""}
                  onClick={() => setEdgeSourceFilter(srcKey)}
                >
                  {lbl}
                </button>
              ))}
            </div>
          )}

          {presentEdgeSources.hasVlm && (
            <label
              data-testid="toggle-vlm-inconsistent"
              style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--muted)", cursor: "pointer" }}
              title="Edges proposed by SmolVLM2-500M that failed box proximity check"
            >
              <input
                type="checkbox"
                checked={showVlmInconsistent}
                onChange={(e) => setShowVlmInconsistent(e.target.checked)}
              />
              <span>Show VLM-inconsistent ({presentEdgeSources.inconsistentVlm})</span>
            </label>
          )}

          {mode === "context_map" && onToggleSensitiveConcepts && (
            <label
              data-testid="toggle-sensitive-concepts"
              style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--muted)", cursor: "pointer" }}
            >
              <input
                type="checkbox"
                checked={showSensitiveConcepts}
                onChange={(e) => onToggleSensitiveConcepts(e.target.checked)}
              />
              <span>Show possible/unverified concepts</span>
            </label>
          )}
          {mode === "context_map" && onToggleIncludeVlmSignal && (
            <label
              data-testid="toggle-cm-vlm-signal"
              style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--muted)", cursor: "pointer" }}
              title="Include or exclude VLM action and held-object tags (vlm_activity) in similarity weights"
            >
              <input
                type="checkbox"
                checked={includeVlmSignal}
                onChange={(e) => onToggleIncludeVlmSignal(e.target.checked)}
              />
              <span>Include VLM-derived signal</span>
            </label>
          )}

          {pathFindingFrom && (
            <span className="badge unverified">Path Finding: Click target node</span>
          )}
        </div>
      </div>

      {/* Controls & Visible Edge Strength Slider */}
      <div className="ng-filter-toggle-row" style={{ flexWrap: "wrap", gap: 10 }}>
        <button className="ng-filter-toggle-btn" onClick={() => setFiltersOpen((o) => !o)}>
          <span>{filtersOpen ? "v" : ">"}</span>
          <span>FILTERS</span>
        </button>
        <span data-testid="edge-count-counter">
          {filteredNodes.length} nodes · showing {rawMatchedCount} of {edges.length} edges
          {mode === "run" && aggregateByPair ? ` (${filteredEdges.length} pairs)` : ""}
          {mode === "run" && communities.length > 0 ? ` · ${communities.length} clusters` : ""}
        </span>
        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--muted)" }}>
          <span>Min strength: {Math.round(minStrength * 100)}%</span>
          <input
            data-testid="edge-strength-slider"
            type="range"
            min={0}
            max={95}
            step={5}
            value={Math.round(minStrength * 100)}
            onChange={(e) => {
              setMinStrengthCustomized(true);
              setMinStrength(Number(e.target.value) / 100);
            }}
            style={{ width: 110 }}
          />
        </label>
        {presentRelTypes.length > 0 && (
          <div
            data-testid="dynamic-edge-legend"
            style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginLeft: "auto" }}
            aria-label="Run edge type legend"
          >
            {presentRelTypes.map((rt) => {
              const enabled = !hiddenRelTypes[rt.rel_type];
              return (
                <button
                  key={rt.rel_type}
                  type="button"
                  data-testid={`legend-edge-${rt.rel_type}`}
                  className={`ng-cat-pill ${enabled ? "active" : ""}`}
                  style={{ fontSize: 10.5, padding: "2px 7px", borderColor: enabled ? rt.color : undefined, opacity: enabled ? 1 : 0.45 }}
                  onClick={() => setHiddenRelTypes((prev) => ({ ...prev, [rt.rel_type]: !prev[rt.rel_type] }))}
                  title={`Toggle ${rt.rel_type} edges (${rt.count})`}
                >
                  <span style={{ width: 8, height: 3, background: rt.color, display: "inline-block", borderRadius: 2 }} />
                  {rt.rel_type} ({rt.count})
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Collapsible Context Map Legend (Shapes, Per-Run Colors, Concept Accent, Edge Types & Badges) */}
      {mode === "context_map" && legendOpen && cmDisplay && (
        <div
          className="ng-filters-drawer"
          data-testid="cm-legend-panel"
          style={{ padding: "8px 14px", gap: 10, fontSize: 11.5 }}
        >
          <div style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "center" }}>
            <strong style={{ fontSize: 10.5, letterSpacing: "0.08em", color: "var(--muted)" }}>SHAPES:</strong>
            <span className="ng-leg-item" data-testid="legend-shape-video">■ Video anchor</span>
            <span className="ng-leg-item" data-testid="legend-shape-concept">◆ Concept (neutral accent; dimmed = single-run)</span>
            <span className="ng-leg-item" data-testid="legend-shape-entity">● Group / Entity (glyph = class: P=Person, C=Car, T=Truck)</span>
            {presentEdgeSources.hasVlm && (
              <span className="ng-leg-item" data-testid="legend-vlm-edge">
                <span style={{ width: 16, borderTop: "2px dashed var(--warn)", display: "inline-block" }} /> VLM-proposed
              </span>
            )}
            <span className="badge unverified" data-testid="legend-unverified-badge" style={{ fontSize: 10 }}>
              ◆ dashed amber = possible/unverified
            </span>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }} data-testid="legend-run-colors">
            <strong style={{ fontSize: 10.5, letterSpacing: "0.08em", color: "var(--muted)" }}>VIDEOS (RUN COLOR):</strong>
            {cmDisplay.runOrder.map((r) => {
              const col = getRunColor(r.colorIndex, isLightTheme);
              return (
                <span
                  key={r.run_id}
                  data-testid={`legend-run-${r.run_id}`}
                  style={{ display: "inline-flex", alignItems: "center", gap: 5, padding: "2px 8px", borderRadius: 999, border: `1px solid ${col}`, color: "var(--text)" }}
                >
                  <span style={{ width: 9, height: 9, borderRadius: "50%", background: col, display: "inline-block" }} />
                  {r.label}
                </span>
              );
            })}
            <span
              style={{ display: "inline-flex", alignItems: "center", gap: 5, padding: "2px 8px", borderRadius: 999, border: `1px solid ${getConceptAccent(isLightTheme)}`, color: "var(--muted)" }}
            >
              ◆ Concept ({getConceptAccent(isLightTheme)})
            </span>
          </div>
        </div>
      )}

      {/* Expandable Filter Panel (matches reference layout) */}
      {filtersOpen && (
        <div className="ng-filters-drawer">
          <input
            ref={searchRef}
            className="ng-search-box"
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            placeholder="Highlight node (person, vehicle, zone, object)...  [/]"
          />

          <div className="ng-cat-pills">
            {presentCategories.map((key) => {
              const meta = categoryMeta[key];
              const on = activeCategories[key];
              return (
                <button
                  key={key}
                  className={`ng-cat-pill ${on ? "active" : ""}`}
                  style={{ borderColor: on ? meta.color : undefined }}
                  onClick={() => setActiveCategories((prev) => ({ ...prev, [key]: !prev[key] }))}
                >
                  <span style={{ width: 8, height: 8, borderRadius: "50%", background: meta.color, display: "inline-block" }} />
                  {meta.label}
                </button>
              );
            })}
          </div>

          {presentConceptTypes.length > 0 && (
            <div data-testid="concept-type-filter-pills" style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span style={{ fontSize: 12, color: "var(--muted)" }}>Concept types:</span>
              {presentConceptTypes.map((ct) => {
                const on = !hiddenConceptTypes[ct.concept_type];
                return (
                  <button
                    key={ct.concept_type}
                    type="button"
                    className={`ng-cat-pill ${on ? "active" : ""}`}
                    onClick={() => setHiddenConceptTypes((p) => ({ ...p, [ct.concept_type]: !p[ct.concept_type] }))}
                  >
                    ◆ {ct.concept_type.replace(/_/g, " ")} ({ct.count})
                  </button>
                );
              })}
            </div>
          )}

          {presentRuns.length > 0 && (
            <div data-testid="run-filter-pills" style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span style={{ fontSize: 12, color: "var(--muted)" }}>Videos in map:</span>
              {presentRuns.map((rp) => {
                const on = !hiddenRunIds[rp.run_id];
                return (
                  <button
                    key={rp.run_id}
                    type="button"
                    className={`ng-cat-pill ${on ? "active" : ""}`}
                    onClick={() => setHiddenRunIds((p) => ({ ...p, [rp.run_id]: !p[rp.run_id] }))}
                  >
                    ■ {rp.label}
                  </button>
                );
              })}
            </div>
          )}

          {presentRelTypes.length > 0 && (
            <div data-testid="edge-type-filter-pills" style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span style={{ fontSize: 12, color: "var(--muted)" }}>Edge types in run:</span>
              {presentRelTypes.map((rt) => {
                const on = !hiddenRelTypes[rt.rel_type];
                return (
                  <button
                    key={rt.rel_type}
                    type="button"
                    data-testid={`edge-filter-${rt.rel_type}`}
                    className={`ng-cat-pill ${on ? "active" : ""}`}
                    style={{ borderColor: on ? rt.color : undefined, opacity: on ? 1 : 0.45 }}
                    onClick={() => setHiddenRelTypes((prev) => ({ ...prev, [rt.rel_type]: !prev[rt.rel_type] }))}
                  >
                    <span style={{ width: 9, height: 3, background: rt.color, display: "inline-block" }} />
                    {rt.rel_type} ({rt.count})
                  </button>
                );
              })}
            </div>
          )}

          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <span style={{ fontSize: 12, color: "var(--muted)" }}>Color by:</span>
            <div className="ng-seg">
              {(
                [
                  ["category", "Category"],
                  ["community", "Community"],
                  ["relationship", "Relationship"],
                  ["confidence", "Confidence"],
                ] as [ColorByMode, string][]
              ).map(([mode, lbl]) => (
                <button key={mode} className={colorBy === mode ? "active" : ""} onClick={() => setColorBy(mode)}>
                  {lbl}
                </button>
              ))}
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, color: "var(--muted)", marginLeft: "auto" }}>
              <span>Min connections: {minConnections}</span>
              <input
                data-testid="min-connections-slider"
                type="range"
                min={0}
                max={maxDegree}
                value={minConnections}
                onChange={(e) => setMinConnections(Number(e.target.value))}
                style={{ width: 140 }}
              />
            </label>
          </div>
        </div>
      )}

      {/* Collapsible Data-Built Context Map Summary Card (non-overlapping above graph workspace) */}
      {mode === "context_map" && contextMapId && (
        <ContextMapSummaryCard
          contextMapId={contextMapId}
          mapStatus={mapStatus}
          minStrength={minStrength}
          includePossible={showSensitiveConcepts}
          includeVlm={includeVlmSignal}
          conceptFilter={conceptFilterParam}
          runFilter={runFilterParam}
          onFocusNode={(nodeId) => {
            setPathResult(null);
            setSelectedEdge(null);
            setActiveCategories((prev) => ({
              ...prev,
              concept: true,
              person: true,
              vehicle: true,
              object: true,
              video: true,
            }));
            setSelectedNodeId(nodeId);
          }}
        />
      )}

      {/* Workspace: Left Node Drawer + Main D3 Canvas */}
      <div className={`ng-workspace ${selectedNode ? "" : "no-drawer"}`}>
        {selectedNode && (() => {
          const props = (selectedNode.properties || {}) as Record<string, unknown>;
          const thumbUri = typeof props.thumbnail_uri === "string" ? props.thumbnail_uri : "";
          const fsSec = typeof props.first_seen_sec === "number" ? props.first_seen_sec : null;
          const lsSec = typeof props.last_seen_sec === "number" ? props.last_seen_sec : null;
          const durSec = typeof props.duration_sec === "number" ? props.duration_sec : null;
          const motionState = typeof props.motion_state === "string" ? props.motion_state : "";
          const frameCount = typeof props.frame_count === "number" ? props.frame_count : null;
          const vlmDesc = typeof props.vlm_description === "string" ? props.vlm_description : "";
          const vlmObject = typeof props.vlm_object === "string" ? props.vlm_object : "";
          const vlmAction = typeof props.vlm_action === "string" ? props.vlm_action : "";
          const vlmHeld = typeof props.vlm_held_object === "string" ? props.vlm_held_object : "";
          const vlmColor = typeof props.vlm_clothing_color === "string" ? props.vlm_clothing_color : "";
          const vlmDisagrees = Boolean(props.vlm_disagrees);
          const vlmBadge = typeof props.vlm_badge_label === "string" ? props.vlm_badge_label : "VLM-described (SmolVLM2-500M)";
          const vlmLatencyMs = typeof props.vlm_latency_ms === "number" ? props.vlm_latency_ms : null;
          const vlmStatus = typeof props.vlm_status === "string" ? props.vlm_status : "";
          return (
          <aside className="ng-drawer" data-testid="entity-flash-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
              <div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <span
                    className="badge"
                    style={{ borderColor: categoryMeta[classifyNode(selectedNode)].color, color: categoryMeta[classifyNode(selectedNode)].color }}
                  >
                    {String(props.class || categoryMeta[classifyNode(selectedNode)].label)}
                  </span>
                  {motionState && <span className="badge">{motionState}</span>}
                </div>
                <h3 style={{ margin: "6px 0 4px 0", fontSize: 17 }}>{shortNodeLabel(selectedNode)}</h3>
                <div style={{ fontSize: 12, color: "var(--muted)" }}>
                  {fsSec != null && lsSec != null
                    ? `Seen ${fmtMmSs(fsSec)}–${fmtMmSs(lsSec)} (${durSec?.toFixed(1) ?? "0.0"}s)`
                    : `Camera: ${selectedNode.feed_id || "all"}`}
                  {frameCount != null ? ` · ${frameCount} frames` : ""}
                </div>
              </div>
              <button className="ghost" aria-label="Close panel" onClick={() => setSelectedNodeId(null)}>×</button>
            </div>

            {thumbUri && (
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <img
                  src={`/api/v1/evidence/clips?uri=${encodeURIComponent(thumbUri)}`}
                  alt={shortNodeLabel(selectedNode)}
                  style={{ width: 72, height: 72, objectFit: "cover", borderRadius: 6, border: "1px solid var(--border)" }}
                />
                <div style={{ fontSize: 11, color: "var(--muted)" }}>
                  Detector class: <code>{String(props.detector_class || props.class || selectedNode.entity_type || "unknown")}</code>
                  <br />
                  Provenance: <code>{String(props.label_provenance || `detector: ${selectedNode.source_agent}`)}</code>
                  <br />
                  Privacy crop (head blurred)
                </div>
              </div>
            )}
            {!thumbUri && (
              <div data-testid="node-label-provenance" style={{ fontSize: 11, color: "var(--muted)" }}>
                Detector class: <code>{String(props.detector_class || props.class || selectedNode.entity_type || "unknown")}</code>
                {" · "}
                Provenance: <code>{String(props.label_provenance || `detector: ${selectedNode.source_agent}`)}</code>
              </div>
            )}

            {(vlmDesc || vlmAction || vlmHeld || vlmColor || (vlmStatus && vlmStatus !== "skipped")) && (
              <div
                data-testid="flashcard-vlm-box"
                className="vlm-section"
                title={vlmLatencyMs != null ? `VLM inference latency: ${vlmLatencyMs} ms` : "Local VLM"}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                    <span className="vlm-badge">{vlmBadge}</span>
                    {vlmDisagrees && (
                      <span className="badge unverified" data-testid="flashcard-vlm-disagrees">disagrees</span>
                    )}
                  </div>
                  {vlmLatencyMs != null && (
                    <span style={{ fontSize: 11, color: "var(--muted)" }}>{Math.round(vlmLatencyMs)} ms</span>
                  )}
                </div>
                <div style={{ fontSize: 12.5 }}>
                  {vlmStatus === "not_processed"
                    ? "not processed (time budget reached)"
                    : vlmDesc
                    ? vlmDesc
                    : `VLM failed for this item (${vlmStatus || "unavailable"})`}
                </div>
                {(vlmObject || vlmAction || vlmHeld || vlmColor) && (
                  <div style={{ fontSize: 11, color: "var(--muted)", display: "flex", gap: 8, flexWrap: "wrap" }}>
                    {vlmObject && <span>Object: <code>{vlmObject}</code></span>}
                    {vlmAction && <span>Action: <code>{vlmAction}</code></span>}
                    {vlmHeld && <span>Held: <code>{vlmHeld}</code></span>}
                    {vlmColor && <span>Color: <code>{vlmColor}</code></span>}
                  </div>
                )}
                <div style={{ fontSize: 11, color: "var(--muted)" }}>
                  Detector/SigLIP label: <code>{shortNodeLabel(selectedNode)}</code> (system facts unchanged)
                </div>
              </div>
            )}

            <div className="ng-kpi-row">
              <div>
                <div className="ng-kpi-val">{durSec != null ? `${durSec.toFixed(1)}s` : `${selectedNode.clip_count ?? 1}`}</div>
                <div className="ng-kpi-lbl">{durSec != null ? "DURATION" : "CLIPS"}</div>
              </div>
              <div>
                <div className="ng-kpi-val">{Math.round(selectedNode.confidence * 100)}%</div>
                <div className="ng-kpi-lbl">CONFIDENCE</div>
              </div>
              <div>
                <div className="ng-kpi-val">{selectedConnections.length}</div>
                <div className="ng-kpi-lbl">CONNECTIONS</div>
              </div>
            </div>

            <button
              className={`ng-pill-btn ${egoMode ? "active" : ""}`}
              style={{ justifyContent: "center" }}
              onClick={() => setEgoMode((v) => !v)}
            >
              {egoMode ? "Show Full Network" : "Focus Ego Network"}
            </button>
            <button
              className={`ng-pill-btn ${pathFindingFrom === selectedNode.node_id ? "active" : ""}`}
              style={{ justifyContent: "center" }}
              onClick={() => {
                setPathResult(null);
                setPathFindingFrom((cur) => (cur === selectedNode.node_id ? null : selectedNode.node_id));
              }}
            >
              {pathFindingFrom === selectedNode.node_id ? "Path Finding Active (click 2nd node)" : "Find Path"}
            </button>

            <div style={{ fontSize: 11, color: "var(--muted)" }}>
              COMMUNITY CLUSTER: <strong>Cluster #{(selectedNode.community_id ?? 0) + 1}</strong>
            </div>

            {(() => {
              if (selectedNode.node_kind === "Concept") {
                const members = Array.isArray(props.members)
                  ? (props.members as {
                      node_id: string;
                      label: string;
                      source_name: string;
                      confidence: number;
                      basis: string;
                      badge_text?: string;
                      thumbnail_uri?: string;
                      clip_uri?: string;
                      offset_ms?: number;
                    }[])
                  : [];
                return (
                  <div className="card" data-testid="concept-members-inspector" style={{ padding: 8, background: "var(--panel-elev)", fontSize: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <strong style={{ fontSize: 11, letterSpacing: "0.06em", color: "var(--muted)" }}>
                        CONCEPT MATCHES ({members.length})
                      </strong>
                      {typeof props.badge_text === "string" && props.badge_text && (
                        <span className="badge unverified">{props.badge_text}</span>
                      )}
                    </div>
                    <div style={{ display: "grid", gap: 6, maxHeight: 240, overflowY: "auto" }}>
                      {members.map((m, idx) => (
                        <div key={`${m.node_id}-${idx}`} style={{ padding: "6px 8px", borderRadius: 6, background: "var(--panel)", border: "1px solid var(--border)" }}>
                          <div style={{ display: "flex", justifyContent: "space-between", gap: 6, fontWeight: 600 }}>
                            <span>{m.label}</span>
                            <span style={{ color: "var(--gold)" }}>{Math.round(m.confidence * 100)}%</span>
                          </div>
                          <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 2 }}>
                            Why: <code>{m.basis}</code>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              }
              if (props.is_group_node) {
                const gid = String(props.group_id || selectedNode.node_id);
                const isExp = Boolean(props.is_expanded);
                const gMembers = Array.isArray(props.members_preview)
                  ? (props.members_preview as { node_id: string; label: string; confidence: number }[])
                  : [];
                return (
                  <div className="card" data-testid="group-members-inspector" style={{ padding: 8, background: "var(--panel-elev)", fontSize: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <strong style={{ fontSize: 11, letterSpacing: "0.06em", color: "var(--muted)" }}>
                        GROUP MEMBERS ({String(props.member_count ?? gMembers.length)})
                      </strong>
                      <button
                        type="button"
                        data-testid="inspector-expand-group-btn"
                        className="ng-pill-btn active"
                        style={{ fontSize: 11, padding: "2px 8px" }}
                        onClick={() => {
                          setExpandedGroupIds((prev) => {
                            const next = new Set(prev);
                            if (next.has(gid)) next.delete(gid);
                            else next.add(gid);
                            return next;
                          });
                        }}
                      >
                        {isExp ? "Collapse group" : "Expand group"}
                      </button>
                    </div>
                    <div style={{ display: "grid", gap: 4, maxHeight: 180, overflowY: "auto" }}>
                      {gMembers.map((gm) => (
                        <div key={gm.node_id} style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, padding: "3px 6px", borderRadius: 4, background: "var(--panel)" }}>
                          <span>{gm.label}</span>
                          <span style={{ color: "var(--muted)" }}>{Math.round((gm.confidence || 0) * 100)}%</span>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              }
              const skipKeys = new Set(["run_id", "first_seen_sec", "last_seen_sec", "duration_sec", "frame_count", "motion_state", "avg_confidence", "max_confidence", "thumbnail_uri", "detector_model", "detector_class", "label_provenance", "relabel_score", "trajectory", "members", "members_preview", "member_ids", "is_group_node", "is_expanded", "group_id", "group_class", "glyph", "parent_group_id", "run_color_index", "motion", "appearance", "relations", "concept_scores", "run_concepts", "class_counts", "clip_uri", "vlm_badge_label", "vlm_description", "vlm_object", "vlm_action", "vlm_held_object", "vlm_clothing_color", "vlm_disagrees", "vlm_latency_ms", "vlm_status"]);
              const domAttrs = Object.entries(props).filter(([k, v]) => !skipKeys.has(k) && v !== null && v !== undefined && v !== "");
              if (domAttrs.length === 0) return null;
              return (
                <div className="card" data-testid="node-domain-attrs" style={{ padding: 8, background: "var(--panel-elev)", fontSize: 11.5, overflow: "hidden" }}>
                  <div style={{ fontWeight: 600, marginBottom: 4, color: "var(--muted)", fontSize: 10.5, letterSpacing: "0.06em" }}>
                    DOMAIN ATTRIBUTES
                  </div>
                  <div style={{ display: "grid", gap: 3 }}>
                    {domAttrs.map(([k, v]) => (
                      <div key={k} style={{ display: "flex", justifyContent: "space-between", gap: 8, minWidth: 0 }}>
                        <span style={{ color: "var(--muted)" }}>{k}:</span>
                        <code style={{ overflowWrap: "anywhere", textAlign: "right" }}>
                          {typeof v === "object" ? JSON.stringify(v) : String(v)}
                        </code>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })()}

            {/* Optional Operator Annotation */}
            <div style={{ display: "flex", gap: 6 }}>
              <input
                value={noteDraft}
                onChange={(e) => setNoteDraft(e.target.value)}
                placeholder="Add annotation note..."
                style={{ flex: 1, fontSize: 12, padding: "5px 8px" }}
              />
              <button
                className="ghost"
                style={{ fontSize: 11 }}
                onClick={() => {
                  if (!noteDraft.trim()) return;
                  setUserNotes((prev) => ({ ...prev, [selectedNode.node_id]: noteDraft.trim() }));
                  setShowAnnotations(true);
                  setNoteDraft("");
                }}
              >
                Pin
              </button>
            </div>

            {pathResult && (
              <div className="card" style={{ padding: 10, fontSize: 12, borderColor: "var(--gold)" }}>
                <strong>Shortest Path:</strong>
                <div style={{ marginTop: 4, color: "var(--muted)" }}>{pathResult.chain.join(" -> ")}</div>
              </div>
            )}

            <div style={{ fontSize: 11, letterSpacing: "0.08em", color: "var(--muted)", marginTop: 4 }}>
              DIRECT CONNECTIONS ({selectedConnections.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {selectedConnections.map(({ neighbor, edge }) => {
                const tier = strengthTier(edge.confidence);
                const dots = tier === "strong" ? "•••" : tier === "moderate" ? "••◦" : "•◦◦";
                return (
                  <div
                    key={edge.edge_id}
                    className="ng-conn-row"
                    data-cross-run={edge.is_cross_run ? "true" : "false"}
                    style={{ alignItems: "flex-start", flexDirection: "column", gap: 4 }}
                    onClick={() => {
                      setSelectedEdge(edge);
                      if (onJumpToVideoTime && edge.frame_offset_ms >= 0) onJumpToVideoTime(edge.frame_offset_ms);
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", width: "100%", alignItems: "center" }}>
                      <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--text)" }}>
                        {neighbor ? shortNodeLabel(neighbor) : edge.dst_id}
                      </div>
                      <span style={{ color: tier === "strong" ? "var(--gold)" : "var(--muted)", letterSpacing: 2 }}>{dots}</span>
                    </div>
                    <div style={{ fontSize: 11, color: "var(--muted)", display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                      <span className="badge" style={{ padding: "1px 6px", fontSize: 10 }}>{edge.rel_type}</span>
                      {getEdgeSource(edge) === "vlm_proposed" && (
                        <>
                          <span className="badge" style={{ padding: "1px 6px", fontSize: 10, borderColor: "var(--warn)", color: "var(--warn)" }}>
                            VLM-proposed
                          </span>
                          <span className={`badge ${edge.geometry_consistent === false ? "unverified" : ""}`} style={{ padding: "1px 6px", fontSize: 10 }}>
                            {edge.geometry_consistent === false ? "geometry-inconsistent" : "geometry-consistent"}
                          </span>
                        </>
                      )}
                      {edge.is_cross_run && (
                        <span className="badge" style={{ padding: "1px 6px", fontSize: 10, borderColor: "var(--gold)", color: "var(--gold)" }}>
                          Cross-Video
                        </span>
                      )}
                      {(edge.includes_vlm_signal || edge.evidence?.includes_vlm_signal) && (
                        <span className="vlm-badge" data-testid="conn-includes-vlm-badge" style={{ padding: "1px 6px", fontSize: 10 }}>
                          includes VLM-derived signal
                        </span>
                      )}
                      <span>
                        {edge.is_cross_run
                          ? `${Math.round(edge.confidence * 100)}% sim`
                          : `${((edge.frame_offset_ms || 0) / 1000).toFixed(1)}s`}
                      </span>
                      {edge.observation_count && edge.observation_count > 1 && <span>({edge.observation_count}×)</span>}
                      {edge.time_ranges && edge.time_ranges.length > 0 && (
                        <span>
                          [{edge.time_ranges.slice(0, 3).map((r) => `${fmtMmSs(r[0])}–${fmtMmSs(r[1])}`).join(", ")}]
                        </span>
                      )}
                      <button
                        type="button"
                        className="ghost"
                        style={{ fontSize: 10, padding: "1px 6px", marginLeft: "auto" }}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setSelectedEdge(edge);
                          if (onJumpToVideoTime && edge.frame_offset_ms >= 0) onJumpToVideoTime(edge.frame_offset_ms);
                        }}
                      >
                        {edge.is_cross_run ? "Compare Clips" : "Play Clip"}
                      </button>
                    </div>
                    <div style={{ fontSize: 10.5, color: "var(--muted)", lineHeight: 1.3 }}>{edge.basis}</div>
                  </div>
                );
              })}
            </div>
          </aside>
          );
        })()}

        <div className="ng-canvas-wrap">
          {filteredNodes.length === 0 ? (
            <div className="empty-state" style={{ margin: 32 }}>
              <strong>No graph relationships yet</strong>
              <p className="help-hint">Analyze a video first or lower your Min Strength / Min Connections filters.</p>
            </div>
          ) : (
            <svg ref={svgRef} className="ng-canvas-svg" />
          )}

          {/* Edge Evidence Popover with Playable H.264 Clip (or Side-by-Side Dual Clips for Cross-Run Links) */}
          {selectedEdge && (
            <div
              className={`ng-edge-popover ${selectedEdge.evidence?.clip_uri_b ? "wide" : ""}`}
              data-testid="edge-detail-panel"
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                <strong style={{ color: "var(--gold)", fontSize: 13 }}>
                  {selectedEdge.evidence?.clip_uri_b ? "Cross-Video Similarity Evidence" : "Connection Evidence"}
                </strong>
                <button className="ghost" style={{ padding: "2px 7px" }} onClick={() => setSelectedEdge(null)}>×</button>
              </div>
              {getEdgeSource(selectedEdge) === "vlm_proposed" && (
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                  <span className="badge" data-testid="edge-vlm-badge" style={{ borderColor: "var(--warn)", color: "var(--warn)" }}>
                    VLM-proposed (SmolVLM2-500M)
                  </span>
                  <span
                    className={`badge ${selectedEdge.geometry_consistent === false ? "unverified" : ""}`}
                    data-testid="edge-consistency-badge"
                  >
                    {selectedEdge.geometry_consistent === false ? "geometry-inconsistent" : "geometry-consistent"}
                  </span>
                </div>
              )}
              {(selectedEdge.includes_vlm_signal || selectedEdge.evidence?.includes_vlm_signal) && (
                <div style={{ marginBottom: 6 }}>
                  <span className="vlm-badge" data-testid="edge-includes-vlm-badge">includes VLM-derived signal</span>
                </div>
              )}
              {selectedEdge.badge_text && selectedEdge.badge_text !== "includes VLM-derived signal" && (
                <div style={{ marginBottom: 6 }}>
                  <span className="badge unverified">{selectedEdge.badge_text}</span>
                </div>
              )}
              {selectedEdge.combinedRelations && selectedEdge.combinedRelations.length > 1 ? (
                <div style={{ display: "grid", gap: 6, marginBottom: 8, maxHeight: 160, overflowY: "auto" }}>
                  <div style={{ fontSize: 11.5, color: "var(--muted)" }}>
                    {selectedEdge.combinedRelations.length} combined relationship types between this pair:
                  </div>
                  {selectedEdge.combinedRelations.map((cr) => (
                    <div key={cr.edge_id} style={{ padding: "5px 7px", borderRadius: 5, background: "var(--panel-elev)", fontSize: 11.5 }}>
                      <div>
                        <strong>{cr.rel_type}</strong> ({strengthTier(cr.confidence)} · {(cr.confidence * 100).toFixed(0)}%) · {((cr.frame_offset_ms || 0) / 1000).toFixed(1)}s
                      </div>
                      {cr.claim && (
                        <div style={{ marginTop: 2 }}>Model claim: <span>{cr.claim}</span></div>
                      )}
                      <div style={{ color: "var(--muted)", marginTop: 2 }}>
                        Why: <code>{cr.basis}</code>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <>
                  <div style={{ fontSize: 12, marginBottom: 4 }}>
                    <strong>{selectedEdge.rel_type}</strong> ({strengthTier(selectedEdge.confidence)} · {(selectedEdge.confidence * 100).toFixed(0)}%)
                    {selectedEdge.is_cross_run && (
                      <span style={{ marginLeft: 8, fontSize: 11, color: "var(--muted)" }}>
                        Similarity score only (never asserts same entity)
                      </span>
                    )}
                  </div>
                  {getEdgeSource(selectedEdge) === "vlm_proposed" && (
                    <div style={{ fontSize: 12, marginBottom: 4 }} data-testid="edge-model-claim">
                      Model claim: <span>{selectedEdge.claim || selectedEdge.relation}</span>
                    </div>
                  )}
                  <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 6 }}>
                    Why: <code>{selectedEdge.basis}</code>
                  </div>
                  {selectedEdge.geometry_verification_detail && (
                    <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 6 }}>
                      Rule check: <code>{selectedEdge.geometry_verification_detail}</code> · Confidence from rule consistency + multi-frame agreement (not model accuracy).
                    </div>
                  )}
                </>
              )}

              {selectedEdge.evidence?.component_breakdown && selectedEdge.evidence.component_breakdown.length > 0 && (
                <div style={{ marginBottom: 8 }} data-testid="cross-edge-component-table">
                  <table style={{ fontSize: 11 }}>
                    <thead>
                      <tr><th>Component</th><th>Weight</th><th>Score</th><th>Contrib</th></tr>
                    </thead>
                    <tbody>
                      {selectedEdge.evidence.component_breakdown.map((row) => (
                        <tr key={row.component}>
                          <td><code>{row.component}</code></td>
                          <td>{row.weight.toFixed(2)}</td>
                          <td>{row.active ? `${Math.round(row.score * 100)}%` : "n/a"}</td>
                          <td>{row.active ? `${Math.round(row.weighted_contribution * 100)}%` : "renorm"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {selectedEdge.evidence?.clip_uri_a && selectedEdge.evidence?.clip_uri_b ? (
                <div className="cm-dual-videos" data-testid="dual-evidence-videos">
                  <div>
                    <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4 }}>
                      A: {selectedEdge.evidence.entity_label_a} ({selectedEdge.evidence.source_name_a}) · {((selectedEdge.evidence.offset_ms_a || 0) / 1000).toFixed(1)}s
                    </div>
                    <video
                      data-testid="evidence-video-a"
                      controls
                      muted
                      src={`/api/v1/evidence/clips?uri=${encodeURIComponent(selectedEdge.evidence.clip_uri_a)}`}
                      onLoadedMetadata={(ev) => {
                        const offset = (selectedEdge.evidence?.offset_ms_a || 0) / 1000;
                        if (offset > 0) ev.currentTarget.currentTime = offset;
                      }}
                    />
                  </div>
                  <div>
                    <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4 }}>
                      B: {selectedEdge.evidence.entity_label_b} ({selectedEdge.evidence.source_name_b}) · {((selectedEdge.evidence.offset_ms_b || 0) / 1000).toFixed(1)}s
                    </div>
                    <video
                      data-testid="evidence-video-b"
                      controls
                      muted
                      src={`/api/v1/evidence/clips?uri=${encodeURIComponent(selectedEdge.evidence.clip_uri_b)}`}
                      onLoadedMetadata={(ev) => {
                        const offset = (selectedEdge.evidence?.offset_ms_b || 0) / 1000;
                        if (offset > 0) ev.currentTarget.currentTime = offset;
                      }}
                    />
                  </div>
                </div>
              ) : (
                <>
                  <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 8 }}>
                    Time: <strong>{((selectedEdge.frame_offset_ms || 0) / 1000).toFixed(1)}s</strong>
                    {selectedEdge.duration_sec ? ` · Duration: ${selectedEdge.duration_sec.toFixed(1)}s` : ""}
                    {selectedEdge.observation_count ? ` · Count: ${selectedEdge.observation_count}` : ""}
                    {selectedEdge.time_ranges && selectedEdge.time_ranges.length > 0 && (
                      <div>Windows: {selectedEdge.time_ranges.map((r) => `${fmtMmSs(r[0])}–${fmtMmSs(r[1])}`).join(", ")}</div>
                    )}
                    {selectedEdge.clip_uri && (
                      <div style={{ wordBreak: "break-all" }}>Clip: <code>{selectedEdge.clip_uri}</code></div>
                    )}
                  </div>
                  {selectedEdge.clip_uri && (
                    <video
                      data-testid="evidence-video"
                      controls
                      autoPlay
                      src={`/api/v1/evidence/clips?uri=${encodeURIComponent(selectedEdge.clip_uri)}`}
                    />
                  )}
                </>
              )}
            </div>
          )}

          {/* Bottom-right Zoom Controls */}
          <div className="ng-zoom-stack">
            <button className="ng-zoom-btn" aria-label="Zoom In" title="Zoom In" onClick={() => zoomBy(1.3)}>+</button>
            <button className="ng-zoom-btn" aria-label="Zoom Out" title="Zoom Out" onClick={() => zoomBy(0.75)}>−</button>
            <button className="ng-zoom-btn" aria-label="Fit to Screen" title="Fit to Screen" onClick={resetZoom}>[ ]</button>
          </div>
        </div>
      </div>

      {hoverInfo && (
        <div className="ng-tooltip" style={{ left: hoverInfo.x, top: hoverInfo.y }}>
          <div style={{ fontWeight: 700, marginBottom: 4, color: "var(--gold)" }}>{hoverInfo.title}</div>
          {hoverInfo.lines.map((l, idx) => (
            <div key={idx} style={{ color: "var(--muted)" }}>{l}</div>
          ))}
        </div>
      )}
    </div>
  );
}
