import React, { Suspense, lazy, useEffect, useRef, useState } from "react";
import type { GraphEdge, GraphNode } from "./components/NetworkGraphClone";

const NetworkGraphClone = lazy(() => import("./components/NetworkGraphClone"));

type MainTab = "analyze" | "graph" | "context_map" | "query";
type FlowStep = 1 | 2 | 3;

interface ContextMapSummary {
  context_map_id: string;
  name: string;
  run_ids: string[];
  status: "ready" | "outdated";
  invalidated_reason?: string;
  weights_version?: string;
  created_at: string;
  stats?: Record<string, number | boolean>;
}

interface ContextMapGraphPayload {
  context_map_id: string;
  name: string;
  run_ids: string[];
  status: "ready" | "outdated";
  invalidated_reason?: string;
  weights_version?: string;
  created_at: string;
  stats?: Record<string, number | boolean>;
  nodes: GraphNode[];
  edges: GraphEdge[];
  communities: { community_id: number; size: number }[];
}

interface DomainSubType {
  id: string;
  name: string;
  scene_cues?: string[];
}

interface DomainCatalogEntry {
  id: string;
  name: string;
  is_fallback?: boolean;
  sub_types: DomainSubType[];
  description?: string;
  licensing_and_ethics_notes?: string;
}

interface AgentRanItem {
  agent_id: string;
  name: string;
  maturity: string;
  outputs_count: number;
  basis?: string;
  metrics?: Record<string, unknown>;
}

interface AgentSkippedItem {
  agent_id: string;
  name: string;
  maturity: string;
  reason: string;
}

interface AgentReport {
  domain_id: string;
  sub_type: string;
  ran: AgentRanItem[];
  skipped: AgentSkippedItem[];
  not_applicable: { agent_id: string; name: string; reason: string }[];
  ran_count: number;
  skipped_count: number;
  not_applicable_count: number;
}

interface AvailableVideo {
  label: string;
  path: string;
  kind: string;
  size_bytes: number;
}

interface TimelineItem {
  t_start_sec: number;
  t_end_sec: number;
  rel_type: string;
  src_label: string;
  dst_label: string;
  edge_id: string;
  text: string;
}

interface VlmStatusPayload {
  enabled: boolean;
  url: string;
  reachable: boolean;
  status_code: "off" | "ready" | "server_unreachable" | string;
  status_label: string;
  model_name: string;
  error?: string;
  start_command: string;
}

interface VlmKeyframeItem {
  frame_index: number;
  t_sec: number;
  prompt_id: string;
  model_name: string;
  badge_label: string;
  status: string;
  raw_text: string;
  sanitized_text: string;
  reject_reason: string;
  latency_ms: number;
}

interface VlmEntityItem {
  track_id: string;
  detector_label: string;
  prompt_id: string;
  model_name: string;
  badge_label: string;
  status: string;
  raw_text: string;
  sanitized_text: string;
  object?: string;
  action?: string;
  held_object?: string;
  clothing_color?: string;
  disagrees?: boolean;
  reject_reason: string;
  latency_ms: number;
}

interface VlmProposedRelationSummary {
  edge_id: string;
  src_track_id: string;
  dst_track_id: string;
  relation: string;
  claim: string;
  basis: string;
  confidence: number;
  geometry_consistent: boolean;
  verification_detail: string;
  frame_index: number;
  t_sec: number;
  supporting_frames: number;
}

interface VlmReportPayload {
  enabled: boolean;
  status: string;
  status_label: string;
  model_name: string;
  error?: string;
  keyframes?: VlmKeyframeItem[];
  entities?: Record<string, VlmEntityItem>;
  proposed_relations?: VlmProposedRelationSummary[];
  rejected_relations?: { frame_index: number; relation?: string; reason: string; raw_text?: string }[];
  budget_exhausted?: boolean;
  time_budget_s?: number;
  total_latency_ms?: number;
}

interface AnalysisRun {
  run_id: string;
  feed_id: string;
  site_id: string;
  source_name: string;
  created_at: string;
  duration_sec: number;
  fps: number;
  frames_analyzed: number;
  is_grayscale_ir: boolean;
  detector_model: string;
  summary_text: string;
  timeline_items: TimelineItem[];
  annotated_clip_uri: string;
  raw_clip_uri: string;
  entity_count: number;
  edge_count: number;
  domain_id?: string;
  domain_name?: string;
  sub_type?: string;
  sub_type_name?: string;
  domain_confidence?: number;
  domain_classification?: {
    domain_id?: string;
    domain_name?: string;
    sub_type?: string;
    sub_type_name?: string;
    confidence?: number;
    fallback_used?: boolean;
    fallback_reason?: string;
    top_domains?: { domain_id: string; domain_name: string; sub_type: string; confidence: number }[];
    reasons?: string[];
  };
  domain_override?: { domain_id: string; sub_type: string; overridden_by?: string; overridden_at?: string } | null;
  agent_report?: AgentReport;
  vlm_report?: VlmReportPayload | null;
}

interface RunResultsPayload {
  run: AnalysisRun;
  graph: {
    nodes: GraphNode[];
    edges: GraphEdge[];
    communities: { community_id: number; size: number }[];
  };
  annotated_clip_url: string;
  raw_clip_url: string;
}

interface NLQueryResult {
  question: string;
  answer: string;
  graph_edges: GraphEdge[];
  matched_nodes?: GraphNode[];
}

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function readInitialTheme(): "dark" | "light" {
  try {
    const saved = window.localStorage.getItem("argus-theme");
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // Ignore storage access failures in restricted frames.
  }
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    if (window.matchMedia("(prefers-color-scheme: light)").matches) return "light";
  }
  return "dark";
}

export default function App() {
  const [tab, setTab] = useState<MainTab>("analyze");
  const [flowStep, setFlowStep] = useState<FlowStep>(1);
  const [theme, setTheme] = useState<"dark" | "light">(readInitialTheme);

  // Run-Isolated Graph & Video Analysis state (no login on local loopback)
  const [availableVideos, setAvailableVideos] = useState<AvailableVideo[]>([]);
  const [runs, setRuns] = useState<AnalysisRun[]>([]);
  const [activeRunId, setActiveRunId] = useState("");
  const [runResults, setRunResults] = useState<RunResultsPayload | null>(null);
  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [communities, setCommunities] = useState<{ community_id: number; size: number }[]>([]);
  const [domainsCatalog, setDomainsCatalog] = useState<DomainCatalogEntry[]>([]);
  const [overrideDomainId, setOverrideDomainId] = useState("general");
  const [overrideSubType, setOverrideSubType] = useState("general_scene");
  const [rerunBusy, setRerunBusy] = useState(false);
  const [showNotApplicableAgents, setShowNotApplicableAgents] = useState(false);
  const [vlmStatus, setVlmStatus] = useState<VlmStatusPayload | null>(null);
  const [vlmToggleBusy, setVlmToggleBusy] = useState(false);

  // Context Map state (v0.7.0)
  const [contextMaps, setContextMaps] = useState<ContextMapSummary[]>([]);
  const [selectedMapRunIds, setSelectedMapRunIds] = useState<string[]>([]);
  const [activeContextMap, setActiveContextMap] = useState<ContextMapGraphPayload | null>(null);
  const [cmNameDraft, setCmNameDraft] = useState("");
  const [cmBusy, setCmBusy] = useState(false);
  const [cmError, setCmError] = useState("");
  const [cmShowSensitive, setCmShowSensitive] = useState(false);
  const [cmIncludeVlmSignal, setCmIncludeVlmSignal] = useState(true);

  // Step 1: Upload / Choose Video
  const [selectedVideoPath, setSelectedVideoPath] = useState("");
  const [cameraName, setCameraName] = useState("Driveway Cam");
  const [targetFps, setTargetFps] = useState(10);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [analyzeError, setAnalyzeError] = useState("");

  // Step 2: Job Progress
  const [jobState, setJobState] = useState<{
    job_id: string;
    run_id?: string;
    feed_id: string;
    status: string;
    stage: string;
    progress_pct: number;
    message: string;
    error?: string;
  } | null>(null);

  // Step 3: Synchronized Video & Graph Playback Time
  const [videoTimeSec, setVideoTimeSec] = useState(0);
  const [syncGraphWithTime, setSyncGraphWithTime] = useState(true);
  const resultsVideoRef = useRef<HTMLVideoElement | null>(null);

  // Ask Questions (NL Query)
  const [question, setQuestion] = useState("What people or vehicles connected in this clip?");
  const [nlResult, setNlResult] = useState<NLQueryResult | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("argus-theme", theme);
    } catch {
      // Ignore storage access failures in restricted frames.
    }
  }, [theme]);

  async function loadVlmStatus() {
    const resp = await fetch("/api/v1/vlm/status");
    if (resp.ok) {
      setVlmStatus(await resp.json());
    }
  }

  async function toggleVlmEnabled() {
    if (vlmToggleBusy) return;
    setVlmToggleBusy(true);
    try {
      const nextEnabled = !(vlmStatus?.enabled ?? false);
      const resp = await fetch("/api/v1/vlm/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: nextEnabled }),
      });
      if (resp.ok) {
        setVlmStatus(await resp.json());
      }
    } finally {
      setVlmToggleBusy(false);
    }
  }

  async function loadRunResults(runId: string) {
    if (!runId) return;
    const resp = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/results`);
    if (!resp.ok) {
      setRunResults(null);
      setNodes([]);
      setEdges([]);
      setCommunities([]);
      return;
    }
    const data: RunResultsPayload = await resp.json();
    setActiveRunId(runId);
    setRunResults(data);
    setNodes(data.graph?.nodes || []);
    setEdges(data.graph?.edges || []);
    setCommunities(data.graph?.communities || []);
    setVideoTimeSec(0);
    setNlResult(null);
    setOverrideDomainId(data.run.domain_id || "general");
    setOverrideSubType(data.run.sub_type || "general_scene");
  }

  async function rerunWithDomainOverride() {
    if (!activeRunId || rerunBusy) return;
    setRerunBusy(true);
    setAnalyzeError("");
    try {
      const resp = await fetch(`/api/v1/runs/${encodeURIComponent(activeRunId)}/rerun`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ domain_id: overrideDomainId, sub_type: overrideSubType }),
      });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        setAnalyzeError(body.detail || "Re-run with domain override failed");
        return;
      }
      const data: RunResultsPayload = await resp.json();
      setRunResults(data);
      setNodes(data.graph?.nodes || []);
      setEdges(data.graph?.edges || []);
      setCommunities(data.graph?.communities || []);
      setRuns((prev) => prev.map((r) => (r.run_id === data.run.run_id ? data.run : r)));
    } finally {
      setRerunBusy(false);
    }
  }

  async function loadContextMapGraph(
    contextMapId: string,
    includeSensitive = cmShowSensitive,
    includeVlm = cmIncludeVlmSignal,
  ) {
    if (!contextMapId) return;
    const resp = await fetch(
      `/api/v1/context-maps/${encodeURIComponent(contextMapId)}/graph?min_confidence=0&include_sensitive=${includeSensitive ? "true" : "false"}&include_vlm_signal=${includeVlm ? "true" : "false"}`
    );
    if (resp.ok) {
      const payload: ContextMapGraphPayload = await resp.json();
      setActiveContextMap(payload);
    }
  }

  async function refreshContextMapsList(preferredMapId?: string) {
    const resp = await fetch("/api/v1/context-maps");
    if (!resp.ok) return;
    const list: ContextMapSummary[] = await resp.json();
    setContextMaps(list);
    const targetId =
      preferredMapId ||
      (activeContextMap && list.some((m) => m.context_map_id === activeContextMap.context_map_id)
        ? activeContextMap.context_map_id
        : list[0]?.context_map_id || "");
    if (targetId) {
      await loadContextMapGraph(targetId);
    } else {
      setActiveContextMap(null);
    }
  }

  async function buildNewContextMap() {
    if (selectedMapRunIds.length < 2) {
      setCmError("Select at least 2 analyzed videos to compare across runs.");
      return;
    }
    setCmBusy(true);
    setCmError("");
    try {
      const resp = await fetch("/api/v1/context-maps", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          run_ids: selectedMapRunIds,
          name: cmNameDraft.trim() || undefined,
          include_sensitive: true,
          include_vlm_signal: true,
        }),
      });
      const body = await resp.json();
      if (!resp.ok) {
        setCmError(body.detail || "Could not build Context Map.");
        return;
      }
      setCmNameDraft("");
      await refreshContextMapsList(body.context_map_id);
      await loadContextMapGraph(body.context_map_id, cmShowSensitive, cmIncludeVlmSignal);
    } finally {
      setCmBusy(false);
    }
  }

  async function deleteSelectedContextMap(contextMapId: string) {
    if (!contextMapId) return;
    const resp = await fetch(`/api/v1/context-maps/${encodeURIComponent(contextMapId)}`, {
      method: "DELETE",
    });
    if (!resp.ok) return;
    setActiveContextMap(null);
    await refreshContextMapsList();
  }

  async function deleteSelectedRun(runId: string) {
    if (!runId) return;
    const resp = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
    });
    if (!resp.ok) return;
    const nextRuns = runs.filter((r) => r.run_id !== runId);
    setRuns(nextRuns);
    setSelectedMapRunIds((prev) => prev.filter((id) => id !== runId));
    await refreshContextMapsList();
    if (nextRuns.length > 0) {
      await loadRunResults(nextRuns[0].run_id);
    } else {
      setActiveRunId("");
      setRunResults(null);
      setNodes([]);
      setEdges([]);
      setCommunities([]);
    }
  }

  async function loadAll(preferredRunId?: string) {
    const [avResp, runsResp, domResp, cmResp] = await Promise.all([
      fetch("/api/v1/videos/available"),
      fetch("/api/v1/runs"),
      fetch("/api/v1/domains"),
      fetch("/api/v1/context-maps"),
    ]);
    if (domResp.ok) {
      const domBody = await domResp.json();
      if (Array.isArray(domBody.domains)) setDomainsCatalog(domBody.domains);
    }
    if (avResp.ok) {
      const vids: AvailableVideo[] = await avResp.json();
      setAvailableVideos(vids);
      if (!selectedVideoPath && vids.length > 0) {
        setSelectedVideoPath(vids[0].path);
      }
    }
    if (runsResp.ok) {
      const runList: AnalysisRun[] = await runsResp.json();
      setRuns(runList);
      setSelectedMapRunIds((prev) => {
        const valid = prev.filter((id) => runList.some((r) => r.run_id === id));
        if (valid.length >= 2) return valid;
        return runList.slice(0, Math.min(4, runList.length)).map((r) => r.run_id);
      });
      const targetRunId = preferredRunId || (runList.some((r) => r.run_id === activeRunId) ? activeRunId : "") || runList[0]?.run_id || "";
      if (targetRunId) {
        await loadRunResults(targetRunId);
      } else {
        setActiveRunId("");
        setRunResults(null);
        setNodes([]);
        setEdges([]);
        setCommunities([]);
      }
    }
    if (cmResp.ok) {
      const cmList: ContextMapSummary[] = await cmResp.json();
      setContextMaps(cmList);
      const firstId = cmList[0]?.context_map_id;
      if (firstId) await loadContextMapGraph(firstId, cmShowSensitive);
    }
  }

  useEffect(() => {
    void loadAll();
    void loadVlmStatus();
  }, []);

  // Poll Step 2 job progress
  useEffect(() => {
    if (!jobState || jobState.status !== "running") return;
    const timer = setInterval(async () => {
      const resp = await fetch(`/api/v1/jobs/${encodeURIComponent(jobState.job_id)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      setJobState(data);
      if (data.status === "done") {
        clearInterval(timer);
        await loadAll(data.run_id || jobState.run_id);
        setFlowStep(3);
      } else if (data.status === "failed") {
        clearInterval(timer);
        setAnalyzeError(data.error || data.message || "Analysis failed");
      }
    }, 450);
    return () => clearInterval(timer);
  }, [jobState]);

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadBusy(true);
    setAnalyzeError("");
    const form = new FormData();
    form.append("file", file);
    const resp = await fetch("/api/v1/videos/upload", {
      method: "POST",
      body: form,
    });
    const body = await resp.json();
    setUploadBusy(false);
    if (!resp.ok) {
      setAnalyzeError(body.detail || "Upload failed");
      return;
    }
    setSelectedVideoPath(body.source_uri);
    setCameraName(file.name.replace(/\.[^.]+$/, ""));
    await loadAll();
  }

  async function startVideoAnalysis(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedVideoPath.trim()) {
      setAnalyzeError("Please choose or upload a video file first.");
      return;
    }
    setAnalyzeError("");
    const feedId = `cam-${Date.now().toString(36)}`;
    const resp = await fetch("/api/v1/jobs/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        feed_id: feedId,
        site_id: "site-local-01",
        site_name: "Local Site",
        name: cameraName.trim() || "Camera Feed",
        source_type: "file",
        source_uri: selectedVideoPath.trim(),
        target_fps: targetFps,
        zones: [],
      }),
    });
    const body = await resp.json();
    if (!resp.ok) {
      setAnalyzeError(body.detail || "Could not start analysis");
      return;
    }
    setJobState({
      job_id: body.job_id,
      run_id: body.run_id,
      feed_id: feedId,
      status: "running",
      stage: "queued",
      progress_pct: 5,
      message: "Starting video analysis...",
    });
    setFlowStep(2);
  }

  function jumpVideoToMs(offsetMs: number) {
    const sec = Math.max(0, offsetMs / 1000);
    setVideoTimeSec(sec);
    const vid = resultsVideoRef.current;
    if (vid) {
      vid.currentTime = sec;
      void vid.play().catch(() => {});
    }
  }

  function scrubTimelineToSec(sec: number) {
    setVideoTimeSec(sec);
    const vid = resultsVideoRef.current;
    if (vid && Math.abs(vid.currentTime - sec) > 0.12) {
      vid.currentTime = sec;
    }
  }

  async function runNLQuery(e: React.FormEvent) {
    e.preventDefault();
    const resp = await fetch("/api/v1/query/nl", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, run_id: activeRunId || undefined }),
    });
    if (resp.ok) setNlResult(await resp.json());
  }

  const maxDurationSec = runResults?.run.duration_sec || 12;

  return (
    <div>
      <header className="topbar">
        <div className="brand-row">
          <div className="brand-mark">A</div>
          <span className="brand">ARGUS VIDEO ANALYSIS</span>
        </div>

        <nav className="tabs">
          <button
            className={`tab ${tab === "analyze" ? "active" : ""}`}
            onClick={() => setTab("analyze")}
          >
            Analyze Video
          </button>
          <button
            className={`tab ${tab === "graph" ? "active" : ""}`}
            onClick={() => setTab("graph")}
          >
            Network Graph ({nodes.length})
          </button>
          <button
            data-testid="tab-context-map"
            className={`tab ${tab === "context_map" ? "active" : ""}`}
            onClick={() => {
              setTab("context_map");
              void refreshContextMapsList();
            }}
          >
            Context Map ({contextMaps.length})
          </button>
          <button
            className={`tab ${tab === "query" ? "active" : ""}`}
            onClick={() => setTab("query")}
          >
            Ask Questions
          </button>
        </nav>

        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span
            data-testid="vlm-status-pill"
            className={`vlm-pill ${
              vlmStatus?.status_code === "ready"
                ? "ready"
                : vlmStatus?.status_code === "server_unreachable"
                ? "unreachable"
                : ""
            }`}
            title={vlmStatus?.error ? `${vlmStatus.url} — ${vlmStatus.error}` : vlmStatus?.url || "Optional local VLM"}
          >
            {vlmStatus?.status_label || "VLM: off"}
          </span>
          <button
            data-testid="vlm-toggle-btn"
            type="button"
            className="ghost"
            style={{ fontSize: 12 }}
            disabled={vlmToggleBusy}
            onClick={() => void toggleVlmEnabled()}
          >
            {vlmStatus?.enabled ? "Disable VLM" : "Enable VLM"}
          </button>
          {runs.length > 0 && tab === "analyze" && flowStep !== 3 && (
            <button className="ghost" style={{ fontSize: 12 }} onClick={() => setFlowStep(3)}>
              View Latest Results ({runs.length} run{runs.length === 1 ? "" : "s"})
            </button>
          )}
          <button
            data-testid="theme-toggle-btn"
            className="ghost"
            style={{ fontSize: 12 }}
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          >
            {theme === "dark" ? "Light Mode" : "Dark Mode"}
          </button>
        </div>
      </header>

      <main className="container">
        {vlmStatus?.status_code === "server_unreachable" && (
          <div data-testid="vlm-start-helper" className="vlm-section" style={{ marginBottom: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <div>
                <strong>Local VLM server unreachable</strong>{" "}
                <span style={{ fontSize: 12, color: "var(--muted)" }}>
                  ({vlmStatus.url}{vlmStatus.error ? ` · ${vlmStatus.error}` : ""})
                </span>
              </div>
              <button type="button" className="ghost" style={{ fontSize: 12 }} onClick={() => void loadVlmStatus()}>
                Check VLM Server
              </button>
            </div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>
              Start Argus with managed VLM (<code>uv run python scripts/serve.py --with-vlm</code>) or start llama-server separately, then click Check VLM Server:
            </div>
            <code style={{ fontSize: 12, wordBreak: "break-all" }}>
              {vlmStatus.start_command || "uv run python scripts/start_vlm_server.py --port 8081"}
            </code>
          </div>
        )}
        {/* ==================== TAB 1: 3-STEP VIDEO ANALYSIS ==================== */}
        {tab === "analyze" && (
          <div>
            <div className="stepper">
              <button className={`step-pill ${flowStep === 1 ? "active" : "done"}`} onClick={() => setFlowStep(1)}>
                1. Upload or Choose Video
              </button>
              <button
                className={`step-pill ${flowStep === 2 ? "active" : jobState?.status === "done" ? "done" : ""}`}
                disabled={!jobState}
                onClick={() => jobState && setFlowStep(2)}
              >
                2. Analysis Progress
              </button>
              <button
                className={`step-pill ${flowStep === 3 ? "active" : ""}`}
                disabled={runs.length === 0 && !runResults}
                onClick={() => setFlowStep(3)}
              >
                3. Results (Video + Graph + Summary)
              </button>
            </div>

            {flowStep === 1 && (
              <div className="card" style={{ maxWidth: 760 }}>
                <h2 style={{ margin: "0 0 6px 0" }}>Choose or Upload a Video</h2>
                <p className="help-hint">
                  Everything runs 100% locally on CPU. Argus detects and tracks people, vehicles, and objects across frames,
                  computes their geometric relationships (distance, approach, dwell, overlap, entry/exit), and produces an interactive graph.
                </p>

                <form onSubmit={startVideoAnalysis} style={{ display: "grid", gap: 14 }}>
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>Option A — Upload a video from your PC</div>
                    <input
                      type="file"
                      accept=".mp4,.avi,.mkv,.mov,.webm"
                      disabled={uploadBusy}
                      onChange={(e) => void handleFileUpload(e)}
                    />
                    {uploadBusy && <span style={{ marginLeft: 10, fontSize: 12 }}>Uploading...</span>}
                  </div>

                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>
                      Option B — Pick a local clip or enter a file path
                    </div>
                    {availableVideos.length > 0 ? (
                      <select
                        value={selectedVideoPath}
                        onChange={(e) => setSelectedVideoPath(e.target.value)}
                        style={{ width: "100%", marginBottom: 8 }}
                      >
                        {availableVideos.map((v) => (
                          <option key={v.path} value={v.path}>
                            {v.label} — {v.path}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <div className="help-hint">
                        No clips found in <code>evals/real_clips/</code> yet. Upload a video above or paste a file path below.
                      </div>
                    )}
                    <input
                      value={selectedVideoPath}
                      onChange={(e) => setSelectedVideoPath(e.target.value)}
                      placeholder="Path to .mp4 / .avi video"
                      style={{ width: "100%" }}
                    />
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "1fr 220px", gap: 12 }}>
                    <label style={{ display: "block", fontSize: 12, color: "var(--muted)" }}>
                      Clip Label
                      <input
                        value={cameraName}
                        onChange={(e) => setCameraName(e.target.value)}
                        style={{ width: "100%", marginTop: 4 }}
                      />
                    </label>
                    <label style={{ display: "block", fontSize: 12, color: "var(--muted)" }}>
                      Tracking Sampling Rate
                      <select
                        value={targetFps}
                        onChange={(e) => setTargetFps(Number(e.target.value))}
                        style={{ width: "100%", marginTop: 4 }}
                      >
                        <option value={10}>Standard (10 frames/sec)</option>
                        <option value={15}>Full IR / Fast Action (15 fps)</option>
                        <option value={5}>Fast Scan (5 fps)</option>
                      </select>
                    </label>
                  </div>

                  {analyzeError && <div style={{ color: "var(--danger)", fontSize: 13 }}>{analyzeError}</div>}

                  <div style={{ display: "flex", gap: 10 }}>
                    <button className="primary" type="submit" disabled={uploadBusy}>
                      Analyze Video
                    </button>
                    {runs.length > 0 && (
                      <button type="button" className="ghost" onClick={() => setFlowStep(3)}>
                        View Existing Run
                      </button>
                    )}
                  </div>
                </form>
              </div>
            )}

            {flowStep === 2 && jobState && (
              <div className="card" style={{ maxWidth: 680 }}>
                <h2 style={{ margin: "0 0 8px 0" }}>Analyzing Video...</h2>
                <p className="help-hint">{jobState.message}</p>
                <div
                  style={{
                    height: 12,
                    borderRadius: 999,
                    background: "var(--bg)",
                    border: "1px solid var(--border)",
                    overflow: "hidden",
                    margin: "12px 0",
                  }}
                >
                  <div
                    style={{
                      width: `${jobState.progress_pct}%`,
                      height: "100%",
                      background: jobState.status === "failed" ? "var(--danger)" : "var(--gold)",
                      transition: "width 0.3s ease",
                    }}
                  />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--muted)" }}>
                  <span>Stage: {jobState.stage.replace(/_/g, " ")}</span>
                  <span>{jobState.progress_pct}%</span>
                </div>
                {jobState.status === "failed" && (
                  <div style={{ marginTop: 12 }}>
                    <div style={{ color: "var(--danger)", marginBottom: 8 }}>{jobState.error}</div>
                    <button className="ghost" onClick={() => setFlowStep(1)}>Back to Step 1</button>
                  </div>
                )}
              </div>
            )}

            {flowStep === 3 && (
              <div>
                {!runResults ? (
                  <div className="empty-state">
                    <strong>No video analysis run yet</strong>
                    <p className="help-hint">Upload or select a clip in Step 1 to view the annotated video, timeline summary, and relationship graph.</p>
                    <button className="primary" onClick={() => setFlowStep(1)}>Go to Step 1</button>
                  </div>
                ) : (
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12, flexWrap: "wrap", gap: 10 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                        <strong style={{ fontSize: 14 }}>Analysis Run:</strong>
                        <select
                          data-testid="run-selector"
                          value={activeRunId}
                          onChange={(e) => void loadRunResults(e.target.value)}
                        >
                          {runs.map((r) => (
                            <option key={r.run_id} value={r.run_id}>
                              {r.source_name} · {new Date(r.created_at).toLocaleString()} · {r.entity_count} entities / {r.edge_count} edges ({r.run_id})
                            </option>
                          ))}
                        </select>
                        <button
                          data-testid="delete-run-btn"
                          type="button"
                          className="ghost"
                          style={{ fontSize: 12, color: "var(--danger)" }}
                          onClick={() => void deleteSelectedRun(activeRunId)}
                        >
                          Delete Run
                        </button>
                        <span className="badge">Detector: {runResults.run.detector_model}</span>
                        {runResults.run.is_grayscale_ir && <span className="badge">Night / IR Grayscale</span>}
                      </div>
                      <button className="ghost" onClick={() => setFlowStep(1)}>+ Analyze Another Video</button>
                    </div>

                    {/* Domain Classification Header + Override + Audit */}
                    <div className="card" data-testid="domain-header-card" style={{ marginBottom: 14 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 12 }}>
                        <div>
                          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                            <strong style={{ fontSize: 15 }}>
                              Domain: {runResults.run.domain_name || runResults.run.domain_id || "general"} &gt;{" "}
                              {runResults.run.sub_type_name || runResults.run.sub_type || "general scene"}
                            </strong>
                            <span className="badge">
                              {Math.round((runResults.run.domain_confidence ?? 0) * 100)}% confidence
                            </span>
                            {runResults.run.domain_classification?.fallback_used && !runResults.run.domain_override && (
                              <span className="badge" data-testid="general-fallback-badge">General Fallback</span>
                            )}
                            {runResults.run.domain_override && (
                              <span className="badge" data-testid="domain-override-badge">
                                Overridden (classifier suggested{" "}
                                {runResults.run.domain_classification?.domain_id || "general"} &gt;{" "}
                                {runResults.run.domain_classification?.sub_type || "general_scene"})
                              </span>
                            )}
                          </div>

                          {runResults.run.domain_classification?.top_domains && runResults.run.domain_classification.top_domains.length > 0 && (
                            <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 6, display: "flex", gap: 8, flexWrap: "wrap" }}>
                              <span>Top-2 classifier signals:</span>
                              {runResults.run.domain_classification.top_domains.slice(0, 2).map((td, i) => (
                                <span key={td.domain_id} className="badge">
                                  #{i + 1} {td.domain_id} ({Math.round(td.confidence * 100)}%)
                                </span>
                              ))}
                            </div>
                          )}

                          {runResults.run.domain_classification?.reasons && runResults.run.domain_classification.reasons.length > 0 && (
                            <ul data-testid="domain-reasons-list" style={{ margin: "8px 0 0 18px", padding: 0, fontSize: 12, color: "var(--muted)" }}>
                              {runResults.run.domain_classification.reasons.map((r, i) => (
                                <li key={i}>{r}</li>
                              ))}
                            </ul>
                          )}
                        </div>

                        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                          <select
                            data-testid="override-domain-select"
                            value={overrideDomainId}
                            onChange={(e) => {
                              const nextDom = e.target.value;
                              setOverrideDomainId(nextDom);
                              const entry = domainsCatalog.find((d) => d.id === nextDom);
                              if (entry && entry.sub_types.length > 0) {
                                setOverrideSubType(entry.sub_types[0].id);
                              }
                            }}
                          >
                            {(domainsCatalog.length > 0
                              ? domainsCatalog
                              : [{ id: runResults.run.domain_id || "general", name: runResults.run.domain_name || "General", sub_types: [{ id: "general_scene", name: "general scene" }] }]
                            ).map((d) => (
                              <option key={d.id} value={d.id}>{d.name} ({d.id})</option>
                            ))}
                          </select>
                          <select
                            data-testid="override-subtype-select"
                            value={overrideSubType}
                            onChange={(e) => setOverrideSubType(e.target.value)}
                          >
                            {(domainsCatalog.find((d) => d.id === overrideDomainId)?.sub_types || [{ id: overrideSubType, name: overrideSubType }]).map((st) => (
                              <option key={st.id} value={st.id}>{st.name}</option>
                            ))}
                          </select>
                          <button
                            data-testid="rerun-domain-btn"
                            type="button"
                            className="primary"
                            disabled={rerunBusy}
                            onClick={() => void rerunWithDomainOverride()}
                          >
                            {rerunBusy ? "Re-running..." : "Re-run with this domain"}
                          </button>
                        </div>
                      </div>
                    </div>

                    <div className="results-grid">
                      {/* Left Column: Annotated Video + Synchronized Slider + Data-Built Timeline Summary */}
                      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                        <div className="card">
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                            <strong>Annotated Video Playback</strong>
                            <span style={{ fontSize: 12, color: "var(--muted)" }}>
                              {fmtSec(videoTimeSec)} / {fmtSec(maxDurationSec)} ({videoTimeSec.toFixed(1)}s)
                            </span>
                          </div>
                          {runResults.annotated_clip_url ? (
                            <video
                              ref={resultsVideoRef}
                              data-testid="annotated-results-video"
                              controls
                              onTimeUpdate={(e) => setVideoTimeSec(e.currentTarget.currentTime)}
                              src={runResults.annotated_clip_url}
                            />
                          ) : (
                            <div className="empty-state">Annotated playback clip is still encoding or unavailable.</div>
                          )}

                          {/* Synchronized Video + Graph Timeline Scrubber */}
                          <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                              <span style={{ fontSize: 12, fontWeight: 600 }}>Synchronized Video + Graph Time Slider</span>
                              <label style={{ fontSize: 11, color: "var(--muted)", display: "flex", alignItems: "center", gap: 6 }}>
                                <input
                                  type="checkbox"
                                  checked={syncGraphWithTime}
                                  onChange={(e) => setSyncGraphWithTime(e.target.checked)}
                                />
                                Highlight active nodes/edges
                              </label>
                            </div>
                            <input
                              data-testid="sync-time-slider"
                              type="range"
                              min={0}
                              max={Math.max(0.5, maxDurationSec)}
                              step={0.1}
                              value={Math.min(maxDurationSec, videoTimeSec)}
                              onChange={(e) => scrubTimelineToSec(Number(e.target.value))}
                              style={{ width: "100%" }}
                            />
                          </div>
                        </div>

                        <div className="card" data-testid="timeline-summary-card">
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                            <strong>Data-Built Timeline Summary</strong>
                            <span className="badge">{runResults.run.frames_analyzed} frames @ {runResults.run.fps} fps</span>
                          </div>
                          <p style={{ margin: "0 0 12px 0", fontSize: 13, lineHeight: 1.5 }}>
                            {runResults.run.summary_text}
                          </p>

                          {runResults.run.timeline_items.length > 0 && (
                            <div className="alert-list">
                              {runResults.run.timeline_items.map((item, idx) => {
                                const isNow =
                                  videoTimeSec >= item.t_start_sec - 0.4 &&
                                  videoTimeSec <= item.t_end_sec + 0.4;
                                return (
                                  <div
                                    key={`${item.edge_id}-${idx}`}
                                    data-testid="synced-timeline-row"
                                    className={`alert-item ${isNow ? "synced" : ""}`}
                                    onClick={() => jumpVideoToMs(item.t_start_sec * 1000)}
                                  >
                                    <div>
                                      <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                                        <span className="badge">{fmtSec(item.t_start_sec)}</span>
                                        <span className="badge">{item.rel_type}</span>
                                        <strong style={{ fontSize: 12.5 }}>{item.text}</strong>
                                      </div>
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>

                        {runResults.run.vlm_report?.enabled && (
                          <div className="card" data-testid="results-vlm-panel">
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, gap: 8, flexWrap: "wrap" }}>
                              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                                <strong>VLM Scene Narrative</strong>
                                <span className="vlm-badge">VLM-described ({runResults.run.vlm_report.model_name || "SmolVLM2-500M"})</span>
                                <span className="badge unverified" data-testid="vlm-narrative-disclaimer">
                                  model-written, may contain errors
                                </span>
                              </div>
                              <span
                                className="badge"
                                title={runResults.run.vlm_report.total_latency_ms != null ? `Total VLM time: ${Math.round(runResults.run.vlm_report.total_latency_ms)} ms` : undefined}
                              >
                                {runResults.run.vlm_report.status_label}
                                {runResults.run.vlm_report.total_latency_ms != null
                                  ? ` · ${Math.round(runResults.run.vlm_report.total_latency_ms)} ms`
                                  : ""}
                              </span>
                            </div>
                            <p className="help-hint" style={{ marginTop: 0 }}>
                              Data-built timeline summary above uses detector/tracker facts only. VLM outputs below add optional semantic context and proposed entity relations without modifying deterministic labels or geometry edges.
                            </p>

                            {runResults.run.vlm_report.budget_exhausted && (
                              <div style={{ fontSize: 12, color: "var(--unverified-fg)", marginBottom: 8 }} data-testid="vlm-budget-notice">
                                VLM time budget ({Math.round(runResults.run.vlm_report.time_budget_s ?? 180)}s) reached; remaining items marked not processed.
                              </div>
                            )}

                            {runResults.run.vlm_report.error && (
                              <div style={{ fontSize: 12, color: "var(--unverified-fg)", marginBottom: 8 }} data-testid="vlm-run-error">
                                {runResults.run.vlm_report.status_label}: {runResults.run.vlm_report.error}
                              </div>
                            )}

                            {(runResults.run.vlm_report.keyframes?.length || 0) > 0 && (
                              <div style={{ display: "grid", gap: 6, marginBottom: 10 }} data-testid="results-vlm-keyframes">
                                {runResults.run.vlm_report.keyframes!.map((kf) => (
                                  <div
                                    key={`kf-${kf.frame_index}`}
                                    className="vlm-section"
                                    title={`Latency: ${Math.round(kf.latency_ms)} ms`}
                                  >
                                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                                      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                                        <span className="badge">{fmtSec(kf.t_sec)}</span>
                                        <span className="vlm-badge">{kf.badge_label}</span>
                                      </div>
                                      <span style={{ fontSize: 11, color: "var(--muted)" }}>{Math.round(kf.latency_ms)} ms</span>
                                    </div>
                                    <div style={{ fontSize: 12.5 }}>
                                      {kf.status === "not_processed"
                                        ? "not processed (time budget reached)"
                                        : kf.sanitized_text
                                        ? kf.sanitized_text
                                        : `VLM failed for this item (${kf.reject_reason || kf.status})`}
                                    </div>
                                  </div>
                                ))}
                              </div>
                            )}

                            {Object.keys(runResults.run.vlm_report.entities || {}).length > 0 && (
                              <div style={{ display: "grid", gap: 6, marginBottom: 10 }}>
                                {Object.values(runResults.run.vlm_report.entities || {}).map((ent) => (
                                  <div
                                    key={`vlm-ent-${ent.track_id}`}
                                    data-testid="results-vlm-entity-row"
                                    className="vlm-section"
                                    title={`Latency: ${Math.round(ent.latency_ms)} ms`}
                                  >
                                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                                      <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                                        <span className="badge">System: {ent.detector_label || ent.track_id}</span>
                                        <span className="vlm-badge">{ent.badge_label}</span>
                                        {ent.disagrees && (
                                          <span className="badge unverified" data-testid="results-vlm-disagrees">disagrees</span>
                                        )}
                                      </div>
                                      <span style={{ fontSize: 11, color: "var(--muted)" }}>{Math.round(ent.latency_ms)} ms</span>
                                    </div>
                                    <div style={{ fontSize: 12.5 }}>
                                      {ent.status === "not_processed"
                                        ? "not processed (time budget reached)"
                                        : ent.sanitized_text
                                        ? ent.sanitized_text
                                        : `VLM failed for this item (${ent.reject_reason || ent.status})`}
                                    </div>
                                    {ent.status === "ok" && (ent.action || ent.held_object || ent.clothing_color) && (
                                      <div style={{ fontSize: 11, color: "var(--muted)", display: "flex", gap: 10, flexWrap: "wrap" }}>
                                        {ent.action && <span>Action: <code>{ent.action}</code></span>}
                                        {ent.held_object && <span>Held: <code>{ent.held_object}</code></span>}
                                        {ent.clothing_color && <span>Clothing: <code>{ent.clothing_color}</code></span>}
                                      </div>
                                    )}
                                  </div>
                                ))}
                              </div>
                            )}

                            {(runResults.run.vlm_report.proposed_relations?.length || 0) > 0 && (
                              <div style={{ fontSize: 11.5, color: "var(--muted)" }} data-testid="results-vlm-relations-summary">
                                VLM proposed {runResults.run.vlm_report.proposed_relations!.length} relation(s) (
                                {runResults.run.vlm_report.proposed_relations!.filter((r) => r.geometry_consistent).length} geometry-consistent,{" "}
                                {runResults.run.vlm_report.proposed_relations!.filter((r) => !r.geometry_consistent).length} geometry-inconsistent — hidden in graph by default).
                              </div>
                            )}
                          </div>
                        )}
                      </div>

                      {/* Right Column: Interactive D3 Network Graph for THIS run_id only */}
                      <div>
                        <Suspense fallback={<div className="empty-state">Loading graph renderer...</div>}>
                          <NetworkGraphClone
                            nodes={nodes}
                            edges={edges}
                            communities={communities}
                            feeds={[{ feed_id: runResults.run.feed_id, name: runResults.run.source_name }]}
                            compact
                            activeTimeSec={syncGraphWithTime ? videoTimeSec : null}
                            onJumpToVideoTime={jumpVideoToMs}
                          />
                        </Suspense>
                      </div>
                    </div>

                    {/* Agents Execution & Skip Report */}
                    {runResults.run.agent_report && (
                      <div className="card" data-testid="agent-report-section" style={{ marginTop: 14 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10, flexWrap: "wrap", gap: 8 }}>
                          <strong>Agents Report ({runResults.run.domain_id} + general)</strong>
                          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                            <span className="badge">Ran: {runResults.run.agent_report.ran_count}</span>
                            <span className="badge">Skipped: {runResults.run.agent_report.skipped_count}</span>
                            <button
                              type="button"
                              className="ghost"
                              style={{ fontSize: 11 }}
                              onClick={() => setShowNotApplicableAgents((v) => !v)}
                            >
                              Not Applicable: {runResults.run.agent_report.not_applicable_count} {showNotApplicableAgents ? "▲" : "▼"}
                            </button>
                          </div>
                        </div>

                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                          <div>
                            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>Ran (Real Executed Agents)</div>
                            <div style={{ display: "grid", gap: 6 }}>
                              {runResults.run.agent_report.ran.map((a) => (
                                <div key={a.agent_id} data-testid={`agent-ran-${a.agent_id}`} style={{ fontSize: 12, padding: 8, borderRadius: 6, background: "var(--panel-elev)" }}>
                                  <div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
                                    <strong>{a.name}</strong>
                                    <span className="badge">outputs: {a.outputs_count}</span>
                                  </div>
                                  {a.basis && <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 2 }}><code>{a.basis}</code></div>}
                                </div>
                              ))}
                            </div>
                          </div>

                          <div>
                            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>Skipped (Missing Requirements — Never Faked)</div>
                            {runResults.run.agent_report.skipped.length === 0 ? (
                              <div className="help-hint">No skipped agents for this domain.</div>
                            ) : (
                              <div style={{ display: "grid", gap: 6 }}>
                                {runResults.run.agent_report.skipped.map((s) => (
                                  <div key={s.agent_id} data-testid={`agent-skipped-${s.agent_id}`} style={{ fontSize: 12, padding: 8, borderRadius: 6, background: "var(--panel-elev)" }}>
                                    <div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
                                      <strong>{s.name}</strong>
                                      <span className="badge">{s.maturity}</span>
                                    </div>
                                    <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 2 }}>{s.reason}</div>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        </div>

                        {showNotApplicableAgents && (
                          <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid var(--border)", fontSize: 11.5, color: "var(--muted)" }}>
                            <strong>Other Domains (Not Selected for {runResults.run.domain_id}):</strong>{" "}
                            {runResults.run.agent_report.not_applicable.map((n) => n.agent_id).join(", ")}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* ==================== TAB 2: FULL NETWORK GRAPH CLONE ==================== */}
        {tab === "graph" && (
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 10 }}>
              <p className="help-hint" style={{ margin: 0 }}>
                Showing entities &amp; relationships exclusively for the active analysis run. Click a node for its flash card or click a connection to watch its evidence clip.
              </p>
              {runs.length > 0 && (
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <select value={activeRunId} onChange={(e) => void loadRunResults(e.target.value)}>
                    {runs.map((r) => (
                      <option key={r.run_id} value={r.run_id}>
                        {r.source_name} · {new Date(r.created_at).toLocaleString()} · {r.entity_count}N/{r.edge_count}E ({r.run_id})
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="ghost"
                    style={{ fontSize: 12, color: "var(--danger)" }}
                    onClick={() => void deleteSelectedRun(activeRunId)}
                  >
                    Delete Run
                  </button>
                </div>
              )}
            </div>
            <Suspense fallback={<div className="empty-state">Loading graph renderer...</div>}>
              <NetworkGraphClone
                nodes={nodes}
                edges={edges}
                communities={communities}
                feeds={runResults ? [{ feed_id: runResults.run.feed_id, name: runResults.run.source_name }] : []}
                activeTimeSec={null}
              />
            </Suspense>
          </div>
        )}

        {/* ==================== TAB 3: CROSS-VIDEO CONTEXT MAP (v0.7.0) ==================== */}
        {tab === "context_map" && (
          <div style={{ display: "grid", gap: 14 }}>
            <div className="card" data-testid="context-map-builder">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                <div>
                  <h2 style={{ margin: "0 0 4px 0" }}>Cross-Video Context Map</h2>
                  <p className="help-hint" style={{ margin: 0 }}>
                    Select 2 or more analyzed videos to find shared concepts and similar object motion, appearance, or scenes across runs. Confidence values reflect visual/motion similarity only — never entity identity.
                  </p>
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <input
                    data-testid="cm-name-input"
                    value={cmNameDraft}
                    onChange={(e) => setCmNameDraft(e.target.value)}
                    placeholder="Optional map label..."
                    style={{ width: 200 }}
                  />
                  <button
                    type="button"
                    data-testid="build-context-map-btn"
                    className="primary"
                    disabled={cmBusy || selectedMapRunIds.length < 2}
                    onClick={() => void buildNewContextMap()}
                  >
                    {cmBusy ? "Building..." : `Build Context Map (${selectedMapRunIds.length} runs)`}
                  </button>
                </div>
              </div>

              {runs.length < 2 ? (
                <div className="empty-state" style={{ marginTop: 12 }} data-testid="cm-need-two-runs">
                  Analyze at least 2 videos first in Step 1 to build a Cross-Video Context Map.
                </div>
              ) : (
                <>
                  <div style={{ display: "flex", gap: 8, marginTop: 10, alignItems: "center", flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="ghost"
                      style={{ fontSize: 12 }}
                      onClick={() => setSelectedMapRunIds(runs.map((r) => r.run_id))}
                    >
                      Select All ({runs.length})
                    </button>
                    <button
                      type="button"
                      className="ghost"
                      style={{ fontSize: 12 }}
                      onClick={() => setSelectedMapRunIds([])}
                    >
                      Clear Selection
                    </button>
                    {selectedMapRunIds.length < 2 && (
                      <span style={{ fontSize: 12, color: "var(--muted)" }}>
                        Select at least 2 videos to build a Context Map.
                      </span>
                    )}
                  </div>
                  <div className="cm-runs-grid">
                    {runs.map((r) => {
                      const checked = selectedMapRunIds.includes(r.run_id);
                      return (
                        <label
                          key={r.run_id}
                          className={`cm-run-check ${checked ? "selected" : ""}`}
                          data-testid={`cm-run-checkbox-${r.run_id}`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) => {
                              setSelectedMapRunIds((prev) =>
                                e.target.checked ? [...prev, r.run_id] : prev.filter((id) => id !== r.run_id)
                              );
                            }}
                          />
                          <div>
                            <div style={{ fontWeight: 600 }}>{r.source_name}</div>
                            <div style={{ fontSize: 11, color: "var(--muted)" }}>
                              {r.domain_name || "General"} · {r.entity_count} entities · {r.duration_sec.toFixed(1)}s
                            </div>
                          </div>
                        </label>
                      );
                    })}
                  </div>
                </>
              )}

              {cmError && (
                <div style={{ color: "var(--danger)", fontSize: 13, marginTop: 6 }}>{cmError}</div>
              )}
            </div>

            {contextMaps.length > 0 && (
              <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                  <span style={{ fontSize: 12, color: "var(--muted)" }}>Saved Context Maps:</span>
                  <select
                    data-testid="cm-saved-select"
                    value={activeContextMap?.context_map_id || ""}
                    onChange={(e) => void loadContextMapGraph(e.target.value, cmShowSensitive, cmIncludeVlmSignal)}
                  >
                    {contextMaps.map((m) => (
                      <option key={m.context_map_id} value={m.context_map_id}>
                        {m.name} [{m.status === "outdated" ? "outdated" : `${m.run_ids.length} runs`}]
                      </option>
                    ))}
                  </select>
                </div>
                {activeContextMap && (
                  <button
                    type="button"
                    data-testid="delete-context-map-btn"
                    className="ghost"
                    style={{ fontSize: 12, color: "var(--danger)" }}
                    onClick={() => void deleteSelectedContextMap(activeContextMap.context_map_id)}
                  >
                    Delete Map (Keep Videos)
                  </button>
                )}
              </div>
            )}

            {activeContextMap?.status === "outdated" && (
              <div
                className="card"
                data-testid="cm-outdated-banner"
                style={{ borderColor: "var(--warn)", background: "var(--unverified-bg)" }}
              >
                <strong style={{ color: "var(--unverified-fg)" }}>Context Map Outdated:</strong>{" "}
                <span>{activeContextMap.invalidated_reason || "One or more source videos were deleted."}</span>
              </div>
            )}

            {activeContextMap ? (
              <Suspense fallback={<div className="empty-state">Loading Context Map...</div>}>
                <NetworkGraphClone
                  mode="context_map"
                  contextMapId={activeContextMap.context_map_id}
                  mapStatus={activeContextMap.status}
                  nodes={activeContextMap.nodes}
                  edges={activeContextMap.edges}
                  communities={activeContextMap.communities}
                  defaultMinStrength={Number(activeContextMap.stats?.default_min_confidence ?? 0.58)}
                  showSensitiveConcepts={cmShowSensitive}
                  onToggleSensitiveConcepts={(next) => {
                    setCmShowSensitive(next);
                    if (activeContextMap) void loadContextMapGraph(activeContextMap.context_map_id, next, cmIncludeVlmSignal);
                  }}
                  includeVlmSignal={cmIncludeVlmSignal}
                  onToggleIncludeVlmSignal={(next) => {
                    setCmIncludeVlmSignal(next);
                    if (activeContextMap) void loadContextMapGraph(activeContextMap.context_map_id, cmShowSensitive, next);
                  }}
                />
              </Suspense>
            ) : (
              <div className="empty-state" data-testid="cm-empty-state">
                No Context Map built yet. Select 2 or more analyzed videos above and click <strong>Build Context Map</strong>.
              </div>
            )}
          </div>
        )}

        {/* ==================== TAB 4: ASK QUESTIONS ==================== */}
        {tab === "query" && (
          <div className="card">
            <h2 style={{ margin: "0 0 6px 0" }}>Ask Questions About This Video</h2>
            <p className="help-hint">
              Searches the tracked entities, geometric relationships, and data-built timeline of the active run.
            </p>
            <form onSubmit={runNLQuery} style={{ display: "flex", gap: 8, marginBottom: 14 }}>
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                style={{ flex: 1 }}
                placeholder="Ask e.g. 'person' or 'near car' or 'moves toward'..."
              />
              <button className="primary" type="submit">Ask</button>
            </form>

            {!nlResult ? (
              <div className="empty-state">Ask a question above to inspect matching tracked entities and relationships.</div>
            ) : (
              <div style={{ display: "grid", gap: 14 }}>
                <div className="card" style={{ background: "var(--panel-elev)" }}>
                  <strong>Answer (Data-Grounded)</strong>
                  <p style={{ margin: "6px 0 0 0", fontSize: 13 }}>{nlResult.answer}</p>
                </div>
                {nlResult.graph_edges.length > 0 && (
                  <table>
                    <thead>
                      <tr><th>Relationship</th><th>Source</th><th>Target</th><th>Basis</th></tr>
                    </thead>
                    <tbody>
                      {nlResult.graph_edges.map((ed) => (
                        <tr key={ed.edge_id}>
                          <td><span className="badge">{ed.rel_type}</span></td>
                          <td>{ed.src_id.split(":").slice(-1)[0]}</td>
                          <td>{ed.dst_id.split(":").slice(-1)[0]}</td>
                          <td><code>{ed.basis}</code></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}
          </div>
        )}

      </main>
    </div>
  );
}
