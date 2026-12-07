import React, { useEffect, useMemo, useRef, useState } from "react";
import NetworkGraphClone, { GraphEdge, GraphNode } from "./components/NetworkGraphClone";

type MainTab = "analyze" | "graph" | "query" | "adv-legacy" | "adv-registry";
type FlowStep = 1 | 2 | 3;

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

interface DomainSankeyData {
  total_domains: number;
  total_agents: number;
  maturity_counts: Record<string, number>;
  reuse_summary: {
    agent_id: string;
    name: string;
    domains: string[];
    maturity: string;
    license: string;
  }[];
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
  vlm_mode: string;
  vlm_model_id?: string;
  summary_text: string;
  vlm_summary?: string;
  scene_captions?: { timestamp_sec: number; caption: string; confidence: number; model_id: string }[];
  timeline_items: TimelineItem[];
  annotated_clip_uri: string;
  raw_clip_uri: string;
  entity_count: number;
  edge_count: number;
  is_demo: boolean;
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
}

interface HardwareVLM {
  ram_total_gb: number;
  ram_available_gb: number;
  ollama_path: string | null;
  llama_server_path: string | null;
  ollama_running: boolean;
  ollama_models: string[];
  recommended_model: string | null;
  recommended_min_free_gb: number;
  fits_with_headroom: boolean;
  recommendation_reason: string;
}

interface VLMTestResult {
  ok: boolean;
  endpoint_ok: boolean;
  ram_ok: boolean;
  status: { mode: string; model_id: string; reason?: string; last_latency_ms?: number };
  hardware: HardwareVLM;
  guidance: string[];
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
  vlm_status: { mode: string; model_id: string; reason?: string };
  legacy_agent_mode: boolean;
}

interface NLQueryResult {
  question: string;
  answer: string;
  detections: { event_id: string; feed_id: string; event_type: string; severity: string; timestamp: string; clip_url: string }[];
  graph_edges: GraphEdge[];
  matched_nodes?: GraphNode[];
}

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export default function App() {
  const [tab, setTab] = useState<MainTab>("analyze");
  const [flowStep, setFlowStep] = useState<FlowStep>(1);
  const [theme, setTheme] = useState<"dark" | "light">("dark");

  // Auth state
  const [authToken, setAuthToken] = useState(() => localStorage.getItem("argus_token") || "");
  const [refreshToken, setRefreshToken] = useState(() => localStorage.getItem("argus_refresh_token") || "");
  const [authUser, setAuthUser] = useState(() => localStorage.getItem("argus_user") || "");
  const [authRole, setAuthRole] = useState(() => localStorage.getItem("argus_role") || "");
  const [authInitialized, setAuthInitialized] = useState<boolean | null>(null);
  const [authUsernameInput, setAuthUsernameInput] = useState("");
  const [authPasswordInput, setAuthPasswordInput] = useState("");
  const [authError, setAuthError] = useState("");

  // System & Run-Isolated Graph state
  const [legacyMode, setLegacyMode] = useState(false);
  const [vlmStatus, setVlmStatus] = useState<{ mode: string; model_id: string; reason?: string; is_cloud?: boolean } | null>(null);
  const [hardwareVlm, setHardwareVlm] = useState<HardwareVLM | null>(null);
  const [showVlmModal, setShowVlmModal] = useState(false);
  const [vlmProviderMode, setVlmProviderMode] = useState("none");
  const [vlmEndpoint, setVlmEndpoint] = useState("http://127.0.0.1:11434/v1");
  const [vlmModelId, setVlmModelId] = useState("moondream:v2");
  const [vlmAllowCloud, setVlmAllowCloud] = useState(false);
  const [vlmApiKey, setVlmApiKey] = useState("");
  const [vlmHasSavedKey, setVlmHasSavedKey] = useState(false);
  const [vlmTestResult, setVlmTestResult] = useState<VLMTestResult | null>(null);
  const [vlmBusy, setVlmBusy] = useState(false);
  const [showDemoData, setShowDemoData] = useState(false);
  const [availableVideos, setAvailableVideos] = useState<AvailableVideo[]>([]);
  const [runs, setRuns] = useState<AnalysisRun[]>([]);
  const [activeRunId, setActiveRunId] = useState("");
  const [runResults, setRunResults] = useState<RunResultsPayload | null>(null);
  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [communities, setCommunities] = useState<{ community_id: number; size: number }[]>([]);
  const [domainsCatalog, setDomainsCatalog] = useState<DomainCatalogEntry[]>([]);
  const [domainSankey, setDomainSankey] = useState<DomainSankeyData | null>(null);
  const [overrideDomainId, setOverrideDomainId] = useState("general");
  const [overrideSubType, setOverrideSubType] = useState("general_scene");
  const [rerunBusy, setRerunBusy] = useState(false);
  const [showNotApplicableAgents, setShowNotApplicableAgents] = useState(false);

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

  const authHeaders = useMemo(
    () => (authToken ? { Authorization: `Bearer ${authToken}` } : ({} as Record<string, string>)),
    [authToken]
  );

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    fetch("/api/v1/auth/status")
      .then((r) => r.json())
      .then((d) => setAuthInitialized(Boolean(d.initialized)))
      .catch(() => setAuthInitialized(true));
  }, []);

  async function submitAuth(e: React.FormEvent) {
    e.preventDefault();
    setAuthError("");
    const endpoint = authInitialized ? "/api/v1/auth/login" : "/api/v1/auth/bootstrap-admin";
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: authUsernameInput.trim(), password: authPasswordInput }),
    });
    const body = await resp.json();
    if (!resp.ok) {
      setAuthError(body.detail || "Sign in failed");
      return;
    }
    localStorage.setItem("argus_token", body.access_token);
    localStorage.setItem("argus_refresh_token", body.refresh_token || "");
    localStorage.setItem("argus_user", body.username);
    localStorage.setItem("argus_role", body.role);
    setAuthToken(body.access_token);
    setRefreshToken(body.refresh_token || "");
    setAuthUser(body.username);
    setAuthRole(body.role);
    setAuthInitialized(true);
    setAuthPasswordInput("");
  }

  async function signOut() {
    if (refreshToken) {
      await fetch("/api/v1/auth/logout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: refreshToken }),
      }).catch(() => {});
    }
    localStorage.removeItem("argus_token");
    localStorage.removeItem("argus_refresh_token");
    localStorage.removeItem("argus_user");
    localStorage.removeItem("argus_role");
    setAuthToken("");
    setRefreshToken("");
    setAuthUser("");
    setAuthRole("");
  }

  async function loadRunResults(runId: string) {
    if (!runId || !authToken) return;
    const resp = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/results`, { headers: authHeaders });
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
    if (!activeRunId || !authToken || rerunBusy) return;
    setRerunBusy(true);
    setAnalyzeError("");
    try {
      const resp = await fetch(`/api/v1/runs/${encodeURIComponent(activeRunId)}/rerun`, {
        method: "POST",
        headers: { ...authHeaders, "Content-Type": "application/json" },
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

  async function deleteSelectedRun(runId: string) {
    if (!runId || !authToken) return;
    const resp = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
      headers: authHeaders,
    });
    if (!resp.ok) return;
    const nextRuns = runs.filter((r) => r.run_id !== runId);
    setRuns(nextRuns);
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

  async function loadVlmConfig() {
    if (!authToken) return;
    const resp = await fetch("/api/v1/vlm/config", { headers: authHeaders });
    if (!resp.ok) return;
    const data = await resp.json();
    setVlmProviderMode(data.provider_mode || "none");
    setVlmEndpoint(data.endpoint || "http://127.0.0.1:11434/v1");
    setVlmModelId(data.model_id || "moondream:v2");
    setVlmAllowCloud(Boolean(data.allow_cloud_vlm));
    setVlmHasSavedKey(Boolean(data.has_api_key));
    if (data.status) setVlmStatus(data.status);
    if (data.hardware) setHardwareVlm(data.hardware);
  }

  async function saveVlmConfig(e?: React.FormEvent) {
    if (e) e.preventDefault();
    setVlmBusy(true);
    const resp = await fetch("/api/v1/vlm/config", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders },
      body: JSON.stringify({
        provider_mode: vlmProviderMode,
        endpoint: vlmEndpoint,
        model_id: vlmModelId,
        allow_cloud_vlm: vlmAllowCloud,
        api_key: vlmApiKey,
      }),
    });
    const body = await resp.json();
    setVlmBusy(false);
    if (!resp.ok) {
      setVlmTestResult({
        ok: false,
        endpoint_ok: false,
        ram_ok: true,
        status: { mode: "none", model_id: "none", reason: body.detail || "Configuration error" },
        hardware: hardwareVlm as HardwareVLM,
        guidance: [body.detail || "Check VLM settings and try again."],
      });
      return;
    }
    setVlmApiKey("");
    setVlmHasSavedKey(vlmProviderMode === "cloud_openai_compatible");
    if (body.status) setVlmStatus(body.status);
    if (body.hardware) setHardwareVlm(body.hardware);
    setVlmTestResult({
      ok: Boolean(body.ok),
      endpoint_ok: Boolean(body.endpoint_ok),
      ram_ok: Boolean(body.ram_ok),
      status: body.status,
      hardware: body.hardware,
      guidance: Array.isArray(body.guidance) ? body.guidance : [],
    });
  }

  async function testVlmConnection() {
    setVlmBusy(true);
    const resp = await fetch("/api/v1/vlm/test", { method: "POST", headers: authHeaders });
    setVlmBusy(false);
    if (!resp.ok) return;
    const data: VLMTestResult = await resp.json();
    setVlmTestResult(data);
    setVlmStatus(data.status);
    setHardwareVlm(data.hardware);
  }

  async function loadAll(preferredRunId?: string, includeDemoOverride?: boolean) {
    if (!authToken) return;
    const useDemo = includeDemoOverride !== undefined ? includeDemoOverride : showDemoData;
    const [capResp, avResp, runsResp, vlmResp, domResp] = await Promise.all([
      fetch("/api/v1/capabilities", { headers: authHeaders }),
      fetch("/api/v1/videos/available", { headers: authHeaders }),
      fetch(`/api/v1/runs?include_demo=${useDemo ? "true" : "false"}`, { headers: authHeaders }),
      fetch("/api/v1/vlm/config", { headers: authHeaders }),
      fetch("/api/v1/domains", { headers: authHeaders }),
    ]);
    if (capResp.status === 401) {
      await signOut();
      return;
    }
    if (capResp.ok) {
      const cap = await capResp.json();
      setLegacyMode(Boolean(cap.legacy_agent_mode));
      setVlmStatus(cap.vlm || { mode: "none", model_id: "none" });
      if (cap.hardware_vlm) setHardwareVlm(cap.hardware_vlm);
    }
    if (vlmResp.ok) {
      const vc = await vlmResp.json();
      setVlmProviderMode(vc.provider_mode || "none");
      setVlmEndpoint(vc.endpoint || "http://127.0.0.1:11434/v1");
      setVlmModelId(vc.model_id || "moondream:v2");
      setVlmAllowCloud(Boolean(vc.allow_cloud_vlm));
      setVlmHasSavedKey(Boolean(vc.has_api_key));
    }
    if (domResp.ok) {
      const domBody = await domResp.json();
      if (Array.isArray(domBody.domains)) setDomainsCatalog(domBody.domains);
      if (domBody.sankey) setDomainSankey(domBody.sankey);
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
  }

  useEffect(() => {
    void loadAll();
  }, [authToken]);

  // Poll Step 2 job progress
  useEffect(() => {
    if (!jobState || jobState.status !== "running" || !authToken) return;
    const timer = setInterval(async () => {
      const resp = await fetch(`/api/v1/jobs/${encodeURIComponent(jobState.job_id)}`, { headers: authHeaders });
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
  }, [jobState, authToken]);

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadBusy(true);
    setAnalyzeError("");
    const form = new FormData();
    form.append("file", file);
    const resp = await fetch("/api/v1/videos/upload", {
      method: "POST",
      headers: authHeaders,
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
      headers: { "Content-Type": "application/json", ...authHeaders },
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
      headers: { "Content-Type": "application/json", ...authHeaders },
      body: JSON.stringify({ question, run_id: activeRunId || undefined }),
    });
    if (resp.ok) setNlResult(await resp.json());
  }

  if (!authToken) {
    return (
      <div className="container" style={{ maxWidth: 440, margin: "80px auto" }}>
        <div className="card">
          <div className="brand-row" style={{ marginBottom: 10 }}>
            <div className="brand-mark">A</div>
            <div className="brand">ARGUS VIDEO INTELLIGENCE</div>
          </div>
          <h2 style={{ margin: "4px 0 6px 0" }}>
            {authInitialized === false ? "Create Local Admin Account" : "Sign In"}
          </h2>
          <p className="help-hint">
            {authInitialized === false
              ? "Set up your local password (at least 8 characters). Everything stays 100% on your computer."
              : "Enter your local Argus username and password to continue."}
          </p>
          <form onSubmit={submitAuth} style={{ display: "grid", gap: 10 }}>
            <input
              data-testid="auth-username"
              value={authUsernameInput}
              onChange={(e) => setAuthUsernameInput(e.target.value)}
              placeholder="Username"
              required
            />
            <input
              data-testid="auth-password"
              type="password"
              value={authPasswordInput}
              onChange={(e) => setAuthPasswordInput(e.target.value)}
              placeholder="Password (8+ characters)"
              required
            />
            {authError && <div style={{ color: "var(--danger)", fontSize: 13 }}>{authError}</div>}
            <button data-testid="auth-submit" className="primary" type="submit">
              {authInitialized === false ? "Create Account & Enter" : "Sign In"}
            </button>
          </form>
        </div>
      </div>
    );
  }

  const vlmMode = vlmStatus?.mode || "none";
  const maxDurationSec = runResults?.run.duration_sec || 12;

  return (
    <div>
      {/* Clean Top Bar: No Alerts, Catalog, Sankey, or Agents clutter */}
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
            className={`tab ${tab === "query" ? "active" : ""}`}
            onClick={() => setTab("query")}
          >
            Ask Questions
          </button>
          {legacyMode && (
            <button
              className={`tab ${tab === "adv-legacy" ? "active" : ""}`}
              onClick={() => setTab("adv-legacy")}
            >
              Legacy Mode
            </button>
          )}
        </nav>

        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <button
            className="ghost"
            style={{ fontSize: 12 }}
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          >
            {theme === "dark" ? "Light Mode" : "Dark Mode"}
          </button>
          <span style={{ fontSize: 12, color: "var(--muted)" }}>
            {authUser} ({authRole})
          </span>
          <button className="ghost" style={{ fontSize: 12 }} onClick={() => void signOut()}>
            Sign Out
          </button>
        </div>
      </header>

      {/* Honest VLM Status Banner (never displays mock output or implies incomplete analysis when VLM is off) */}
      <div className={`vlm-banner ${vlmMode === "real" ? "real" : ""}`} data-testid="vlm-status-pill">
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <span>
            {vlmMode === "real"
              ? `VLM: ${vlmStatus?.model_id} active`
              : "VLM: off"}
          </span>
          <button
            data-testid="enable-vlm-btn"
            className="ghost"
            style={{ fontSize: 12 }}
            onClick={() => setShowVlmModal((v) => !v)}
          >
            {vlmMode === "real" ? "VLM Settings" : "Enable VLM"}
          </button>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <label style={{ fontSize: 11, color: "var(--muted)", display: "flex", alignItems: "center", gap: 4 }}>
            <input
              type="checkbox"
              checked={showDemoData}
              onChange={(e) => {
                const next = e.target.checked;
                setShowDemoData(next);
                void loadAll(undefined, next);
              }}
            />
            DEMO
          </label>
          <button
            data-testid="advanced-registry-btn"
            className="ghost"
            style={{ fontSize: 11 }}
            onClick={() => setTab(tab === "adv-registry" ? "analyze" : "adv-registry")}
          >
            {tab === "adv-registry" ? "Back to Analysis" : "Advanced"}
          </button>
          {runs.length > 0 && tab === "analyze" && flowStep !== 3 && (
            <button className="ghost" style={{ fontSize: 12 }} onClick={() => setFlowStep(3)}>
              View Latest Results ({runs.length} run{runs.length === 1 ? "" : "s"})
            </button>
          )}
        </div>
      </div>

      {showVlmModal && (
        <div className="container" style={{ paddingBottom: 0 }}>
          <div className="card" data-testid="vlm-setup-panel" style={{ marginBottom: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <strong>Optional Real VLM Setup (Local-First or Opt-In Cloud — Never Mock)</strong>
              <button className="ghost" onClick={() => setShowVlmModal(false)}>Close</button>
            </div>
            {hardwareVlm && (
              <p className="help-hint" style={{ marginBottom: 10 }}>
                Host RAM: <strong>{hardwareVlm.ram_available_gb} GB free</strong> / {hardwareVlm.ram_total_gb} GB total ·{" "}
                Recommended: <code>{hardwareVlm.recommended_model || "moondream:v2"}</code> (Apache-2.0) ·{" "}
                {hardwareVlm.ollama_running
                  ? `Ollama online (${hardwareVlm.ollama_models.length ? hardwareVlm.ollama_models.join(", ") : "no models pulled yet"})`
                  : "Ollama server offline"}
                <br />
                {hardwareVlm.recommendation_reason}
              </p>
            )}
            <form onSubmit={(e) => void saveVlmConfig(e)} style={{ display: "grid", gap: 10 }}>
              <div style={{ display: "grid", gridTemplateColumns: "220px 1fr 220px", gap: 10 }}>
                <label style={{ fontSize: 12 }}>
                  Provider Mode
                  <select
                    data-testid="vlm-provider-select"
                    value={vlmProviderMode}
                    onChange={(e) => {
                      const m = e.target.value;
                      setVlmProviderMode(m);
                      if (m === "local_ollama") {
                        setVlmEndpoint("http://127.0.0.1:11434/v1");
                        setVlmModelId("moondream:v2");
                        setVlmAllowCloud(false);
                      } else if (m === "local_llama_cpp") {
                        setVlmEndpoint("http://127.0.0.1:8080/v1");
                        setVlmModelId("moondream:v2");
                        setVlmAllowCloud(false);
                      } else if (m === "cloud_openai_compatible") {
                        setVlmEndpoint("https://api.openai.com/v1");
                        setVlmModelId("gpt-4o-mini");
                      }
                    }}
                    style={{ width: "100%", marginTop: 4 }}
                  >
                    <option value="none">No VLM (OFF — Geometry + ONNX only)</option>
                    <option value="local_ollama">Local Ollama (Sequential Load/Unload)</option>
                    <option value="local_llama_cpp">Local llama.cpp OpenAI Server</option>
                    <option value="cloud_openai_compatible">Cloud OpenAI-Compatible (Opt-In)</option>
                  </select>
                </label>
                <label style={{ fontSize: 12 }}>
                  OpenAI-Compatible Endpoint URL
                  <input
                    data-testid="vlm-endpoint-input"
                    value={vlmEndpoint}
                    onChange={(e) => setVlmEndpoint(e.target.value)}
                    disabled={vlmProviderMode === "none"}
                    style={{ width: "100%", marginTop: 4 }}
                  />
                </label>
                <label style={{ fontSize: 12 }}>
                  Model ID
                  <input
                    data-testid="vlm-model-input"
                    value={vlmModelId}
                    onChange={(e) => setVlmModelId(e.target.value)}
                    disabled={vlmProviderMode === "none"}
                    style={{ width: "100%", marginTop: 4 }}
                  />
                </label>
              </div>
              {vlmProviderMode === "local_ollama" && (
                <div className="help-hint" style={{ margin: 0 }}>
                  Setup commands: <code>ollama serve</code> then <code>ollama pull moondream:v2</code> (requires ~2.8 GB free RAM; loads only for queued keyframes &amp; face-blurred crops, then unloads).
                </div>
              )}
              {vlmProviderMode === "cloud_openai_compatible" && (
                <div style={{ display: "grid", gap: 8 }}>
                  <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 8 }}>
                    <input
                      data-testid="vlm-cloud-optin"
                      type="checkbox"
                      checked={vlmAllowCloud}
                      onChange={(e) => setVlmAllowCloud(e.target.checked)}
                    />
                    I explicitly opt in to sending face-blurred crops &amp; keyframes to this remote endpoint.
                  </label>
                  <input
                    data-testid="vlm-api-key-input"
                    type="password"
                    value={vlmApiKey}
                    onChange={(e) => setVlmApiKey(e.target.value)}
                    placeholder={vlmHasSavedKey ? "API key saved (enter new key to replace)" : "Enter cloud API key"}
                  />
                </div>
              )}
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <button data-testid="save-vlm-btn" className="primary" type="submit" disabled={vlmBusy}>
                  Save VLM Config
                </button>
                <button
                  data-testid="test-vlm-btn"
                  type="button"
                  className="ghost"
                  disabled={vlmBusy}
                  onClick={() => void testVlmConnection()}
                >
                  Test VLM
                </button>
              </div>
            </form>
            {vlmTestResult && (
              <div
                data-testid="vlm-test-output"
                style={{
                  marginTop: 10,
                  padding: 10,
                  borderRadius: 6,
                  background: "var(--panel-elev)",
                  fontSize: 12,
                }}
              >
                <strong>
                  {vlmTestResult.ok ? "VLM Ready" : "VLM Offline / Skipped"}:
                </strong>{" "}
                {vlmTestResult.status.reason}
                {vlmTestResult.guidance.length > 0 && (
                  <ul style={{ margin: "6px 0 0 18px", padding: 0 }}>
                    {vlmTestResult.guidance.map((g, idx) => (
                      <li key={idx}>{g}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      <main className="container">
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
                              src={`${runResults.annotated_clip_url}&token=${encodeURIComponent(authToken)}`}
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
                          {runResults.run.vlm_summary && (
                            <div
                              data-testid="vlm-summary-box"
                              style={{
                                margin: "0 0 12px 0",
                                padding: 10,
                                borderRadius: 6,
                                background: "var(--panel-elev)",
                                border: "1px dashed var(--gold)",
                                fontSize: 12.5,
                              }}
                            >
                              <strong>{runResults.run.vlm_summary}</strong>
                            </div>
                          )}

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
                      </div>

                      {/* Right Column: Interactive D3 Network Graph for THIS run_id only */}
                      <div>
                        <NetworkGraphClone
                          nodes={nodes}
                          edges={edges}
                          communities={communities}
                          authToken={authToken}
                          feeds={[{ feed_id: runResults.run.feed_id, name: runResults.run.source_name }]}
                          compact
                          activeTimeSec={syncGraphWithTime ? videoTimeSec : null}
                          onJumpToVideoTime={jumpVideoToMs}
                        />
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
            <NetworkGraphClone
              nodes={nodes}
              edges={edges}
              communities={communities}
              authToken={authToken}
              feeds={runResults ? [{ feed_id: runResults.run.feed_id, name: runResults.run.source_name }] : []}
              activeTimeSec={null}
            />
          </div>
        )}

        {/* ==================== TAB 3: ASK QUESTIONS ==================== */}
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

        {tab === "adv-registry" && (
          <div className="card" data-testid="advanced-registry-view">
            <h2>Advanced: Hierarchical Domain &amp; Agent Registry</h2>
            <p className="help-hint">
              Live declarative counts computed directly from <code>platform/registry/domains.yaml</code> and <code>platform/registry/domain_agents/*.yaml</code>. Kept off default navigation.
            </p>
            {domainSankey && (
              <div style={{ display: "grid", gap: 14 }}>
                <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                  <span className="badge">Domains: {domainSankey.total_domains}</span>
                  <span className="badge">Total Agents: {domainSankey.total_agents}</span>
                  {Object.entries(domainSankey.maturity_counts).map(([k, v]) => (
                    <span key={k} className="badge">{k}: {v}</span>
                  ))}
                </div>
                <table>
                  <thead>
                    <tr><th>Agent ID</th><th>Domains</th><th>Maturity</th><th>License</th></tr>
                  </thead>
                  <tbody>
                    {domainSankey.reuse_summary.map((row) => (
                      <tr key={row.agent_id}>
                        <td><code>{row.agent_id}</code></td>
                        <td>{row.domains.join(", ")}</td>
                        <td><span className="badge">{row.maturity}</span></td>
                        <td>{row.license}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {tab === "adv-legacy" && legacyMode && (
          <div className="card">
            <h2>Legacy Agent Mode Active</h2>
            <p className="help-hint">Started with <code>ARGUS_LEGACY_AGENT_MODE=true</code>. Legacy agent catalog/alert endpoints remain accessible via API.</p>
          </div>
        )}
      </main>
    </div>
  );
}
