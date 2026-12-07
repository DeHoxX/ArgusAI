import React, { useEffect, useMemo, useRef, useState } from "react";
import NetworkGraphClone, { GraphEdge, GraphNode } from "./components/NetworkGraphClone";

type MainTab = "analyze" | "graph" | "query" | "adv-legacy";
type FlowStep = 1 | 2 | 3;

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
  summary_text: string;
  timeline_items: TimelineItem[];
  annotated_clip_uri: string;
  raw_clip_uri: string;
  entity_count: number;
  edge_count: number;
  is_demo: boolean;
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
  const [vlmStatus, setVlmStatus] = useState<{ mode: string; model_id: string; reason?: string } | null>(null);
  const [availableVideos, setAvailableVideos] = useState<AvailableVideo[]>([]);
  const [runs, setRuns] = useState<AnalysisRun[]>([]);
  const [activeRunId, setActiveRunId] = useState("");
  const [runResults, setRunResults] = useState<RunResultsPayload | null>(null);
  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [communities, setCommunities] = useState<{ community_id: number; size: number }[]>([]);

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
    if (!resp.ok) return;
    const data: RunResultsPayload = await resp.json();
    setActiveRunId(runId);
    setRunResults(data);
    setNodes(data.graph?.nodes || []);
    setEdges(data.graph?.edges || []);
    setCommunities(data.graph?.communities || []);
    setVideoTimeSec(0);
  }

  async function loadAll(preferredRunId?: string) {
    if (!authToken) return;
    const [capResp, avResp, runsResp] = await Promise.all([
      fetch("/api/v1/capabilities", { headers: authHeaders }),
      fetch("/api/v1/videos/available", { headers: authHeaders }),
      fetch("/api/v1/runs", { headers: authHeaders }),
    ]);
    if (capResp.status === 401) {
      await signOut();
      return;
    }
    let isLegacy = false;
    if (capResp.ok) {
      const cap = await capResp.json();
      isLegacy = Boolean(cap.legacy_agent_mode);
      setLegacyMode(isLegacy);
      setVlmStatus(cap.vlm || { mode: "none", model_id: "none" });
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
      const targetRunId = preferredRunId || activeRunId || runList[0]?.run_id || "";
      if (targetRunId) {
        await loadRunResults(targetRunId);
      } else if (isLegacy) {
        const gResp = await fetch("/api/v1/graph/subgraph?limit=400", { headers: authHeaders });
        if (gResp.ok) {
          const g = await gResp.json();
          setNodes(g.nodes || []);
          setEdges(g.edges || []);
          setCommunities(g.communities || []);
        }
      } else {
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

      {/* Honest VLM Status Banner (never displays mock output in real analysis) */}
      <div className={`vlm-banner ${vlmMode === "real" ? "real" : ""}`} data-testid="vlm-status-pill">
        <span>
          {vlmMode === "real"
            ? `VLM: ${vlmStatus?.model_id} — Local vision model active.`
            : "VLM: no VLM active — Using ONNX object detection, ByteKalman tracking, and geometric relationships only."}
        </span>
        {runs.length > 0 && tab === "analyze" && flowStep !== 3 && (
          <button className="ghost" style={{ fontSize: 12 }} onClick={() => setFlowStep(3)}>
            View Latest Results ({runs.length} run{runs.length === 1 ? "" : "s"})
          </button>
        )}
      </div>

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
                          value={activeRunId}
                          onChange={(e) => void loadRunResults(e.target.value)}
                        >
                          {runs.map((r) => (
                            <option key={r.run_id} value={r.run_id}>
                              {r.source_name} · {r.entity_count} entities / {r.edge_count} edges ({r.run_id})
                            </option>
                          ))}
                        </select>
                        <span className="badge">Detector: {runResults.run.detector_model}</span>
                        {runResults.run.is_grayscale_ir && <span className="badge">Night / IR Grayscale</span>}
                      </div>
                      <button className="ghost" onClick={() => setFlowStep(1)}>+ Analyze Another Video</button>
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
                <select value={activeRunId} onChange={(e) => void loadRunResults(e.target.value)}>
                  {runs.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.source_name} ({r.run_id})
                    </option>
                  ))}
                </select>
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
