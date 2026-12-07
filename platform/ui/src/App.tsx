import React, { useEffect, useMemo, useRef, useState } from "react";
import NetworkGraphClone, { GraphEdge, GraphNode } from "./components/NetworkGraphClone";

type MainTab = "analyze" | "graph" | "query" | "adv-catalog" | "adv-sankey" | "adv-cameras";
type FlowStep = 1 | 2 | 3;

interface AlertRecord {
  alert_id: string;
  feed_id: string;
  agent_id: string;
  event_type: string;
  severity: string;
  claim_kind: string;
  event_count: number;
  peak_confidence: number;
  first_seen_at: string;
  last_seen_at: string;
  clip_uri: string;
  clip_url?: string;
  frame_offset_ms: number;
  status: string;
  verification_status?: string;
  summary: string;
}

interface FeedConfig {
  feed_id: string;
  site_id: string;
  name: string;
  source_type: string;
  source_uri: string;
  feed_type: string;
  feed_type_confidence: number;
  target_fps: number;
  status: string;
}

interface AvailableVideo {
  label: string;
  path: string;
  kind: string;
  size_bytes: number;
}

interface FeedResults {
  feed: FeedConfig;
  annotated_clip_uri: string;
  annotated_clip_url: string;
  raw_clip_uri: string;
  alerts: AlertRecord[];
  events_count: number;
  active_detector_model: string;
  vlm_status: { mode: string; model_id: string; reason?: string };
}

interface CapabilitySkill {
  skill_id: string;
  display_name: string;
  description: string;
  supported_industries: string[];
  active_feed_count: number;
  agents: { agent_id: string; required: boolean; role: string; maturity?: string; enabled_by_default?: boolean }[];
}

interface NLQueryResult {
  question: string;
  answer: string;
  detections: { event_id: string; feed_id: string; event_type: string; severity: string; timestamp: string; clip_url: string }[];
  predictions: { event_id: string; feed_id: string; event_type: string; severity: string; timestamp: string; clip_url: string }[];
  graph_edges: GraphEdge[];
}

interface SankeyData {
  nodes: { id: string; label: string; column: number; maturity?: string }[];
  links: { source: string; target: string; value: number }[];
  maturity_counts?: Record<string, number>;
  reuse_summary: {
    agent_id: string;
    category_id: string;
    tier: number;
    maturity?: string;
    enabled_by_default?: boolean;
    industry_count: number;
    industries: string[];
  }[];
}

const PLAIN_EVENT_NAMES: Record<string, string> = {
  person_detected: "Person Spotted",
  vehicle_detected: "Vehicle Spotted",
  zone_intrusion: "Restricted Zone Entry",
  near_miss: "Close Vehicle-Person Proximity",
  fire_detected: "Fire / Smoke Cue",
  person_fall: "Possible Fall Posture",
  ppe_violation: "Safety Vest / Helmet Missing",
  abandoned_object: "Unattended Object",
  incident_unverified: "Incident Check (Unverified)",
  incident_verified: "Incident Confirmed",
};

function plainEventTitle(evType: string): string {
  return PLAIN_EVENT_NAMES[evType] || evType.replace(/_/g, " ");
}

export default function App() {
  const [tab, setTab] = useState<MainTab>("analyze");
  const [flowStep, setFlowStep] = useState<FlowStep>(1);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [advOpen, setAdvOpen] = useState(false);

  // Auth state
  const [authToken, setAuthToken] = useState(() => localStorage.getItem("argus_token") || "");
  const [refreshToken, setRefreshToken] = useState(() => localStorage.getItem("argus_refresh_token") || "");
  const [authUser, setAuthUser] = useState(() => localStorage.getItem("argus_user") || "");
  const [authRole, setAuthRole] = useState(() => localStorage.getItem("argus_role") || "");
  const [authInitialized, setAuthInitialized] = useState<boolean | null>(null);
  const [authUsernameInput, setAuthUsernameInput] = useState("");
  const [authPasswordInput, setAuthPasswordInput] = useState("");
  const [authError, setAuthError] = useState("");

  // System & Graph state
  const [vlmStatus, setVlmStatus] = useState<{ mode: string; model_id: string; fallback_active?: boolean; reason?: string } | null>(null);
  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [communities, setCommunities] = useState<{ community_id: number; size: number }[]>([]);
  const [alerts, setAlerts] = useState<AlertRecord[]>([]);
  const [feeds, setFeeds] = useState<FeedConfig[]>([]);
  const [availableVideos, setAvailableVideos] = useState<AvailableVideo[]>([]);
  const [skills, setSkills] = useState<CapabilitySkill[]>([]);
  const [sankey, setSankey] = useState<SankeyData | null>(null);

  // Step 1: Upload / Choose Video
  const [selectedVideoPath, setSelectedVideoPath] = useState("");
  const [cameraName, setCameraName] = useState("Camera 1");
  const [targetFps, setTargetFps] = useState(2);
  const [enableDefaultZone, setEnableDefaultZone] = useState(true);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [analyzeError, setAnalyzeError] = useState("");

  // Step 2: Job Progress
  const [jobState, setJobState] = useState<{
    job_id: string;
    feed_id: string;
    status: string;
    stage: string;
    progress_pct: number;
    message: string;
    error?: string;
  } | null>(null);

  // Step 3: Results (Annotated Video + Synced Alerts + Graph)
  const [activeFeedId, setActiveFeedId] = useState("");
  const [feedResults, setFeedResults] = useState<FeedResults | null>(null);
  const [videoTimeSec, setVideoTimeSec] = useState(0);
  const resultsVideoRef = useRef<HTMLVideoElement | null>(null);

  // NL Query
  const [question, setQuestion] = useState("Where were people or vehicles detected?");
  const [nlResult, setNlResult] = useState<NLQueryResult | null>(null);

  // Advanced manual camera add
  const [advFeedId, setAdvFeedId] = useState("cam-01");
  const [advFeedName, setAdvFeedName] = useState("Loading Dock Cam");
  const [advSourceUri, setAdvSourceUri] = useState("");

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

  async function loadAll(preferredFeedId?: string) {
    if (!authToken) return;
    const [gResp, aResp, fResp, sResp, kResp, vResp, avResp] = await Promise.all([
      fetch("/api/v1/graph/subgraph?limit=400", { headers: authHeaders }),
      fetch("/api/v1/alerts", { headers: authHeaders }),
      fetch("/api/v1/feeds", { headers: authHeaders }),
      fetch("/api/v1/catalog/capability-skills", { headers: authHeaders }),
      fetch("/api/v1/catalog/sankey", { headers: authHeaders }),
      fetch("/api/v1/vlm/status", { headers: authHeaders }),
      fetch("/api/v1/videos/available", { headers: authHeaders }),
    ]);
    if (gResp.status === 401) {
      await signOut();
      return;
    }
    if (gResp.ok) {
      const g = await gResp.json();
      setNodes(g.nodes || []);
      setEdges(g.edges || []);
      setCommunities(g.communities || []);
    }
    if (aResp.ok) setAlerts(await aResp.json());
    if (fResp.ok) {
      const fList: FeedConfig[] = await fResp.json();
      setFeeds(fList);
      const targetFid = preferredFeedId || activeFeedId || fList[0]?.feed_id || "";
      if (targetFid) {
        setActiveFeedId(targetFid);
        const rResp = await fetch(`/api/v1/feeds/${encodeURIComponent(targetFid)}/results`, { headers: authHeaders });
        if (rResp.ok) setFeedResults(await rResp.json());
      }
    }
    if (sResp.ok) setSkills(await sResp.json());
    if (kResp.ok) setSankey(await kResp.json());
    if (vResp.ok) setVlmStatus(await vResp.json());
    if (avResp.ok) {
      const vids: AvailableVideo[] = await avResp.json();
      setAvailableVideos(vids);
      if (!selectedVideoPath && vids.length > 0) {
        setSelectedVideoPath(vids[0].path);
      }
    }
  }

  useEffect(() => {
    void loadAll();
  }, [authToken]);

  // Poll job progress when Step 2 is running
  useEffect(() => {
    if (!jobState || jobState.status !== "running" || !authToken) return;
    const timer = setInterval(async () => {
      const resp = await fetch(`/api/v1/jobs/${encodeURIComponent(jobState.job_id)}`, { headers: authHeaders });
      if (!resp.ok) return;
      const data = await resp.json();
      setJobState(data);
      if (data.status === "done") {
        clearInterval(timer);
        await loadAll(data.feed_id);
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
    const zones = enableDefaultZone
      ? [
          {
            zone_id: `${feedId}-monitored-zone`,
            name: `${cameraName || "Camera"} Monitored Area`,
            zone_type: "restricted",
            polygon_norm: [
              [0.25, 0.25],
              [0.75, 0.25],
              [0.75, 0.85],
              [0.25, 0.85],
            ],
          },
        ]
      : [];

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
        zones,
      }),
    });
    const body = await resp.json();
    if (!resp.ok) {
      setAnalyzeError(body.detail || "Could not start analysis");
      return;
    }
    setJobState({
      job_id: body.job_id,
      feed_id: feedId,
      status: "running",
      stage: "queued",
      progress_pct: 5,
      message: "Starting video analysis...",
    });
    setFlowStep(2);
  }

  function jumpVideoToMs(offsetMs: number) {
    const vid = resultsVideoRef.current;
    if (!vid) return;
    const sec = Math.max(0, offsetMs / 1000);
    vid.currentTime = sec;
    void vid.play().catch(() => {});
  }

  async function selectResultFeed(fid: string) {
    setActiveFeedId(fid);
    const resp = await fetch(`/api/v1/feeds/${encodeURIComponent(fid)}/results`, { headers: authHeaders });
    if (resp.ok) setFeedResults(await resp.json());
  }

  async function sendAlertFeedback(alertId: string, status: string) {
    await fetch(`/api/v1/alerts/${alertId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders },
      body: JSON.stringify({ status }),
    });
    await loadAll(activeFeedId);
  }

  async function runNLQuery(e: React.FormEvent) {
    e.preventDefault();
    const resp = await fetch("/api/v1/query/nl", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders },
      body: JSON.stringify({ question }),
    });
    if (resp.ok) setNlResult(await resp.json());
  }

  async function submitManualFeed(e: React.FormEvent) {
    e.preventDefault();
    await fetch("/api/v1/feeds", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders },
      body: JSON.stringify({
        feed_id: advFeedId,
        site_id: "site-local-01",
        name: advFeedName,
        source_type: "file",
        source_uri: advSourceUri,
        target_fps: 2,
      }),
    });
    await loadAll(advFeedId);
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

  const isMockVlm = !vlmStatus || vlmStatus.mode === "mock";

  return (
    <div>
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand-row">
          <div className="brand-mark">A</div>
          <span className="brand">ARGUS VIDEO INTELLIGENCE</span>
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

          <div style={{ position: "relative" }}>
            <button
              className={`tab ${tab.startsWith("adv-") ? "active" : ""}`}
              onClick={() => setAdvOpen((o) => !o)}
            >
              Advanced ▾
            </button>
            {advOpen && (
              <div
                className="card"
                style={{
                  position: "absolute",
                  right: 0,
                  top: "110%",
                  width: 240,
                  padding: 6,
                  zIndex: 40,
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <button
                  className="ghost"
                  style={{ textAlign: "left" }}
                  onClick={() => {
                    setTab("adv-cameras");
                    setAdvOpen(false);
                  }}
                >
                  Cameras &amp; System Status
                </button>
                <button
                  className="ghost"
                  style={{ textAlign: "left" }}
                  onClick={() => {
                    setTab("adv-catalog");
                    setAdvOpen(false);
                  }}
                >
                  Agents &amp; Skill Catalog
                </button>
                <button
                  className="ghost"
                  style={{ textAlign: "left" }}
                  onClick={() => {
                    setTab("adv-sankey");
                    setAdvOpen(false);
                  }}
                >
                  Cross-Industry Reuse
                </button>
              </div>
            )}
          </div>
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

      {/* Honest VLM Status Banner */}
      <div className={`vlm-banner ${isMockVlm ? "mock" : "real"}`} data-testid="vlm-status-pill">
        <span>
          {isMockVlm
            ? "VLM: mock — Alerts are unverified (automatic vision verification is offline on this machine)."
            : `VLM: real (${vlmStatus?.model_id}) — Visual verification active locally.`}
        </span>
        {feeds.length > 0 && tab === "analyze" && flowStep !== 3 && (
          <button className="ghost" style={{ fontSize: 12 }} onClick={() => setFlowStep(3)}>
            View Latest Results ({feeds.length} video{feeds.length === 1 ? "" : "s"})
          </button>
        )}
      </div>

      <main className="container">
        {/* ==================== TAB 1: ANALYZE 3-STEP FLOW ==================== */}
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
                disabled={feeds.length === 0 && !feedResults}
                onClick={() => setFlowStep(3)}
              >
                3. Results (Video + Alerts + Graph)
              </button>
            </div>

            {flowStep === 1 && (
              <div className="card" style={{ maxWidth: 760 }}>
                <h2 style={{ margin: "0 0 6px 0" }}>Choose or Upload a Video</h2>
                <p className="help-hint">
                  Everything stays local on your computer. Argus detects people and vehicles on CPU, saves an annotated
                  video with boxes and track IDs, builds an alert timeline, and maps how objects relate.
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
                      placeholder="Full path to .mp4 / .avi video (e.g. evals/real_clips/vtest.avi)"
                      style={{ width: "100%" }}
                    />
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "1fr 180px", gap: 12 }}>
                    <label style={{ display: "block", fontSize: 12, color: "var(--muted)" }}>
                      Camera / Clip Name
                      <input
                        value={cameraName}
                        onChange={(e) => setCameraName(e.target.value)}
                        style={{ width: "100%", marginTop: 4 }}
                      />
                    </label>
                    <label style={{ display: "block", fontSize: 12, color: "var(--muted)" }}>
                      Analysis Speed
                      <select
                        value={targetFps}
                        onChange={(e) => setTargetFps(Number(e.target.value))}
                        style={{ width: "100%", marginTop: 4 }}
                      >
                        <option value={2}>Fast (2 frames/sec)</option>
                        <option value={5}>Detailed (5 frames/sec)</option>
                      </select>
                    </label>
                  </div>

                  <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
                    <input
                      type="checkbox"
                      checked={enableDefaultZone}
                      onChange={(e) => setEnableDefaultZone(e.target.checked)}
                    />
                    Flag people entering the center monitored area
                  </label>

                  {analyzeError && <div style={{ color: "var(--danger)", fontSize: 13 }}>{analyzeError}</div>}

                  <div style={{ display: "flex", gap: 10 }}>
                    <button className="primary" type="submit" disabled={uploadBusy}>
                      Analyze Video
                    </button>
                    {feeds.length > 0 && (
                      <button type="button" className="ghost" onClick={() => setFlowStep(3)}>
                        Jump to Previous Results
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
                {feeds.length === 0 ? (
                  <div className="empty-state">
                    <strong>No analyzed videos yet</strong>
                    <p className="help-hint">Upload or pick a video in Step 1 to see annotated playback, alerts, and the relationship graph.</p>
                    <button className="primary" onClick={() => setFlowStep(1)}>Go to Step 1</button>
                  </div>
                ) : (
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12, flexWrap: "wrap", gap: 10 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                        <strong style={{ fontSize: 14 }}>Analyzed Video:</strong>
                        <select
                          value={activeFeedId}
                          onChange={(e) => void selectResultFeed(e.target.value)}
                        >
                          {feeds.map((f) => (
                            <option key={f.feed_id} value={f.feed_id}>
                              {f.name} ({f.feed_id})
                            </option>
                          ))}
                        </select>
                        {feedResults && (
                          <span className="badge">
                            Detector: {feedResults.active_detector_model} · {feedResults.events_count} detections
                          </span>
                        )}
                      </div>
                      <button className="ghost" onClick={() => setFlowStep(1)}>+ Analyze Another Video</button>
                    </div>

                    <div className="results-grid">
                      {/* Left Side: Annotated Video + Synced Alerts */}
                      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                        <div className="card">
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                            <strong>Annotated Video Playback</strong>
                            <span style={{ fontSize: 12, color: "var(--muted)" }}>
                              Video time: {videoTimeSec.toFixed(1)}s
                            </span>
                          </div>
                          {feedResults?.annotated_clip_url ? (
                            <video
                              ref={resultsVideoRef}
                              data-testid="annotated-results-video"
                              controls
                              onTimeUpdate={(e) => setVideoTimeSec(e.currentTarget.currentTime)}
                              src={`${feedResults.annotated_clip_url}&token=${encodeURIComponent(authToken)}`}
                            />
                          ) : (
                            <div className="empty-state">Annotated playback clip is still encoding or unavailable.</div>
                          )}
                          <p className="help-hint" style={{ marginTop: 8, marginBottom: 0 }}>
                            Boxes, track IDs, and labels are drawn directly on the video. Click any alert below to jump straight to that moment.
                          </p>
                        </div>

                        <div className="card">
                          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                            <strong>Alerts ({feedResults?.alerts.length ?? 0})</strong>
                            {isMockVlm && <span className="badge unverified">unverified (mock VLM)</span>}
                          </div>
                          {!feedResults || feedResults.alerts.length === 0 ? (
                            <div className="empty-state" style={{ padding: 20 }}>
                              No alerts triggered for this video. You can still inspect every tracked person, vehicle, and connection in the graph on the right.
                            </div>
                          ) : (
                            <div className="alert-list">
                              {feedResults.alerts.map((a) => {
                                const sec = a.frame_offset_ms / 1000;
                                const isCurrent = Math.abs(videoTimeSec - sec) <= 2.5;
                                return (
                                  <div
                                    key={a.alert_id}
                                    data-testid="synced-alert-row"
                                    className={`alert-item ${isCurrent ? "synced" : ""}`}
                                    onClick={() => jumpVideoToMs(a.frame_offset_ms)}
                                  >
                                    <div>
                                      <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                                        <span className={`badge sev-${a.severity}`}>{a.severity}</span>
                                        <strong style={{ fontSize: 13 }}>{plainEventTitle(a.event_type)}</strong>
                                        <span className="badge">{sec.toFixed(1)}s</span>
                                        {a.verification_status && a.verification_status.includes("mock") && (
                                          <span className="badge unverified">{a.verification_status}</span>
                                        )}
                                      </div>
                                      <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 4 }}>{a.summary}</div>
                                    </div>
                                    <div style={{ display: "flex", gap: 4 }} onClick={(e) => e.stopPropagation()}>
                                      <button className="ghost" style={{ fontSize: 11, padding: "3px 7px" }} onClick={() => void sendAlertFeedback(a.alert_id, "acknowledged")}>
                                        Ack
                                      </button>
                                      <button className="ghost" style={{ fontSize: 11, padding: "3px 7px" }} onClick={() => void sendAlertFeedback(a.alert_id, "false_positive")}>
                                        Dismiss
                                      </button>
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Right Side: Interactive D3 Network Graph */}
                      <div>
                        <NetworkGraphClone
                          nodes={nodes}
                          edges={edges}
                          communities={communities}
                          authToken={authToken}
                          feeds={feeds}
                          compact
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
            <p className="help-hint">
              Explore every detected person, vehicle, zone, and incident and how they connect. Click a node to inspect direct connections, double-click to focus, or click any line to watch the video clip.
            </p>
            <NetworkGraphClone
              nodes={nodes}
              edges={edges}
              communities={communities}
              authToken={authToken}
              feeds={feeds}
            />
          </div>
        )}

        {/* ==================== TAB 3: ASK QUESTIONS (NL QUERY) ==================== */}
        {tab === "query" && (
          <div className="card">
            <h2 style={{ margin: "0 0 6px 0" }}>Ask Questions About Your Videos</h2>
            <p className="help-hint">
              Search across detected events and relationships in plain English. Results always cite the underlying video clips.
            </p>
            <form onSubmit={runNLQuery} style={{ display: "flex", gap: 8, marginBottom: 14 }}>
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                style={{ flex: 1 }}
                placeholder="Ask e.g. 'person detected' or 'restricted zone entry'..."
              />
              <button className="primary" type="submit">Ask</button>
            </form>

            {!nlResult ? (
              <div className="empty-state">Ask a question above to search analyzed detections and graph connections.</div>
            ) : (
              <div style={{ display: "grid", gap: 14 }}>
                <div className="card" style={{ background: "var(--panel-elev)" }}>
                  <strong>Summary</strong>
                  <p style={{ margin: "6px 0 0 0", fontSize: 13 }}>{nlResult.answer}</p>
                </div>
                <div>
                  <strong>Matching Detections ({nlResult.detections.length})</strong>
                  {nlResult.detections.length === 0 ? (
                    <div className="empty-state" style={{ marginTop: 8 }}>No matching detections found.</div>
                  ) : (
                    <table>
                      <thead>
                        <tr><th>Event</th><th>Severity</th><th>Camera</th><th>Time</th><th>Clip</th></tr>
                      </thead>
                      <tbody>
                        {nlResult.detections.map((d) => (
                          <tr key={d.event_id}>
                            <td>{plainEventTitle(d.event_type)}</td>
                            <td><span className={`badge sev-${d.severity}`}>{d.severity}</span></td>
                            <td>{d.feed_id}</td>
                            <td>{d.timestamp}</td>
                            <td>
                              <a href={`${d.clip_url}&token=${encodeURIComponent(authToken)}`} target="_blank" rel="noreferrer" style={{ color: "var(--gold)" }}>
                                Open Clip
                              </a>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* ==================== ADVANCED: CAMERAS & DIAGNOSTICS ==================== */}
        {tab === "adv-cameras" && (
          <div className="card">
            <h2 style={{ margin: "0 0 6px 0" }}>Cameras &amp; System Diagnostics (Advanced)</h2>
            <p className="help-hint">
              Register local video sources manually or inspect active camera feed statuses and alerts.
            </p>
            <form onSubmit={submitManualFeed} style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
              <input value={advFeedId} onChange={(e) => setAdvFeedId(e.target.value)} placeholder="Feed ID" />
              <input value={advFeedName} onChange={(e) => setAdvFeedName(e.target.value)} placeholder="Camera Name" />
              <input value={advSourceUri} onChange={(e) => setAdvSourceUri(e.target.value)} placeholder="Video path" style={{ minWidth: 260 }} />
              <button className="primary" type="submit">Add &amp; Process Feed</button>
            </form>
            {feeds.length === 0 ? (
              <div className="empty-state">No cameras configured yet.</div>
            ) : (
              <table>
                <thead>
                  <tr><th>Feed ID</th><th>Name</th><th>Source</th><th>Scene Type</th><th>Target FPS</th><th>Status</th><th>Action</th></tr>
                </thead>
                <tbody>
                  {feeds.map((f) => (
                    <tr key={f.feed_id}>
                      <td><code>{f.feed_id}</code></td>
                      <td>{f.name}</td>
                      <td>{f.source_uri}</td>
                      <td>{f.feed_type} ({f.feed_type_confidence})</td>
                      <td>{f.target_fps}</td>
                      <td>{f.status}</td>
                      <td>
                        <button className="ghost" onClick={() => { void selectResultFeed(f.feed_id); setTab("analyze"); setFlowStep(3); }}>
                          View Results
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            <h3 style={{ marginTop: 20 }}>All Alerts ({alerts.length})</h3>
            {alerts.length === 0 ? (
              <div className="empty-state">No alerts recorded yet.</div>
            ) : (
              <table>
                <thead>
                  <tr><th>Severity</th><th>Verification</th><th>Event</th><th>Camera</th><th>Count</th><th>Summary</th><th>Feedback</th></tr>
                </thead>
                <tbody>
                  {alerts.map((a) => (
                    <tr key={a.alert_id}>
                      <td><span className={`badge sev-${a.severity}`}>{a.severity}</span></td>
                      <td><span className={`badge ${a.verification_status?.includes("mock") ? "unverified" : ""}`}>{a.verification_status || "verified"}</span></td>
                      <td>{a.event_type}</td>
                      <td>{a.feed_id}</td>
                      <td>{a.event_count}</td>
                      <td>{a.summary}</td>
                      <td>
                        <button className="ghost" onClick={() => void sendAlertFeedback(a.alert_id, "acknowledged")}>Ack</button>{" "}
                        <button className="ghost" onClick={() => void sendAlertFeedback(a.alert_id, "false_positive")}>False Pos</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}

        {/* ==================== ADVANCED: AGENT & SKILL CATALOG ==================== */}
        {tab === "adv-catalog" && (
          <div className="card">
            <h2 style={{ margin: "0 0 6px 0" }}>Capability Skills &amp; Agent Catalog (Advanced)</h2>
            <p className="help-hint">
              Inspect bundled capability skills, underlying detection agents, and whether each agent is active by default or experimental.
            </p>
            {skills.length === 0 ? (
              <div className="empty-state">Catalog is empty or still loading.</div>
            ) : (
              <table>
                <thead>
                  <tr><th>Skill</th><th>Description</th><th>Industries</th><th>Agents</th><th>Active Feeds</th></tr>
                </thead>
                <tbody>
                  {skills.map((s) => (
                    <tr key={s.skill_id}>
                      <td><code>{s.skill_id}</code><br /><small>{s.display_name}</small></td>
                      <td>{s.description}</td>
                      <td>{s.supported_industries.join(", ")}</td>
                      <td>
                        {s.agents.map((a) => (
                          <div key={a.agent_id}>
                            <code>{a.agent_id}</code> ({a.role}) · {a.maturity || "experimental"}
                            {a.enabled_by_default === false ? " [disabled]" : ""}
                          </div>
                        ))}
                      </td>
                      <td>{s.active_feed_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}

        {/* ==================== ADVANCED: CROSS-INDUSTRY SANKEY ==================== */}
        {tab === "adv-sankey" && (
          <div className="card">
            <h2 style={{ margin: "0 0 6px 0" }}>Cross-Industry Agent Reuse (Advanced)</h2>
            <p className="help-hint">
              Shows how core detection agents are shared across multiple industries and lists all 60 catalog entries with maturity classification.
            </p>
            {!sankey ? (
              <div className="empty-state">Reuse summary is loading...</div>
            ) : (
              <div>
                {sankey.maturity_counts && (
                  <div style={{ display: "flex", gap: 10, marginBottom: 12, flexWrap: "wrap" }}>
                    <span className="badge">Real Detector: {sankey.maturity_counts.real_detector ?? 0}</span>
                    <span className="badge">VLM-Dependent: {sankey.maturity_counts.vlm_dependent ?? 0}</span>
                    <span className="badge">Experimental (off by default): {sankey.maturity_counts.experimental ?? 0}</span>
                  </div>
                )}
                <table>
                  <thead>
                    <tr><th>Agent ID</th><th>Category</th><th>Maturity</th><th>Industries Covered</th></tr>
                  </thead>
                  <tbody>
                    {sankey.reuse_summary.map((r) => (
                      <tr key={r.agent_id}>
                        <td><code>{r.agent_id}</code></td>
                        <td>{r.category_id}</td>
                        <td>{r.maturity || "experimental"}</td>
                        <td>{r.industry_count}: {r.industries.join(", ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
