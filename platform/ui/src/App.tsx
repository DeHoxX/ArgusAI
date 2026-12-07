import React, { useEffect, useRef, useState } from "react";
import cytoscape from "cytoscape";

type Tab = "graph" | "alerts" | "feeds" | "catalog" | "sankey" | "query";

interface GraphNode {
  node_id: string;
  node_kind: "Entity" | "Zone" | "Event";
  entity_type?: string;
  label: string;
  feed_id: string;
  confidence: number;
  source_agent: string;
}

interface GraphEdge {
  edge_id: string;
  src_id: string;
  dst_id: string;
  rel_type: string;
  relation: string;
  t_start: string;
  t_end: string;
  confidence: number;
  observed_or_inferred: "observed" | "inferred";
  basis_type: string;
  basis: string;
  source_system: string;
  clip_uri: string;
  frame_offset_ms: number;
}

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
  status: string;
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

interface CapabilitySkill {
  skill_id: string;
  display_name: string;
  description: string;
  supported_industries: string[];
  active_feed_count: number;
  agents: { agent_id: string; required: boolean; role: string; maturity?: string; enabled_by_default?: boolean }[];
  workflow: { mode: string; steps: Record<string, unknown>[] };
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

export default function App() {
  const [tab, setTab] = useState<Tab>("graph");
  const [feeds, setFeeds] = useState<FeedConfig[]>([]);
  const [alerts, setAlerts] = useState<AlertRecord[]>([]);
  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [skills, setSkills] = useState<CapabilitySkill[]>([]);
  const [sankey, setSankey] = useState<SankeyData | null>(null);
  const [vlmStatus, setVlmStatus] = useState<{ mode: string; model_id: string; fallback_active: boolean; reason?: string } | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [token, setToken] = useState<string>("");
  const [refreshToken, setRefreshToken] = useState<string>("");
  const [role, setRole] = useState<string>("");
  const [username, setUsername] = useState<string>("");
  const [authInitialized, setAuthInitialized] = useState<boolean>(true);
  const [authUsernameInput, setAuthUsernameInput] = useState<string>("");
  const [authPasswordInput, setAuthPasswordInput] = useState<string>("");
  const [authError, setAuthError] = useState<string>("");
  const [nlQuestion, setNlQuestion] = useState("near_miss or fire at dock");
  const [nlResult, setNlResult] = useState<NLQueryResult | null>(null);

  // Filters
  const [feedFilter, setFeedFilter] = useState<string>("");
  const [minConf, setMinConf] = useState<number>(0.5);
  const [windowMinutes, setWindowMinutes] = useState<number>(1440);

  // New feed form
  const [newFeedId, setNewFeedId] = useState("feed-dock-demo");
  const [newFeedName, setNewFeedName] = useState("Loading Dock Demo Cam");
  const [newSourceUri, setNewSourceUri] = useState("evals/fixtures/warehouse_demo.mp4");

  const cyContainerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);

  async function fetchAuthStatus(): Promise<boolean> {
    const res = await fetch("/api/v1/auth/status");
    if (!res.ok) return true;
    const st = await res.json();
    setAuthInitialized(Boolean(st.initialized));
    return Boolean(st.initialized);
  }

  async function ensureToken(): Promise<string> {
    if (token) return token;
    if (refreshToken) {
      const refRes = await fetch("/api/v1/auth/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: refreshToken })
      });
      if (refRes.ok) {
        const d = await refRes.json();
        setToken(d.access_token);
        setRefreshToken(d.refresh_token);
        setRole(d.role);
        setUsername(d.username);
        return d.access_token as string;
      }
    }
    return "";
  }

  async function handleAuthSubmit(e: React.FormEvent) {
    e.preventDefault();
    setAuthError("");
    const endpoint = authInitialized ? "/api/v1/auth/login" : "/api/v1/auth/bootstrap-admin";
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: authUsernameInput, password: authPasswordInput })
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setAuthError(String(err.detail || `Authentication failed (${res.status})`));
      return;
    }
    const data = await res.json();
    setToken(data.access_token);
    setRefreshToken(data.refresh_token || "");
    setRole(data.role);
    setUsername(data.username);
    setAuthInitialized(true);
    setAuthPasswordInput("");
    await loadAll(data.access_token as string);
  }

  async function handleLogout() {
    if (refreshToken) {
      await fetch("/api/v1/auth/logout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: refreshToken })
      });
    }
    setToken("");
    setRefreshToken("");
    setRole("");
    setUsername("");
    setNodes([]);
    setEdges([]);
    setAlerts([]);
    setFeeds([]);
  }

  async function loadAll(overrideToken?: string) {
    await fetchAuthStatus();
    const jwt = overrideToken || (await ensureToken());
    if (!jwt) return;
    const authHeaders: Record<string, string> = { Authorization: `Bearer ${jwt}` };
    const since = new Date(Date.now() - windowMinutes * 60_000).toISOString();
    const params = new URLSearchParams({ min_confidence: String(minConf), window_start: since });
    if (feedFilter) params.set("feed_id", feedFilter);

    const [fRes, aRes, gRes, sRes, skRes, vRes] = await Promise.all([
      fetch("/api/v1/feeds", { headers: authHeaders }),
      fetch("/api/v1/alerts", { headers: authHeaders }),
      fetch(`/api/v1/graph/subgraph?${params.toString()}`, { headers: authHeaders }),
      fetch("/api/v1/catalog/capability-skills", { headers: authHeaders }),
      fetch("/api/v1/catalog/sankey", { headers: authHeaders }),
      fetch("/api/v1/vlm/status", { headers: authHeaders })
    ]);
    if (fRes.ok) setFeeds(await fRes.json());
    if (aRes.ok) setAlerts(await aRes.json());
    if (gRes.ok) {
      const data = await gRes.json();
      setNodes(data.nodes || []);
      setEdges(data.edges || []);
    }
    if (sRes.ok) setSkills(await sRes.json());
    if (skRes.ok) setSankey(await skRes.json());
    if (vRes.ok) setVlmStatus(await vRes.json());
  }

  useEffect(() => {
    void loadAll();
  }, [feedFilter, minConf, windowMinutes]);

  useEffect(() => {
    if (tab !== "graph" || !cyContainerRef.current) return;

    const elements: cytoscape.ElementDefinition[] = [
      ...nodes.map((n) => ({
        data: {
          id: n.node_id,
          label: n.label,
          kind: n.node_kind,
          entityType: n.entity_type || n.node_kind
        }
      })),
      ...edges.map((e) => ({
        data: {
          id: e.edge_id,
          source: e.src_id,
          target: e.dst_id,
          label: e.rel_type,
          observedOrInferred: e.observed_or_inferred,
          raw: e
        }
      }))
    ];

    if (cyRef.current) {
      cyRef.current.destroy();
    }

    const cy = cytoscape({
      container: cyContainerRef.current,
      elements,
      style: [
        {
          selector: "node",
          style: {
            label: "data(label)",
            "font-size": "10px",
            color: "#e6edf7",
            "text-valign": "bottom",
            "background-color": "#38bdf8",
            width: 28,
            height: 28
          }
        },
        {
          selector: 'node[kind="Event"]',
          style: { "background-color": "#ef4444", shape: "diamond", width: 32, height: 32 }
        },
        {
          selector: 'node[kind="Zone"]',
          style: { "background-color": "#64748b", shape: "round-rectangle" }
        },
        {
          selector: 'node[entityType="forklift"]',
          style: { "background-color": "#f59e0b" }
        },
        {
          selector: "edge",
          style: {
            label: "data(label)",
            "font-size": "9px",
            color: "#93a4bd",
            width: 2,
            "line-color": "#38bdf8",
            "target-arrow-color": "#38bdf8",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier"
          }
        },
        {
          selector: 'edge[observedOrInferred="inferred"]',
          style: { "line-style": "dashed", "line-color": "#f59e0b", "target-arrow-color": "#f59e0b" }
        }
      ],
      layout: { name: "cose", animate: false }
    });

    cy.on("tap", "edge", (evt) => {
      const raw = evt.target.data("raw") as GraphEdge;
      setSelectedEdge(raw);
    });

    cyRef.current = cy;
    (window as unknown as { __argusCy?: cytoscape.Core }).__argusCy = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [tab, nodes, edges]);

  async function submitFeed(e: React.FormEvent) {
    e.preventDefault();
    const jwt = await ensureToken();
    await fetch("/api/v1/feeds", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${jwt}` },
      body: JSON.stringify({
        feed_id: newFeedId,
        name: newFeedName,
        source_type: "file",
        source_uri: newSourceUri,
        process_now: true
      })
    });
    await loadAll();
  }

  async function sendAlertFeedback(alertId: string, status: "acknowledged" | "false_positive") {
    const jwt = await ensureToken();
    await fetch(`/api/v1/alerts/${alertId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${jwt}` },
      body: JSON.stringify({ status })
    });
    await loadAll();
  }

  async function runNlQuery(e: React.FormEvent) {
    e.preventDefault();
    const jwt = await ensureToken();
    const res = await fetch("/api/v1/query/nl", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${jwt}` },
      body: JSON.stringify({ question: nlQuestion })
    });
    if (res.ok) setNlResult(await res.json());
  }

  return (
    <div>
      <header className="topbar">
        <div className="brand">
          ARGUS · Video Intelligence{" "}
          <span
            data-testid="vlm-status-badge"
            title={vlmStatus?.reason || "VLM provider status"}
            style={{
              marginLeft: 10,
              padding: "2px 8px",
              borderRadius: 999,
              fontSize: 12,
              background: vlmStatus?.mode === "real" ? "#065f46" : "#78350f",
              color: vlmStatus?.mode === "real" ? "#a7f3d0" : "#fde68a",
              border: "1px solid currentColor"
            }}
          >
            VLM: {vlmStatus?.mode || "mock"}
            {vlmStatus?.mode === "real" ? ` (${vlmStatus.model_id})` : ""}
          </span>
        </div>
        <div className="tabs">
          {token && (
            <span style={{ fontSize: 12, marginRight: 8, opacity: 0.9 }}>
              {username} ({role}){" "}
              <button onClick={() => void handleLogout()} style={{ marginLeft: 4 }}>
                Sign Out
              </button>
            </span>
          )}
          <button className={`tab ${tab === "graph" ? "active" : ""}`} onClick={() => setTab("graph")}>
            Graph Explorer ({edges.length})
          </button>
          <button className={`tab ${tab === "alerts" ? "active" : ""}`} onClick={() => setTab("alerts")}>
            Live Alerts ({alerts.length})
          </button>
          <button className={`tab ${tab === "feeds" ? "active" : ""}`} onClick={() => setTab("feeds")}>
            Feeds ({feeds.length})
          </button>
          <button className={`tab ${tab === "catalog" ? "active" : ""}`} onClick={() => setTab("catalog")}>
            Capability Skills ({skills.length})
          </button>
          <button className={`tab ${tab === "sankey" ? "active" : ""}`} onClick={() => setTab("sankey")}>
            Sankey Reuse
          </button>
          <button className={`tab ${tab === "query" ? "active" : ""}`} onClick={() => setTab("query")}>
            NL Query
          </button>
        </div>
      </header>

      <main className="container">
        {!token && (
          <section className="inspector" style={{ maxWidth: 420, margin: "24px auto" }}>
            <h2>{authInitialized ? "Sign In to Argus" : "First-Run Admin Setup"}</h2>
            <p style={{ fontSize: 13, opacity: 0.8 }}>
              {authInitialized
                ? "Enter your local Argus account credentials (Argon2id verified)."
                : "Create the initial administrator account (or run scripts/init_admin.py). No default passwords exist."}
            </p>
            <form onSubmit={(e) => void handleAuthSubmit(e)} style={{ display: "grid", gap: 10 }}>
              <input
                data-testid="auth-username"
                value={authUsernameInput}
                onChange={(e) => setAuthUsernameInput(e.target.value)}
                placeholder="Username (min 2 chars)"
                required
              />
              <input
                data-testid="auth-password"
                type="password"
                value={authPasswordInput}
                onChange={(e) => setAuthPasswordInput(e.target.value)}
                placeholder={authInitialized ? "Password" : "Password (min 8 chars)"}
                required
              />
              {authError && <div style={{ color: "#f87171", fontSize: 13 }}>{authError}</div>}
              <button className="primary" type="submit" data-testid="auth-submit">
                {authInitialized ? "Sign In" : "Create Admin"}
              </button>
            </form>
          </section>
        )}
        {token && tab === "graph" && (
          <>
            <div className="filters">
              <label>
                Camera Feed
                <select value={feedFilter} onChange={(e) => setFeedFilter(e.target.value)}>
                  <option value="">All Feeds</option>
                  {feeds.map((f) => (
                    <option key={f.feed_id} value={f.feed_id}>
                      {f.name} ({f.feed_id})
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Time Window
                <select value={windowMinutes} onChange={(e) => setWindowMinutes(Number(e.target.value))}>
                  <option value={15}>Last 15 min</option>
                  <option value={60}>Last 1 hour</option>
                  <option value={1440}>Last 24 hours</option>
                  <option value={10080}>Last 7 days</option>
                </select>
              </label>
              <label>
                Min Confidence: {minConf.toFixed(2)}
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={minConf}
                  onChange={(e) => setMinConf(Number(e.target.value))}
                />
              </label>
              <button onClick={() => void loadAll()}>Refresh</button>
            </div>

            <div className="graph-layout">
              <div ref={cyContainerRef} className="graph-canvas" />
              <aside className="inspector">
                <h3>Edge Evidence Inspector</h3>
                {!selectedEdge ? (
                  <p style={{ color: "var(--muted)", fontSize: 13 }}>
                    Click any edge in the graph to inspect its system-generated basis, timestamps, and evidence clip.
                  </p>
                ) : (
                  <div style={{ fontSize: 13, display: "grid", gap: 8 }}>
                    <div>
                      <span className={`badge ${selectedEdge.observed_or_inferred}`}>
                        {selectedEdge.observed_or_inferred}
                      </span>{" "}
                      <code>{selectedEdge.basis_type}</code>
                    </div>
                    <div>
                      <strong>Relation:</strong> {selectedEdge.src_id} → <strong>{selectedEdge.rel_type}</strong> →{" "}
                      {selectedEdge.dst_id}
                    </div>
                    <div>
                      <strong>Basis:</strong> <code>{selectedEdge.basis}</code>
                    </div>
                    <div>
                      <strong>Source System:</strong> {selectedEdge.source_system}
                    </div>
                    <div>
                      <strong>Window:</strong> {selectedEdge.t_start} — {selectedEdge.t_end}
                    </div>
                    <div>
                      <strong>Confidence:</strong> {selectedEdge.confidence}
                    </div>
                    <div>
                      <strong>Evidence Clip:</strong>
                      <video
                        key={selectedEdge.clip_uri}
                        controls
                        src={`/api/v1/evidence/clips?uri=${encodeURIComponent(selectedEdge.clip_uri)}&token=${encodeURIComponent(token)}`}
                      />
                    </div>
                  </div>
                )}
              </aside>
            </div>
          </>
        )}

        {tab === "alerts" && (
          <table>
            <thead>
              <tr>
                <th>Severity</th>
                <th>Claim</th>
                <th>Feed</th>
                <th>Agent / Event</th>
                <th>Summary</th>
                <th>Count</th>
                <th>Clip</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {alerts.map((a) => (
                <tr key={a.alert_id}>
                  <td>
                    <span className={`badge ${a.severity}`}>{a.severity}</span>
                  </td>
                  <td>{a.claim_kind}</td>
                  <td>{a.feed_id}</td>
                  <td>
                    {a.agent_id}
                    <br />
                    <code>{a.event_type}</code>
                  </td>
                  <td>{a.summary}</td>
                  <td>{a.event_count}</td>
                  <td>
                    <a
                      href={`/api/v1/evidence/clips?uri=${encodeURIComponent(a.clip_uri)}`}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Play MP4
                    </a>
                  </td>
                  <td>
                    <button onClick={() => void sendAlertFeedback(a.alert_id, "acknowledged")}>Ack</button>{" "}
                    <button onClick={() => void sendAlertFeedback(a.alert_id, "false_positive")}>False Pos</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {tab === "feeds" && (
          <div style={{ display: "grid", gap: 16 }}>
            <form className="filters" onSubmit={(e) => void submitFeed(e)}>
              <input value={newFeedId} onChange={(e) => setNewFeedId(e.target.value)} placeholder="Feed ID" />
              <input value={newFeedName} onChange={(e) => setNewFeedName(e.target.value)} placeholder="Feed Name" />
              <input
                value={newSourceUri}
                onChange={(e) => setNewSourceUri(e.target.value)}
                placeholder="Video path"
                style={{ minWidth: 260 }}
              />
              <button className="primary" type="submit">
                Add &amp; Process Feed
              </button>
            </form>
            <table>
              <thead>
                <tr>
                  <th>Feed ID</th>
                  <th>Name</th>
                  <th>Source</th>
                  <th>Feed Type</th>
                  <th>Target FPS</th>
                  <th>Status</th>
                </tr>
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
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {tab === "catalog" && (
          <table>
            <thead>
              <tr>
                <th>Skill</th>
                <th>Description</th>
                <th>Supported Industries</th>
                <th>Workflow DAG Agents</th>
                <th>Active Feeds</th>
              </tr>
            </thead>
            <tbody>
              {skills.map((s) => (
                <tr key={s.skill_id}>
                  <td>
                    <strong>{s.display_name}</strong>
                    <br />
                    <code>{s.skill_id}</code>
                  </td>
                  <td>{s.description}</td>
                  <td>{s.supported_industries.join(", ")}</td>
                  <td>
                    {s.agents.map((a) => `${a.agent_id} [${a.maturity || "experimental"}${a.enabled_by_default === false ? ", disabled" : ""}]`).join(", ")}
                  </td>
                  <td>{s.active_feed_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {tab === "sankey" && sankey && (
          <div style={{ display: "grid", gap: 14 }}>
            <div className="inspector" style={{ overflowX: "auto" }}>
              <h3>
                Cross-Industry Agent Reuse Flow (Industries → Categories → Top Reused Agents)
                {sankey.maturity_counts && (
                  <span style={{ fontSize: 12, marginLeft: 12, opacity: 0.85 }}>
                    [real_detector: {sankey.maturity_counts.real_detector || 0} | vlm_dependent:{" "}
                    {sankey.maturity_counts.vlm_dependent || 0} | experimental (disabled default):{" "}
                    {sankey.maturity_counts.experimental || 0}]
                  </span>
                )}
              </h3>
              {(() => {
                const cols = [0, 1, 2].map((c) => sankey.nodes.filter((n) => n.column === c));
                const pos: Record<string, { x: number; y: number }> = {};
                cols.forEach((list, cIdx) => {
                  const x = 40 + cIdx * 360;
                  list.forEach((n, idx) => {
                    pos[n.id] = { x, y: 30 + idx * 32 };
                  });
                });
                const svgHeight = Math.max(...cols.map((c) => c.length * 32 + 50), 320);
                return (
                  <svg width={980} height={svgHeight} style={{ display: "block" }}>
                    {sankey.links.map((l, idx) => {
                      const s = pos[l.source];
                      const t = pos[l.target];
                      if (!s || !t) return null;
                      const x1 = s.x + 180;
                      const y1 = s.y + 11;
                      const x2 = t.x;
                      const y2 = t.y + 11;
                      const mx = (x1 + x2) / 2;
                      return (
                        <path
                          key={idx}
                          d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                          fill="none"
                          stroke="rgba(56, 189, 248, 0.28)"
                          strokeWidth={Math.min(8, Math.max(1.5, l.value))}
                        />
                      );
                    })}
                    {sankey.nodes.map((n) => {
                      const p = pos[n.id];
                      if (!p) return null;
                      return (
                        <g key={n.id}>
                          <rect x={p.x} y={p.y} width={180} height={22} rx={4} fill="#1e293b" stroke="#38bdf8" />
                          <text x={p.x + 8} y={p.y + 15} fill="#e6edf7" fontSize="11">
                            {n.label}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                );
              })()}
            </div>
            <table>
              <thead>
                <tr>
                  <th>Agent ID</th>
                  <th>Category</th>
                  <th>Maturity</th>
                  <th>Default</th>
                  <th>Tier</th>
                  <th>Reuse Count</th>
                  <th>Supported Industries</th>
                </tr>
              </thead>
              <tbody>
                {sankey.reuse_summary.map((r) => (
                  <tr key={r.agent_id}>
                    <td><code>{r.agent_id}</code></td>
                    <td>{r.category_id}</td>
                    <td><code>{r.maturity || "experimental"}</code></td>
                    <td>{r.enabled_by_default === false ? "disabled" : "enabled"}</td>
                    <td>T{r.tier}</td>
                    <td>{r.industry_count}</td>
                    <td>{r.industries.join(", ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "query" && (
          <div style={{ display: "grid", gap: 14 }}>
            <form className="filters" onSubmit={(e) => void runNlQuery(e)}>
              <input
                value={nlQuestion}
                onChange={(e) => setNlQuestion(e.target.value)}
                style={{ flex: 1, minWidth: 320 }}
                placeholder="Ask about events, zones, or relationships..."
              />
              <button className="primary" type="submit">Ask Argus</button>
            </form>
            {nlResult && (
              <div className="inspector">
                <p><strong>Answer:</strong> {nlResult.answer}</p>
                <h4>Observed Detections ({nlResult.detections.length})</h4>
                <ul>
                  {nlResult.detections.map((d) => (
                    <li key={d.event_id}>
                      <span className="badge observed">DETECTION</span> <code>{d.event_type}</code> on {d.feed_id} ({d.timestamp}) —{" "}
                      <a href={d.clip_url} target="_blank" rel="noreferrer">Clip</a>
                    </li>
                  ))}
                </ul>
                {nlResult.predictions.length > 0 && (
                  <>
                    <h4>Predictions — Unverified Forecasts ({nlResult.predictions.length})</h4>
                    <ul>
                      {nlResult.predictions.map((p) => (
                        <li key={p.event_id}>
                          <span className="badge inferred">PREDICTION</span> <code>{p.event_type}</code> on {p.feed_id} —{" "}
                          <a href={p.clip_url} target="_blank" rel="noreferrer">Clip</a>
                        </li>
                      ))}
                    </ul>
                  </>
                )}
                <h4>Cited Graph Edges ({nlResult.graph_edges.length})</h4>
                <ul>
                  {nlResult.graph_edges.map((ge) => (
                    <li key={ge.edge_id}>
                      {ge.src_id} —[<code>{ge.rel_type}</code>]→ {ge.dst_id} (basis: <code>{ge.basis}</code>)
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
