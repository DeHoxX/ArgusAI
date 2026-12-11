import { useEffect, useRef, useState } from "react";

export interface ContextMapSummaryChip {
  kind: "concept" | "group";
  node_id: string;
  label: string;
  run_id?: string | null;
  count?: number | null;
  confidence_pct?: number | null;
  relabelled?: boolean;
  unidentified?: boolean;
  sensitive?: boolean;
}

export interface ContextMapSummaryItem {
  text: string;
  node_id?: string | null;
  run_id?: string | null;
  edge_id?: string | null;
  rel_type?: string | null;
  confidence_pct?: number | null;
  basis?: string | null;
  chips?: ContextMapSummaryChip[];
}

export interface ContextMapSummarySection {
  key: string;
  heading: string;
  items: ContextMapSummaryItem[];
}

export interface ContextMapSummaryPayload {
  context_map_id: string;
  name: string;
  status: string;
  invalidated_reason?: string;
  built_notice: string;
  similarity_notice: string;
  text: string;
  sections: ContextMapSummarySection[];
  based_on: {
    edge_count: number;
    total_edge_count: number;
    min_strength: number;
    min_strength_pct: number;
    include_possible: boolean;
    include_vlm: boolean;
    concept_filter: string[];
    run_filter: string[];
    line: string;
  };
}

export interface ContextMapSummaryCardProps {
  contextMapId: string;
  mapStatus?: string;
  minStrength: number;
  includePossible: boolean;
  includeVlm: boolean;
  conceptFilter: string;
  runFilter: string;
  onFocusNode: (nodeId: string) => void;
}

const STORAGE_KEY = "argus.cm.summaryOpen";

function readInitialOpen(): boolean {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === "false") return false;
  } catch {
    // Ignore storage access restrictions
  }
  return true;
}

export default function ContextMapSummaryCard({
  contextMapId,
  mapStatus,
  minStrength,
  includePossible,
  includeVlm,
  conceptFilter,
  runFilter,
  onFocusNode,
}: ContextMapSummaryCardProps) {
  const [open, setOpen] = useState<boolean>(readInitialOpen);
  const [summary, setSummary] = useState<ContextMapSummaryPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>("");
  const [copied, setCopied] = useState<boolean>(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, open ? "true" : "false");
    } catch {
      // Ignore storage access restrictions
    }
  }, [open]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!contextMapId) {
      setSummary(null);
      return;
    }
    const ctrl = new AbortController();
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError("");
      try {
        const qs = new URLSearchParams({
          min_strength: minStrength.toFixed(4),
          include_possible: includePossible ? "true" : "false",
          include_vlm: includeVlm ? "true" : "false",
          concept_filter: conceptFilter,
          run_filter: runFilter,
        });
        const resp = await fetch(
          `/api/v1/context-maps/${encodeURIComponent(contextMapId)}/summary?${qs.toString()}`,
          { signal: ctrl.signal }
        );
        if (!resp.ok) {
          let detail = `HTTP ${resp.status}`;
          try {
            const errBody = await resp.json();
            if (errBody?.detail) detail = String(errBody.detail);
          } catch {
            // Keep HTTP status fallback
          }
          setError(detail);
          return;
        }
        const data: ContextMapSummaryPayload = await resp.json();
        setSummary(data);
      } catch (err) {
        if ((err as { name?: string })?.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Could not load summary");
      } finally {
        setLoading(false);
      }
    }, 120);

    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [contextMapId, mapStatus, minStrength, includePossible, includeVlm, conceptFilter, runFilter]);

  async function handleCopyText() {
    if (!summary?.text) return;
    let ok = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(summary.text);
        ok = true;
      }
    } catch {
      ok = false;
    }
    if (!ok) {
      try {
        const ta = document.createElement("textarea");
        ta.value = summary.text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        document.body.appendChild(ta);
        ta.select();
        ok = document.execCommand("copy");
        document.body.removeChild(ta);
      } catch {
        ok = false;
      }
    }
    if (ok) {
      setCopied(true);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1600);
    }
  }

  return (
    <section
      className="cm-summary-card"
      data-testid="cm-summary-card"
      aria-label="Context Map Summary"
    >
      <div className="cm-summary-header">
        <div className="cm-summary-title-row">
          <button
            type="button"
            className="cm-summary-toggle-btn"
            data-testid="cm-summary-toggle"
            aria-expanded={open}
            onClick={() => setOpen((prev) => !prev)}
          >
            <span>{open ? "▾" : "▸"}</span>
            <strong>Summary</strong>
          </button>
          <span className="cm-summary-badge" data-testid="cm-summary-nomodel-badge">
            Built from map data, no model
          </span>
          <span className="cm-summary-sim-note" data-testid="cm-summary-sim-note">
            Confidence is similarity, not accuracy
          </span>
        </div>
        <div className="cm-summary-actions">
          {loading && <span className="cm-summary-loading">Updating...</span>}
          <button
            type="button"
            className="ng-pill-btn"
            data-testid="cm-summary-copy"
            disabled={!summary?.text}
            onClick={() => void handleCopyText()}
          >
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      </div>

      {open && (
        <div className="cm-summary-body" data-testid="cm-summary-body">
          {error ? (
            <div className="cm-summary-error" data-testid="cm-summary-error">
              Summary unavailable: {error}
            </div>
          ) : !summary ? (
            <div className="cm-summary-empty" data-testid="cm-summary-empty">
              {loading ? "Building deterministic summary from map data..." : "No summary data available."}
            </div>
          ) : (
            <>
              <div className="cm-summary-based-on" data-testid="cm-summary-based-on">
                {summary.based_on.line}
              </div>

              {summary.status === "outdated" && (
                <div className="cm-summary-outdated" data-testid="cm-summary-outdated">
                  <strong>Outdated map:</strong>{" "}
                  {summary.invalidated_reason || "One or more source videos were deleted."}
                </div>
              )}

              <div className="cm-summary-sections" data-testid="cm-summary-sections">
                {summary.sections.map((sec) => (
                  <div key={sec.key} className="cm-summary-section" data-testid={`cm-summary-section-${sec.key}`}>
                    <h4 className="cm-summary-sec-title">{sec.heading}</h4>
                    <ul className="cm-summary-list">
                      {sec.items.map((item, idx) => (
                        <li key={`${sec.key}-${idx}`} className="cm-summary-item">
                          <span className="cm-summary-item-text">{item.text}</span>
                          {item.chips && item.chips.length > 0 && (
                            <span className="cm-summary-chips">
                              {item.chips.map((chip, cidx) => (
                                <button
                                  key={`${chip.node_id}-${cidx}`}
                                  type="button"
                                  className={`cm-summary-chip ${chip.kind} ${chip.sensitive ? "sensitive" : ""}`}
                                  data-testid={`cm-summary-chip-${chip.kind}`}
                                  data-node-id={chip.node_id}
                                  onClick={() => onFocusNode(chip.node_id)}
                                  title={`Focus ${chip.label} in Context Map`}
                                >
                                  {chip.kind === "concept" ? "◆ " : "● "}
                                  {chip.label}
                                </button>
                              ))}
                            </span>
                          )}
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}
