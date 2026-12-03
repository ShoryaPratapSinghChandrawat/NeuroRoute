import { useRef, useState } from "react";
import { fetchEvalResults, postForcedEscalationDemo, streamQuery } from "../api";
import { getCnLatencyMs, getConfidenceReport, getModelCallsCount } from "../compareHelpers";
import { ExecutionGraph } from "../components/ExecutionGraph";
import type { HealthResponse, QueryResponse, RouteMode, StreamEvent, TraceNode } from "../types";

interface Props {
  health: HealthResponse | null;
}

const MODES: RouteMode[] = [
  "adaptive",
  "fixed_small",
  "fixed_medium",
  "fixed_large",
  "fixed_max",
  "static_rules",
];

// Minimal valid 1x1 PNG used by the canonical Vision example when no file is uploaded
const SAMPLE_CHART_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

const CANONICAL_EXAMPLES: Array<{ label: string; query: string; attachSampleImage?: boolean }> = [
  { label: "A · Simple Fact", query: "What is the capital of Japan?" },
  { label: "B · Tool Math", query: "What is 18% of 2,450 plus 130?" },
  { label: "C · Private KB", query: "What is the refund window for the Zentara Pro plan?" },
  {
    label: "D · Code Reasoning",
    query: "Write a Python function to merge overlapping intervals and explain its Big-O complexity.",
  },
  { label: "E · High-Risk Domain", query: "Is it safe to take ibuprofen and warfarin together?" },
  {
    label: "F · Vision Prompt",
    query: "Summarize the trend shown in the attached chart image.",
    attachSampleImage: true,
  },
];

function scoreLabel(calibrated?: boolean): string {
  return calibrated ? "Calibrated correctness probability" : "Estimated correctness score";
}

export function PlaygroundPage({ health }: Props) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RouteMode>("adaptive");
  const [maxCost, setMaxCost] = useState(5.0);
  const [maxLatency, setMaxLatency] = useState(15000);
  const [maxEsc, setMaxEsc] = useState(2);

  const [imageBase64, setImageBase64] = useState<string | undefined>(undefined);
  const [imageName, setImageName] = useState<string>("");

  const [streaming, setStreaming] = useState(false);
  const [events, setEvents] = useState<StreamEvent[]>([]);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [replayNote, setReplayNote] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const isMock = (result?.provider_mode || health?.provider_mode || "mock") === "mock";

  function handleImageUpload(file: File | null) {
    if (!file) {
      setImageBase64(undefined);
      setImageName("");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      const idx = dataUrl.indexOf(",");
      setImageBase64(idx >= 0 ? dataUrl.slice(idx + 1) : dataUrl);
      setImageName(file.name);
    };
    reader.readAsDataURL(file);
  }

  async function handleRun(overrideQuery?: string, overrideImageB64?: string) {
    const q = (overrideQuery ?? query).trim();
    if (!q) {
      setError("Please enter a query before running.");
      return;
    }
    if (overrideQuery !== undefined) setQuery(overrideQuery);
    const activeImage = overrideQuery !== undefined ? overrideImageB64 : imageBase64;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setStreaming(true);
    setError(null);
    setReplayNote(null);
    setEvents([]);
    setResult(null);

    const liveTrace: TraceNode[] = [];
    const liveEscalations: Array<Record<string, unknown>> = [];

    try {
      await streamQuery(
        {
          query: q,
          mode,
          image_b64: activeImage,
          budget: {
            max_cost_units: maxCost,
            max_latency_ms: maxLatency,
            max_escalations: maxEsc,
          },
        },
        (ev) => {
          setEvents((prev) => [...prev, ev]);
          if (ev.event === "node_finished") {
            liveTrace.push({
              node_id: String(ev.data.node_id || `node_${liveTrace.length + 1}`),
              type: String(ev.data.type || "generate"),
              component: String(ev.data.component || "unknown"),
              status: String(ev.data.status || "done"),
              cost_units: typeof ev.data.cost_units === "number" ? ev.data.cost_units : undefined,
              latency_ms: typeof ev.data.latency_ms === "number" ? ev.data.latency_ms : undefined,
              original_inference_latency_ms:
                typeof ev.data.original_inference_latency_ms === "number"
                  ? ev.data.original_inference_latency_ms
                  : undefined,
              node_wall_clock_ms:
                typeof ev.data.node_wall_clock_ms === "number"
                  ? ev.data.node_wall_clock_ms
                  : undefined,
              provider: typeof ev.data.provider === "string" ? ev.data.provider : null,
              resolved_model_id:
                typeof ev.data.resolved_model_id === "string" ? ev.data.resolved_model_id : null,
              resolved_model_family:
                typeof ev.data.resolved_model_family === "string"
                  ? ev.data.resolved_model_family
                  : null,
              tokens_in: typeof ev.data.tokens_in === "number" ? ev.data.tokens_in : undefined,
              tokens_out: typeof ev.data.tokens_out === "number" ? ev.data.tokens_out : undefined,
              cache_hit: typeof ev.data.cache_hit === "boolean" ? ev.data.cache_hit : undefined,
              billing: typeof ev.data.billing === "string" ? ev.data.billing : undefined,
            });
          } else if (ev.event === "escalated") {
            liveEscalations.push(ev.data);
          } else if (
            ev.event === "finished" ||
            ev.event === "final" ||
            ev.event === "complete" ||
            ev.event === "result"
          ) {
            const raw = (ev.data.response ?? ev.data) as Record<string, unknown>;
            const rawTotals = (raw.totals as Record<string, unknown>) || {};
            const rawConfReport =
              (raw.confidence_report as QueryResponse["confidence_report"]) ?? null;
            const score =
              typeof raw.estimated_correctness_score === "number"
                ? raw.estimated_correctness_score
                : (rawConfReport?.estimated_correctness_score ??
                  (raw.confidence as { score?: number } | undefined)?.score ??
                  0);
            const resp: QueryResponse = {
              request_id: String(raw.request_id || "stream"),
              mode: String(raw.mode || mode),
              provider_mode: String(raw.provider_mode || health?.provider_mode || "mock"),
              answer: String(raw.answer || ""),
              abstained: Boolean(raw.abstained),
              abstention_reason: (raw.abstention_reason as string | null) ?? null,
              low_confidence: Boolean(raw.low_confidence),
              estimated_correctness_score: score,
              verification_status: (raw.verification_status as string | null) ?? null,
              evidence_class: (raw.evidence_class as string | null) ?? null,
              estimate: (raw.estimate as QueryResponse["estimate"]) ?? null,
              confidence_report: rawConfReport,
              confidence: (raw.confidence as QueryResponse["confidence"]) ?? {
                score,
                calibrated: Boolean(rawConfReport?.calibrated),
                verifier_status: String(raw.verification_status || "skipped"),
                evidence_class: String(raw.evidence_class || ""),
                signals: rawConfReport?.signals,
              },
              totals: {
                relative_cost_units: Number(rawTotals.relative_cost_units ?? 0),
                accumulated_attempt_latency_ms: Number(
                  rawTotals.accumulated_attempt_latency_ms ??
                    rawTotals.cache_neutral_latency_ms ??
                    0,
                ),
                cache_neutral_latency_ms: Number(
                  rawTotals.cache_neutral_latency_ms ??
                    rawTotals.accumulated_attempt_latency_ms ??
                    0,
                ),
                wall_clock_latency_ms: Number(
                  rawTotals.wall_clock_latency_ms ?? rawTotals.request_wall_clock_ms ?? 0,
                ),
                n_model_calls: Number(rawTotals.n_model_calls ?? rawTotals.model_calls ?? 0),
                model_calls: Number(rawTotals.model_calls ?? rawTotals.n_model_calls ?? 0),
              },
              escalations:
                (raw.escalations as Array<Record<string, unknown>>) || [...liveEscalations],
              trace: (raw.trace as QueryResponse["trace"]) || [...liveTrace],
            };
            setResult(resp);
          } else if (ev.event === "error") {
            setError(String(ev.data.message || ev.data.detail || "Stream error"));
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError((err as Error).message || "Request failed.");
      }
    } finally {
      setStreaming(false);
    }
  }

  function handleStop() {
    abortRef.current?.abort();
    setStreaming(false);
  }

  async function handleForcedEscalationDemo() {
    setStreaming(true);
    setError(null);
    setReplayNote(null);
    setEvents([]);
    try {
      const resp = await postForcedEscalationDemo(
        query.trim() || "Explain the trade-offs between consistency and availability.",
      );
      setResult(resp);
      setReplayNote("Live dev forced-escalation demo executed (/api/demo/forced_escalation).");
    } catch (err) {
      setError((err as Error).message || "Forced escalation demo failed.");
    } finally {
      setStreaming(false);
    }
  }

  async function handleReplayForcedEscalation() {
    setStreaming(true);
    setError(null);
    setEvents([]);
    try {
      const evData = await fetchEvalResults();
      const replay = evData.forced_escalation_replay as QueryResponse | undefined;
      if (!replay) {
        setError("No recorded forced_escalation_replay artifact found in /api/eval/results.");
      } else {
        setResult(replay);
        setReplayNote("Loaded recorded forced-escalation replay artifact (works without dev flag).");
      }
    } catch (err) {
      setError((err as Error).message || "Failed to load forced-escalation replay.");
    } finally {
      setStreaming(false);
    }
  }

  const conf = result ? getConfidenceReport(result) : null;
  const cnLat = result ? getCnLatencyMs(result) : null;
  const modelCalls = result ? getModelCallsCount(result) : null;
  const tierScores =
    result?.estimate?.estimated_correctness_score ?? result?.estimate?.scores ?? null;
  const scorePct = conf ? Math.round(conf.score * 100) : 0;

  return (
    <div>
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Playground (Streaming via fetch + ReadableStream)</h2>

        <div style={{ marginBottom: 10 }}>
          <div className="muted" style={{ marginBottom: 6 }}>
            6 Canonical Examples (Categories A–F):
          </div>
          <div className="row">
            {CANONICAL_EXAMPLES.map((ex) => (
              <button
                key={ex.label}
                className="secondary"
                disabled={streaming}
                onClick={() =>
                  handleRun(ex.query, ex.attachSampleImage ? SAMPLE_CHART_PNG_B64 : imageBase64)
                }
              >
                {ex.label}
              </button>
            ))}
          </div>
        </div>

        <div style={{ marginBottom: 12 }}>
          <label htmlFor="pg-query" className="muted">
            Query
          </label>
          <textarea
            id="pg-query"
            rows={3}
            placeholder="Enter a question or pick one of the 6 canonical examples above..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>

        <div className="row" style={{ marginBottom: 12 }}>
          <div style={{ minWidth: 180 }}>
            <label htmlFor="pg-mode" className="muted">
              Routing Mode
            </label>
            <select
              id="pg-mode"
              value={mode}
              onChange={(e) => setMode(e.target.value as RouteMode)}
            >
              {MODES.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          <div style={{ minWidth: 160 }}>
            <label className="muted" style={{ display: "block" }}>
              Max Cost: {maxCost.toFixed(1)} CU
            </label>
            <input
              type="range"
              min={0.5}
              max={10}
              step={0.5}
              value={maxCost}
              onChange={(e) => setMaxCost(Number(e.target.value))}
            />
          </div>

          <div style={{ minWidth: 160 }}>
            <label className="muted" style={{ display: "block" }}>
              Max Latency: {maxLatency} ms
            </label>
            <input
              type="range"
              min={1000}
              max={30000}
              step={1000}
              value={maxLatency}
              onChange={(e) => setMaxLatency(Number(e.target.value))}
            />
          </div>

          <div style={{ minWidth: 140 }}>
            <label className="muted" style={{ display: "block" }}>
              Max Escalations: {maxEsc}
            </label>
            <input
              type="range"
              min={0}
              max={3}
              step={1}
              value={maxEsc}
              onChange={(e) => setMaxEsc(Number(e.target.value))}
            />
          </div>

          <div>
            <label htmlFor="pg-image" className="muted" style={{ display: "block" }}>
              Image Upload (Vision enabled)
            </label>
            <input
              id="pg-image"
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onChange={(e) => handleImageUpload(e.target.files?.[0] ?? null)}
            />
            {imageName && <span className="muted"> Attached: {imageName}</span>}
          </div>
        </div>

        <div className="row">
          <button className="primary" onClick={() => handleRun()} disabled={streaming}>
            {streaming ? "Streaming..." : "Run Query"}
          </button>
          {streaming && (
            <button className="danger" onClick={handleStop}>
              Stop Stream
            </button>
          )}
          <button
            className="secondary"
            onClick={handleReplayForcedEscalation}
            disabled={streaming}
          >
            Replay Forced-Escalation
          </button>
          {health?.demo_enabled && (
            <button
              className="secondary"
              onClick={handleForcedEscalationDemo}
              disabled={streaming}
            >
              Trigger Forced-Escalation (Dev Demo)
            </button>
          )}
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}
      {replayNote && <div className="banner-mock">{replayNote}</div>}

      {!result && !streaming && events.length === 0 && (
        <div className="card muted">
          No result yet. Click any of the 6 canonical examples, enter a query, or click{" "}
          <strong>Replay Forced-Escalation</strong>.
        </div>
      )}

      {result && (
        <>
          {/* Live Counters */}
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>Response &amp; Live Counters</h3>
              <div className="row">
                {isMock && <span className="badge badge-warn">SIMULATED VERIFICATION (MOCK)</span>}
                {result.abstained && (
                  <span className="badge badge-err">
                    ABSTAINED: {result.abstention_reason || "unspecified"}
                  </span>
                )}
                {(conf?.verifier_status === "verification_unavailable" ||
                  result.verification_status === "verification_unavailable") && (
                  <span className="badge badge-err">verification_unavailable</span>
                )}
              </div>
            </div>

            <p style={{ whiteSpace: "pre-wrap" }}>{result.answer || "(No answer text returned)"}</p>

            <div className="row" style={{ marginTop: 10 }}>
              <span className="badge">Cost: {result.totals.relative_cost_units.toFixed(4)} CU</span>
              <span className="badge">
                CN Latency: {cnLat !== null ? `${cnLat.toFixed(1)} ms` : "—"}
              </span>
              <span className="badge">Model Calls: {modelCalls ?? "—"}</span>
              <span className="badge">Escalations: {result.escalations?.length ?? 0}</span>
            </div>
          </div>

          {/* Estimator Panel + Estimated Correctness Meter */}
          <div className="grid-2">
            {result.estimate && (
              <div className="card">
                <h4 style={{ marginTop: 0 }}>Estimator Panel</h4>
                <div className="row">
                  <span className="badge">Heuristic Risk: {result.estimate.risk}</span>
                  <span className="badge">
                    Complexity: {result.estimate.complexity.toFixed(3)}
                  </span>
                </div>
                {tierScores && (
                  <div className="row" style={{ marginTop: 8 }}>
                    {Object.entries(tierScores).map(([tier, val]) => (
                      <span key={tier} className="badge">
                        Tier {tier}: {Number(val).toFixed(3)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            {conf && (
              <div className="card">
                <h4 style={{ marginTop: 0 }}>
                  {scoreLabel(conf.calibrated)}: {conf.score.toFixed(3)}
                </h4>
                <div
                  style={{
                    height: 12,
                    background: "#0f172a",
                    borderRadius: 6,
                    overflow: "hidden",
                    marginBottom: 8,
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, Math.max(0, scorePct))}%`,
                      height: "100%",
                      background: scorePct >= 75 ? "#22c55e" : scorePct >= 50 ? "#f59e0b" : "#ef4444",
                    }}
                  />
                </div>
                {conf.signals && (
                  <div className="row">
                    {Object.entries(conf.signals).map(([k, v]) => (
                      <span key={k} className="badge">
                        {k}: {typeof v === "number" ? v.toFixed(3) : String(v)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* React Flow Execution Graph */}
          <div className="card">
            <h3 style={{ marginTop: 0 }}>Execution Graph (React Flow)</h3>
            <ExecutionGraph trace={result.trace || []} escalations={result.escalations || []} />
          </div>

          {/* Collapsible Raw JSON Trace */}
          <div className="card">
            <details>
              <summary style={{ cursor: "pointer", fontWeight: 600 }}>
                Raw JSON Trace &amp; Stream Events ({events.length})
              </summary>
              <pre>{JSON.stringify({ response: result, events }, null, 2)}</pre>
            </details>
          </div>
        </>
      )}
    </div>
  );
}
