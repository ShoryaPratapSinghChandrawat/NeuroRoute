import { useRef, useState } from "react";
import { fetchEvalResults, postForcedEscalationDemo, streamQuery } from "../api";
import type { HealthResponse, QueryResponse, RouteMode, StreamEvent } from "../types";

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
  "no_escalation",
];

function scoreLabel(calibrated?: boolean): string {
  return calibrated ? "Calibrated correctness probability" : "Estimated correctness score";
}

export function PlaygroundPage({ health }: Props) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RouteMode>("adaptive");
  const [imageBase64, setImageBase64] = useState<string | undefined>(undefined);
  const [imageMime, setImageMime] = useState<string | undefined>(undefined);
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
      setImageMime(undefined);
      setImageName("");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      const idx = dataUrl.indexOf(",");
      setImageBase64(idx >= 0 ? dataUrl.slice(idx + 1) : dataUrl);
      setImageMime(file.type || "image/png");
      setImageName(file.name);
    };
    reader.readAsDataURL(file);
  }

  async function handleRun() {
    if (!query.trim()) {
      setError("Please enter a query before running.");
      return;
    }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setStreaming(true);
    setError(null);
    setReplayNote(null);
    setEvents([]);
    setResult(null);

    try {
      await streamQuery(
        {
          query: query.trim(),
          mode,
          image_base64: imageBase64,
          image_mime_type: imageMime,
        },
        (ev) => {
          setEvents((prev) => [...prev, ev]);
          if (ev.event === "final" || ev.event === "complete" || ev.event === "result") {
            const resp = (ev.data.response ?? ev.data) as unknown as QueryResponse;
            if (resp && typeof resp.answer === "string") {
              setResult(resp);
            }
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

  return (
    <div>
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Playground (Streaming via fetch + ReadableStream)</h2>
        <p className="muted">
          Adaptive multi-model routing workbench. Vision image upload is enabled. No learner retrain
          endpoint is exposed.
        </p>

        <div style={{ marginBottom: 12 }}>
          <label htmlFor="pg-query" className="muted">
            Query
          </label>
          <textarea
            id="pg-query"
            rows={3}
            placeholder="Enter a question (e.g., What is 18% of 2,450 plus 130?)"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>

        <div className="row" style={{ marginBottom: 12 }}>
          <div style={{ minWidth: 200 }}>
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
          <button className="primary" onClick={handleRun} disabled={streaming}>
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
          No result yet. Enter a query and click <strong>Run Query</strong>, or click{" "}
          <strong>Replay Forced-Escalation</strong>.
        </div>
      )}

      {result && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <h3 style={{ margin: 0 }}>Response</h3>
            <div className="row">
              {isMock && <span className="badge badge-warn">SIMULATED VERIFICATION (MOCK)</span>}
              {result.abstained && (
                <span className="badge badge-err">
                  ABSTAINED: {result.abstention_reason || "unspecified"}
                </span>
              )}
              {result.confidence?.verifier_status === "unavailable" && (
                <span className="badge badge-err">verification_unavailable</span>
              )}
            </div>
          </div>

          <p style={{ whiteSpace: "pre-wrap" }}>{result.answer || "(No answer text returned)"}</p>

          <div className="row" style={{ marginTop: 12 }}>
            {result.confidence && (
              <span className="badge">
                {scoreLabel(result.confidence.calibrated)}: {result.confidence.score.toFixed(3)}
              </span>
            )}
            {result.estimate && (
              <span className="badge">
                Heuristic risk: {result.estimate.risk} | complexity:{" "}
                {result.estimate.complexity.toFixed(2)}
              </span>
            )}
            <span className="badge">
              Cost: {result.totals.relative_cost_units.toFixed(4)} CU
            </span>
            {result.totals.cache_neutral_latency_ms !== undefined && (
              <span className="badge">
                Cache-neutral latency: {result.totals.cache_neutral_latency_ms.toFixed(1)} ms
              </span>
            )}
            <span className="badge">Escalations: {result.escalations?.length ?? 0}</span>
          </div>

          {result.trace && result.trace.length > 0 && (
            <div style={{ marginTop: 14 }}>
              <h4>Execution Trace</h4>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Node</th>
                      <th>Type</th>
                      <th>Component</th>
                      <th>Cost (CU)</th>
                      <th>Latency (ms)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.trace.map((n, idx) => (
                      <tr key={`${n.node_id}-${idx}`}>
                        <td>{n.node_id}</td>
                        <td>{n.type}</td>
                        <td>{n.component}</td>
                        <td>{n.cost_units !== undefined ? n.cost_units.toFixed(4) : "—"}</td>
                        <td>{n.latency_ms !== undefined ? n.latency_ms.toFixed(1) : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {events.length > 0 && (
        <div className="card">
          <h4 style={{ marginTop: 0 }}>Stream Events ({events.length})</h4>
          <pre>{JSON.stringify(events, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}
