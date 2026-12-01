import { useState } from "react";
import { postCompare } from "../api";
import { ExecutionGraph } from "../components/ExecutionGraph";
import type { CompareResponse, HealthResponse, QueryResponse, RouteMode } from "../types";

interface Props {
  health: HealthResponse | null;
}

const BASELINES: RouteMode[] = [
  "fixed_large",
  "fixed_max",
  "fixed_medium",
  "fixed_small",
  "static_rules",
];

const COMPARE_PRESETS: Array<{ label: string; query: string }> = [
  { label: "1 · Simple Fact", query: "What is the capital of Japan?" },
  { label: "2 · Tool Math", query: "What is 18% of 2,450 plus 130?" },
  { label: "3 · Private KB", query: "What is the refund window for the Zentara Pro plan?" },
];

function ResultCard({
  title,
  resp,
  isMock,
}: {
  title: string;
  resp: QueryResponse;
  isMock: boolean;
}) {
  const scoreLbl = resp.confidence?.calibrated
    ? "Calibrated correctness probability"
    : "Estimated correctness score";
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>{title}</h3>
        {isMock && <span className="badge badge-warn">SIMULATED VERIFICATION</span>}
      </div>
      {resp.abstained && (
        <div className="error-box">
          Abstained — reason: <strong>{resp.abstention_reason || "unspecified"}</strong>
        </div>
      )}
      <p style={{ whiteSpace: "pre-wrap" }}>{resp.answer}</p>
      <div className="row" style={{ marginBottom: 10 }}>
        {resp.confidence && (
          <span className="badge">
            {scoreLbl}: {resp.confidence.score.toFixed(3)}
          </span>
        )}
        <span className="badge">Cost: {resp.totals.relative_cost_units.toFixed(4)} CU</span>
        {resp.totals.cache_neutral_latency_ms !== undefined && (
          <span className="badge">
            CN Latency: {resp.totals.cache_neutral_latency_ms.toFixed(1)} ms
          </span>
        )}
        <span className="badge">Escalations: {resp.escalations?.length ?? 0}</span>
      </div>
      <ExecutionGraph trace={resp.trace || []} escalations={resp.escalations || []} height={210} />
    </div>
  );
}

export function ComparePage({ health }: Props) {
  const [query, setQuery] = useState("");
  const [baseline, setBaseline] = useState<RouteMode>("fixed_large");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<CompareResponse | null>(null);

  const isMock = (health?.provider_mode || "mock") === "mock";

  async function handleCompare(overrideQuery?: string) {
    const q = (overrideQuery ?? query).trim();
    if (!q) {
      setError("Please enter a query to compare.");
      return;
    }
    if (overrideQuery !== undefined) setQuery(overrideQuery);
    setLoading(true);
    setError(null);
    try {
      const res = await postCompare(q, baseline);
      setData(res);
    } catch (err) {
      setError((err as Error).message || "Comparison failed.");
    } finally {
      setLoading(false);
    }
  }

  const costSavingsPct =
    data && data.baseline.totals.relative_cost_units > 0
      ? ((data.baseline.totals.relative_cost_units - data.adaptive.totals.relative_cost_units) /
          data.baseline.totals.relative_cost_units) *
        100
      : null;

  const latSavingsPct =
    data &&
    data.baseline.totals.cache_neutral_latency_ms &&
    data.adaptive.totals.cache_neutral_latency_ms !== undefined
      ? ((data.baseline.totals.cache_neutral_latency_ms -
          data.adaptive.totals.cache_neutral_latency_ms) /
          data.baseline.totals.cache_neutral_latency_ms) *
        100
      : null;

  return (
    <div>
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Compare Adaptive vs Baseline</h2>
        <div className="row" style={{ marginBottom: 10 }}>
          {COMPARE_PRESETS.map((p) => (
            <button
              key={p.label}
              className="secondary"
              disabled={loading}
              onClick={() => handleCompare(p.query)}
            >
              {p.label}
            </button>
          ))}
        </div>
        <div style={{ marginBottom: 12 }}>
          <textarea
            rows={3}
            placeholder="Enter a query to compare adaptive routing against a fixed baseline..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="row">
          <select
            style={{ maxWidth: 220 }}
            value={baseline}
            onChange={(e) => {
              setBaseline(e.target.value as RouteMode);
              setData(null);
            }}
          >
            {BASELINES.map((b) => (
              <option key={b} value={b}>
                {b}
              </option>
            ))}
          </select>
          <button className="primary" onClick={() => handleCompare()} disabled={loading}>
            {loading ? "Comparing..." : "Run Comparison"}
          </button>
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      {!data && !loading && (
        <div className="card muted">
          No comparison yet. Pick a preset or enter a query and click <strong>Run Comparison</strong>.
        </div>
      )}

      {data && (
        <>
          <div className="card">
            <strong>Savings Summary (Adaptive vs {baseline}): </strong>
            <span className="badge">
              Cost delta: {costSavingsPct !== null ? `${costSavingsPct >= 0 ? "+" : ""}${costSavingsPct.toFixed(1)}% saved` : "N/A"}
            </span>{" "}
            <span className="badge">
              CN Latency delta: {latSavingsPct !== null ? `${latSavingsPct >= 0 ? "+" : ""}${latSavingsPct.toFixed(1)}% faster` : "N/A"}
            </span>
          </div>
          <div className="grid-2">
            <ResultCard title="Adaptive" resp={data.adaptive} isMock={isMock} />
            <ResultCard title={`Baseline (${baseline})`} resp={data.baseline} isMock={isMock} />
          </div>
        </>
      )}
    </div>
  );
}
