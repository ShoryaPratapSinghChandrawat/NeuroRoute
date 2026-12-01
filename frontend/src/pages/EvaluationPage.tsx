import { useEffect, useState } from "react";
import { fetchEvalResults } from "../api";
import type { EvalResultsResponse } from "../types";

export function EvaluationPage() {
  const [data, setData] = useState<EvalResultsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchEvalResults()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err: Error) => {
        if (active) setError(err.message || "Failed to load /api/eval/results.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return <div className="card muted">Loading evaluation results from /api/eval/results...</div>;
  }
  if (error) {
    return <div className="error-box">Error loading evaluation results: {error}</div>;
  }
  if (!data) {
    return <div className="card muted">No evaluation results available.</div>;
  }

  const modeEntries = Object.entries(data.modes || {});

  return (
    <div>
      <div className="banner-mock">
        [{data.provider_mode.toUpperCase()} | split={data.split}] {data.banner}
      </div>

      <div className="card">
        <h2 style={{ marginTop: 0 }}>Evaluation Summary (Read-Only)</h2>
        <p className="muted">
          Data source: <code>/api/eval/results</code>. Final test / <code>split=test</code> runs
          cannot be triggered from the UI.
        </p>
        <p>
          <strong>Section 8 Targets Assessment:</strong> {data.section_8_targets_assessment}
        </p>
        <div className="row" style={{ marginTop: 8 }}>
          <span className="badge badge-warn">
            adaptive_tuned: {data.adaptive_tuned?.status || "SKIPPED"} —{" "}
            {data.adaptive_tuned?.reason || "no feasible policy on validation"}
          </span>
          <span className="badge badge-warn">
            adaptive_trained: {data.adaptive_trained?.status || "SKIPPED"} —{" "}
            {data.adaptive_trained?.reason || "no trusted trained artifact"}
          </span>
        </div>
      </div>

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Main Comparison Table</h3>
        <p className="muted">
          Routing Efficiency = behavioural_accuracy / mean_cost_units. ECE and Brier exclude
          abstentions. Wall-clock latency reflects warm-cache replay; cache-neutral latency is the
          primary latency metric.
        </p>
        {modeEntries.length === 0 ? (
          <p className="muted">No mode rows found in summary.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Mode</th>
                  <th>n</th>
                  <th>Beh. Acc (95% CI)</th>
                  <th>Coverage</th>
                  <th>Esc. Rate</th>
                  <th>Mean / Med / p95 Cost (CU)</th>
                  <th>Routing Eff.</th>
                  <th>Mean / Med / p95 CN Lat (ms)</th>
                  <th>ECE*</th>
                  <th>Brier*</th>
                </tr>
              </thead>
              <tbody>
                {modeEntries.map(([modeName, mm]) => {
                  const ci = mm.behavioural_accuracy_ci95;
                  const ciStr =
                    ci?.ci_low !== undefined && ci?.ci_low !== null && ci?.ci_high !== undefined && ci?.ci_high !== null
                      ? ` [${ci.ci_low.toFixed(2)}, ${ci.ci_high.toFixed(2)}]`
                      : "";
                  return (
                    <tr key={modeName}>
                      <td>{modeName}</td>
                      <td>{mm.n_completed}</td>
                      <td>
                        {mm.behavioural_accuracy.display}
                        {ciStr}
                      </td>
                      <td>{mm.coverage.display}</td>
                      <td>{mm.escalation_rate.display}</td>
                      <td>
                        {mm.mean_cost_units.toFixed(3)} / {mm.median_cost_units.toFixed(3)} /{" "}
                        {mm.p95_cost_units.toFixed(3)}
                      </td>
                      <td>{mm.routing_efficiency !== null ? mm.routing_efficiency.toFixed(3) : "N/A"}</td>
                      <td>
                        {mm.mean_cache_neutral_latency_ms.toFixed(1)} /{" "}
                        {mm.median_cache_neutral_latency_ms.toFixed(1)} /{" "}
                        {mm.p95_cache_neutral_latency_ms.toFixed(1)}
                      </td>
                      <td>{mm.calibration.ece !== null ? mm.calibration.ece.toFixed(3) : "N/A"}</td>
                      <td>
                        {mm.calibration.brier !== null ? mm.calibration.brier.toFixed(3) : "N/A"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Ablation &amp; Calibration Highlights</h3>
        <div className="row">
          {data.modes?.adaptive_cold && data.modes?.no_escalation && (
            <span className="badge">
              Escalation ablation (adaptive_cold vs no_escalation):{" "}
              {data.modes.adaptive_cold.behavioural_accuracy.display} vs{" "}
              {data.modes.no_escalation.behavioural_accuracy.display}
            </span>
          )}
          <span className="badge">
            Savings vs fixed_large:{" "}
            {data.cost_savings_adaptive_cold?.vs_fixed_large_pct !== undefined
              ? `${data.cost_savings_adaptive_cold.vs_fixed_large_pct.toFixed(2)}%`
              : "N/A"}
          </span>
          <span className="badge">
            Savings vs fixed_max:{" "}
            {data.cost_savings_adaptive_cold?.vs_fixed_max_pct !== undefined
              ? `${data.cost_savings_adaptive_cold.vs_fixed_max_pct.toFixed(2)}%`
              : "N/A"}
          </span>
        </div>
      </div>

      {data.modes?.adaptive_cold?.subgroups && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Subgroup Results (adaptive_cold)</h3>
          <p className="muted">
            Read-only validation subgroup breakdown from <code>/api/eval/results</code>. Small
            subgroups (n &lt; 10) carry wide uncertainty intervals.
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Category</th>
                  <th>n</th>
                  <th>Sample Size Note</th>
                  <th>Beh. Acc</th>
                  <th>Mean Cost (CU)</th>
                  <th>Tiers (S / M / L)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.modes.adaptive_cold.subgroups).map(([cat, sg]) => {
                  const tiers = data.modes.adaptive_cold.tier_distribution_by_category?.[cat] || {};
                  return (
                    <tr key={cat}>
                      <td>{cat}</td>
                      <td>{sg.n}</td>
                      <td>
                        {sg.n < 10 ? (
                          <span className="badge badge-warn">small subgroup (n={sg.n})</span>
                        ) : (
                          `n=${sg.n}`
                        )}
                      </td>
                      <td>{sg.behavioural_accuracy?.display ?? "N/A"}</td>
                      <td>
                        {sg.mean_cost_units !== undefined ? sg.mean_cost_units.toFixed(3) : "N/A"}
                      </td>
                      <td>
                        {tiers.S ?? 0} / {tiers.M ?? 0} / {tiers.L ?? 0}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {data.charts && data.charts.length > 0 && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Evaluation Charts ({data.charts.length})</h3>
          <div className="grid-2">
            {data.charts.map((ch) => {
              const name = ch.split("/").pop() || ch;
              return (
                <div key={name}>
                  <p className="muted" style={{ marginBottom: 6 }}>
                    {name}
                  </p>
                  <img
                    className="chart-img"
                    src={`/api/eval/charts/${encodeURIComponent(name)}`}
                    alt={name}
                  />
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
