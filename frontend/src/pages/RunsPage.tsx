import { useEffect, useState } from "react";
import { fetchRuns } from "../api";
import type { RunSummary } from "../types";

export function RunsPage() {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchRuns(50)
      .then((res) => {
        if (active) setRuns(res.runs || []);
      })
      .catch((err: Error) => {
        if (active) setError(err.message || "Failed to load /api/runs.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <div className="card muted">Loading recent runs...</div>;
  if (error) return <div className="error-box">{error}</div>;

  return (
    <div className="card">
      <h2 style={{ marginTop: 0 }}>Recent Runs ({runs.length})</h2>
      {runs.length === 0 ? (
        <p className="muted">No stored runs yet. Run a query in Playground or Compare.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Request ID</th>
                <th>Mode</th>
                <th>Query</th>
                <th>Abstained</th>
                <th>Cost (CU)</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.request_id}>
                  <td>{r.request_id}</td>
                  <td>{r.mode || "—"}</td>
                  <td>{r.query || "—"}</td>
                  <td>{r.abstained ? "Yes" : "No"}</td>
                  <td>
                    {typeof r.relative_cost_units === "number"
                      ? r.relative_cost_units.toFixed(4)
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
