import { useEffect, useState } from "react";
import { fetchComponents } from "../api";
import type { HealthResponse } from "../types";

interface Props {
  health: HealthResponse | null;
}

export function RouterLabPage({ health }: Props) {
  const [components, setComponents] = useState<Array<Record<string, unknown>>>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchComponents()
      .then((res) => {
        if (active) setComponents(res.components || []);
      })
      .catch((err: Error) => {
        if (active) setError(err.message || "Failed to load /api/components.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div>
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Router Lab (Read-Only Inspector)</h2>
        <p className="muted">
          Inspect active model tiers, registered components, and heuristic routing configuration.
          The domain-risk estimator is a keyword heuristic, not a safety system. No learner retrain
          control is exposed.
        </p>
        <div className="row">
          <span className="badge">Provider mode: {health?.provider_mode || "unknown"}</span>
          <span className="badge">Demo mode: {health?.demo_enabled ? "enabled" : "disabled"}</span>
          <span className="badge badge-warn">Learner: deferred (no Retrain button)</span>
        </div>
      </div>

      {loading && <div className="card muted">Loading components...</div>}
      {error && <div className="error-box">{error}</div>}
      {!loading && !error && components.length === 0 && (
        <div className="card muted">No components reported by /api/components.</div>
      )}
      {!loading && !error && components.length > 0 && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Registered Components ({components.length})</h3>
          <pre>{JSON.stringify(components, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}
