import { useEffect, useMemo, useState } from "react";
import {
  clonePolicy,
  createPolicy,
  createPolicyVersion,
  fetchPolicies,
  fetchPolicyDetail,
  fetchPolicyEvaluationDetail,
  fetchPolicyEvaluations,
  fetchPromotionGates,
  fetchWorkloadCollections,
  runPolicyEvaluation,
} from "../api";
import type {
  HealthResponse,
  PolicyDetail,
  PolicyEvaluationDetail,
  PolicyEvaluationSummary,
  PolicyParameters,
  PolicySummary,
  PromotionGateConfig,
  RouteMode,
  WorkloadCollectionSummary,
} from "../types";
import {
  defaultPolicyParameters,
  formatDeltaValue,
  gateBadgeClass,
  pairEvaluationOutcomes,
  recommendationLabel,
  validatePolicyParameters,
} from "../policyHelpers";
import { executionKindLabel, formatMetricOrUnavailable } from "../workloadHelpers";

export function PolicyIntelligencePage({ health }: { health: HealthResponse | null }) {
  const [policies, setPolicies] = useState<PolicySummary[]>([]);
  const [collections, setCollections] = useState<WorkloadCollectionSummary[]>([]);
  const [gates, setGates] = useState<PromotionGateConfig[]>([]);
  const [evalHistory, setEvalHistory] = useState<PolicyEvaluationSummary[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [pageError, setPageError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Policy draft editor state
  const [selectedPolicyDetail, setSelectedPolicyDetail] = useState<PolicyDetail | null>(null);
  const [draftName, setDraftName] = useState<string>("");
  const [draftDescription, setDraftDescription] = useState<string>("");
  const [params, setParams] = useState<PolicyParameters>(defaultPolicyParameters());
  const [savingPolicy, setSavingPolicy] = useState<boolean>(false);

  // Evaluation setup state
  const [collectionId, setCollectionId] = useState<string>("");
  const [baselinePolicyId, setBaselinePolicyId] = useState<string>("baseline-active");
  const [baselineVersion, setBaselineVersion] = useState<number>(1);
  const [candidatePolicyId, setCandidatePolicyId] = useState<string>("");
  const [candidateVersion, setCandidateVersion] = useState<number>(1);
  const [routingStrategy, setRoutingStrategy] = useState<RouteMode>("adaptive");
  const [gateId, setGateId] = useState<string>("default-safe-gates");
  const [evaluating, setEvaluating] = useState<boolean>(false);

  // Active evaluation detail
  const [activeEval, setActiveEval] = useState<PolicyEvaluationDetail | null>(null);

  async function refreshAll() {
    setLoading(true);
    setPageError(null);
    try {
      const [polRes, colRes, gateRes, histRes] = await Promise.all([
        fetchPolicies(),
        fetchWorkloadCollections(),
        fetchPromotionGates(),
        fetchPolicyEvaluations(),
      ]);
      setPolicies(polRes.policies);
      setCollections(colRes.collections);
      setGates(gateRes.gates);
      setEvalHistory(histRes.evaluations);
      if (!collectionId && colRes.collections.length > 0) {
        setCollectionId(colRes.collections[0].collection_id);
      }
      const nonBaseline = polRes.policies.find((p) => !p.is_baseline);
      if (!candidatePolicyId && nonBaseline) {
        setCandidatePolicyId(nonBaseline.policy_id);
        setCandidateVersion(nonBaseline.latest_version);
      }
    } catch (err) {
      setPageError((err as Error).message || "Failed to load Policy Intelligence data.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refreshAll();
  }, []);

  async function handleInspectPolicy(policyId: string) {
    setPageError(null);
    try {
      const detail = await fetchPolicyDetail(policyId);
      setSelectedPolicyDetail(detail);
      const latest = detail.versions[detail.versions.length - 1];
      if (latest) {
        setParams(latest.parameters);
      }
    } catch (err) {
      setPageError((err as Error).message || "Failed to load policy detail.");
    }
  }

  async function handleCreateDraft() {
    if (!draftName.trim()) {
      setPageError("Enter a policy name before creating a draft.");
      return;
    }
    const validationErr = validatePolicyParameters(params);
    if (validationErr) {
      setPageError(validationErr);
      return;
    }
    setSavingPolicy(true);
    setPageError(null);
    setStatusMessage(null);
    try {
      const created = await createPolicy({
        name: draftName.trim(),
        description: draftDescription.trim(),
        parameters: params,
      });
      await refreshAll();
      setSelectedPolicyDetail(created);
      setCandidatePolicyId(created.policy_id);
      setCandidateVersion(created.latest_version);
      setDraftName("");
      setDraftDescription("");
      setStatusMessage(
        `Created policy "${created.name}" v1 (hash ${created.latest_hash.slice(0, 12)}).`,
      );
    } catch (err) {
      setPageError((err as Error).message || "Failed to create policy.");
    } finally {
      setSavingPolicy(false);
    }
  }

  async function handleSaveNewVersion() {
    if (!selectedPolicyDetail || selectedPolicyDetail.is_baseline) {
      setPageError("Select a non-baseline policy or clone the baseline to save a new version.");
      return;
    }
    const validationErr = validatePolicyParameters(params);
    if (validationErr) {
      setPageError(validationErr);
      return;
    }
    setSavingPolicy(true);
    setPageError(null);
    setStatusMessage(null);
    try {
      const ver = await createPolicyVersion(selectedPolicyDetail.policy_id, {
        description: draftDescription.trim() || `Updated v${selectedPolicyDetail.latest_version + 1}`,
        parameters: params,
      });
      await refreshAll();
      const updated = await fetchPolicyDetail(selectedPolicyDetail.policy_id);
      setSelectedPolicyDetail(updated);
      setCandidatePolicyId(updated.policy_id);
      setCandidateVersion(ver.version);
      setStatusMessage(
        `Saved immutable version v${ver.version} (hash ${ver.content_sha256.slice(0, 12)}).`,
      );
    } catch (err) {
      setPageError((err as Error).message || "Failed to save new version.");
    } finally {
      setSavingPolicy(false);
    }
  }

  async function handleCloneBaseline() {
    setPageError(null);
    try {
      const cloned = await clonePolicy("baseline-active", {
        name: `Candidate Policy ${policies.length}`,
        description: "Cloned from Active Baseline Policy",
      });
      await refreshAll();
      setSelectedPolicyDetail(cloned);
      setCandidatePolicyId(cloned.policy_id);
      setCandidateVersion(cloned.latest_version);
      setParams(cloned.versions[0].parameters);
      setStatusMessage(`Cloned baseline into "${cloned.name}" v1.`);
    } catch (err) {
      setPageError((err as Error).message || "Failed to clone baseline policy.");
    }
  }

  async function handleRunEvaluation() {
    if (!collectionId || !candidatePolicyId) {
      setPageError("Select both a workload collection and a candidate policy before evaluating.");
      return;
    }
    setEvaluating(true);
    setPageError(null);
    setStatusMessage(null);
    try {
      const result = await runPolicyEvaluation({
        collection_id: collectionId,
        baseline_policy_id: baselinePolicyId,
        baseline_version: baselineVersion,
        candidate_policy_id: candidatePolicyId,
        candidate_version: candidateVersion,
        routing_strategy: routingStrategy,
        gate_id: gateId,
      });
      setActiveEval(result);
      await refreshAll();
    } catch (err) {
      setPageError((err as Error).message || "Policy evaluation failed.");
    } finally {
      setEvaluating(false);
    }
  }

  async function handleOpenEvaluation(evaluationId: string) {
    setPageError(null);
    try {
      const detail = await fetchPolicyEvaluationDetail(evaluationId);
      setActiveEval(detail);
    } catch (err) {
      setPageError((err as Error).message || "Failed to load evaluation detail.");
    }
  }

  const pairedOutcomes = useMemo(
    () => (activeEval ? pairEvaluationOutcomes(activeEval) : []),
    [activeEval],
  );

  return (
    <main className="page-grid">
      <section className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h2>Policy Intelligence &amp; Promotion Gates</h2>
            <p className="muted">
              Version routing policies, evaluate candidates against the active baseline on identical
              workloads, and enforce evidence-backed promotion gates.
            </p>
          </div>
          <div className="row" style={{ gap: 8 }}>
            <span className="badge badge-warn">
              Execution:{" "}
              {String(health?.provider_mode || "mock") === "mock"
                ? "SIMULATED (MOCK)"
                : String(health?.provider_mode).toUpperCase()}
            </span>
            <button onClick={handleCloneBaseline}>Clone Active Baseline</button>
          </div>
        </div>
        {pageError && (
          <div className="error-box" style={{ marginTop: 10 }}>
            {pageError}
          </div>
        )}
        {statusMessage && (
          <div className="badge badge-ok" style={{ marginTop: 10, display: "inline-block" }}>
            {statusMessage}
          </div>
        )}
      </section>

      {/* 1. Policy Manager */}
      <section className="card">
        <h3>1. Routing Policies &amp; Versions</h3>
        {loading ? (
          <p className="muted">Loading policies...</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Latest Version</th>
                  <th>Status</th>
                  <th>Hash</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {policies.map((p) => (
                  <tr key={p.policy_id}>
                    <td>
                      <strong>{p.name}</strong>{" "}
                      {p.is_baseline && <span className="badge badge-ok">Active Baseline</span>}
                      {p.description && <div className="muted">{p.description}</div>}
                    </td>
                    <td>
                      v{p.latest_version} ({p.version_count} total)
                    </td>
                    <td>{p.latest_status}</td>
                    <td>
                      <code>{p.latest_hash.slice(0, 12)}</code>
                    </td>
                    <td>
                      <button onClick={() => handleInspectPolicy(p.policy_id)}>Inspect / Edit</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 2. Policy Editor */}
      <section className="card">
        <h3>2. Policy Parameter Editor (Supported Router Controls)</h3>
        <div className="row" style={{ gap: 10, flexWrap: "wrap", marginBottom: 10 }}>
          <input
            type="text"
            placeholder="New policy name"
            value={draftName}
            onChange={(e) => setDraftName(e.target.value)}
            style={{ flex: 1, minWidth: 200 }}
          />
          <input
            type="text"
            placeholder="Description / change note"
            value={draftDescription}
            onChange={(e) => setDraftDescription(e.target.value)}
            style={{ flex: 1, minWidth: 200 }}
          />
        </div>

        <div className="row" style={{ gap: 12, flexWrap: "wrap" }}>
          <label>
            tau_route.low{" "}
            <input
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={params.tau_route.low}
              onChange={(e) =>
                setParams({
                  ...params,
                  tau_route: { ...params.tau_route, low: Number(e.target.value) },
                })
              }
            />
          </label>
          <label>
            tau_route.medium{" "}
            <input
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={params.tau_route.medium}
              onChange={(e) =>
                setParams({
                  ...params,
                  tau_route: { ...params.tau_route, medium: Number(e.target.value) },
                })
              }
            />
          </label>
          <label>
            tau_route.high{" "}
            <input
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={params.tau_route.high}
              onChange={(e) =>
                setParams({
                  ...params,
                  tau_route: { ...params.tau_route, high: Number(e.target.value) },
                })
              }
            />
          </label>
          <label>
            tau_abstain{" "}
            <input
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={params.tau_abstain}
              onChange={(e) => setParams({ ...params, tau_abstain: Number(e.target.value) })}
            />
          </label>
          <label>
            tau_kb{" "}
            <input
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={params.tau_kb}
              onChange={(e) => setParams({ ...params, tau_kb: Number(e.target.value) })}
            />
          </label>
          <label>
            max_escalations{" "}
            <input
              type="number"
              step="1"
              min="0"
              max="5"
              value={params.max_escalations}
              onChange={(e) => setParams({ ...params, max_escalations: Number(e.target.value) })}
            />
          </label>
        </div>

        <div className="row" style={{ gap: 8, marginTop: 12 }}>
          <button onClick={handleCreateDraft} disabled={savingPolicy}>
            {savingPolicy ? "Saving..." : "Create New Policy (v1)"}
          </button>
          <button
            onClick={handleSaveNewVersion}
            disabled={savingPolicy || !selectedPolicyDetail || selectedPolicyDetail.is_baseline}
          >
            Save New Version on Selected Policy
          </button>
        </div>
      </section>

      {/* 3. Evaluation Setup */}
      <section className="card">
        <h3>3. Compare Baseline vs Candidate Policy</h3>
        <div className="row" style={{ gap: 12, flexWrap: "wrap", marginBottom: 12 }}>
          <label>
            Workload Collection{" "}
            <select value={collectionId} onChange={(e) => setCollectionId(e.target.value)}>
              <option value="">Select collection...</option>
              {collections.map((c) => (
                <option key={c.collection_id} value={c.collection_id}>
                  {c.name} ({c.record_count} workloads)
                </option>
              ))}
            </select>
          </label>
          <label>
            Baseline Policy{" "}
            <select
              value={baselinePolicyId}
              onChange={(e) => {
                setBaselinePolicyId(e.target.value);
                setBaselineVersion(1);
              }}
            >
              {policies.map((p) => (
                <option key={p.policy_id} value={p.policy_id}>
                  {p.name} (v{p.latest_version})
                </option>
              ))}
            </select>
          </label>
          <label>
            Candidate Policy{" "}
            <select
              value={candidatePolicyId}
              onChange={(e) => {
                const pid = e.target.value;
                setCandidatePolicyId(pid);
                const found = policies.find((p) => p.policy_id === pid);
                if (found) setCandidateVersion(found.latest_version);
              }}
            >
              <option value="">Select candidate...</option>
              {policies
                .filter((p) => !p.is_baseline)
                .map((p) => (
                  <option key={p.policy_id} value={p.policy_id}>
                    {p.name} (v{p.latest_version})
                  </option>
                ))}
            </select>
          </label>
          <label>
            Strategy{" "}
            <select
              value={routingStrategy}
              onChange={(e) => setRoutingStrategy(e.target.value as RouteMode)}
            >
              <option value="adaptive">adaptive</option>
              <option value="static_rules">static_rules</option>
              <option value="fixed_small">fixed_small</option>
              <option value="fixed_medium">fixed_medium</option>
              <option value="fixed_large">fixed_large</option>
            </select>
          </label>
          <label>
            Promotion Gates{" "}
            <select value={gateId} onChange={(e) => setGateId(e.target.value)}>
              {gates.map((g) => (
                <option key={g.gate_id} value={g.gate_id}>
                  {g.name}
                </option>
              ))}
            </select>
          </label>
        </div>
        <button onClick={handleRunEvaluation} disabled={evaluating}>
          {evaluating ? "Evaluating Policies..." : "Run Policy Evaluation"}
        </button>
      </section>

      {/* 4. Comparison Dashboard & Recommendation Report */}
      {activeEval && (
        <section className="card">
          <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <h3>4. Recommendation Report — {activeEval.collection_name}</h3>
            <div className="row" style={{ gap: 8 }}>
              <span className={gateBadgeClass(activeEval.overall_gate_status)}>
                Gate: {activeEval.overall_gate_status}
              </span>
              <span className="badge badge-warn">
                {executionKindLabel(activeEval.execution_kind)}
              </span>
            </div>
          </div>

          <p style={{ marginTop: 8 }}>
            <strong>{recommendationLabel(activeEval.recommendation)}</strong>
          </p>
          <p className="muted">{activeEval.recommendation_report.summary}</p>
          <p>
            <strong>Next Action:</strong> {activeEval.recommendation_report.next_action}
          </p>

          {activeEval.recommendation_report.unknowns_and_caveats.length > 0 && (
            <div className="disclaimer-bar" style={{ marginTop: 8 }}>
              <strong>Caveats &amp; Unknowns:</strong>{" "}
              {activeEval.recommendation_report.unknowns_and_caveats.join(" | ")}
            </div>
          )}

          <h4 style={{ marginTop: 14 }}>Promotion Gates</h4>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Gate</th>
                  <th>Threshold</th>
                  <th>Baseline</th>
                  <th>Candidate</th>
                  <th>Delta</th>
                  <th>Status</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {activeEval.gate_results.map((g) => (
                  <tr key={g.gate_name}>
                    <td>
                      <code>{g.gate_name}</code>
                    </td>
                    <td>{g.threshold}</td>
                    <td>{g.baseline_value}</td>
                    <td>{g.candidate_value}</td>
                    <td>{g.actual_delta}</td>
                    <td>
                      <span className={gateBadgeClass(g.status)}>{g.status}</span>
                    </td>
                    <td>{g.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h4 style={{ marginTop: 14 }}>Metric Deltas</h4>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Baseline</th>
                  <th>Candidate</th>
                  <th>Diff</th>
                  <th>Direction</th>
                  <th>Notes</th>
                </tr>
              </thead>
              <tbody>
                {activeEval.metric_deltas.map((m) => (
                  <tr key={m.metric}>
                    <td>
                      <strong>{m.metric}</strong> ({m.unit})
                    </td>
                    <td>{formatMetricOrUnavailable(m.baseline_value, "", 4)}</td>
                    <td>{formatMetricOrUnavailable(m.candidate_value, "", 4)}</td>
                    <td>{formatDeltaValue(m)}</td>
                    <td>{m.direction}</td>
                    <td className="muted">{m.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h4 style={{ marginTop: 14 }}>Per-Workload Comparison</h4>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Workload</th>
                  <th>Category</th>
                  <th>Baseline (Tiers / Cost)</th>
                  <th>Candidate (Tiers / Cost)</th>
                </tr>
              </thead>
              <tbody>
                {pairedOutcomes.map((row) => (
                  <tr key={row.workload_id}>
                    <td>
                      <code>{row.workload_id}</code>
                    </td>
                    <td>{row.category}</td>
                    <td>
                      {row.baseline.status} · {row.baseline.resolved_tiers.join(",") || "—"} ·{" "}
                      {formatMetricOrUnavailable(row.baseline.relative_cost_units, " RCU", 4)}
                    </td>
                    <td>
                      {row.candidate
                        ? `${row.candidate.status} · ${row.candidate.resolved_tiers.join(",") || "—"} · ${formatMetricOrUnavailable(row.candidate.relative_cost_units, " RCU", 4)}`
                        : "Missing"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* 5. Historical Evaluations */}
      <section className="card">
        <h3>5. Historical Policy Evaluations</h3>
        {evalHistory.length === 0 ? (
          <p className="muted">No policy evaluations saved yet.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Evaluation ID</th>
                  <th>Collection</th>
                  <th>Candidate</th>
                  <th>Gate Status</th>
                  <th>Recommendation</th>
                  <th>Created</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {evalHistory.map((ev) => (
                  <tr key={ev.evaluation_id}>
                    <td>
                      <code>{ev.evaluation_id}</code>
                    </td>
                    <td>{ev.collection_name}</td>
                    <td>
                      {ev.candidate_policy_id} v{ev.candidate_version}
                    </td>
                    <td>
                      <span className={gateBadgeClass(ev.overall_gate_status)}>
                        {ev.overall_gate_status}
                      </span>
                    </td>
                    <td>{ev.recommendation}</td>
                    <td>{ev.created_at.slice(0, 19).replace("T", " ")}</td>
                    <td>
                      <button onClick={() => handleOpenEvaluation(ev.evaluation_id)}>Open</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </main>
  );
}
