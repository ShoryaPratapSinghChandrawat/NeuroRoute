import { useEffect, useState } from "react";
import {
  advanceRollout,
  createRollout,
  fetchApprovals,
  fetchPolicyAuditEvents,
  fetchPolicyEvaluations,
  fetchRolloutEvents,
  fetchRolloutMetrics,
  fetchRollouts,
  fetchWorkloadCollections,
  pauseRollout,
  resumeRollout,
  rollbackRollout,
  simulateRollout,
} from "../api";
import type {
  HealthResponse,
  LifecycleAuditEvent,
  PolicyApprovalRecord,
  PolicyEvaluationSummary,
  RolloutEvent,
  RolloutMetricsSnapshot,
  RolloutMode,
  RolloutRecord,
  RolloutSimulationResult,
  RolloutStagePct,
  WorkloadCollectionSummary,
} from "../types";
import { formatDeltaValue, gateBadgeClass } from "../policyHelpers";
import {
  ROLLOUT_STAGES,
  canAdvanceRollout,
  canResumeRollout,
  nextRolloutStage,
  rolloutStatusBadgeClass,
} from "../rolloutHelpers";
import { executionKindLabel, formatMetricOrUnavailable } from "../workloadHelpers";

export function RolloutControlCenterPage({ health }: { health: HealthResponse | null }) {
  const [evaluations, setEvaluations] = useState<PolicyEvaluationSummary[]>([]);
  const [approvals, setApprovals] = useState<PolicyApprovalRecord[]>([]);
  const [selectedApprovalId, setSelectedApprovalId] = useState<string>("");
  const [collections, setCollections] = useState<WorkloadCollectionSummary[]>([]);
  const [rollouts, setRollouts] = useState<RolloutRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [pageError, setPageError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Create rollout form
  const [sourceEvalId, setSourceEvalId] = useState<string>("");
  const [rolloutMode, setRolloutMode] = useState<RolloutMode>("shadow");
  const [rolloutPct, setRolloutPct] = useState<RolloutStagePct>(5);
  const [cohortSeed, setCohortSeed] = useState<string>("default-cohort-v1");
  const [creating, setCreating] = useState<boolean>(false);

  // Active rollout inspection
  const [activeRollout, setActiveRollout] = useState<RolloutRecord | null>(null);
  const [metrics, setMetrics] = useState<RolloutMetricsSnapshot | null>(null);
  const [latestSim, setLatestSim] = useState<RolloutSimulationResult | null>(null);
  const [events, setEvents] = useState<RolloutEvent[]>([]);
  const [auditEvents, setAuditEvents] = useState<LifecycleAuditEvent[]>([]);
  const [busyAction, setBusyAction] = useState<boolean>(false);

  async function refreshAll(keepRolloutId?: string) {
    setLoading(true);
    setPageError(null);
    try {
      const [evRes, colRes, rollRes, apprRes] = await Promise.all([
        fetchPolicyEvaluations(),
        fetchWorkloadCollections(),
        fetchRollouts(),
        fetchApprovals(),
      ]);
      const eligible = evRes.evaluations.filter((e) => e.overall_gate_status === "PASS");
      const activeApprs = apprRes.approvals.filter((a) => a.decision === "approved");
      setEvaluations(eligible);
      setApprovals(activeApprs);
      setCollections(colRes.collections);
      setRollouts(rollRes.rollouts);

      if (!sourceEvalId && eligible.length > 0) {
        setSourceEvalId(eligible[0].evaluation_id);
      }
      if (!selectedApprovalId && activeApprs.length > 0) {
        setSelectedApprovalId(activeApprs[0].approval_id);
      }

      const targetId = keepRolloutId || activeRollout?.rollout_id || rollRes.rollouts[0]?.rollout_id;
      if (targetId) {
        const found = rollRes.rollouts.find((r) => r.rollout_id === targetId) ?? null;
        setActiveRollout(found);
        if (found) {
          await loadRolloutDetails(found);
        }
      }
    } catch (err) {
      setPageError((err as Error).message || "Failed to load Rollout Control Center.");
    } finally {
      setLoading(false);
    }
  }

  async function loadRolloutDetails(rollout: RolloutRecord) {
    try {
      const [mRes, evRes, audRes] = await Promise.all([
        fetchRolloutMetrics(rollout.rollout_id),
        fetchRolloutEvents(rollout.rollout_id),
        fetchPolicyAuditEvents(rollout.policy_id),
      ]);
      setMetrics(mRes);
      setEvents(evRes.events);
      setAuditEvents(audRes.audit_events);
    } catch (err) {
      setPageError((err as Error).message || "Failed to load rollout details.");
    }
  }

  useEffect(() => {
    void refreshAll();
  }, []);

  async function handleCreateRollout() {
    const selectedEv = evaluations.find((e) => e.evaluation_id === sourceEvalId);
    if (!selectedEv) {
      setPageError("Select an eligible PASSing policy evaluation first.");
      return;
    }
    const matchingApproval = approvals.find(
      (a) =>
        a.approval_id === selectedApprovalId &&
        a.source_evaluation_id === selectedEv.evaluation_id &&
        a.decision === "approved",
    );
    if (!matchingApproval) {
      setPageError(
        "An active operator approval bound to this evaluation is mandatory. " +
          "Approve the evaluation in Reliability Center first.",
      );
      return;
    }
    setCreating(true);
    setPageError(null);
    setStatusMessage(null);
    try {
      const created = await createRollout({
        policy_id: selectedEv.candidate_policy_id,
        policy_version: selectedEv.candidate_version,
        fallback_policy_id: selectedEv.baseline_policy_id,
        fallback_policy_version: selectedEv.baseline_version,
        source_evaluation_id: selectedEv.evaluation_id,
        approval_id: matchingApproval.approval_id,
        collection_id: selectedEv.collection_id,
        routing_strategy: selectedEv.routing_strategy,
        rollout_mode: rolloutMode,
        rollout_pct: rolloutPct,
        cohort_seed: cohortSeed.trim() || "default-cohort-v1",
      });
      setStatusMessage(
        `Created simulated ${created.rollout_mode} rollout ${created.rollout_id} at ${created.rollout_pct}%.`,
      );
      await refreshAll(created.rollout_id);
    } catch (err) {
      setPageError((err as Error).message || "Failed to create rollout.");
    } finally {
      setCreating(false);
    }
  }

  async function handleSimulate() {
    if (!activeRollout) return;
    setBusyAction(true);
    setPageError(null);
    setStatusMessage(null);
    try {
      const sim = await simulateRollout(activeRollout.rollout_id);
      setLatestSim(sim);
      setStatusMessage(
        sim.auto_paused
          ? `Simulation auto-paused rollout: ${sim.auto_pause_reason}`
          : `Completed ${sim.rollout_mode} simulation (${sim.overall_gate_status}).`,
      );
      await refreshAll(activeRollout.rollout_id);
    } catch (err) {
      setPageError((err as Error).message || "Simulation failed.");
    } finally {
      setBusyAction(false);
    }
  }

  async function handleAdvance() {
    if (!activeRollout) return;
    const nextPct = nextRolloutStage(activeRollout.rollout_pct);
    if (!nextPct) return;
    setBusyAction(true);
    setPageError(null);
    try {
      await advanceRollout(
        activeRollout.rollout_id,
        nextPct,
        `Advancing simulated rollout to ${nextPct}%`,
      );
      setStatusMessage(`Advanced simulated rollout to ${nextPct}%.`);
      await refreshAll(activeRollout.rollout_id);
    } catch (err) {
      setPageError((err as Error).message || "Advance failed.");
    } finally {
      setBusyAction(false);
    }
  }

  async function handlePause() {
    if (!activeRollout) return;
    setBusyAction(true);
    setPageError(null);
    try {
      await pauseRollout(activeRollout.rollout_id, "Operator paused simulated rollout");
      setStatusMessage("Rollout paused.");
      await refreshAll(activeRollout.rollout_id);
    } catch (err) {
      setPageError((err as Error).message || "Pause failed.");
    } finally {
      setBusyAction(false);
    }
  }

  async function handleResume() {
    if (!activeRollout) return;
    setBusyAction(true);
    setPageError(null);
    try {
      await resumeRollout(activeRollout.rollout_id, "Operator resumed simulated rollout");
      setStatusMessage("Rollout resumed.");
      await refreshAll(activeRollout.rollout_id);
    } catch (err) {
      setPageError((err as Error).message || "Resume failed.");
    } finally {
      setBusyAction(false);
    }
  }

  async function handleRollback() {
    if (!activeRollout) return;
    setBusyAction(true);
    setPageError(null);
    try {
      await rollbackRollout(
        activeRollout.rollout_id,
        `Rolled back to ${activeRollout.fallback_policy_id} v${activeRollout.fallback_policy_version}`,
      );
      setStatusMessage("Rollout rolled back to known-good fallback policy.");
      await refreshAll(activeRollout.rollout_id);
    } catch (err) {
      setPageError((err as Error).message || "Rollback failed.");
    } finally {
      setBusyAction(false);
    }
  }

  return (
    <main className="page-grid">
      <section className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h2>Rollout Control Center</h2>
            <p className="muted">
              Governed, reversible offline rollout simulation with deterministic cohort assignment,
              safety gates, automatic pause, and append-only audit history.
            </p>
          </div>
          <span className="badge badge-warn">
            SIMULATED / OFFLINE ONLY — NO PRODUCTION TRAFFIC ({String(health?.provider_mode || "mock").toUpperCase()})
          </span>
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

      {/* 1. Create Rollout from Eligible PASSing Evaluation */}
      <section className="card">
        <h3>1. Create Controlled Rollout (from Eligible PASSing Evaluation)</h3>
        {loading ? (
          <p className="muted">Loading eligible evaluations...</p>
        ) : evaluations.length === 0 ? (
          <p className="muted">
            No PASSing policy evaluations available yet. Run a policy evaluation in{" "}
            <strong>Policy Intelligence</strong> first.
          </p>
        ) : (
          <div className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "center" }}>
            <label>
              Eligible Evaluation{" "}
              <select value={sourceEvalId} onChange={(e) => setSourceEvalId(e.target.value)}>
                {evaluations.map((ev) => (
                  <option key={ev.evaluation_id} value={ev.evaluation_id}>
                    {ev.candidate_policy_id} v{ev.candidate_version} on {ev.collection_name} (PASS)
                  </option>
                ))}
              </select>
            </label>
            <label>
              Mandatory Operator Approval{" "}
              <select
                value={selectedApprovalId}
                onChange={(e) => setSelectedApprovalId(e.target.value)}
              >
                <option value="">Select active approval...</option>
                {approvals
                  .filter((a) => !sourceEvalId || a.source_evaluation_id === sourceEvalId)
                  .map((a) => (
                    <option key={a.approval_id} value={a.approval_id}>
                      {a.approval_id} ({a.approver_label})
                    </option>
                  ))}
              </select>
            </label>
            <label>
              Mode{" "}
              <select
                value={rolloutMode}
                onChange={(e) => setRolloutMode(e.target.value as RolloutMode)}
              >
                <option value="shadow">shadow</option>
                <option value="canary">canary</option>
              </select>
            </label>
            <label>
              Stage (%){" "}
              <select
                value={rolloutPct}
                onChange={(e) => setRolloutPct(Number(e.target.value) as RolloutStagePct)}
              >
                {ROLLOUT_STAGES.map((pct) => (
                  <option key={pct} value={pct}>
                    {pct}%
                  </option>
                ))}
              </select>
            </label>
            <label>
              Cohort Seed{" "}
              <input
                type="text"
                value={cohortSeed}
                onChange={(e) => setCohortSeed(e.target.value)}
              />
            </label>
            <button onClick={handleCreateRollout} disabled={creating}>
              {creating ? "Creating..." : "Create Simulated Rollout"}
            </button>
          </div>
        )}
        <p className="muted" style={{ marginTop: 8 }}>
          Saved workload collections available: {collections.length}. Production traffic routing is
          permanently disabled in offline mode.
        </p>
      </section>

      {/* 2. Rollout List */}
      <section className="card">
        <h3>2. Configured Rollouts</h3>
        {rollouts.length === 0 ? (
          <p className="muted">No rollouts configured yet.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Rollout ID</th>
                  <th>Policy</th>
                  <th>Fallback</th>
                  <th>Mode / Stage</th>
                  <th>Status</th>
                  <th>Last Gate</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {rollouts.map((r) => (
                  <tr key={r.rollout_id}>
                    <td>
                      <code>{r.rollout_id}</code>
                    </td>
                    <td>
                      {r.policy_id} v{r.policy_version}
                    </td>
                    <td>
                      {r.fallback_policy_id} v{r.fallback_policy_version}
                    </td>
                    <td>
                      {r.rollout_mode} · {r.rollout_pct}%
                    </td>
                    <td>
                      <span className={rolloutStatusBadgeClass(r.status)}>{r.status}</span>
                    </td>
                    <td>
                      {r.last_gate_status ? (
                        <span className={gateBadgeClass(r.last_gate_status)}>
                          {r.last_gate_status}
                        </span>
                      ) : (
                        "No simulation"
                      )}
                    </td>
                    <td>
                      <button
                        onClick={() => {
                          setActiveRollout(r);
                          void loadRolloutDetails(r);
                        }}
                      >
                        Open
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 3. Active Rollout Controls, Metrics & Timeline */}
      {activeRollout && (
        <section className="card">
          <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <h3>
              3. Rollout Control — <code>{activeRollout.rollout_id}</code>
            </h3>
            <div className="row" style={{ gap: 8 }}>
              <span className={rolloutStatusBadgeClass(activeRollout.status)}>
                {activeRollout.status} ({activeRollout.rollout_pct}%)
              </span>
              <span className="badge badge-warn">
                {executionKindLabel(activeRollout.execution_kind)}
              </span>
            </div>
          </div>

          <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 10 }}>
            <button
              onClick={handleSimulate}
              disabled={busyAction || activeRollout.status === "rolled_back"}
            >
              Run {activeRollout.rollout_mode} Simulation
            </button>
            <button
              onClick={handleAdvance}
              disabled={busyAction || !canAdvanceRollout(activeRollout)}
            >
              Advance to {nextRolloutStage(activeRollout.rollout_pct) ?? 100}%
            </button>
            <button
              onClick={handlePause}
              disabled={
                busyAction ||
                activeRollout.status === "paused" ||
                activeRollout.status === "rolled_back"
              }
            >
              Pause
            </button>
            <button
              onClick={handleResume}
              disabled={busyAction || !canResumeRollout(activeRollout)}
            >
              Resume
            </button>
            <button
              onClick={handleRollback}
              disabled={busyAction || activeRollout.status === "rolled_back"}
            >
              Roll Back to {activeRollout.fallback_policy_id} v{activeRollout.fallback_policy_version}
            </button>
          </div>

          {metrics && (
            <div style={{ marginTop: 14 }}>
              <h4>Monitoring Snapshot ({metrics.health_status})</h4>
              <p className="muted">{metrics.note}</p>
              {metrics.telemetry_available ? (
                <>
                  <p>
                    Baseline requests: <strong>{metrics.baseline_request_count}</strong> · Candidate
                    requests: <strong>{metrics.candidate_request_count}</strong>
                  </p>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Metric</th>
                          <th>Baseline</th>
                          <th>Candidate</th>
                          <th>Diff</th>
                          <th>Direction</th>
                        </tr>
                      </thead>
                      <tbody>
                        {metrics.metric_deltas.map((m) => (
                          <tr key={m.metric}>
                            <td>
                              <strong>{m.metric}</strong> ({m.unit})
                            </td>
                            <td>{formatMetricOrUnavailable(m.baseline_value, "", 4)}</td>
                            <td>{formatMetricOrUnavailable(m.candidate_value, "", 4)}</td>
                            <td>{formatDeltaValue(m)}</td>
                            <td>{m.direction}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <p className="muted">
                  Telemetry unavailable — run a simulation to collect offline measurements.
                </p>
              )}
            </div>
          )}

          {latestSim && latestSim.rollout_id === activeRollout.rollout_id && (
            <div style={{ marginTop: 14 }}>
              <h4>Latest Simulation Cohort Assignments ({latestSim.assignments.length})</h4>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Workload</th>
                      <th>Bucket</th>
                      <th>Cohort</th>
                      <th>Policy</th>
                      <th>Explanation</th>
                    </tr>
                  </thead>
                  <tbody>
                    {latestSim.assignments.map((a) => (
                      <tr key={a.workload_id}>
                        <td>
                          <code>{a.workload_id}</code>
                        </td>
                        <td>{a.bucket}</td>
                        <td>{a.assigned_cohort}</td>
                        <td>
                          {a.assigned_policy_id} v{a.assigned_policy_version}
                        </td>
                        <td className="muted">{a.explanation}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <h4 style={{ marginTop: 14 }}>Rollout Timeline ({events.length})</h4>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Event</th>
                  <th>Transition</th>
                  <th>Stage</th>
                  <th>Actor</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {events.map((e) => (
                  <tr key={e.event_id}>
                    <td>
                      <code>{e.event_type}</code>
                    </td>
                    <td>
                      {e.previous_status || "—"} → {e.new_status}
                    </td>
                    <td>{e.rollout_pct}%</td>
                    <td>{e.actor}</td>
                    <td>{e.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h4 style={{ marginTop: 14 }}>Policy Lifecycle Audit Events ({auditEvents.length})</h4>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Version</th>
                  <th>Transition</th>
                  <th>Actor</th>
                  <th>Reason</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {auditEvents.map((a) => (
                  <tr key={a.event_id}>
                    <td>v{a.version}</td>
                    <td>
                      {a.previous_state} → {a.new_state}
                    </td>
                    <td>{a.actor}</td>
                    <td>{a.reason}</td>
                    <td>{a.created_at.slice(0, 19).replace("T", " ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </main>
  );
}
