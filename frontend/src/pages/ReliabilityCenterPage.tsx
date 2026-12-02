import { useCallback, useEffect, useState } from "react";
import {
  acknowledgeRegressionAlert,
  cancelEvaluationJob,
  createApproval,
  fetchApprovals,
  fetchEvaluationJobs,
  fetchPolicyEvaluations,
  fetchRegressionAlerts,
  fetchRollouts,
  fetchRolloutTelemetry,
  resolveRegressionAlert,
  revokeApproval,
  submitEvaluationJob,
} from "../api";
import type {
  EvaluationJobRecord,
  PolicyApprovalRecord,
  PolicyEvaluationSummary,
  RegressionAlert,
  RolloutRecord,
  TelemetrySnapshot,
} from "../types";
import {
  alertStatusBadgeClass,
  approvalBadgeClass,
  formatIdentityModeLabel,
  jobStatusBadgeClass,
} from "./reliabilityHelpers";

export function ReliabilityCenterPage() {
  const [approvals, setApprovals] = useState<PolicyApprovalRecord[]>([]);
  const [evaluations, setEvaluations] = useState<PolicyEvaluationSummary[]>([]);
  const [jobs, setJobs] = useState<EvaluationJobRecord[]>([]);
  const [rollouts, setRollouts] = useState<RolloutRecord[]>([]);
  const [selectedRolloutId, setSelectedRolloutId] = useState<string>("");
  const [snapshots, setSnapshots] = useState<TelemetrySnapshot[]>([]);
  const [alerts, setAlerts] = useState<RegressionAlert[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Approval form state
  const [sourceEvalId, setSourceEvalId] = useState<string>("");
  const [approverLabel, setApproverLabel] = useState<string>("local-operator");
  const [approvalReason, setApprovalReason] = useState<string>(
    "Verified offline mock evaluation metrics.",
  );

  const loadAll = useCallback(async () => {
    try {
      setError(null);
      const [apprRes, evalRes, jobRes, rollRes, alertRes] = await Promise.all([
        fetchApprovals(),
        fetchPolicyEvaluations(),
        fetchEvaluationJobs(),
        fetchRollouts(),
        fetchRegressionAlerts(),
      ]);
      setApprovals(apprRes.approvals);
      setEvaluations(evalRes.evaluations);
      setJobs(jobRes.jobs);
      setRollouts(rollRes.rollouts);
      setAlerts(alertRes.alerts);
      if (!sourceEvalId && evalRes.evaluations.length > 0) {
        const passEval = evalRes.evaluations.find((e) => e.overall_gate_status === "PASS");
        setSourceEvalId((passEval ?? evalRes.evaluations[0]).evaluation_id);
      }
      if (!selectedRolloutId && rollRes.rollouts.length > 0) {
        setSelectedRolloutId(rollRes.rollouts[0].rollout_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Reliability Center data.");
    }
  }, [selectedRolloutId, sourceEvalId]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (!selectedRolloutId) {
      setSnapshots([]);
      return;
    }
    void fetchRolloutTelemetry(selectedRolloutId)
      .then((res) => setSnapshots(res.snapshots))
      .catch(() => setSnapshots([]));
  }, [selectedRolloutId]);

  async function handleCreateApproval(decision: "approved" | "rejected") {
    if (!sourceEvalId) return;
    setBusy(true);
    try {
      await createApproval({
        source_evaluation_id: sourceEvalId,
        decision,
        approver_label: approverLabel.trim() || "local-operator",
        reason: approvalReason.trim() || "Operator decision",
      });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to record approval.");
    } finally {
      setBusy(false);
    }
  }

  async function handleRevoke(approvalId: string) {
    setBusy(true);
    try {
      await revokeApproval(approvalId, "Revoked from Reliability Center", approverLabel);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to revoke approval.");
    } finally {
      setBusy(false);
    }
  }

  async function handleSubmitJob() {
    setBusy(true);
    try {
      await submitEvaluationJob({
        job_type: "policy_evaluation",
        payload: { source: "reliability_center_ui" },
      });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit async evaluation job.");
    } finally {
      setBusy(false);
    }
  }

  async function handleCancelJob(jobId: string) {
    setBusy(true);
    try {
      await cancelEvaluationJob(jobId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cancel job.");
    } finally {
      setBusy(false);
    }
  }

  async function handleAckAlert(alertId: string) {
    setBusy(true);
    try {
      await acknowledgeRegressionAlert(alertId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to acknowledge alert.");
    } finally {
      setBusy(false);
    }
  }

  async function handleResolveAlert(alertId: string) {
    setBusy(true);
    try {
      await resolveRegressionAlert(alertId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resolve alert.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-amber-700/50 bg-amber-950/30 p-4 text-sm text-amber-200">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="mr-2 rounded bg-amber-500/20 px-2 py-0.5 font-mono text-xs font-semibold text-amber-300">
              SIMULATED / OFFLINE
            </span>
            <strong>Reliability & Governance Center (Sprint 4)</strong> — Mock-only offline
            governance. Paid dispatch remains blocked. Approvals use{" "}
            <code className="text-amber-300">local_operator_self_assertion</code> (not SSO/RBAC).
          </div>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1 text-xs text-slate-200 hover:bg-slate-700"
          >
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-700/60 bg-rose-950/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Operator Approvals */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
        <h2 className="text-base font-semibold text-slate-100">
          1. Operator Approvals (Evidence-Bound)
        </h2>
        <div className="grid gap-3 md:grid-cols-3">
          <label className="text-xs text-slate-400">
            Source Evaluation
            <select
              value={sourceEvalId}
              onChange={(e) => setSourceEvalId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100"
            >
              <option value="">Select evaluation...</option>
              {evaluations.map((ev) => (
                <option key={ev.evaluation_id} value={ev.evaluation_id}>
                  {ev.evaluation_id} ({ev.candidate_policy_id} v{ev.candidate_version} —{" "}
                  {ev.overall_gate_status})
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs text-slate-400">
            Operator Label (Self-Asserted)
            <input
              value={approverLabel}
              onChange={(e) => setApproverLabel(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100"
            />
          </label>
          <label className="text-xs text-slate-400">
            Rationale
            <input
              value={approvalReason}
              onChange={(e) => setApprovalReason(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100"
            />
          </label>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            disabled={busy || !sourceEvalId}
            onClick={() => void handleCreateApproval("approved")}
            className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            Approve Evaluation
          </button>
          <button
            type="button"
            disabled={busy || !sourceEvalId}
            onClick={() => void handleCreateApproval("rejected")}
            className="rounded-lg bg-rose-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-600 disabled:opacity-50"
          >
            Reject Evaluation
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3">Approval ID</th>
                <th className="py-2 pr-3">Policy</th>
                <th className="py-2 pr-3">Decision</th>
                <th className="py-2 pr-3">Identity Mode</th>
                <th className="py-2 pr-3">Operator</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {approvals.map((a) => (
                <tr key={a.approval_id}>
                  <td className="py-2 pr-3 font-mono">{a.approval_id}</td>
                  <td className="py-2 pr-3">
                    {a.policy_id} v{a.policy_version} ({a.routing_strategy})
                  </td>
                  <td className="py-2 pr-3">
                    <span
                      className={`rounded border px-2 py-0.5 text-[11px] ${approvalBadgeClass(a.decision)}`}
                    >
                      {a.decision}
                    </span>
                  </td>
                  <td className="py-2 pr-3 text-slate-400">
                    {formatIdentityModeLabel(a.identity_verification_mode)}
                  </td>
                  <td className="py-2 pr-3">{a.approver_label}</td>
                  <td className="py-2">
                    {a.decision === "approved" && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleRevoke(a.approval_id)}
                        className="rounded border border-amber-700 px-2 py-0.5 text-[11px] text-amber-300 hover:bg-amber-950"
                      >
                        Revoke
                      </button>
                    )}
                  </td>
                </tr>
              ))}
              {approvals.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-3 text-slate-500">
                    No operator approvals recorded yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Durable Async Evaluation Jobs */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-100">
            2. Durable Asynchronous Evaluation Jobs (SQLite-Backed)
          </h2>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleSubmitJob()}
            className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-50"
          >
            Submit Async Job (HTTP 202)
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3">Job ID</th>
                <th className="py-2 pr-3">Type</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Progress</th>
                <th className="py-2 pr-3">Created</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {jobs.map((j) => (
                <tr key={j.job_id}>
                  <td className="py-2 pr-3 font-mono">{j.job_id}</td>
                  <td className="py-2 pr-3">{j.job_type}</td>
                  <td className="py-2 pr-3">
                    <span
                      className={`rounded border px-2 py-0.5 text-[11px] ${jobStatusBadgeClass(j.status)}`}
                    >
                      {j.status}
                    </span>
                  </td>
                  <td className="py-2 pr-3">{j.progress_pct}%</td>
                  <td className="py-2 pr-3 text-slate-400">{j.created_at}</td>
                  <td className="py-2">
                    {(j.status === "queued" || j.status === "running") && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleCancelJob(j.job_id)}
                        className="rounded border border-rose-700 px-2 py-0.5 text-[11px] text-rose-300 hover:bg-rose-950"
                      >
                        Cancel
                      </button>
                    )}
                  </td>
                </tr>
              ))}
              {jobs.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-3 text-slate-500">
                    No async evaluation jobs submitted yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Historical Telemetry & Regression Alerts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-100">
              3. Historical Telemetry Snapshots
            </h2>
            <select
              value={selectedRolloutId}
              onChange={(e) => setSelectedRolloutId(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200"
            >
              <option value="">Select rollout...</option>
              {rollouts.map((r) => (
                <option key={r.rollout_id} value={r.rollout_id}>
                  {r.rollout_id} ({r.policy_id} v{r.policy_version})
                </option>
              ))}
            </select>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-2">Snapshot</th>
                  <th className="py-2 pr-2">Pct</th>
                  <th className="py-2 pr-2">Gate</th>
                  <th className="py-2">Auto-Paused</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {snapshots.map((s) => (
                  <tr key={s.snapshot_id}>
                    <td className="py-2 pr-2 font-mono">{s.snapshot_id}</td>
                    <td className="py-2 pr-2">{s.rollout_pct}%</td>
                    <td className="py-2 pr-2">{s.overall_gate_status}</td>
                    <td className="py-2">{s.auto_paused ? "Yes" : "No"}</td>
                  </tr>
                ))}
                {snapshots.length === 0 && (
                  <tr>
                    <td colSpan={4} className="py-3 text-slate-500">
                      No telemetry snapshots for the selected rollout.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h2 className="text-base font-semibold text-slate-100">
            4. Deterministic Regression Alerts
          </h2>
          <div className="space-y-2">
            {alerts.map((al) => (
              <div
                key={al.alert_id}
                className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-slate-200">{al.trigger_metric}</span>
                  <span
                    className={`rounded border px-2 py-0.5 text-[11px] ${alertStatusBadgeClass(al.status)}`}
                  >
                    {al.status}
                  </span>
                </div>
                <p className="text-slate-400">{al.message}</p>
                <div className="flex items-center justify-between text-[11px] text-slate-500">
                  <span>
                    Observed: {al.observed_value} | Threshold: {al.threshold}
                  </span>
                  <div className="flex gap-2">
                    {al.status === "open" && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleAckAlert(al.alert_id)}
                        className="rounded border border-amber-700 px-2 py-0.5 text-amber-300 hover:bg-amber-950"
                      >
                        Acknowledge
                      </button>
                    )}
                    {al.status !== "resolved" && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleResolveAlert(al.alert_id)}
                        className="rounded border border-emerald-700 px-2 py-0.5 text-emerald-300 hover:bg-emerald-950"
                      >
                        Resolve
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}
            {alerts.length === 0 && (
              <p className="text-xs text-slate-500">No regression alerts recorded.</p>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
