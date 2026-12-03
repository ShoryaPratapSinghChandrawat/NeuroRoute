import { useCallback, useEffect, useState } from "react";
import {
  acknowledgeRegressionAlert,
  cancelEvaluationJob,
  createApproval,
  createPolicyBenchmark,
  createSpendCapPlan,
  createSpendScenarioReport,
  fetchApprovals,
  fetchEvaluationJobs,
  fetchPolicies,
  fetchPolicyEvaluations,
  fetchRegressionAlerts,
  fetchRollouts,
  fetchRolloutTelemetry,
  fetchWorkloadCollections,
  listPolicyBenchmarks,
  listSpendCapPlans,
  listSpendScenarioReports,
  resolveRegressionAlert,
  retryEvaluationJob,
  revokeApproval,
  submitEvaluationJob,
} from "../api";
import type {
  EvaluationJobRecord,
  PolicyApprovalRecord,
  PolicyBenchmarkReportRecord,
  PolicyEvaluationSummary,
  PolicySummary,
  RegressionAlert,
  RolloutRecord,
  RouteMode,
  SpendCapPlanRecord,
  SpendScenarioReportRecord,
  TelemetrySnapshot,
  WorkloadCollectionSummary,
} from "../types";
import {
  checkEvaluationCompatibility,
  formatBenchmarkMetric,
  paretoBadgeLabel,
  selectActiveBenchmarkReport,
  summarizeCategoryRegressions,
} from "../benchmarkHelpers";
import {
  alertStatusBadgeClass,
  approvalBadgeClass,
  formatIdentityModeLabel,
  jobStatusBadgeClass,
} from "./reliabilityHelpers";

const STRATEGIES: RouteMode[] = [
  "adaptive",
  "static_rules",
  "fixed_small",
  "fixed_medium",
  "fixed_large",
  "fixed_max",
];

export function ReliabilityCenterPage() {
  const [approvals, setApprovals] = useState<PolicyApprovalRecord[]>([]);
  const [evaluations, setEvaluations] = useState<PolicyEvaluationSummary[]>([]);
  const [collections, setCollections] = useState<WorkloadCollectionSummary[]>([]);
  const [policies, setPolicies] = useState<PolicySummary[]>([]);
  const [spendCapPlans, setSpendCapPlans] = useState<SpendCapPlanRecord[]>([]);
  const [scenarioReports, setScenarioReports] = useState<SpendScenarioReportRecord[]>([]);
  const [selectedScenarioReportId, setSelectedScenarioReportId] = useState<string>("");
  const [benchmarkReports, setBenchmarkReports] = useState<PolicyBenchmarkReportRecord[]>([]);
  const [selectedBenchmarkReportId, setSelectedBenchmarkReportId] = useState<string>("");
  const [selectedBenchmarkEvalIds, setSelectedBenchmarkEvalIds] = useState<string[]>([]);
  const [scapMode, setScapMode] = useState<"shadow" | "canary">("shadow");
  const [scapPct, setScapPct] = useState<5 | 25 | 50 | 100>(5);
  const [scapMaxUnits, setScapMaxUnits] = useState<string>("25.0");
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

  // Real Async Policy Evaluation Job form state (Sprint 5)
  const [jobCollectionId, setJobCollectionId] = useState<string>("");
  const [jobBaselinePolicyId, setJobBaselinePolicyId] = useState<string>("baseline-active");
  const [jobCandidatePolicyId, setJobCandidatePolicyId] = useState<string>("");
  const [jobStrategy, setJobStrategy] = useState<RouteMode>("adaptive");
  const [jobIdempotencyKey, setJobIdempotencyKey] = useState<string>("");

  const loadAll = useCallback(async () => {
    try {
      setError(null);
      const [apprRes, evalRes, jobRes, rollRes, alertRes, colRes, polRes, scapRes, scenRes, bmkRes] =
        await Promise.all([
          fetchApprovals(),
          fetchPolicyEvaluations(),
          fetchEvaluationJobs(),
          fetchRollouts(),
          fetchRegressionAlerts(),
          fetchWorkloadCollections(),
          fetchPolicies(),
          listSpendCapPlans(),
          listSpendScenarioReports(),
          listPolicyBenchmarks(),
        ]);
      setApprovals(apprRes.approvals);
      setEvaluations(evalRes.evaluations);
      setJobs(jobRes.jobs);
      setRollouts(rollRes.rollouts);
      setAlerts(alertRes.alerts);
      setCollections(colRes.collections);
      setPolicies(polRes.policies);
      setSpendCapPlans(scapRes.plans);
      setScenarioReports(scenRes.reports);
      setBenchmarkReports(bmkRes.reports);
      if (!selectedScenarioReportId && scenRes.reports.length > 0) {
        setSelectedScenarioReportId(scenRes.reports[0].report_id);
      }
      if (!selectedBenchmarkReportId && bmkRes.reports.length > 0) {
        setSelectedBenchmarkReportId(bmkRes.reports[0].report_id);
      }

      if (!sourceEvalId && evalRes.evaluations.length > 0) {
        const passEval = evalRes.evaluations.find((e) => e.overall_gate_status === "PASS");
        setSourceEvalId((passEval ?? evalRes.evaluations[0]).evaluation_id);
      }
      if (!selectedRolloutId && rollRes.rollouts.length > 0) {
        setSelectedRolloutId(rollRes.rollouts[0].rollout_id);
      }
      if (!jobCollectionId && colRes.collections.length > 0) {
        setJobCollectionId(colRes.collections[0].collection_id);
      }
      if (!jobCandidatePolicyId && polRes.policies.length > 0) {
        const nonBase = polRes.policies.find((p) => p.policy_id !== "baseline-active");
        setJobCandidatePolicyId((nonBase ?? polRes.policies[0]).policy_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Reliability Center data.");
    }
  }, [jobCandidatePolicyId, jobCollectionId, selectedRolloutId, sourceEvalId]);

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
    if (!jobCollectionId || !jobCandidatePolicyId) return;
    setBusy(true);
    try {
      const basePol = policies.find((p) => p.policy_id === jobBaselinePolicyId);
      const candPol = policies.find((p) => p.policy_id === jobCandidatePolicyId);
      await submitEvaluationJob({
        job_type: "policy_evaluation",
        payload: {
          collection_id: jobCollectionId,
          baseline_policy_id: jobBaselinePolicyId,
          baseline_version: basePol?.latest_version ?? 1,
          candidate_policy_id: jobCandidatePolicyId,
          candidate_version: candPol?.latest_version ?? 1,
          routing_strategy: jobStrategy,
        },
        idempotency_key: jobIdempotencyKey.trim() || undefined,
      });
      setJobIdempotencyKey("");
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

  async function handleRetryJob(jobId: string) {
    setBusy(true);
    try {
      await retryEvaluationJob(jobId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to retry interrupted job.");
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

  async function handleCreateSpendCapPlan() {
    const selectedEval = evaluations.find((e) => e.evaluation_id === sourceEvalId);
    const maxCap = Number(scapMaxUnits);
    if (!selectedEval || !Number.isFinite(maxCap) || maxCap <= 0) {
      setError("Select a source evaluation and enter a positive simulated cost-unit cap.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await createSpendCapPlan({
        source_evaluation_id: selectedEval.evaluation_id,
        collection_id: selectedEval.collection_id,
        rollout_mode: scapMode,
        rollout_pct: scapPct,
        max_cost_cap_units: maxCap,
      });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create spend-cap plan.");
    } finally {
      setBusy(false);
    }
  }

  async function handleCreateScenarioReport() {
    const selectedEval = evaluations.find((e) => e.evaluation_id === sourceEvalId);
    const maxCap = Number(scapMaxUnits);
    if (!selectedEval || !Number.isFinite(maxCap) || maxCap <= 0) {
      setError("Select a source evaluation and enter a positive simulated cost-unit cap.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const created = await createSpendScenarioReport({
        source_evaluation_id: selectedEval.evaluation_id,
        collection_id: selectedEval.collection_id,
        max_cost_cap_units: maxCap,
      });
      setSelectedScenarioReportId(created.report_id);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create spend scenario report.");
    } finally {
      setBusy(false);
    }
  }

  const activeScenarioReport =
    scenarioReports.find((r) => r.report_id === selectedScenarioReportId) ??
    scenarioReports[0] ??
    null;

  const selectedBenchmarkEvals = evaluations.filter((e) =>
    selectedBenchmarkEvalIds.includes(e.evaluation_id),
  );
  const benchmarkCompat = checkEvaluationCompatibility(selectedBenchmarkEvals);
  const activeBenchmarkReport = selectActiveBenchmarkReport(
    benchmarkReports,
    selectedBenchmarkReportId,
  );

  function toggleBenchmarkEval(evalId: string) {
    setSelectedBenchmarkEvalIds((prev) =>
      prev.includes(evalId) ? prev.filter((id) => id !== evalId) : [...prev, evalId],
    );
  }

  async function handleCreateBenchmarkReport() {
    if (!benchmarkCompat.compatible) {
      setError(benchmarkCompat.reasons.join(" "));
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const created = await createPolicyBenchmark({
        evaluation_ids: selectedBenchmarkEvalIds,
      });
      setSelectedBenchmarkReportId(created.report_id);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create benchmark report.");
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
            <strong>Reliability &amp; Governance Center</strong> — Mock-only offline
            governance with live single-process SQLite worker. Paid dispatch remains blocked.
            Approvals use <code className="text-amber-300">local_operator_self_assertion</code>{" "}
            (not SSO/RBAC).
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
          1. Mandatory Operator Approvals (Evidence-Bound)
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
                        Revoke (Pauses Rollouts)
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
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
        <h2 className="text-base font-semibold text-slate-100">
          2. Durable Asynchronous Evaluation Jobs (Single-Process SQLite Worker)
        </h2>
        <div className="grid gap-3 md:grid-cols-5">
          <label className="text-xs text-slate-400">
            Workload Collection
            <select
              value={jobCollectionId}
              onChange={(e) => setJobCollectionId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100"
            >
              <option value="">Select collection...</option>
              {collections.map((c) => (
                <option key={c.collection_id} value={c.collection_id}>
                  {c.name} ({c.record_count})
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs text-slate-400">
            Baseline Policy
            <select
              value={jobBaselinePolicyId}
              onChange={(e) => setJobBaselinePolicyId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100"
            >
              {policies.map((p) => (
                <option key={p.policy_id} value={p.policy_id}>
                  {p.name} (v{p.latest_version})
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs text-slate-400">
            Candidate Policy
            <select
              value={jobCandidatePolicyId}
              onChange={(e) => setJobCandidatePolicyId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100"
            >
              <option value="">Select candidate...</option>
              {policies.map((p) => (
                <option key={p.policy_id} value={p.policy_id}>
                  {p.name} (v{p.latest_version})
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs text-slate-400">
            Routing Strategy
            <select
              value={jobStrategy}
              onChange={(e) => setJobStrategy(e.target.value as RouteMode)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100"
            >
              {STRATEGIES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs text-slate-400">
            Idempotency Key (Optional)
            <input
              value={jobIdempotencyKey}
              onChange={(e) => setJobIdempotencyKey(e.target.value)}
              placeholder="e.g. eval-run-01"
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100"
            />
          </label>
        </div>
        <div>
          <button
            type="button"
            disabled={busy || !jobCollectionId || !jobCandidatePolicyId}
            onClick={() => void handleSubmitJob()}
            className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-50"
          >
            Submit Async Policy Evaluation (HTTP 202)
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
                <th className="py-2 pr-3">Result / Error</th>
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
                  <td className="py-2 pr-3">
                    {j.progress_pct}% ({j.current_stage})
                  </td>
                  <td className="py-2 pr-3 font-mono text-[11px] text-slate-400">
                    {j.result_ref
                      ? JSON.stringify(j.result_ref)
                      : j.error_detail || j.error_message || "—"}
                  </td>
                  <td className="py-2 flex gap-1.5">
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
                    {j.status === "interrupted" && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleRetryJob(j.job_id)}
                        className="rounded border border-sky-700 px-2 py-0.5 text-[11px] text-sky-300 hover:bg-sky-950"
                      >
                        Retry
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
              3. Historical Telemetry (Baseline vs Candidate)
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
                  <th className="py-2 pr-2">Pct</th>
                  <th className="py-2 pr-2">Cohorts (B/C)</th>
                  <th className="py-2 pr-2">Cost (B/C)</th>
                  <th className="py-2 pr-2">Gate</th>
                  <th className="py-2">Paused</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {snapshots.map((s) => (
                  <tr key={s.snapshot_id}>
                    <td className="py-2 pr-2">{s.rollout_pct}%</td>
                    <td className="py-2 pr-2">
                      {s.baseline_cohort_size ?? "—"} / {s.candidate_cohort_size ?? "—"}
                    </td>
                    <td className="py-2 pr-2 font-mono">
                      {s.baseline_mean_cost_units != null
                        ? s.baseline_mean_cost_units.toFixed(2)
                        : "—"}{" "}
                      /{" "}
                      {s.candidate_mean_cost_units != null
                        ? s.candidate_mean_cost_units.toFixed(2)
                        : "—"}
                    </td>
                    <td className="py-2 pr-2">{s.overall_gate_status}</td>
                    <td className="py-2">{s.auto_paused ? "Yes" : "No"}</td>
                  </tr>
                ))}
                {snapshots.length === 0 && (
                  <tr>
                    <td colSpan={5} className="py-3 text-slate-500">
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

      {/* Sprint 6: Offline Spend-Cap Planner */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Offline Spend-Cap Planner (Simulated Relative Cost Units)
            </h3>
            <p className="text-xs text-slate-400">
              Preflight projection in simulated relative cost units (RCU) from pinned offline mock
              evaluations. Not real currency (no USD/INR) and does not bypass operator approvals or
              enable live/paid provider dispatch.
            </p>
          </div>
          <span className="rounded-full border border-amber-700/60 bg-amber-950/40 px-2.5 py-0.5 text-[11px] font-medium text-amber-300">
            simulated_mock · RCU only
          </span>
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-4">
          <select
            aria-label="Spend-cap rollout mode"
            value={scapMode}
            onChange={(e) => setScapMode(e.target.value as "shadow" | "canary")}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
          >
            <option value="shadow">Shadow (Baseline + Candidate)</option>
            <option value="canary">Canary (Weighted Split)</option>
          </select>
          <select
            aria-label="Spend-cap rollout percentage"
            value={scapPct}
            onChange={(e) => setScapPct(Number(e.target.value) as 5 | 25 | 50 | 100)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
          >
            <option value={5}>5% stage</option>
            <option value={25}>25% stage</option>
            <option value={50}>50% stage</option>
            <option value={100}>100% stage</option>
          </select>
          <input
            aria-label="Max simulated cost-unit cap (RCU)"
            type="number"
            min="0.01"
            step="0.5"
            value={scapMaxUnits}
            onChange={(e) => setScapMaxUnits(e.target.value)}
            placeholder="Max cap (RCU)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
          />
          <button
            type="button"
            disabled={busy || !sourceEvalId}
            onClick={() => void handleCreateSpendCapPlan()}
            className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            Compute &amp; Save Preflight Plan
          </button>
        </div>

        <div className="space-y-2 max-h-56 overflow-y-auto">
          {spendCapPlans.map((plan) => (
            <div
              key={plan.plan_id}
              className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-slate-200">
                  {plan.plan_id} · {plan.rollout_mode} ({plan.rollout_pct}%)
                </span>
                <span
                  className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                    plan.status === "PASS"
                      ? "border-emerald-700 bg-emerald-950/50 text-emerald-300"
                      : plan.status === "BLOCKED"
                        ? "border-rose-700 bg-rose-950/50 text-rose-300"
                        : "border-amber-700 bg-amber-950/50 text-amber-300"
                  }`}
                >
                  {plan.status}
                </span>
              </div>
              <p className="mt-1 text-slate-400">
                Projected:{" "}
                <span className="font-mono text-slate-200">
                  {plan.projected_combined_cost_units !== null
                    ? `${plan.projected_combined_cost_units.toFixed(4)} RCU`
                    : "INSUFFICIENT_EVIDENCE"}
                </span>{" "}
                / Cap:{" "}
                <span className="font-mono text-slate-200">
                  {plan.max_cost_cap_units.toFixed(4)} RCU
                </span>{" "}
                · {plan.reason}
              </p>
            </div>
          ))}
          {spendCapPlans.length === 0 && (
            <p className="text-xs text-slate-500">
              No offline spend-cap preflight plans recorded yet.
            </p>
          )}
        </div>
      </section>

      {/* Sprint 7: Offline Spend Scenario Explorer */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Spend Scenario Explorer (Shadow + All Canary Stages)
            </h3>
            <p className="text-xs text-slate-400">
              Offline expected exposure projections in simulated relative cost units (RCU) from
              pinned mock evidence. A scenario PASS does not authorize rollout creation; operator
              approval remains mandatory and live/paid provider dispatch remains blocked.
            </p>
          </div>
          <div className="flex items-center gap-2">
            {scenarioReports.length > 0 && (
              <select
                aria-label="Saved spend scenario reports"
                value={activeScenarioReport?.report_id ?? ""}
                onChange={(e) => setSelectedScenarioReportId(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100"
              >
                {scenarioReports.map((r) => (
                  <option key={r.report_id} value={r.report_id}>
                    {r.report_id} · cap {r.max_cost_cap_units} RCU
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              disabled={busy || !sourceEvalId}
              onClick={() => void handleCreateScenarioReport()}
              className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              Compare All Stages
            </button>
          </div>
        </div>

        {activeScenarioReport ? (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
              <span>
                Source Evaluation Gate:{" "}
                <strong className="font-mono text-amber-300">
                  {activeScenarioReport.source_gate_status}
                </strong>
              </span>
              <span>
                Cap:{" "}
                <strong className="font-mono">
                  {activeScenarioReport.max_cost_cap_units.toFixed(4)} RCU
                </strong>
              </span>
              <span>
                Workloads: <strong className="font-mono">{activeScenarioReport.workload_count}</strong>
              </span>
              {activeScenarioReport.highest_cost_scenario && (
                <span>
                  Highest-cost scenario:{" "}
                  <strong className="font-mono text-rose-300">
                    {activeScenarioReport.highest_cost_scenario}
                  </strong>
                </span>
              )}
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-1.5 pr-3">Scenario</th>
                    <th className="py-1.5 pr-3 text-right">Candidate %</th>
                    <th className="py-1.5 pr-3 text-right">Projected baseline RCU</th>
                    <th className="py-1.5 pr-3 text-right">Projected candidate RCU</th>
                    <th className="py-1.5 pr-3 text-right">Combined RCU</th>
                    <th className="py-1.5 pr-3 text-right">Headroom</th>
                    <th className="py-1.5">Cap result</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {activeScenarioReport.scenarios.map((row) => {
                    const isHighest =
                      row.scenario_name === activeScenarioReport.highest_cost_scenario;
                    return (
                      <tr
                        key={row.scenario_name}
                        className={
                          row.status === "BLOCKED"
                            ? "bg-rose-950/25"
                            : isHighest
                              ? "bg-amber-950/20"
                              : ""
                        }
                      >
                        <td className="py-1.5 pr-3 font-mono text-slate-200">
                          {row.scenario_name}
                          {isHighest && (
                            <span className="ml-1.5 rounded bg-amber-900/60 px-1 py-0.5 text-[10px] text-amber-200">
                              MAX
                            </span>
                          )}
                        </td>
                        <td className="py-1.5 pr-3 text-right font-mono text-slate-300">
                          {row.rollout_mode === "shadow" ? "100% (dual)" : `${row.candidate_pct}%`}
                        </td>
                        <td className="py-1.5 pr-3 text-right font-mono text-slate-300">
                          {row.projected_baseline_cost_units !== null
                            ? row.projected_baseline_cost_units.toFixed(4)
                            : "—"}
                        </td>
                        <td className="py-1.5 pr-3 text-right font-mono text-slate-300">
                          {row.projected_candidate_cost_units !== null
                            ? row.projected_candidate_cost_units.toFixed(4)
                            : "—"}
                        </td>
                        <td className="py-1.5 pr-3 text-right font-mono font-semibold text-slate-100">
                          {row.projected_combined_cost_units !== null
                            ? row.projected_combined_cost_units.toFixed(4)
                            : "—"}
                        </td>
                        <td className="py-1.5 pr-3 text-right font-mono text-slate-300">
                          {row.headroom_cost_units !== null
                            ? row.headroom_cost_units.toFixed(4)
                            : "—"}
                        </td>
                        <td className="py-1.5">
                          <span
                            className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                              row.status === "PASS"
                                ? "border-emerald-700 bg-emerald-950/50 text-emerald-300"
                                : row.status === "BLOCKED"
                                  ? "border-rose-700 bg-rose-950/50 text-rose-300"
                                  : "border-amber-700 bg-amber-950/50 text-amber-300"
                            }`}
                          >
                            {row.status}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <p className="text-xs text-slate-500">
            Click &ldquo;Compare All Stages&rdquo; to generate an immutable shadow + 6-stage canary
            cost projection report.
          </p>
        )}
      </section>

      {/* Policy Benchmark & Evidence Explorer */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Policy Benchmark &amp; Evidence Explorer
            </h3>
            <p className="text-xs text-slate-400">
              Compare multiple candidates pinned to the exact same collection, baseline, and
              routing strategy. Pareto analysis is analytical only and never authorizes rollout
              creation or enables live/paid provider dispatch.
            </p>
          </div>
          <div className="flex items-center gap-2">
            {benchmarkReports.length > 0 && (
              <select
                aria-label="Saved policy benchmark reports"
                value={activeBenchmarkReport?.report_id ?? ""}
                onChange={(e) => setSelectedBenchmarkReportId(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100"
              >
                {benchmarkReports.map((r) => (
                  <option key={r.report_id} value={r.report_id}>
                    {r.report_id} · {r.source_evaluation_ids.length} candidates
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              disabled={busy || !benchmarkCompat.compatible}
              onClick={() => void handleCreateBenchmarkReport()}
              className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              Run &amp; Save Benchmark
            </button>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {evaluations.slice(0, 12).map((ev) => {
            const checked = selectedBenchmarkEvalIds.includes(ev.evaluation_id);
            return (
              <button
                key={ev.evaluation_id}
                type="button"
                onClick={() => toggleBenchmarkEval(ev.evaluation_id)}
                className={`rounded-lg border px-2.5 py-1 text-xs font-mono ${
                  checked
                    ? "border-indigo-500 bg-indigo-950/60 text-indigo-200"
                    : "border-slate-700 bg-slate-950/60 text-slate-400 hover:text-slate-200"
                }`}
              >
                {ev.candidate_policy_id}@v{ev.candidate_version} ({ev.evaluation_id.slice(0, 10)}) ·{" "}
                {ev.overall_gate_status}
              </button>
            );
          })}
        </div>

        {selectedBenchmarkEvalIds.length > 0 && !benchmarkCompat.compatible && (
          <div className="rounded-lg border border-amber-700/60 bg-amber-950/30 p-2 text-xs text-amber-200">
            {benchmarkCompat.reasons.join(" ")}
          </div>
        )}

        {activeBenchmarkReport ? (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
              <span>
                Report: <strong className="font-mono">{activeBenchmarkReport.report_id}</strong>
              </span>
              <span>
                Collection:{" "}
                <strong className="font-mono">{activeBenchmarkReport.collection_id}</strong>{" "}
                <span className="font-mono text-[10px] text-slate-500">
                  (sha256: {activeBenchmarkReport.collection_hash})
                </span>
              </span>
              <span>
                Baseline:{" "}
                <strong className="font-mono">
                  {activeBenchmarkReport.baseline_policy_id}@v
                  {activeBenchmarkReport.baseline_version}
                </strong>{" "}
                <span className="font-mono text-[10px] text-slate-500">
                  (sha256: {activeBenchmarkReport.baseline_hash})
                </span>
              </span>
              <span>
                Strategy:{" "}
                <strong className="font-mono">{activeBenchmarkReport.routing_strategy}</strong>
              </span>
              {(() => {
                const reg = summarizeCategoryRegressions(activeBenchmarkReport.categories);
                return reg.regressedCategories.length > 0 ? (
                  <span className="text-rose-300">
                    Category regressions: {reg.regressedCategories.join(", ")}
                  </span>
                ) : null;
              })()}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-1.5 pr-3">Candidate (Eval ID)</th>
                    <th className="py-1.5 pr-3 text-right">Success</th>
                    <th className="py-1.5 pr-3 text-right">Grader</th>
                    <th className="py-1.5 pr-3 text-right">Mean Latency</th>
                    <th className="py-1.5 pr-3 text-right">Mean Cost</th>
                    <th className="py-1.5 pr-3">Source Gate</th>
                    <th className="py-1.5 pr-3">Pareto</th>
                    <th className="py-1.5">Promotion Eligible</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {activeBenchmarkReport.candidates.map((c) => (
                    <tr key={c.evaluation_id}>
                      <td className="py-1.5 pr-3 font-mono text-slate-200">
                        <div>
                          {c.candidate_policy_id}@v{c.candidate_version}
                        </div>
                        <div className="text-[10px] text-slate-500">
                          eval: {c.evaluation_id} · hash: {c.candidate_hash}
                        </div>
                        {c.missing_evidence_reasons.length > 0 && (
                          <div className="text-[10px] text-amber-300">
                            Missing: {c.missing_evidence_reasons.join(", ")}
                          </div>
                        )}
                      </td>
                      <td className="py-1.5 pr-3 text-right font-mono">
                        <div>{formatBenchmarkMetric(c.success_rate, "pct")}</div>
                        <div className="text-[10px] text-slate-500">
                          n={c.sample_count} workloads
                        </div>
                      </td>
                      <td className="py-1.5 pr-3 text-right font-mono">
                        <div>{formatBenchmarkMetric(c.grader_pass_rate, "pct")}</div>
                        <div
                          className={`text-[10px] ${
                            c.graded_workload_count < c.sample_count
                              ? "text-amber-300"
                              : "text-slate-500"
                          }`}
                        >
                          graded: {c.graded_workload_count}/{c.sample_count}
                        </div>
                      </td>
                      <td className="py-1.5 pr-3 text-right font-mono">
                        <div>{formatBenchmarkMetric(c.mean_latency_ms, "ms")}</div>
                        <div
                          className={`text-[10px] ${
                            c.latency_observation_count != null &&
                            c.latency_observation_count < c.sample_count
                              ? "text-amber-300"
                              : "text-slate-500"
                          }`}
                        >
                          obs: {c.latency_observation_count ?? "—"}/{c.sample_count}
                        </div>
                      </td>
                      <td className="py-1.5 pr-3 text-right font-mono">
                        <div>{formatBenchmarkMetric(c.mean_relative_cost_units, "rcu")}</div>
                        <div
                          className={`text-[10px] ${
                            c.cost_observation_count != null &&
                            c.cost_observation_count < c.sample_count
                              ? "text-amber-300"
                              : "text-slate-500"
                          }`}
                        >
                          obs: {c.cost_observation_count ?? "—"}/{c.sample_count}
                        </div>
                      </td>
                      <td className="py-1.5 pr-3 font-mono">{c.source_gate_status}</td>
                      <td className="py-1.5 pr-3">
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                            c.pareto_status === "pareto_frontier"
                              ? "border-emerald-700 bg-emerald-950/50 text-emerald-300"
                              : c.pareto_status === "dominated"
                                ? "border-rose-700 bg-rose-950/50 text-rose-300"
                                : "border-amber-700 bg-amber-950/50 text-amber-300"
                          }`}
                        >
                          {paretoBadgeLabel(c)}
                        </span>
                      </td>
                      <td className="py-1.5 font-mono">
                        {c.promotion_eligible ? "Yes (approval required)" : "No (gate blocked)"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {activeBenchmarkReport.categories.length > 0 && (
              <div className="space-y-2 border-t border-slate-800 pt-3">
                <h4 className="text-xs font-semibold text-slate-200">
                  Category-Level Intelligence (min_category_samples:{" "}
                  {activeBenchmarkReport.min_category_samples})
                </h4>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="py-1 pr-3">Category</th>
                        <th className="py-1 pr-3">Candidate (Eval)</th>
                        <th className="py-1 pr-3 text-right">N</th>
                        <th className="py-1 pr-3 text-right">Base / Cand Success</th>
                        <th className="py-1 pr-3 text-right">Base / Cand Failure</th>
                        <th className="py-1 pr-3 text-right">Base / Cand Cost (RCU)</th>
                        <th className="py-1 pr-3 text-right">Base / Cand Grader</th>
                        <th className="py-1">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {activeBenchmarkReport.categories.flatMap((cat) =>
                        cat.comparisons.map((comp) => (
                          <tr key={`${cat.category}-${comp.evaluation_id}`}>
                            <td className="py-1 pr-3 font-mono text-slate-200">{cat.category}</td>
                            <td className="py-1 pr-3 font-mono text-slate-300">
                              {comp.candidate_policy_id}@v{comp.candidate_version} (
                              {comp.evaluation_id})
                            </td>
                            <td className="py-1 pr-3 text-right font-mono">{comp.workload_count}</td>
                            <td className="py-1 pr-3 text-right font-mono">
                              {formatBenchmarkMetric(comp.baseline_success_rate, "pct")} /{" "}
                              {formatBenchmarkMetric(comp.candidate_success_rate, "pct")}
                            </td>
                            <td className="py-1 pr-3 text-right font-mono">
                              {formatBenchmarkMetric(comp.baseline_failure_rate, "pct")} /{" "}
                              {formatBenchmarkMetric(comp.candidate_failure_rate, "pct")}
                            </td>
                            <td className="py-1 pr-3 text-right font-mono">
                              {formatBenchmarkMetric(comp.baseline_mean_cost_units, "rcu")} /{" "}
                              {formatBenchmarkMetric(comp.candidate_mean_cost_units, "rcu")}
                            </td>
                            <td className="py-1 pr-3 text-right font-mono">
                              {formatBenchmarkMetric(comp.baseline_grader_pass_rate, "pct")} /{" "}
                              {formatBenchmarkMetric(comp.candidate_grader_pass_rate, "pct")}
                            </td>
                            <td className="py-1">
                              <span
                                className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                                  comp.status === "improved"
                                    ? "border-emerald-700 bg-emerald-950/50 text-emerald-300"
                                    : comp.status === "regressed" || comp.status === "mixed"
                                      ? "border-rose-700 bg-rose-950/50 text-rose-300"
                                      : "border-amber-700 bg-amber-950/50 text-amber-300"
                                }`}
                              >
                                {comp.status}
                              </span>
                            </td>
                          </tr>
                        )),
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        ) : (
          <p className="text-xs text-slate-500">
            Select at least two compatible evaluations above to create a persisted benchmark report.
          </p>
        )}
      </section>
    </div>
  );
}
