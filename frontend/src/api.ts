import { parseSseStream } from "./sseParser";
import type {
  CompareResponse,
  EvalResultsResponse,
  EvaluationJobRecord,
  HealthResponse,
  LifecycleAuditEvent,
  PolicyApprovalRecord,
  PolicyBenchmarkReportRecord,
  PolicyDetail,
  PolicyEvaluationDetail,
  PolicyEvaluationSummary,
  PolicyParameters,
  PolicySummary,
  PolicyVersionRecord,
  PromotionGateConfig,
  QueryResponse,
  RegressionAlert,
  ReplayRunDetail,
  ReplayRunSummary,
  RolloutEvent,
  RolloutMetricsSnapshot,
  RolloutMode,
  RolloutRecord,
  RolloutSimulationResult,
  RolloutStagePct,
  RouteMode,
  RunSummary,
  SpendCapPlanRecord,
  SpendScenarioReportRecord,
  StreamEvent,
  TelemetrySnapshot,
  WorkloadCollectionDetail,
  WorkloadCollectionSummary,
  WorkloadImportPreviewResponse,
} from "./types";

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string; message?: string };
      msg = body.detail || body.message || msg;
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchEvalResults(): Promise<EvalResultsResponse> {
  const res = await fetch("/api/eval/results");
  return parseJsonOrThrow<EvalResultsResponse>(res);
}

export async function fetchRuns(limit = 50): Promise<{ runs: RunSummary[] }> {
  const res = await fetch(`/api/runs?limit=${limit}`);
  return parseJsonOrThrow<{ runs: RunSummary[] }>(res);
}

export async function fetchComponents(): Promise<{ components: Array<Record<string, unknown>> }> {
  const res = await fetch("/api/components");
  return parseJsonOrThrow<{ components: Array<Record<string, unknown>> }>(res);
}

export async function postCompare(
  query: string,
  baseline: RouteMode = "fixed_large",
): Promise<CompareResponse> {
  const res = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, baseline }),
  });
  return parseJsonOrThrow<CompareResponse>(res);
}

export async function postForcedEscalationDemo(query: string): Promise<QueryResponse> {
  const res = await fetch("/api/demo/forced_escalation", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  return parseJsonOrThrow<QueryResponse>(res);
}

/**
 * SPEC 12J: Stream SSE over POST using fetch() + ReadableStream reader + AbortController.
 * Never uses EventSource.
 */
export async function streamQuery(
  payload: {
    query: string;
    mode: RouteMode;
    image_b64?: string;
    budget?: {
      max_cost_units?: number;
      max_latency_ms?: number;
      max_escalations?: number;
    };
  },
  onEvent: (ev: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    let msg = `Stream failed (HTTP ${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string; message?: string };
      msg = errBody.detail || errBody.message || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  if (!res.body) {
    throw new Error("Streaming response body unavailable.");
  }

  await parseSseStream(res.body.getReader(), onEvent, signal);
}

// ---- Workload Lab API ----

export async function fetchWorkloadCollections(): Promise<{
  collections: WorkloadCollectionSummary[];
  privacy_notice: string;
}> {
  const res = await fetch("/api/workloads/collections");
  return parseJsonOrThrow<{
    collections: WorkloadCollectionSummary[];
    privacy_notice: string;
  }>(res);
}

export async function seedSampleWorkloadCollection(): Promise<WorkloadCollectionDetail> {
  const res = await fetch("/api/workloads/collections/sample", { method: "POST" });
  return parseJsonOrThrow<WorkloadCollectionDetail>(res);
}

export async function previewWorkloadImport(
  jsonlText: string,
): Promise<WorkloadImportPreviewResponse> {
  const res = await fetch("/api/workloads/collections/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jsonl_text: jsonlText }),
  });
  return parseJsonOrThrow<WorkloadImportPreviewResponse>(res);
}

export async function createWorkloadCollection(payload: {
  name: string;
  description: string;
  jsonl_text: string;
}): Promise<WorkloadCollectionDetail> {
  const res = await fetch("/api/workloads/collections", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<WorkloadCollectionDetail>(res);
}

export async function fetchWorkloadCollection(
  collectionId: string,
): Promise<WorkloadCollectionDetail> {
  const res = await fetch(`/api/workloads/collections/${encodeURIComponent(collectionId)}`);
  return parseJsonOrThrow<WorkloadCollectionDetail>(res);
}

export function workloadExportUrl(collectionId: string): string {
  return `/api/workloads/collections/${encodeURIComponent(collectionId)}/export`;
}

export async function runWorkloadReplay(payload: {
  collection_id: string;
  candidate_modes: RouteMode[];
}): Promise<ReplayRunDetail> {
  const res = await fetch("/api/workloads/replays", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<ReplayRunDetail>(res);
}

export async function fetchReplayRuns(limit = 50): Promise<{ replays: ReplayRunSummary[] }> {
  const res = await fetch(`/api/workloads/replays?limit=${limit}`);
  return parseJsonOrThrow<{ replays: ReplayRunSummary[] }>(res);
}

export async function fetchReplayRun(replayId: string): Promise<ReplayRunDetail> {
  const res = await fetch(`/api/workloads/replays/${encodeURIComponent(replayId)}`);
  return parseJsonOrThrow<ReplayRunDetail>(res);
}

// ---- Policy Intelligence API ----

export async function fetchPolicies(): Promise<{ policies: PolicySummary[] }> {
  const res = await fetch("/api/policies");
  return parseJsonOrThrow<{ policies: PolicySummary[] }>(res);
}

export async function fetchPolicyDetail(policyId: string): Promise<PolicyDetail> {
  const res = await fetch(`/api/policies/${encodeURIComponent(policyId)}`);
  return parseJsonOrThrow<PolicyDetail>(res);
}

export async function createPolicy(payload: {
  name: string;
  description: string;
  parameters: PolicyParameters;
}): Promise<PolicyDetail> {
  const res = await fetch("/api/policies", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PolicyDetail>(res);
}

export async function clonePolicy(
  policyId: string,
  payload: { name: string; description?: string; source_version?: number },
): Promise<PolicyDetail> {
  const res = await fetch(`/api/policies/${encodeURIComponent(policyId)}/clone`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PolicyDetail>(res);
}

export async function createPolicyVersion(
  policyId: string,
  payload: { description: string; parameters: PolicyParameters },
): Promise<PolicyVersionRecord> {
  const res = await fetch(`/api/policies/${encodeURIComponent(policyId)}/versions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PolicyVersionRecord>(res);
}

export async function fetchPromotionGates(): Promise<{ gates: PromotionGateConfig[] }> {
  const res = await fetch("/api/promotion-gates");
  return parseJsonOrThrow<{ gates: PromotionGateConfig[] }>(res);
}

export async function runPolicyEvaluation(payload: {
  collection_id: string;
  baseline_policy_id: string;
  baseline_version: number;
  candidate_policy_id: string;
  candidate_version: number;
  routing_strategy: RouteMode;
  gate_id?: string;
}): Promise<PolicyEvaluationDetail> {
  const res = await fetch("/api/policy-evaluations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PolicyEvaluationDetail>(res);
}

export async function fetchPolicyEvaluations(
  limit = 50,
): Promise<{ evaluations: PolicyEvaluationSummary[] }> {
  const res = await fetch(`/api/policy-evaluations?limit=${limit}`);
  return parseJsonOrThrow<{ evaluations: PolicyEvaluationSummary[] }>(res);
}

export async function fetchPolicyEvaluationDetail(
  evaluationId: string,
): Promise<PolicyEvaluationDetail> {
  const res = await fetch(`/api/policy-evaluations/${encodeURIComponent(evaluationId)}`);
  return parseJsonOrThrow<PolicyEvaluationDetail>(res);
}

// ---- Sprint 3: Rollout Control Center API ----

export async function fetchRollouts(limit = 50): Promise<{ rollouts: RolloutRecord[] }> {
  const res = await fetch(`/api/rollouts?limit=${limit}`);
  return parseJsonOrThrow<{ rollouts: RolloutRecord[] }>(res);
}

export async function createRollout(payload: {
  policy_id: string;
  policy_version: number;
  fallback_policy_id: string;
  fallback_policy_version: number;
  source_evaluation_id: string;
  approval_id: string;
  collection_id: string;
  routing_strategy: RouteMode;
  rollout_mode: RolloutMode;
  rollout_pct: RolloutStagePct;
  cohort_seed?: string;
}): Promise<RolloutRecord> {
  const res = await fetch("/api/rollouts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<RolloutRecord>(res);
}

export async function simulateRollout(rolloutId: string): Promise<RolloutSimulationResult> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  });
  return parseJsonOrThrow<RolloutSimulationResult>(res);
}

export async function advanceRollout(
  rolloutId: string,
  targetPct: RolloutStagePct,
  reason = "Advancing simulated rollout stage",
): Promise<RolloutRecord> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/advance`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_pct: targetPct, reason }),
  });
  return parseJsonOrThrow<RolloutRecord>(res);
}

export async function pauseRollout(rolloutId: string, reason: string): Promise<RolloutRecord> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/pause`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason }),
  });
  return parseJsonOrThrow<RolloutRecord>(res);
}

export async function resumeRollout(rolloutId: string, reason: string): Promise<RolloutRecord> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason }),
  });
  return parseJsonOrThrow<RolloutRecord>(res);
}

export async function rollbackRollout(
  rolloutId: string,
  reason: string,
): Promise<RolloutRecord> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/rollback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason }),
  });
  return parseJsonOrThrow<RolloutRecord>(res);
}

export async function fetchRolloutMetrics(rolloutId: string): Promise<RolloutMetricsSnapshot> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/metrics`);
  return parseJsonOrThrow<RolloutMetricsSnapshot>(res);
}

export async function fetchRolloutEvents(
  rolloutId: string,
): Promise<{ rollout_id: string; events: RolloutEvent[] }> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/events`);
  return parseJsonOrThrow<{ rollout_id: string; events: RolloutEvent[] }>(res);
}

export async function fetchPolicyAuditEvents(
  policyId: string,
): Promise<{ policy_id: string; audit_events: LifecycleAuditEvent[] }> {
  const res = await fetch(`/api/policies/${encodeURIComponent(policyId)}/audit-events`);
  return parseJsonOrThrow<{ policy_id: string; audit_events: LifecycleAuditEvent[] }>(res);
}

// ---- Sprint 4: Operator Approvals, Async Jobs, Telemetry & Alerts ----

export async function fetchApprovals(
  policyId?: string,
): Promise<{ approvals: PolicyApprovalRecord[] }> {
  const qs = policyId ? `?policy_id=${encodeURIComponent(policyId)}` : "";
  const res = await fetch(`/api/approvals${qs}`);
  return parseJsonOrThrow<{ approvals: PolicyApprovalRecord[] }>(res);
}

export async function createApproval(payload: {
  source_evaluation_id: string;
  decision: "approved" | "rejected";
  approver_label: string;
  reason: string;
}): Promise<PolicyApprovalRecord> {
  const res = await fetch("/api/approvals", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PolicyApprovalRecord>(res);
}

export async function revokeApproval(
  approvalId: string,
  reason: string,
  actorLabel = "local-operator",
): Promise<PolicyApprovalRecord> {
  const res = await fetch(`/api/approvals/${encodeURIComponent(approvalId)}/revoke`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason, actor_label: actorLabel }),
  });
  return parseJsonOrThrow<PolicyApprovalRecord>(res);
}

export async function fetchEvaluationJobs(): Promise<{ jobs: EvaluationJobRecord[] }> {
  const res = await fetch("/api/jobs");
  return parseJsonOrThrow<{ jobs: EvaluationJobRecord[] }>(res);
}

export async function submitEvaluationJob(payload: {
  job_type: "workload_replay" | "policy_evaluation" | "rollout_simulation";
  payload: Record<string, unknown>;
  idempotency_key?: string;
}): Promise<EvaluationJobRecord> {
  const res = await fetch("/api/jobs/evaluations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<EvaluationJobRecord>(res);
}

export async function cancelEvaluationJob(jobId: string): Promise<EvaluationJobRecord> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ actor: "local-operator", reason: "Cancelled from Reliability Center" }),
  });
  return parseJsonOrThrow<EvaluationJobRecord>(res);
}

export async function retryEvaluationJob(jobId: string): Promise<EvaluationJobRecord> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: "POST",
  });
  return parseJsonOrThrow<EvaluationJobRecord>(res);
}

export async function fetchRolloutTelemetry(
  rolloutId: string,
): Promise<{ rollout_id: string; snapshots: TelemetrySnapshot[] }> {
  const res = await fetch(`/api/rollouts/${encodeURIComponent(rolloutId)}/telemetry`);
  return parseJsonOrThrow<{ rollout_id: string; snapshots: TelemetrySnapshot[] }>(res);
}

export async function fetchRegressionAlerts(
  rolloutId?: string,
): Promise<{ alerts: RegressionAlert[] }> {
  const qs = rolloutId ? `?rollout_id=${encodeURIComponent(rolloutId)}` : "";
  const res = await fetch(`/api/alerts${qs}`);
  return parseJsonOrThrow<{ alerts: RegressionAlert[] }>(res);
}

export async function acknowledgeRegressionAlert(
  alertId: string,
  note = "Acknowledged in Reliability Center",
): Promise<RegressionAlert> {
  const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/acknowledge`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ actor: "local-operator", note }),
  });
  return parseJsonOrThrow<RegressionAlert>(res);
}

export async function resolveRegressionAlert(
  alertId: string,
  note = "Resolved in Reliability Center",
): Promise<RegressionAlert> {
  const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ actor: "local-operator", note }),
  });
  return parseJsonOrThrow<RegressionAlert>(res);
}

// ---- Sprint 6: Offline Spend-Cap Planner ----

export async function createSpendCapPlan(payload: {
  source_evaluation_id: string;
  collection_id: string;
  rollout_mode: "shadow" | "canary";
  rollout_pct: 5 | 25 | 50 | 100;
  max_cost_cap_units: number;
  actor?: string;
}): Promise<SpendCapPlanRecord> {
  const res = await fetch("/api/spend-cap-plans", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<SpendCapPlanRecord>(res);
}

export async function listSpendCapPlans(
  limit = 50,
): Promise<{ plans: SpendCapPlanRecord[] }> {
  const res = await fetch(`/api/spend-cap-plans?limit=${limit}`);
  return parseJsonOrThrow<{ plans: SpendCapPlanRecord[] }>(res);
}

// ---- Sprint 7: Offline Spend Scenario Explorer ----

export async function createSpendScenarioReport(payload: {
  source_evaluation_id: string;
  collection_id: string;
  max_cost_cap_units: number;
  actor?: string;
}): Promise<SpendScenarioReportRecord> {
  const res = await fetch("/api/spend-scenario-reports", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<SpendScenarioReportRecord>(res);
}

export async function listSpendScenarioReports(
  limit = 50,
): Promise<{ reports: SpendScenarioReportRecord[] }> {
  const res = await fetch(`/api/spend-scenario-reports?limit=${limit}`);
  return parseJsonOrThrow<{ reports: SpendScenarioReportRecord[] }>(res);
}

// ---- Sprint 8: Cross-Evaluation Policy Benchmark & Evidence Explorer ----

export async function createPolicyBenchmark(payload: {
  evaluation_ids: string[];
  min_category_samples?: number;
  actor?: string;
}): Promise<PolicyBenchmarkReportRecord> {
  const res = await fetch("/api/policy-benchmarks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PolicyBenchmarkReportRecord>(res);
}

export async function listPolicyBenchmarks(
  limit = 50,
): Promise<{ reports: PolicyBenchmarkReportRecord[] }> {
  const res = await fetch(`/api/policy-benchmarks?limit=${limit}`);
  return parseJsonOrThrow<{ reports: PolicyBenchmarkReportRecord[] }>(res);
}

