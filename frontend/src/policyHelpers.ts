import type {
  GateOutcomeStatus,
  MetricDelta,
  PolicyEvaluationDetail,
  PolicyParameters,
  RecommendationAction,
} from "./types";

export function defaultPolicyParameters(): PolicyParameters {
  return {
    tau_route: { low: 0.7, medium: 0.8, high: 0.9 },
    tau_accept: { low: 0.7, medium: 0.78, high: 0.88 },
    tau_abstain: 0.5,
    epsilon: 0.03,
    tau_kb: 0.55,
    self_consistency_k: 3,
    max_cost_units: null,
    max_latency_ms: null,
    max_escalations: 2,
  };
}

export function validatePolicyParameters(params: PolicyParameters): string | null {
  if (!(params.tau_route.low <= params.tau_route.medium && params.tau_route.medium <= params.tau_route.high)) {
    return "tau_route thresholds must satisfy low <= medium <= high.";
  }
  if (!(params.tau_accept.low <= params.tau_accept.medium && params.tau_accept.medium <= params.tau_accept.high)) {
    return "tau_accept thresholds must satisfy low <= medium <= high.";
  }
  if (params.tau_abstain < 0 || params.tau_abstain > 1) {
    return "tau_abstain must be between 0.0 and 1.0.";
  }
  if (params.max_escalations < 0 || params.max_escalations > 5) {
    return "max_escalations must be between 0 and 5.";
  }
  return null;
}

export function gateBadgeClass(status: GateOutcomeStatus): string {
  if (status === "PASS") return "badge badge-ok";
  if (status === "FAIL" || status === "BLOCKED") return "badge badge-err";
  return "badge badge-warn";
}

export function recommendationLabel(action: RecommendationAction): string {
  switch (action) {
    case "RECOMMEND_CONTROLLED_ROLLOUT":
      return "Recommend Controlled Rollout (Requires Real-Environment Validation)";
    case "DO_NOT_PROMOTE":
      return "Do Not Promote";
    case "COLLECT_MORE_EVIDENCE":
      return "Collect More Evidence";
    case "EVALUATION_BLOCKED":
      return "Evaluation Blocked";
  }
}

export function formatDeltaValue(delta: MetricDelta): string {
  if (!delta.sufficient_evidence || delta.absolute_diff === null || delta.absolute_diff === undefined) {
    return "Unavailable";
  }
  const absStr = `${delta.absolute_diff >= 0 ? "+" : ""}${delta.absolute_diff.toFixed(4)}`;
  if (delta.relative_pct_change !== null && delta.relative_pct_change !== undefined) {
    const pctStr = `${delta.relative_pct_change >= 0 ? "+" : ""}${delta.relative_pct_change.toFixed(1)}%`;
    return `${absStr} (${pctStr})`;
  }
  return absStr;
}

export function pairEvaluationOutcomes(evalDetail: PolicyEvaluationDetail) {
  const candById = new Map(evalDetail.candidate_outcomes.map((o) => [o.workload_id, o]));
  return evalDetail.baseline_outcomes.map((b) => ({
    workload_id: b.workload_id,
    category: b.category,
    baseline: b,
    candidate: candById.get(b.workload_id) ?? null,
  }));
}
