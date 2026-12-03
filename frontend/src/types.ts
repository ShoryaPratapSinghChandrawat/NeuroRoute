export type RouteMode =
  | "adaptive"
  | "fixed_small"
  | "fixed_medium"
  | "fixed_large"
  | "fixed_max"
  | "static_rules";

export interface HealthResponse {
  provider_mode?: string;
  demo_enabled?: boolean;
  artifact_status?: string;
  independent_verifier_available?: boolean;
  tiers?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface TraceNode {
  node_id: string;
  type: string;
  component: string;
  status?: string;
  latency_ms?: number;
  original_inference_latency_ms?: number;
  node_wall_clock_ms?: number;
  cost_units?: number;
  tokens_in?: number;
  tokens_out?: number;
  provider?: string | null;
  resolved_model_id?: string | null;
  resolved_model_family?: string | null;
  cache_hit?: boolean;
  billing?: string;
  error?: string | null;
  output?: unknown;
  detail?: Record<string, unknown>;
}

export interface ConfidenceReport {
  score?: number;
  estimated_correctness_score?: number;
  calibrated?: boolean;
  verifier_status?: string;
  verification_status?: string;
  evidence_class?: string;
  signals?: Record<string, unknown>;
  abstention_reason?: string | null;
}

export interface QueryResponse {
  request_id: string;
  mode: string;
  provider_mode?: string;
  answer: string;
  abstained: boolean;
  abstention_reason?: string | null;
  low_confidence?: boolean;
  estimated_correctness_score?: number;
  verification_status?: string | null;
  evidence_class?: string | null;
  estimate?: {
    complexity: number;
    risk: string;
    scores?: Record<string, number>;
    estimated_correctness_score?: Record<string, number>;
  } | null;
  confidence?: ConfidenceReport | null;
  confidence_report?: ConfidenceReport | null;
  totals: {
    relative_cost_units: number;
    accumulated_attempt_latency_ms?: number;
    cache_neutral_latency_ms?: number;
    request_wall_clock_ms?: number;
    wall_clock_latency_ms?: number;
    n_model_calls?: number;
    model_calls?: number;
    tool_calls?: number;
  };
  escalations?: Array<Record<string, unknown>>;
  trace?: TraceNode[];
}

export interface StreamEvent {
  event: string;
  data: Record<string, unknown>;
}

export interface CompareResponse {
  adaptive: QueryResponse;
  baseline: QueryResponse;
  baseline_mode?: string;
  [key: string]: unknown;
}

export interface MetricDisplay {
  value: number | null;
  display: string;
}

export interface ModeMetrics {
  n_completed: number;
  behavioural_accuracy: MetricDisplay;
  behavioural_accuracy_ci95?: { ci_low?: number | null; ci_high?: number | null };
  coverage: MetricDisplay;
  selective_accuracy: MetricDisplay;
  selective_risk: MetricDisplay;
  abstention_precision: MetricDisplay;
  abstention_recall: MetricDisplay;
  verifier_catch_rate: MetricDisplay;
  verifier_false_alarm_rate: MetricDisplay;
  unverified_count: number;
  escalation_rate: MetricDisplay;
  mean_cost_units: number;
  median_cost_units: number;
  p95_cost_units: number;
  routing_efficiency: number | null;
  mean_cache_neutral_latency_ms: number;
  median_cache_neutral_latency_ms: number;
  p95_cache_neutral_latency_ms: number;
  mean_wall_clock_latency_ms: number;
  calibration: {
    ece: number | null;
    brier: number | null;
    n_abstained_excluded?: number;
    bins?: unknown[];
  };
  subgroups?: Record<
    string,
    {
      n: number;
      behavioural_accuracy?: MetricDisplay;
      mean_cost_units?: number;
    }
  >;
  tier_distribution_by_category?: Record<string, Record<string, number>>;
}

export interface EvalResultsResponse {
  banner: string;
  provider_mode: string;
  split: string;
  section_8_targets_assessment: string;
  cost_savings_adaptive_cold: {
    vs_fixed_large_pct?: number;
    vs_fixed_max_pct?: number;
  };
  modes: Record<string, ModeMetrics>;
  adaptive_tuned?: { status: string; reason?: string };
  adaptive_trained?: { status: string; reason?: string };
  charts?: string[];
  forced_escalation_replay?: QueryResponse | Record<string, unknown>;
}

export interface RunSummary {
  request_id: string;
  mode?: string;
  query?: string;
  created_at?: string;
  abstained?: boolean;
  relative_cost_units?: number;
  [key: string]: unknown;
}

// ---- Workload Lab Types ----

export type GraderKind = "exact" | "numeric" | "keywords" | "regex";

export interface WorkloadMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface WorkloadCriteria {
  grader: GraderKind;
  expected: unknown;
  tolerance?: number;
}

export interface WorkloadRecord {
  workload_id: string;
  messages: WorkloadMessage[];
  category: string;
  expected_answer?: string | null;
  evaluation_criteria?: WorkloadCriteria | null;
  tags: string[];
  metadata: Record<string, unknown>;
  created_at?: string | null;
}

export interface WorkloadValidationIssue {
  line: number;
  workload_id?: string | null;
  code: string;
  message: string;
}

export interface WorkloadImportPreviewResponse {
  valid_count: number;
  invalid_count: number;
  total_lines: number;
  can_import: boolean;
  content_sha256?: string | null;
  privacy_notice: string;
  valid_records: WorkloadRecord[];
  issues: WorkloadValidationIssue[];
}

export interface WorkloadCollectionSummary {
  collection_id: string;
  name: string;
  description: string;
  record_count: number;
  content_sha256: string;
  is_sample: boolean;
  categories: Record<string, number>;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface WorkloadCollectionDetail extends WorkloadCollectionSummary {
  records: WorkloadRecord[];
}

export interface ReplayGradeOutcome {
  grader: GraderKind;
  passed: boolean;
  score: number;
  detail: string;
}

export interface ReplayItemOutcome {
  workload_id: string;
  category: string;
  candidate_mode: RouteMode;
  status: "completed" | "failed";
  provider_mode: string;
  execution_kind: "simulated_mock" | "live_provider";
  request_id?: string | null;
  answer?: string | null;
  abstained: boolean;
  abstention_reason?: string | null;
  low_confidence: boolean;
  verification_status?: string | null;
  latency_ms?: number | null;
  cache_neutral_latency_ms?: number | null;
  tokens_in: number;
  tokens_out: number;
  relative_cost_units?: number | null;
  resolved_tiers: string[];
  resolved_models: string[];
  escalation_count: number;
  fallback_occurred: boolean;
  trace_summary: Array<Record<string, unknown>>;
  grade?: ReplayGradeOutcome | null;
  error_code?: string | null;
  error_message?: string | null;
}

export interface ReplayCandidateSummary {
  candidate_mode: RouteMode;
  execution_kind: "simulated_mock" | "live_provider";
  total_workloads: number;
  succeeded: number;
  failed: number;
  mean_latency_ms?: number | null;
  median_latency_ms?: number | null;
  total_tokens_in: number;
  total_tokens_out: number;
  total_relative_cost_units?: number | null;
  mean_relative_cost_units?: number | null;
  abstention_count: number;
  escalation_count: number;
  fallback_count: number;
  graded_count: number;
  passed_count: number;
  pass_rate?: number | null;
  tier_distribution: Record<string, number>;
}

export interface ReplayRunSummary {
  replay_id: string;
  collection_id: string;
  collection_name: string;
  collection_hash: string;
  provider_mode: string;
  execution_kind: "simulated_mock" | "live_provider";
  status: "completed" | "completed_with_errors" | "failed";
  candidate_modes: RouteMode[];
  workload_count: number;
  created_at: string;
}

export interface ReplayRunDetail extends ReplayRunSummary {
  candidate_summaries: ReplayCandidateSummary[];
  outcomes: ReplayItemOutcome[];
  reproducibility: Record<string, unknown>;
}

// ---- Policy Intelligence Types ----

export type PolicyLifecycle =
  | "active_baseline"
  | "draft"
  | "evaluated"
  | "approved_for_shadow"
  | "shadow_configured"
  | "canary_configured"
  | "paused"
  | "rolled_back"
  | "archived";
export type GateOutcomeStatus = "PASS" | "FAIL" | "INSUFFICIENT_DATA" | "BLOCKED";
export type RecommendationAction =
  | "RECOMMEND_CONTROLLED_ROLLOUT"
  | "DO_NOT_PROMOTE"
  | "COLLECT_MORE_EVIDENCE"
  | "EVALUATION_BLOCKED";

export interface RiskThresholds {
  low: number;
  medium: number;
  high: number;
}

export interface PolicyParameters {
  tau_route: RiskThresholds;
  tau_accept: RiskThresholds;
  tau_abstain: number;
  epsilon: number;
  tau_kb: number;
  self_consistency_k: number;
  max_cost_units?: number | null;
  max_latency_ms?: number | null;
  max_escalations: number;
}

export interface PolicyVersionRecord {
  policy_id: string;
  version: number;
  parent_version?: number | null;
  name: string;
  description: string;
  parameters: PolicyParameters;
  content_sha256: string;
  status: PolicyLifecycle;
  created_at: string;
}

export interface PolicySummary {
  policy_id: string;
  name: string;
  description: string;
  is_baseline: boolean;
  latest_version: number;
  latest_status: PolicyLifecycle;
  latest_hash: string;
  version_count: number;
  created_at: string;
  updated_at: string;
}

export interface PolicyDetail extends PolicySummary {
  versions: PolicyVersionRecord[];
}

export interface ParameterDiffItem {
  parameter: string;
  baseline_value: unknown;
  candidate_value: unknown;
}

export interface PolicyDefinitionDiff {
  baseline_policy_id: string;
  baseline_version: number;
  baseline_hash: string;
  candidate_policy_id: string;
  candidate_version: number;
  candidate_hash: string;
  changed_count: number;
  changes: ParameterDiffItem[];
}

export interface PromotionGateConfig {
  gate_id: string;
  name: string;
  min_evaluated_workloads: number;
  max_failure_rate_increase: number;
  max_latency_increase_pct: number;
  max_relative_cost_increase_pct: number;
  max_abstention_rate_increase: number;
  require_graded_quality_gate: boolean;
  min_graded_workloads: number;
  min_grader_pass_rate_delta: number;
  category_max_failure_increase: Record<string, number>;
}

export interface MetricDelta {
  metric: string;
  unit: string;
  baseline_value?: number | null;
  candidate_value?: number | null;
  absolute_diff?: number | null;
  relative_pct_change?: number | null;
  direction: "beneficial" | "harmful" | "neutral" | "insufficient_evidence";
  sufficient_evidence: boolean;
  note: string;
}

export interface CategoryComparison {
  category: string;
  workload_count: number;
  baseline_success_rate: number;
  candidate_success_rate: number;
  baseline_failure_rate: number;
  candidate_failure_rate: number;
  baseline_mean_cost?: number | null;
  candidate_mean_cost?: number | null;
  baseline_pass_rate?: number | null;
  candidate_pass_rate?: number | null;
  status: "improved" | "regressed" | "unchanged" | "insufficient_evidence";
}

export interface GateResult {
  gate_name: string;
  threshold: string;
  baseline_value: string;
  candidate_value: string;
  actual_delta: string;
  status: GateOutcomeStatus;
  reason: string;
}

export interface RecommendationReport {
  recommendation: RecommendationAction;
  overall_gate_status: GateOutcomeStatus;
  execution_kind: "simulated_mock" | "live_provider";
  summary: string;
  policy_changes: ParameterDiffItem[];
  improvements: string[];
  regressions: string[];
  benefited_categories: string[];
  regressed_categories: string[];
  unknowns_and_caveats: string[];
  next_action: string;
}

export interface PolicyEvaluationSummary {
  evaluation_id: string;
  collection_id: string;
  collection_name: string;
  collection_hash: string;
  routing_strategy: RouteMode;
  baseline_policy_id: string;
  baseline_version: number;
  baseline_hash: string;
  candidate_policy_id: string;
  candidate_version: number;
  candidate_hash: string;
  provider_mode: string;
  execution_kind: "simulated_mock" | "live_provider";
  workload_count: number;
  overall_gate_status: GateOutcomeStatus;
  recommendation: RecommendationAction;
  created_at: string;
}

export interface PolicyEvaluationDetail extends PolicyEvaluationSummary {
  gate_config: PromotionGateConfig;
  policy_diff: PolicyDefinitionDiff;
  baseline_summary: ReplayCandidateSummary;
  candidate_summary: ReplayCandidateSummary;
  metric_deltas: MetricDelta[];
  category_comparisons: CategoryComparison[];
  gate_results: GateResult[];
  recommendation_report: RecommendationReport;
  baseline_outcomes: ReplayItemOutcome[];
  candidate_outcomes: ReplayItemOutcome[];
  reproducibility: Record<string, unknown>;
}

// ---- Sprint 3: Rollout Control Center Types ----

export type RolloutStagePct = 1 | 5 | 10 | 25 | 50 | 100;
export type RolloutMode = "shadow" | "canary";
export type RolloutStatus =
  | "shadow_configured"
  | "canary_configured"
  | "paused"
  | "rolled_back"
  | "completed_simulation";

export interface RolloutRecord {
  rollout_id: string;
  policy_id: string;
  policy_version: number;
  policy_hash: string;
  fallback_policy_id: string;
  fallback_policy_version: number;
  fallback_policy_hash: string;
  source_evaluation_id: string;
  approval_id?: string;
  collection_id: string;
  routing_strategy: RouteMode;
  rollout_mode: RolloutMode;
  rollout_pct: RolloutStagePct;
  cohort_seed: string;
  assignment_strategy: string;
  gate_config: PromotionGateConfig;
  status: RolloutStatus;
  execution_kind: "simulated_mock" | "live_provider";
  production_traffic_enabled: boolean;
  last_gate_status?: GateOutcomeStatus | null;
  last_simulated_at?: string | null;
  pause_reason?: string | null;
  created_at: string;
  updated_at: string;
}

export interface CohortAssignment {
  workload_id: string;
  cohort_key: string;
  bucket: number;
  rollout_pct: number;
  assigned_cohort: "baseline" | "candidate";
  assigned_policy_id: string;
  assigned_policy_version: number;
  explanation: string;
}

export interface RolloutSimulationResult {
  simulation_id: string;
  rollout_id: string;
  rollout_mode: RolloutMode;
  rollout_pct: number;
  cohort_seed: string;
  execution_kind: "simulated_mock" | "live_provider";
  collection_id: string;
  collection_hash: string;
  workload_count: number;
  baseline_assigned_count: number;
  candidate_assigned_count: number;
  assignments: CohortAssignment[];
  baseline_summary: ReplayCandidateSummary;
  candidate_summary: ReplayCandidateSummary;
  metric_deltas: MetricDelta[];
  category_comparisons: CategoryComparison[];
  overall_gate_status: GateOutcomeStatus;
  gate_results: GateResult[];
  auto_paused: boolean;
  auto_pause_reason?: string | null;
  created_at: string;
}

export interface RolloutEvent {
  event_id: string;
  rollout_id: string;
  event_type: string;
  previous_status?: string | null;
  new_status: string;
  rollout_pct: number;
  actor: string;
  reason: string;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface RolloutMetricsSnapshot {
  rollout_id: string;
  status: RolloutStatus;
  rollout_mode: RolloutMode;
  rollout_pct: number;
  execution_kind: "simulated_mock" | "live_provider";
  production_traffic_enabled: boolean;
  telemetry_available: boolean;
  health_status: "healthy_simulated" | "degraded_paused" | "rolled_back" | "no_telemetry";
  baseline_request_count?: number | null;
  candidate_request_count?: number | null;
  baseline_summary?: ReplayCandidateSummary | null;
  candidate_summary?: ReplayCandidateSummary | null;
  metric_deltas: MetricDelta[];
  category_comparisons: CategoryComparison[];
  last_gate_status?: GateOutcomeStatus | null;
  last_simulated_at?: string | null;
  note: string;
}

export interface LifecycleAuditEvent {
  event_id: string;
  policy_id: string;
  version: number;
  previous_state: string;
  new_state: string;
  actor: string;
  reason: string;
  evaluation_id?: string | null;
  rollout_id?: string | null;
  created_at: string;
}

// ---- Sprint 4: Reliability, Telemetry, Async Jobs & Operator Approvals ----

export type ApprovalDecision = "approved" | "rejected" | "revoked";

export interface PolicyApprovalRecord {
  approval_id: string;
  policy_id: string;
  policy_version: number;
  policy_hash: string;
  baseline_policy_id: string;
  baseline_version: number;
  baseline_hash: string;
  collection_id: string;
  collection_hash: string;
  routing_strategy: RouteMode;
  source_evaluation_id: string;
  decision: ApprovalDecision;
  approver_label: string;
  identity_verification_mode: "local_operator_self_assertion";
  reason: string;
  created_at: string;
  updated_at: string;
}

export type EvaluationJobStatus =
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "cancelled"
  | "interrupted";

export interface EvaluationJobRecord {
  job_id: string;
  job_type: "workload_replay" | "policy_evaluation" | "rollout_simulation";
  idempotency_key?: string | null;
  status: EvaluationJobStatus;
  progress_pct: number;
  current_stage: string;
  attempt_count: number;
  execution_kind: "simulated_mock" | "live_provider";
  payload: Record<string, unknown>;
  result_ref?: Record<string, unknown> | null;
  error_detail?: string | null;
  error_message?: string | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface TelemetrySnapshot {
  snapshot_id: string;
  rollout_id: string;
  simulation_id: string;
  policy_id: string;
  policy_version: number;
  baseline_policy_id: string;
  baseline_policy_version: number;
  collection_id: string;
  collection_hash: string;
  rollout_pct: number;
  overall_gate_status: GateOutcomeStatus;
  baseline_cohort_size?: number;
  candidate_cohort_size?: number;
  baseline_mean_latency_ms?: number | null;
  candidate_mean_latency_ms?: number | null;
  baseline_mean_cost_units?: number | null;
  candidate_mean_cost_units?: number | null;
  auto_paused: boolean;
  created_at: string;
}

export type AlertStatus = "open" | "acknowledged" | "resolved";
export type AlertSeverity = "warning" | "critical";

export interface RegressionAlert {
  alert_id: string;
  rollout_id: string;
  policy_id: string;
  policy_version: number;
  simulation_id: string;
  dedup_key: string;
  trigger_metric: string;
  observed_value: string;
  threshold: string;
  severity: AlertSeverity;
  status: AlertStatus;
  message: string;
  acknowledged_by?: string | null;
  resolved_by?: string | null;
  created_at: string;
  updated_at: string;
}

export type SpendCapPlanStatus = "PASS" | "BLOCKED" | "INSUFFICIENT_EVIDENCE";

export interface SpendCapPlanRecord {
  plan_id: string;
  source_evaluation_id: string;
  source_gate_status: string;
  collection_id: string;
  collection_hash: string;
  workload_count: number;
  baseline_policy_id: string;
  baseline_version: number;
  baseline_hash: string;
  candidate_policy_id: string;
  candidate_version: number;
  candidate_hash: string;
  rollout_mode: "shadow" | "canary";
  rollout_pct: 5 | 25 | 50 | 100;
  calculation_version: string;
  cost_unit_label: string;
  baseline_unit_cost: number | null;
  candidate_unit_cost: number | null;
  projected_baseline_cost_units: number | null;
  projected_candidate_cost_units: number | null;
  projected_combined_cost_units: number | null;
  max_cost_cap_units: number;
  headroom_cost_units: number | null;
  status: SpendCapPlanStatus;
  reason: string;
  execution_kind: "simulated_mock";
  created_at: string;
}

export interface SpendScenarioRow {
  scenario_name: string;
  rollout_mode: "shadow" | "canary";
  candidate_pct: number;
  projected_baseline_cost_units: number | null;
  projected_candidate_cost_units: number | null;
  projected_combined_cost_units: number | null;
  headroom_cost_units: number | null;
  status: SpendCapPlanStatus;
  reason: string;
}

export interface SpendScenarioReportRecord {
  report_id: string;
  source_evaluation_id: string;
  source_gate_status: string;
  collection_id: string;
  collection_hash: string;
  workload_count: number;
  baseline_policy_id: string;
  baseline_version: number;
  baseline_hash: string;
  candidate_policy_id: string;
  candidate_version: number;
  candidate_hash: string;
  calculation_version: string;
  cost_unit_label: string;
  baseline_unit_cost: number | null;
  candidate_unit_cost: number | null;
  max_cost_cap_units: number;
  scenarios: SpendScenarioRow[];
  highest_cost_scenario: string | null;
  any_scenario_blocked: boolean;
  execution_kind: "simulated_mock";
  created_at: string;
}

export type ParetoStatus = "pareto_frontier" | "dominated" | "non_comparable";
export type CategoryBenchmarkStatus =
  | "improved"
  | "regressed"
  | "mixed"
  | "neutral"
  | "insufficient_evidence"
  | "absent_on_one_side";

export interface CandidateBenchmarkMetrics {
  evaluation_id: string;
  candidate_policy_id: string;
  candidate_version: number;
  candidate_hash: string;
  sample_count: number;
  latency_observation_count?: number | null;
  cost_observation_count?: number | null;
  graded_workload_count: number;
  success_rate: number | null;
  failure_rate: number | null;
  mean_latency_ms: number | null;
  median_latency_ms: number | null;
  mean_relative_cost_units: number | null;
  total_relative_cost_units: number | null;
  abstention_rate: number | null;
  escalation_rate: number | null;
  fallback_rate: number | null;
  grader_pass_rate: number | null;
  source_gate_status: string;
  promotion_eligible: boolean;
  pareto_status: ParetoStatus;
  dominated_by: string[];
  missing_evidence_reasons: string[];
}

export interface CategoryCandidateComparison {
  evaluation_id: string;
  candidate_policy_id: string;
  candidate_version: number;
  workload_count: number;
  baseline_success_rate: number | null;
  baseline_failure_rate: number | null;
  candidate_success_rate: number | null;
  candidate_failure_rate: number | null;
  baseline_mean_cost_units: number | null;
  candidate_mean_cost_units: number | null;
  baseline_cost_observation_count?: number | null;
  candidate_cost_observation_count?: number | null;
  baseline_grader_pass_rate: number | null;
  candidate_grader_pass_rate: number | null;
  baseline_grader_observation_count?: number | null;
  candidate_grader_observation_count?: number | null;
  status: CategoryBenchmarkStatus;
  reason: string;
}

export interface CategoryBenchmarkSummary {
  category: string;
  min_category_samples: number;
  comparisons: CategoryCandidateComparison[];
  has_regression: boolean;
  has_insufficient_evidence: boolean;
}

export interface PolicyBenchmarkReportRecord {
  report_id: string;
  source_evaluation_ids: string[];
  collection_id: string;
  collection_hash: string;
  baseline_policy_id: string;
  baseline_version: number;
  baseline_hash: string;
  routing_strategy: string;
  min_category_samples: number;
  calculation_version: string;
  candidates: CandidateBenchmarkMetrics[];
  categories: CategoryBenchmarkSummary[];
  pareto: {
    metric_directions: Record<string, string>;
    frontier_evaluation_ids: string[];
    dominated_evaluation_ids: string[];
    non_comparable_evaluation_ids: string[];
    note: string;
  };
  execution_kind: "simulated_mock";
  created_at: string;
}

