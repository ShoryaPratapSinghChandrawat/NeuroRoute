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
