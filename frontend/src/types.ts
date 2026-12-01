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
