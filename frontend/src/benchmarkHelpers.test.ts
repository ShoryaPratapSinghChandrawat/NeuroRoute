import { describe, expect, it } from "vitest";
import {
  checkEvaluationCompatibility,
  formatBenchmarkMetric,
  paretoBadgeLabel,
  selectActiveBenchmarkReport,
  summarizeCategoryRegressions,
} from "./benchmarkHelpers";
import type {
  CandidateBenchmarkMetrics,
  CategoryBenchmarkSummary,
  PolicyBenchmarkReportRecord,
  PolicyEvaluationSummary,
} from "./types";

const baseEval = (overrides: Partial<PolicyEvaluationSummary> = {}): PolicyEvaluationSummary => ({
  evaluation_id: "ev_1",
  collection_id: "col_1",
  collection_name: "Support Triage",
  collection_hash: "a".repeat(64),
  routing_strategy: "fixed_small",
  baseline_policy_id: "baseline-active",
  baseline_version: 1,
  baseline_hash: "b".repeat(64),
  candidate_policy_id: "cand_1",
  candidate_version: 1,
  candidate_hash: "c".repeat(64),
  provider_mode: "mock",
  execution_kind: "simulated_mock",
  workload_count: 10,
  overall_gate_status: "PASS",
  recommendation: "RECOMMEND_CONTROLLED_ROLLOUT",
  created_at: "2026-12-02T00:00:00Z",
  ...overrides,
});

describe("benchmarkHelpers", () => {
  it("validates compatible and incompatible evaluation selections", () => {
    const ok = checkEvaluationCompatibility([
      baseEval({ evaluation_id: "ev_1" }),
      baseEval({ evaluation_id: "ev_2", candidate_policy_id: "cand_2" }),
    ]);
    expect(ok.compatible).toBe(true);
    expect(ok.reasons).toHaveLength(0);

    const bad = checkEvaluationCompatibility([
      baseEval({ evaluation_id: "ev_1" }),
      baseEval({
        evaluation_id: "ev_2",
        collection_id: "col_other",
        collection_hash: "9".repeat(64),
        baseline_hash: "8".repeat(64),
        routing_strategy: "adaptive",
        provider_mode: "live",
      }),
    ]);
    expect(bad.compatible).toBe(false);
    expect(bad.reasons.length).toBeGreaterThanOrEqual(5);
  });

  it("formats metrics and preserves INSUFFICIENT_EVIDENCE for missing values", () => {
    expect(formatBenchmarkMetric(0.95, "pct")).toBe("95.0%");
    expect(formatBenchmarkMetric(12.34, "ms")).toBe("12.3 ms");
    expect(formatBenchmarkMetric(0.1234, "rcu")).toBe("0.1234 RCU");
    expect(formatBenchmarkMetric(null, "rcu")).toBe("INSUFFICIENT_EVIDENCE");
  });

  it("labels Pareto frontier, dominated, and non-comparable candidates accurately", () => {
    const mk = (
      pareto_status: CandidateBenchmarkMetrics["pareto_status"],
      dominated_by: string[] = [],
    ): CandidateBenchmarkMetrics => ({
      evaluation_id: "ev_x",
      candidate_policy_id: "cand_x",
      candidate_version: 1,
      candidate_hash: "h",
      sample_count: 10,
      graded_workload_count: 10,
      success_rate: 1,
      failure_rate: 0,
      mean_latency_ms: 10,
      median_latency_ms: 10,
      mean_relative_cost_units: 1,
      total_relative_cost_units: 10,
      abstention_rate: 0,
      escalation_rate: 0,
      fallback_rate: 0,
      grader_pass_rate: 1,
      source_gate_status: "PASS",
      promotion_eligible: true,
      pareto_status,
      dominated_by,
      missing_evidence_reasons: [],
    });

    expect(paretoBadgeLabel(mk("pareto_frontier"))).toBe("Pareto Frontier");
    expect(paretoBadgeLabel(mk("dominated", ["ev_1"]))).toBe("Dominated (1)");
    expect(paretoBadgeLabel(mk("non_comparable"))).toBe("Non-Comparable");
  });

  it("summarizes category regressions and insufficient evidence", () => {
    const cats: CategoryBenchmarkSummary[] = [
      {
        category: "code",
        min_category_samples: 2,
        comparisons: [],
        has_regression: true,
        has_insufficient_evidence: false,
      },
      {
        category: "math",
        min_category_samples: 2,
        comparisons: [],
        has_regression: false,
        has_insufficient_evidence: true,
      },
    ];
    const summary = summarizeCategoryRegressions(cats);
    expect(summary.regressedCategories).toEqual(["code"]);
    expect(summary.insufficientCategories).toEqual(["math"]);
  });

  it("selects historical benchmark reports by ID with fallback to latest", () => {
    const r1 = { report_id: "bmk_1" } as PolicyBenchmarkReportRecord;
    const r2 = { report_id: "bmk_2" } as PolicyBenchmarkReportRecord;
    expect(selectActiveBenchmarkReport([r1, r2], "bmk_2")?.report_id).toBe("bmk_2");
    expect(selectActiveBenchmarkReport([r1, r2], "missing")?.report_id).toBe("bmk_1");
    expect(selectActiveBenchmarkReport([], "bmk_1")).toBeNull();
  });
});
