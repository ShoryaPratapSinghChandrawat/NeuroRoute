import type {
  CandidateBenchmarkMetrics,
  CategoryBenchmarkSummary,
  PolicyBenchmarkReportRecord,
  PolicyEvaluationSummary,
} from "./types";

export interface BenchmarkCompatibilityCheck {
  compatible: boolean;
  reasons: string[];
}

export function checkEvaluationCompatibility(
  selected: PolicyEvaluationSummary[],
): BenchmarkCompatibilityCheck {
  if (selected.length < 2) {
    return {
      compatible: false,
      reasons: ["Select at least two evaluations to run a cross-evaluation benchmark."],
    };
  }
  const anchor = selected[0];
  const reasons: string[] = [];
  for (const ev of selected) {
    if (ev.execution_kind !== "simulated_mock" || ev.provider_mode !== "mock") {
      reasons.push(
        `Non-mock evidence: ${ev.evaluation_id} (${ev.execution_kind}/${ev.provider_mode}) is not simulated_mock/mock.`,
      );
    }
  }
  for (const ev of selected.slice(1)) {
    if (ev.collection_id !== anchor.collection_id) {
      reasons.push(
        `Collection mismatch: ${ev.evaluation_id} uses ${ev.collection_id} != ${anchor.collection_id}.`,
      );
    }
    if (ev.collection_hash !== anchor.collection_hash) {
      reasons.push(`Collection hash mismatch on ${ev.evaluation_id}.`);
    }
    if (
      ev.baseline_policy_id !== anchor.baseline_policy_id ||
      ev.baseline_version !== anchor.baseline_version
    ) {
      reasons.push(
        `Baseline mismatch: ${ev.evaluation_id} uses ${ev.baseline_policy_id}@v${ev.baseline_version}.`,
      );
    }
    if (ev.baseline_hash !== anchor.baseline_hash) {
      reasons.push(`Baseline hash mismatch on ${ev.evaluation_id}.`);
    }
    if (ev.routing_strategy !== anchor.routing_strategy) {
      reasons.push(
        `Routing strategy mismatch: ${ev.evaluation_id} uses ${ev.routing_strategy} != ${anchor.routing_strategy}.`,
      );
    }
  }
  return { compatible: reasons.length === 0, reasons };
}

export function formatBenchmarkMetric(
  value: number | null,
  unit: "pct" | "ms" | "rcu" = "pct",
): string {
  if (value === null || Number.isNaN(value)) {
    return "INSUFFICIENT_EVIDENCE";
  }
  if (unit === "pct") return `${(value * 100).toFixed(1)}%`;
  if (unit === "ms") return `${value.toFixed(1)} ms`;
  return `${value.toFixed(4)} RCU`;
}

export function paretoBadgeLabel(c: CandidateBenchmarkMetrics): string {
  if (c.pareto_status === "pareto_frontier") return "Pareto Frontier";
  if (c.pareto_status === "dominated") {
    return `Dominated (${c.dominated_by.length})`;
  }
  return "Non-Comparable";
}

export function summarizeCategoryRegressions(
  categories: CategoryBenchmarkSummary[],
): { regressedCategories: string[]; insufficientCategories: string[] } {
  return {
    regressedCategories: categories.filter((c) => c.has_regression).map((c) => c.category),
    insufficientCategories: categories
      .filter((c) => c.has_insufficient_evidence)
      .map((c) => c.category),
  };
}

export function selectActiveBenchmarkReport(
  reports: PolicyBenchmarkReportRecord[],
  selectedId: string,
): PolicyBenchmarkReportRecord | null {
  return reports.find((r) => r.report_id === selectedId) ?? reports[0] ?? null;
}
