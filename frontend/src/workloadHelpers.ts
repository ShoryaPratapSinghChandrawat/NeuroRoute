import type {
  ReplayCandidateSummary,
  ReplayItemOutcome,
  ReplayRunDetail,
  RouteMode,
  WorkloadImportPreviewResponse,
} from "./types";

export const SUPPORTED_REPLAY_MODES: Array<{ mode: RouteMode; label: string; description: string }> =
  [
    {
      mode: "adaptive",
      label: "Adaptive Router",
      description: "Complexity-based routing with confidence checks and escalation.",
    },
    {
      mode: "static_rules",
      label: "Static Rules",
      description: "Deterministic keyword/length routing baseline.",
    },
    {
      mode: "fixed_small",
      label: "Fixed Small (S)",
      description: "Always routes to the smallest configured tier.",
    },
    {
      mode: "fixed_medium",
      label: "Fixed Medium (M)",
      description: "Always routes to the medium configured tier.",
    },
    {
      mode: "fixed_large",
      label: "Fixed Large (L)",
      description: "Always routes to the large configured tier.",
    },
    {
      mode: "fixed_max",
      label: "Fixed Max",
      description: "Always routes to the highest-capacity pipeline.",
    },
  ];

export function formatMetricOrUnavailable(
  value: number | null | undefined,
  suffix = "",
  digits = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "Unavailable";
  }
  return `${value.toFixed(digits)}${suffix}`;
}

export function formatPassRate(summary: ReplayCandidateSummary): string {
  if (summary.graded_count === 0 || summary.pass_rate === null || summary.pass_rate === undefined) {
    return "Unavailable (no grader)";
  }
  return `${(summary.pass_rate * 100).toFixed(1)}% (${summary.passed_count}/${summary.graded_count})`;
}

export function executionKindLabel(kind: "simulated_mock" | "live_provider"): string {
  return kind === "simulated_mock"
    ? "SIMULATED (MOCK PROVIDER — NOT PRODUCTION METRICS)"
    : "LIVE PROVIDER EVIDENCE";
}

export function validateReplaySelection(
  collectionId: string | null,
  selectedModes: RouteMode[],
): string | null {
  if (!collectionId) {
    return "Select or import a workload collection first.";
  }
  if (selectedModes.length < 2) {
    return "Select at least 2 routing strategies to compare.";
  }
  return null;
}

export function summarizeValidationPreview(preview: WorkloadImportPreviewResponse): string {
  if (preview.can_import) {
    return `${preview.valid_count} valid workload(s) ready to import.`;
  }
  return `${preview.valid_count} valid, ${preview.invalid_count} invalid — fix validation issues before saving.`;
}

export function groupOutcomesByWorkload(
  replay: ReplayRunDetail,
): Array<{ workload_id: string; category: string; items: ReplayItemOutcome[] }> {
  const order: string[] = [];
  const map = new Map<string, { workload_id: string; category: string; items: ReplayItemOutcome[] }>();
  for (const outcome of replay.outcomes) {
    let entry = map.get(outcome.workload_id);
    if (!entry) {
      entry = {
        workload_id: outcome.workload_id,
        category: outcome.category,
        items: [],
      };
      map.set(outcome.workload_id, entry);
      order.push(outcome.workload_id);
    }
    entry.items.push(outcome);
  }
  return order.map((id) => map.get(id)!);
}
