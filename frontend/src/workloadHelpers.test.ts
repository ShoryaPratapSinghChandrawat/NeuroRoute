import { describe, expect, it } from "vitest";
import type { ReplayCandidateSummary, ReplayRunDetail, WorkloadImportPreviewResponse } from "./types";
import {
  executionKindLabel,
  formatMetricOrUnavailable,
  formatPassRate,
  groupOutcomesByWorkload,
  summarizeValidationPreview,
  validateReplaySelection,
} from "./workloadHelpers";

describe("workloadHelpers", () => {
  it("validates replay selection requires a collection and at least 2 strategies", () => {
    expect(validateReplaySelection(null, ["adaptive", "fixed_large"])).toContain("Select or import");
    expect(validateReplaySelection("col_1", ["adaptive"])).toContain("at least 2");
    expect(validateReplaySelection("col_1", ["adaptive", "fixed_large"])).toBeNull();
  });

  it("formats unavailable metrics and pass rates honestly without inventing scores", () => {
    expect(formatMetricOrUnavailable(null, " ms")).toBe("Unavailable");
    expect(formatMetricOrUnavailable(12.345, " ms", 1)).toBe("12.3 ms");

    const ungraded: ReplayCandidateSummary = {
      candidate_mode: "adaptive",
      execution_kind: "simulated_mock",
      total_workloads: 2,
      succeeded: 2,
      failed: 0,
      total_tokens_in: 100,
      total_tokens_out: 50,
      abstention_count: 0,
      escalation_count: 0,
      fallback_count: 0,
      graded_count: 0,
      passed_count: 0,
      pass_rate: null,
      tier_distribution: {},
    };
    expect(formatPassRate(ungraded)).toBe("Unavailable (no grader)");

    const graded: ReplayCandidateSummary = {
      ...ungraded,
      graded_count: 2,
      passed_count: 1,
      pass_rate: 0.5,
    };
    expect(formatPassRate(graded)).toBe("50.0% (1/2)");
  });

  it("labels simulated mock execution explicitly", () => {
    expect(executionKindLabel("simulated_mock")).toContain("SIMULATED (MOCK");
    expect(executionKindLabel("live_provider")).toContain("LIVE PROVIDER");
  });

  it("summarizes validation previews for valid and invalid imports", () => {
    const validPreview: WorkloadImportPreviewResponse = {
      valid_count: 3,
      invalid_count: 0,
      total_lines: 3,
      can_import: true,
      privacy_notice: "Sanitize",
      valid_records: [],
      issues: [],
    };
    expect(summarizeValidationPreview(validPreview)).toContain("3 valid workload(s) ready");

    const badPreview: WorkloadImportPreviewResponse = {
      ...validPreview,
      invalid_count: 1,
      can_import: false,
    };
    expect(summarizeValidationPreview(badPreview)).toContain("1 invalid");
  });

  it("groups replay outcomes by workload_id for per-workload inspection", () => {
    const replay: ReplayRunDetail = {
      replay_id: "replay_1",
      collection_id: "col_1",
      collection_name: "Sample",
      collection_hash: "abc123",
      provider_mode: "mock",
      execution_kind: "simulated_mock",
      status: "completed",
      candidate_modes: ["adaptive", "fixed_large"],
      workload_count: 1,
      created_at: "2026-11-30T00:00:00Z",
      candidate_summaries: [],
      outcomes: [
        {
          workload_id: "wk-1",
          category: "faq",
          candidate_mode: "adaptive",
          status: "completed",
          provider_mode: "mock",
          execution_kind: "simulated_mock",
          abstained: false,
          low_confidence: false,
          tokens_in: 10,
          tokens_out: 5,
          resolved_tiers: ["S"],
          resolved_models: ["mock-small"],
          escalation_count: 0,
          fallback_occurred: false,
          trace_summary: [],
        },
        {
          workload_id: "wk-1",
          category: "faq",
          candidate_mode: "fixed_large",
          status: "failed",
          provider_mode: "mock",
          execution_kind: "simulated_mock",
          abstained: false,
          low_confidence: false,
          tokens_in: 0,
          tokens_out: 0,
          resolved_tiers: [],
          resolved_models: [],
          escalation_count: 0,
          fallback_occurred: false,
          trace_summary: [],
          error_code: "PROVIDER_ERROR",
          error_message: "Simulated error",
        },
      ],
      reproducibility: {},
    };
    const grouped = groupOutcomesByWorkload(replay);
    expect(grouped).toHaveLength(1);
    expect(grouped[0].workload_id).toBe("wk-1");
    expect(grouped[0].items).toHaveLength(2);
    expect(grouped[0].items[1].status).toBe("failed");
  });
});
