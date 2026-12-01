import { describe, expect, it } from "vitest";
import {
  computeCnLatencyDeltaPct,
  getCnLatencyMs,
  getConfidenceReport,
  getModelCallsCount,
  shouldShowSimulatedVerification,
} from "./compareHelpers";
import type { QueryResponse } from "./types";

function makeResp(overrides: Partial<QueryResponse> = {}): QueryResponse {
  return {
    request_id: "req_1",
    mode: "fixed_large",
    answer: "ok",
    abstained: false,
    totals: {
      relative_cost_units: 0.5,
      accumulated_attempt_latency_ms: 1000,
    },
    trace: [{ node_id: "gen_1", type: "generate", component: "llm:L", status: "done" }],
    ...overrides,
  };
}

describe("compareHelpers", () => {
  it("hides SIMULATED VERIFICATION badge on fixed_small/medium/large when no verifier ran", () => {
    for (const mode of ["fixed_small", "fixed_medium", "fixed_large"]) {
      const resp = makeResp({ mode, verification_status: "skipped" });
      expect(shouldShowSimulatedVerification(resp)).toBe(false);
    }
  });

  it("shows SIMULATED VERIFICATION badge when verification_status is simulated_mock", () => {
    const resp = makeResp({
      mode: "adaptive",
      verification_status: "simulated_mock",
      trace: [
        { node_id: "gen_1", type: "generate", component: "llm:M", status: "done" },
        { node_id: "ver_1", type: "verify", component: "llm:V", status: "done" },
      ],
    });
    expect(shouldShowSimulatedVerification(resp)).toBe(true);
  });

  it("computes CN Latency delta from accumulated_attempt_latency_ms when both exist", () => {
    const baseline = makeResp({
      totals: { relative_cost_units: 0.8, accumulated_attempt_latency_ms: 2000 },
    });
    const adaptive = makeResp({
      totals: { relative_cost_units: 0.3, accumulated_attempt_latency_ms: 500 },
    });
    expect(getCnLatencyMs(baseline)).toBe(2000);
    expect(getCnLatencyMs(adaptive)).toBe(500);
    expect(computeCnLatencyDeltaPct(adaptive, baseline)).toBeCloseTo(75.0, 5);
  });

  it("normalizes backend confidence_report and n_model_calls", () => {
    const resp = makeResp({
      estimated_correctness_score: 0.91,
      verification_status: "simulated_mock",
      evidence_class: "independent_verified",
      confidence_report: {
        estimated_correctness_score: 0.91,
        calibrated: false,
        verification_status: "simulated_mock",
        signals: { verifier: 0.91 },
      },
      totals: {
        relative_cost_units: 0.42,
        accumulated_attempt_latency_ms: 420,
        n_model_calls: 2,
      },
    });
    const norm = getConfidenceReport(resp);
    expect(norm).not.toBeNull();
    expect(norm?.score).toBe(0.91);
    expect(norm?.verifier_status).toBe("simulated_mock");
    expect(getModelCallsCount(resp)).toBe(2);
  });
});
