import { describe, expect, it } from "vitest";
import type { MetricDelta } from "./types";
import {
  defaultPolicyParameters,
  formatDeltaValue,
  gateBadgeClass,
  recommendationLabel,
  validatePolicyParameters,
} from "./policyHelpers";

describe("policyHelpers", () => {
  it("validates monotonic risk thresholds and bounds", () => {
    const valid = defaultPolicyParameters();
    expect(validatePolicyParameters(valid)).toBeNull();

    const badRoute = { ...valid, tau_route: { low: 0.9, medium: 0.5, high: 0.8 } };
    expect(validatePolicyParameters(badRoute)).toContain("tau_route");

    const badEsc = { ...valid, max_escalations: 9 };
    expect(validatePolicyParameters(badEsc)).toContain("max_escalations");
  });

  it("maps gate statuses to expected badge classes", () => {
    expect(gateBadgeClass("PASS")).toBe("badge badge-ok");
    expect(gateBadgeClass("FAIL")).toBe("badge badge-err");
    expect(gateBadgeClass("BLOCKED")).toBe("badge badge-err");
    expect(gateBadgeClass("INSUFFICIENT_DATA")).toBe("badge badge-warn");
  });

  it("formats metric deltas and unavailable states honestly", () => {
    const missing: MetricDelta = {
      metric: "grader_pass_rate",
      unit: "ratio",
      direction: "insufficient_evidence",
      sufficient_evidence: false,
      note: "No graders",
    };
    expect(formatDeltaValue(missing)).toBe("Unavailable");

    const present: MetricDelta = {
      metric: "total_relative_cost_units",
      unit: "RCU",
      baseline_value: 1.0,
      candidate_value: 0.8,
      absolute_diff: -0.2,
      relative_pct_change: -20.0,
      direction: "beneficial",
      sufficient_evidence: true,
      note: "",
    };
    expect(formatDeltaValue(present)).toBe("-0.2000 (-20.0%)");
  });

  it("labels recommendations including real-environment caveat", () => {
    expect(recommendationLabel("RECOMMEND_CONTROLLED_ROLLOUT")).toContain(
      "Real-Environment Validation",
    );
    expect(recommendationLabel("DO_NOT_PROMOTE")).toBe("Do Not Promote");
    expect(recommendationLabel("COLLECT_MORE_EVIDENCE")).toBe("Collect More Evidence");
    expect(recommendationLabel("EVALUATION_BLOCKED")).toBe("Evaluation Blocked");
  });
});
