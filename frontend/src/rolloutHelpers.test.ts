import { describe, expect, it } from "vitest";
import type { RolloutRecord } from "./types";
import {
  canAdvanceRollout,
  canResumeRollout,
  nextRolloutStage,
  rolloutStatusBadgeClass,
} from "./rolloutHelpers";

const baseRollout: RolloutRecord = {
  rollout_id: "roll_1",
  policy_id: "pol_1",
  policy_version: 1,
  policy_hash: "abc",
  fallback_policy_id: "baseline-active",
  fallback_policy_version: 1,
  fallback_policy_hash: "def",
  source_evaluation_id: "peval_1",
  collection_id: "col_1",
  routing_strategy: "adaptive",
  rollout_mode: "shadow",
  rollout_pct: 5,
  cohort_seed: "seed-1",
  assignment_strategy: "sha256_monotonic_bucket_100",
  gate_config: {
    gate_id: "g1",
    name: "Default",
    min_evaluated_workloads: 5,
    max_failure_rate_increase: 0,
    max_latency_increase_pct: 25,
    max_relative_cost_increase_pct: 15,
    max_abstention_rate_increase: 0.2,
    require_graded_quality_gate: false,
    min_graded_workloads: 2,
    min_grader_pass_rate_delta: 0,
    category_max_failure_increase: {},
  },
  status: "shadow_configured",
  execution_kind: "simulated_mock",
  production_traffic_enabled: false,
  last_gate_status: "PASS",
  created_at: "2026-11-30T00:00:00Z",
  updated_at: "2026-11-30T00:00:00Z",
};

describe("rolloutHelpers", () => {
  it("computes next rollout stage monotonically", () => {
    expect(nextRolloutStage(1)).toBe(5);
    expect(nextRolloutStage(5)).toBe(10);
    expect(nextRolloutStage(50)).toBe(100);
    expect(nextRolloutStage(100)).toBeNull();
  });

  it("permits advance only when active and last_gate_status is PASS", () => {
    expect(canAdvanceRollout(baseRollout)).toBe(true);
    expect(canAdvanceRollout({ ...baseRollout, last_gate_status: "FAIL" })).toBe(false);
    expect(canAdvanceRollout({ ...baseRollout, status: "paused" })).toBe(false);
    expect(canAdvanceRollout({ ...baseRollout, status: "rolled_back" })).toBe(false);
  });

  it("blocks resume when paused due to FAIL or BLOCKED gate", () => {
    expect(canResumeRollout({ ...baseRollout, status: "paused", last_gate_status: "PASS" })).toBe(
      true,
    );
    expect(canResumeRollout({ ...baseRollout, status: "paused", last_gate_status: "FAIL" })).toBe(
      false,
    );
    expect(
      canResumeRollout({ ...baseRollout, status: "paused", last_gate_status: "BLOCKED" }),
    ).toBe(false);
  });

  it("maps rollout statuses to badge classes", () => {
    expect(rolloutStatusBadgeClass("rolled_back")).toBe("badge badge-err");
    expect(rolloutStatusBadgeClass("paused")).toBe("badge badge-warn");
    expect(rolloutStatusBadgeClass("canary_configured")).toBe("badge badge-ok");
  });
});
