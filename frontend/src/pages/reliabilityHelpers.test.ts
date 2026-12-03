import { describe, expect, it } from "vitest";
import {
  alertStatusBadgeClass,
  approvalBadgeClass,
  formatIdentityModeLabel,
  jobStatusBadgeClass,
} from "./reliabilityHelpers";

describe("reliabilityHelpers", () => {
  it("formats approval, job, and alert status badge classes", () => {
    expect(approvalBadgeClass("approved")).toContain("emerald");
    expect(approvalBadgeClass("revoked")).toContain("amber");
    expect(jobStatusBadgeClass("succeeded")).toContain("emerald");
    expect(jobStatusBadgeClass("interrupted")).toContain("amber");
    expect(alertStatusBadgeClass("open")).toContain("rose");
    expect(alertStatusBadgeClass("resolved")).toContain("emerald");
  });

  it("renders honest local operator self-assertion label", () => {
    expect(formatIdentityModeLabel("local_operator_self_assertion")).toContain(
      "Self-Assertion",
    );
  });
});
