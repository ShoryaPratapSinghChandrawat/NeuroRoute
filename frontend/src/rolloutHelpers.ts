import type { RolloutRecord, RolloutStagePct, RolloutStatus } from "./types";

export const ROLLOUT_STAGES: RolloutStagePct[] = [1, 5, 10, 25, 50, 100];

export function nextRolloutStage(currentPct: RolloutStagePct): RolloutStagePct | null {
  const idx = ROLLOUT_STAGES.indexOf(currentPct);
  if (idx < 0 || idx >= ROLLOUT_STAGES.length - 1) return null;
  return ROLLOUT_STAGES[idx + 1];
}

export function rolloutStatusBadgeClass(status: RolloutStatus): string {
  if (status === "rolled_back") return "badge badge-err";
  if (status === "paused") return "badge badge-warn";
  return "badge badge-ok";
}

export function canAdvanceRollout(rollout: RolloutRecord): boolean {
  if (rollout.status === "paused" || rollout.status === "rolled_back") return false;
  if (rollout.last_gate_status !== "PASS") return false;
  return nextRolloutStage(rollout.rollout_pct) !== null;
}

export function canResumeRollout(rollout: RolloutRecord): boolean {
  return (
    rollout.status === "paused" &&
    rollout.last_gate_status !== "FAIL" &&
    rollout.last_gate_status !== "BLOCKED"
  );
}
