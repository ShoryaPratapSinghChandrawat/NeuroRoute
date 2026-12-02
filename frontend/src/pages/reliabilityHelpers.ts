import type { AlertStatus, ApprovalDecision, EvaluationJobStatus } from "../types";

export function approvalBadgeClass(decision: ApprovalDecision): string {
  switch (decision) {
    case "approved":
      return "bg-emerald-950/70 text-emerald-300 border-emerald-700/60";
    case "rejected":
      return "bg-rose-950/70 text-rose-300 border-rose-700/60";
    case "revoked":
      return "bg-amber-950/70 text-amber-300 border-amber-700/60";
  }
}

export function jobStatusBadgeClass(status: EvaluationJobStatus): string {
  switch (status) {
    case "succeeded":
      return "bg-emerald-950/70 text-emerald-300 border-emerald-700/60";
    case "running":
      return "bg-sky-950/70 text-sky-300 border-sky-700/60";
    case "queued":
      return "bg-slate-800 text-slate-300 border-slate-600";
    case "failed":
      return "bg-rose-950/70 text-rose-300 border-rose-700/60";
    case "cancelled":
    case "interrupted":
      return "bg-amber-950/70 text-amber-300 border-amber-700/60";
  }
}

export function alertStatusBadgeClass(status: AlertStatus): string {
  switch (status) {
    case "open":
      return "bg-rose-950/70 text-rose-300 border-rose-700/60";
    case "acknowledged":
      return "bg-amber-950/70 text-amber-300 border-amber-700/60";
    case "resolved":
      return "bg-emerald-950/70 text-emerald-300 border-emerald-700/60";
  }
}

export function formatIdentityModeLabel(mode: string): string {
  if (mode === "local_operator_self_assertion") {
    return "Local Operator Self-Assertion (Unverified Local Identity)";
  }
  return mode;
}
