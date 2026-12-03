import type { QueryResponse } from "./types";

/**
 * Show the SIMULATED VERIFICATION badge ONLY when a verifier node actually ran
 * with verification_status === "simulated_mock". fixed_small/medium/large without
 * a verifier node must NOT display the badge.
 */
export function shouldShowSimulatedVerification(resp: QueryResponse): boolean {
  const verStatus = resp.verification_status ?? resp.confidence?.verifier_status;
  if (verStatus === "simulated_mock") {
    return true;
  }
  const trace = resp.trace || [];
  return trace.some(
    (n) =>
      (n.type === "verify" || n.type === "grounding_check") &&
      n.status === "done" &&
      (n.detail?.verification_status === "simulated_mock" ||
        (n as unknown as { output?: { verification_status?: string } }).output
          ?.verification_status === "simulated_mock"),
  );
}

/**
 * Extract cache-neutral latency from accumulated_attempt_latency_ms (primary)
 * falling back to cache_neutral_latency_ms.
 */
export function getCnLatencyMs(resp: QueryResponse): number | null {
  const val =
    resp.totals.accumulated_attempt_latency_ms ?? resp.totals.cache_neutral_latency_ms;
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

/**
 * Compute CN Latency delta (%) between baseline and adaptive.
 * Positive means adaptive is faster than baseline; negative means slower.
 */
export function computeCnLatencyDeltaPct(
  adaptive: QueryResponse,
  baseline: QueryResponse,
): number | null {
  const baseLat = getCnLatencyMs(baseline);
  const adapLat = getCnLatencyMs(adaptive);
  if (baseLat === null || adapLat === null || baseLat <= 0) {
    return null;
  }
  return ((baseLat - adapLat) / baseLat) * 100;
}

export interface NormalizedConfidence {
  score: number;
  calibrated: boolean;
  verifier_status: string;
  evidence_class: string;
  signals?: Record<string, unknown>;
}

/**
 * Normalize backend QueryResponse.confidence_report / estimated_correctness_score
 * and legacy frontend confidence shape into one consistent object.
 */
export function getConfidenceReport(resp: QueryResponse): NormalizedConfidence | null {
  const raw = resp.confidence_report ?? resp.confidence;
  const score =
    raw?.estimated_correctness_score ?? raw?.score ?? resp.estimated_correctness_score;
  if (typeof score !== "number" || !Number.isFinite(score)) {
    return null;
  }
  return {
    score,
    calibrated: Boolean(raw?.calibrated),
    verifier_status: String(
      raw?.verification_status ?? raw?.verifier_status ?? resp.verification_status ?? "skipped",
    ),
    evidence_class: String(raw?.evidence_class ?? resp.evidence_class ?? ""),
    signals: raw?.signals,
  };
}

export function getModelCallsCount(resp: QueryResponse): number | null {
  const val = resp.totals.n_model_calls ?? resp.totals.model_calls;
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}
