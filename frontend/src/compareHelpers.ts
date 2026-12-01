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
