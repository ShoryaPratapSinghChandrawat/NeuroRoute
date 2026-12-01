"""Confidence engine implementing Section 5.4 and AX acceptance rules."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import (
    AbstentionReason,
    ArtifactPolicy,
    ConfidenceReport,
    RiskLevel,
    VerificationStatus,
)

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def compute_tool_agreement(answer: str, tool_result: dict[str, Any] | None) -> float | None:
    """Check whether a numeric tool output agrees with a number present in the answer."""
    if not tool_result or "result" not in tool_result:
        return None
    try:
        expected = float(tool_result["result"])
    except (TypeError, ValueError):
        return None

    nums = _NUM_RE.findall(answer or "")
    for raw in nums:
        try:
            val = float(raw.replace(",", ""))
            if abs(val - expected) <= max(1e-2, abs(expected) * 1e-3):
                return 1.0
        except ValueError:
            continue
    return 0.0


def _load_calibration(config: AppConfig) -> dict[str, Any] | None:
    if config.artifact_policy == ArtifactPolicy.NEVER:
        return None
    cal_path: Path = config.project_root / "config" / "calibration.json"
    if not cal_path.exists():
        return None
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("fitted") is True:
            return data
    except Exception:
        return None
    return None


def score_attempt(
    *,
    risk: RiskLevel,
    verification_planned: bool,
    router_estimate: float,
    grounding_planned: bool = False,
    verifier_score: float | None = None,
    grounding_score: float | None = None,
    tool_agreement: float | None = None,
    consistency_score: float | None = None,
    self_report: float | None = None,
    logprob_score: float | None = None,
    verification_status: VerificationStatus = "skipped",
    generator_resolved_family: str | None = None,
    verifier_resolved_family: str | None = None,
    config: AppConfig,
) -> ConfidenceReport:
    """Combine available signals into a ConfidenceReport following Section 5.4 and AX."""
    policy = config.policy
    tau_accept = policy.tau_accept.get(risk, 0.70)
    cal = _load_calibration(config)
    calibrated = bool(cal is not None)

    # Case 1: Deliberate verification=none AND no retrieval grounding (LOW RISK ONLY, AX)
    if not verification_planned and not grounding_planned and risk == "low":
        signals: dict[str, float] = {"router_estimate": round(router_estimate, 4)}
        weights_raw: dict[str, float] = {"router_estimate": 0.85}

        if tool_agreement is not None:
            signals["tool_agreement"] = round(tool_agreement, 4)
            weights_raw["tool_agreement"] = 0.10
        if logprob_score is not None:
            signals["logprob"] = round(logprob_score, 4)
            weights_raw["logprob"] = 0.05

        total_w = sum(weights_raw.values())
        weights_used = {k: round(v / total_w, 4) for k, v in weights_raw.items()}
        score = sum(signals[k] * weights_used[k] for k in signals)

        # AX: self_report may ONLY lower the score, never raise it
        if self_report is not None:
            signals["self_report"] = round(self_report, 4)
            if self_report < score:
                score = 0.85 * score + 0.15 * self_report

        score = round(max(0.0, min(1.0, score)), 4)
        decision = "accept" if score >= tau_accept else "escalate"
        reason = (
            f"Low-risk plan with verification=none (router_estimate_only): "
            f"score={score:.3f} vs tau_accept[low]={tau_accept:.2f}."
        )
        return ConfidenceReport(
            estimated_correctness_score=score,
            signals=signals,
            weights_used=weights_used,
            decision=decision,  # type: ignore[arg-type]
            reason=reason,
            calibrated=calibrated,
            verification_status="skipped",
            generator_resolved_family=generator_resolved_family,
            verifier_resolved_family=None,
            evidence_class="router_estimate_only",
        )

    # Case 2: Standard independent-evidence path (medium/high risk, or verification planned)
    raw_signals: dict[str, float | None] = {
        "verifier": verifier_score if verification_status in ("ok", "simulated_mock") else None,
        "consistency": consistency_score,
        "grounding": grounding_score,
        "self_report": self_report,
        "logprob": logprob_score,
        "tool_agreement": tool_agreement,
    }

    present = {k: round(v, 4) for k, v in raw_signals.items() if v is not None}
    independent_keys = {"verifier", "consistency", "grounding", "tool_agreement"}
    has_independent = any(k in present for k in independent_keys)

    # High risk requires independent-family verification (12C, 12V, AX)
    if risk == "high" and verification_status not in ("ok", "simulated_mock"):
        abs_reason: AbstentionReason = (
            "verification_failed" if verification_status == "failed" else "verification_unavailable"
        )
        return ConfidenceReport(
            estimated_correctness_score=0.0,
            signals=present,
            weights_used={},
            decision="abstain",
            reason=(
                f"High-risk request cannot be accepted: verification_status={verification_status}."
            ),
            calibrated=calibrated,
            verification_status=verification_status,
            generator_resolved_family=generator_resolved_family,
            verifier_resolved_family=verifier_resolved_family,
            evidence_class="insufficient_evidence",
            abstention_reason=abs_reason,
        )

    # Medium/high risk or planned verification without independent signal -> insufficient evidence
    if not has_independent:
        return ConfidenceReport(
            estimated_correctness_score=round(min(0.45, self_report or 0.45), 4),
            signals=present,
            weights_used={},
            decision="abstain" if risk == "high" else "escalate",
            reason=(
                "Insufficient independent evidence "
                "(self_report alone cannot justify acceptance)."
            ),
            calibrated=calibrated,
            verification_status=verification_status,
            generator_resolved_family=generator_resolved_family,
            verifier_resolved_family=verifier_resolved_family,
            evidence_class="insufficient_evidence",
        )

    # Drop missing signals and renormalize configured weights (Section 5.4)
    w_cfg = policy.confidence_weights
    active_w = {k: float(w_cfg.get(k, 0.0)) for k in present if float(w_cfg.get(k, 0.0)) > 0.0}
    w_sum = sum(active_w.values())
    if w_sum <= 0.0:
        weights_used = {k: round(1.0 / len(present), 4) for k in present}
    else:
        weights_used = {k: round(v / w_sum, 4) for k, v in active_w.items()}

    score = round(
        max(0.0, min(1.0, sum(present[k] * weights_used.get(k, 0.0) for k in present))),
        4,
    )

    if score >= tau_accept:
        decision = "accept"
        reason = f"Accepted: score={score:.3f} >= tau_accept[{risk}]={tau_accept:.2f}."
    else:
        decision = "escalate"
        reason = f"Below threshold: score={score:.3f} < tau_accept[{risk}]={tau_accept:.2f}."

    evidence_class = (
        "independent_verified"
        if verification_status == "ok"
        else (
            "simulated_mock_verified"
            if verification_status == "simulated_mock"
            else "grounded_or_tool"
        )
    )

    return ConfidenceReport(
        estimated_correctness_score=score,
        signals=present,
        weights_used=weights_used,
        decision=decision,  # type: ignore[arg-type]
        reason=reason,
        calibrated=calibrated,
        verification_status=verification_status,
        generator_resolved_family=generator_resolved_family,
        verifier_resolved_family=verifier_resolved_family,
        evidence_class=evidence_class,
    )
