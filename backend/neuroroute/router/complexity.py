"""Complexity estimator and artifact-policy resolver (Section 5.1, 12AA, AY)."""

from __future__ import annotations

import math
import re

from neuroroute.core.config import AppConfig, load_config
from neuroroute.core.schemas import (
    ArtifactError,
    ArtifactPolicy,
    ArtifactStatus,
    ComplexityEstimate,
    Features,
    RiskLevel,
    TierName,
)
from neuroroute.router.features import extract_features

_PRIVATE_KB_CUES = re.compile(
    r"\b(zentara|refund window|uptime sla|overage|znt_live|znt_test"
    r"|winter shutdown|founders' day)\b",
    re.IGNORECASE,
)
_DATE_CUES = re.compile(
    r"\b(days between|add \d+ days|subtract \d+ days|what day of the week"
    r"|weekday of|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def resolve_effective_config(
    base_config: AppConfig,
    *,
    mode: str = "adaptive",
    artifact_policy: ArtifactPolicy | None = None,
) -> AppConfig:
    """Resolve effective AppConfig according to 12AA and AY execution modes."""
    if mode == "adaptive_cold":
        return load_config(
            project_root=base_config.project_root,
            artifact_policy=ArtifactPolicy.NEVER,
        )
    if mode == "adaptive_tuned":
        cfg = load_config(
            project_root=base_config.project_root,
            artifact_policy=ArtifactPolicy.REQUIRED,
        )
        # adaptive_tuned uses heuristic router + required policy.tuned.yaml
        cfg.artifact_status = ArtifactStatus.TUNED_POLICY
        return cfg
    if mode == "adaptive_trained":
        cfg = load_config(
            project_root=base_config.project_root,
            artifact_policy=ArtifactPolicy.REQUIRED,
        )
        trusted_router = (
            cfg.project_root / "backend" / "data" / "models" / "trusted" / "router.joblib"
        )
        if not trusted_router.exists():
            raise ArtifactError(
                f"adaptive_trained requires a trusted router artifact at {trusted_router}"
            )
        cfg.artifact_status = ArtifactStatus.TRAINED_TRUSTED
        return cfg
    if artifact_policy is not None:
        if artifact_policy == ArtifactPolicy.NEVER and mode == "adaptive":
            return base_config
        return load_config(
            project_root=base_config.project_root,
            artifact_policy=artifact_policy,
        )
    return base_config


def estimate(
    query: str,
    *,
    has_image: bool = False,
    has_audio: bool = False,
    kb_affinity: float = 0.0,
    config: AppConfig,
    artifact_policy: ArtifactPolicy = ArtifactPolicy.AUTO,
) -> tuple[ComplexityEstimate, Features]:
    """Compute cold-start ComplexityEstimate and Features from a query (Section 5.1, Task 2)."""
    feats = extract_features(
        query,
        has_image=has_image,
        has_audio=has_audio,
        kb_affinity=kb_affinity,
    )

    length_norm = min(1.0, max(feats.n_tokens / 400.0, feats.n_sentences / 10.0))
    complexity = _clamp01(
        0.20 * length_norm
        + 0.20 * feats.multi_step_score
        + 0.20 * feats.math_score
        + 0.15 * feats.code_score
        + 0.10 * feats.ambiguity_score
        + 0.15 * feats.domain_risk
    )

    # Heuristic correctness scores (not calibrated probabilities, 12S)
    scores: dict[str, float] = {
        "S": round(_sigmoid(2.0 - 6.0 * complexity), 4),
        "M": round(_sigmoid(3.5 - 6.0 * complexity), 4),
        "L": round(_sigmoid(5.0 - 6.0 * complexity), 4),
    }

    if feats.domain_risk >= 0.6:
        risk: RiskLevel = "high"
    elif feats.domain_risk >= 0.3 or complexity >= 0.6:
        risk = "medium"
    else:
        risk = "low"

    # Retrieval need: kb_affinity >= tau_kb or private cues, NEVER for high-risk domains
    private_cue = bool(_PRIVATE_KB_CUES.search(query))
    needs_retrieval = risk != "high" and (feats.kb_affinity >= config.policy.tau_kb or private_cue)

    tools: list[str] = []
    if feats.math_score >= 0.35 and feats.has_numbers:
        tools.append("calculator")
    if _DATE_CUES.search(query):
        tools.append("date_math")

    # Predicted tier from tau_route[risk]
    tau = config.policy.tau_route.get(risk, 0.70)
    predicted_tier: TierName = "L"
    if risk == "high":
        predicted_tier = "L"
    else:
        for tier_name in ("S", "M", "L"):
            if scores[tier_name] >= tau:
                predicted_tier = tier_name  # type: ignore[assignment]
                break

    rationale = [
        f"Computed heuristic complexity={complexity:.3f} (tokens={feats.n_tokens}, "
        f"math={feats.math_score:.2f}, code={feats.code_score:.2f}, "
        f"multi_step={feats.multi_step_score:.2f}, domain_risk={feats.domain_risk:.2f}).",
        f"Assigned risk={risk}, predicted_tier={predicted_tier} (tau_route[{risk}]={tau:.2f}).",
    ]
    if needs_retrieval:
        rationale.append(
            f"Retrieval enabled (kb_affinity={feats.kb_affinity:.2f}, private_cue={private_cue})."
        )
    elif risk == "high":
        rationale.append(
            "High-risk domain detected: Zentara KB retrieval disabled; "
            "independent verification required."
        )
    if tools:
        rationale.append(f"Selected tools: {', '.join(tools)}.")

    est = ComplexityEstimate(
        complexity=complexity,
        risk=risk,
        predicted_tier=predicted_tier,
        estimated_correctness_score=scores,
        needs_retrieval=needs_retrieval,
        needs_vision=feats.needs_vision,
        needs_audio=feats.needs_audio,
        tools=tools,
        artifact_policy=artifact_policy,
        artifact_status=config.artifact_status,
        rationale=rationale,
    )
    return est, feats
