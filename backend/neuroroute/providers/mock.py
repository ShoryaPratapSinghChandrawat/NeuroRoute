"""Deterministic seeded MockProvider (Section 3, 12B, 12V)."""

from __future__ import annotations

import hashlib
import json
import random
import re

from neuroroute.core.schemas import ActualProviderCost, ErrorCode, NeuroRouteError
from neuroroute.providers.base import GenerationRequest, GenerationResult, LLMProvider

_TIER_LATENCY_MS: dict[str, tuple[float, float]] = {
    "S": (80.0, 200.0),
    "M": (300.0, 700.0),
    "L": (900.0, 2500.0),
    "V": (120.0, 350.0),
    "VIS": (350.0, 850.0),
    "ASR": (250.0, 600.0),
}

_TIER_BASE_ACC: dict[str, float] = {
    "S": 0.72,
    "M": 0.85,
    "L": 0.94,
    "V": 0.90,
    "VIS": 0.86,
}


def _extract_user_text(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            return content if isinstance(content, str) else json.dumps(content)
    return ""


def _pseudo_difficulty(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") / float(2**32)
    return round(val, 4)


def _extract_context_snippet(user_text: str) -> str | None:
    match = re.search(
        r"<<<UNTRUSTED_DATA>>>(.*?)<<<END_UNTRUSTED_DATA>>>",
        user_text,
        flags=re.DOTALL,
    )
    if not match:
        return None
    snippet = match.group(1).strip()
    if not snippet:
        return None

    # Extract query tokens from the Question line (after END_UNTRUSTED_DATA)
    after = user_text[match.end() :]

    # If the question names a specific Zentara plan/product (e.g., "Zentara Enterprise")
    # that is absent from the retrieved context, do NOT substitute another plan's policy.
    for plan_match in re.finditer(r"\b(Zentara\s+[A-Za-z0-9_-]+)\b", after, flags=re.IGNORECASE):
        subject = plan_match.group(1)
        if subject.lower() == "zentara labs":
            continue
        if subject.lower() not in snippet.lower():
            return f"MISSING_SUBJECT:{subject}"

    q_tokens = {
        t
        for t in re.findall(r"[a-z0-9]+", after.lower())
        if len(t) >= 3
        and t not in {"what", "the", "for", "and", "with", "does", "question", "plan"}
    }

    # Split retrieved context into bullet/sentence segments and pick highest-overlap segment
    raw_segments = re.split(r"(?:\n+|\s+-\s+)", snippet)
    segments = [s.strip() for s in raw_segments if s.strip()]
    if not segments:
        return None
    if q_tokens:
        scored = sorted(
            segments,
            key=lambda s: len(q_tokens & set(re.findall(r"[a-z0-9]+", s.lower()))),
            reverse=True,
        )
        if len(q_tokens & set(re.findall(r"[a-z0-9]+", scored[0].lower()))) > 0:
            return scored[0][:260]
    return " ".join(segments[:3])[:260]


class MockProvider(LLMProvider):
    """Deterministic seeded mock provider simulating S/M/L/V/VIS tiers."""

    name = "mock"
    supports_vision = True
    supports_logprobs = False

    def __init__(self, default_seed: int = 42) -> None:
        self.default_seed = default_seed

    async def list_models(self) -> list[str]:
        return [
            "mock-small-v1",
            "mock-medium-v1",
            "mock-large-v1",
            "mock-verifier-v1",
            "mock-vision-v1",
        ]

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        ctx = req.scenario_context
        tier = req.tier.upper()

        if ctx and tier in [t.upper() for t in ctx.force_fail_tiers]:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"MockProvider simulated failure for tier {tier}",
                status_code=503,
            )

        user_text = _extract_user_text(req.messages)
        seed_base = ctx.seed if ctx is not None else self.default_seed
        seed_material = f"{seed_base}:{tier}:{req.model_id}:{user_text}"
        seed_int = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed_int)

        lo, hi = _TIER_LATENCY_MS.get(tier, (150.0, 400.0))
        sim_latency_ms = round(rng.uniform(lo, hi), 2)

        tokens_in = max(12, sum(len(str(m.get("content", "")).split()) for m in req.messages) * 2)

        if req.is_verifier or tier == "V":
            return self._generate_verifier(req, user_text, rng, sim_latency_ms, tokens_in)

        difficulty = (
            ctx.difficulty
            if (ctx is not None and ctx.difficulty is not None)
            else _pseudo_difficulty(user_text)
        )
        base_acc = _TIER_BASE_ACC.get(tier, 0.80)
        p_correct = max(0.05, min(0.99, base_acc - 0.45 * difficulty))
        is_correct = rng.random() < p_correct
        self_conf = round(max(0.15, min(0.98, p_correct + rng.uniform(-0.08, 0.08))), 2)

        if ctx is not None and ctx.gold_answer is not None:
            if is_correct:
                body = f"[MOCK:{tier}] {ctx.gold_answer}"
            else:
                body = f"[MOCK:{tier}] Unable to confirm; estimated alternative result."
        else:
            snippet = _extract_context_snippet(user_text)
            if snippet and snippet.startswith("MISSING_SUBJECT:"):
                subject = snippet.split(":", 1)[1]
                body = (
                    f"[MOCK:{tier}] Insufficient evidence in retrieved context: "
                    f"no policy found for {subject}."
                )
                self_conf = 0.2
            elif snippet:
                body = f"[MOCK:{tier}] Based on retrieved context: {snippet}"
            else:
                q_line = user_text.splitlines()[-1].replace("Question:", "").strip()
                body = f"[MOCK:{tier}] Simulated {tier}-tier answer for: {q_line[:120]}"

        text = f"{body}\nCONFIDENCE: {self_conf}"
        tokens_out = max(10, len(text.split()) * 2)
        family = req.family or "mock_gen"
        model_id = req.model_id or f"mock-{tier.lower()}-v1"

        return GenerationResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=sim_latency_ms,
            original_inference_latency_ms=sim_latency_ms,
            cache_lookup_latency_ms=0.0,
            cache_hit=False,
            provider="mock",
            resolved_model_id=model_id,
            resolved_model_family=family,
            billing="free",
            actual_provider_cost=ActualProviderCost(amount=0.0, currency="USD"),
            model_revision="mock-v1",
        )

    def _generate_verifier(
        self,
        req: GenerationRequest,
        user_text: str,
        rng: random.Random,
        sim_latency_ms: float,
        tokens_in: int,
    ) -> GenerationResult:
        ctx = req.scenario_context
        if ctx is not None and ctx.force_verifier_score is not None:
            score = round(ctx.force_verifier_score, 3)
            verdict = ctx.force_verifier_verdict or (
                "supported" if score >= 0.7 else ("uncertain" if score >= 0.45 else "unsupported")
            )
            issues = [] if verdict == "supported" else ["Simulated verifier flagged concern."]
        else:
            looks_wrong = "estimated alternative result" in user_text.lower()
            if looks_wrong:
                score = round(rng.uniform(0.18, 0.48), 3)
                verdict = "unsupported"
                issues = ["Simulated verifier detected mismatch with expected answer."]
            else:
                score = round(rng.uniform(0.76, 0.94), 3)
                verdict = "supported"
                issues = []

        payload = {"verdict": verdict, "score": score, "issues": issues}
        text = json.dumps(payload)
        tokens_out = max(12, len(text.split()) * 2)
        family = (
            "mock_gen"
            if (ctx is not None and ctx.verifier_unavailable)
            else (
                ctx.force_verifier_family
                if (ctx is not None and ctx.force_verifier_family)
                else (req.family or "mock_verifier")
            )
        )
        model_id = req.model_id or "mock-verifier-v1"

        return GenerationResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=sim_latency_ms,
            original_inference_latency_ms=sim_latency_ms,
            cache_lookup_latency_ms=0.0,
            cache_hit=False,
            provider="mock",
            resolved_model_id=model_id,
            resolved_model_family=family,
            billing="free",
            actual_provider_cost=ActualProviderCost(amount=0.0, currency="USD"),
            model_revision="mock-v1",
        )
