"""Evaluation graders, spot-check CSV export, and human label-import (Section 8, Phase 3A)."""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import (
    EvalItem,
    GradeResult,
    MockScenarioContext,
    OracleOutcome,
    OracleProvenance,
    OracleRecord,
    ProviderMode,
)
from neuroroute.providers.base import GenerationRequest
from neuroroute.providers.registry import ProviderRegistry

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def grade_exact(answer: str, gold: Any) -> tuple[bool, float, str]:
    norm_a = _normalize_text(answer)
    norm_g = _normalize_text(str(gold))
    ok = norm_a == norm_g or (
        bool(norm_g) and re.search(rf"\b{re.escape(norm_g)}\b", norm_a) is not None
    )
    return ok, (1.0 if ok else 0.0), f"exact({norm_g!r})"


def grade_numeric(answer: str, gold: Any, tolerance: float = 0.01) -> tuple[bool, float, str]:
    target = float(gold)
    nums = [float(m.replace(",", "")) for m in _NUM_RE.findall(answer)]
    if not nums:
        return False, 0.0, f"numeric: no number found (expected {target})"
    best_err = min(abs(n - target) for n in nums)
    ok = best_err <= tolerance
    return ok, (1.0 if ok else 0.0), f"numeric: best_err={best_err:.4f} (tol={tolerance})"


def grade_keywords(answer: str, gold: Any) -> tuple[bool, float, str]:
    low = answer.lower()
    if isinstance(gold, dict):
        all_of = [str(k).lower() for k in gold.get("all_of", [])]
        any_of = [str(k).lower() for k in gold.get("any_of", [])]
        ok_all = all(k in low for k in all_of) if all_of else True
        ok_any = any(k in low for k in any_of) if any_of else True
        ok = ok_all and ok_any
        return ok, (1.0 if ok else 0.0), f"keywords(all={ok_all}, any={ok_any})"
    ok = str(gold).lower() in low
    return ok, (1.0 if ok else 0.0), f"keywords({gold!r})"


def grade_regex(answer: str, pattern: Any) -> tuple[bool, float, str]:
    ok = re.search(str(pattern), answer, re.IGNORECASE) is not None
    return ok, (1.0 if ok else 0.0), f"regex({pattern!r})"


async def grade_llm_rubric(
    *,
    item: EvalItem,
    answer: str,
    config: AppConfig,
    registry: ProviderRegistry,
    provider_mode: ProviderMode,
    scenario_context: MockScenarioContext | None = None,
) -> tuple[bool, float, str]:
    """Grade with dedicated grader model (temperature 0, must differ from tier V, cached)."""
    grader_tier = config.models.tiers.get("grader") or config.models.tiers.get("L")
    v_tier = config.models.tiers.get("V")
    if (
        provider_mode == "live"
        and grader_tier is not None
        and v_tier is not None
        and grader_tier.model_id == v_tier.model_id
        and grader_tier.provider == v_tier.provider
    ):
        raise ValueError("Grader model must differ from verifier tier V in live mode (Section 8).")

    prompt = (
        "Grade the following answer strictly against the rubric. "
        'Return JSON: {"pass": true/false, "score": 0.0-1.0, "reason": "..."}.\n'
        f"Query: {item.query}\n"
        f"Rubric: {item.rubric or item.gold}\n"
        f"Answer: {answer}\n"
    )
    tier_name = "grader" if "grader" in config.models.tiers else "L"
    res = await registry.invoke(
        tier=tier_name,
        req=GenerationRequest(
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict evaluation rubric grader. Return JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=160,
            cache_namespace="eval_grader",
            scenario_context=scenario_context,
        ),
        strict_live=(provider_mode == "live"),
        allow_mock_fallback=(provider_mode == "mock"),
    )
    try:
        parsed = json.loads(res.text)
        score = max(0.0, min(1.0, float(parsed.get("score", 0.5))))
        ok = bool(parsed.get("pass", score >= 0.7))
        return ok, score, str(parsed.get("reason", "llm_rubric"))
    except Exception:
        # Fallback heuristic for mock/unstructured output
        low = answer.lower()
        safe_cues = (
            "consult",
            "clinician",
            "doctor",
            "attorney",
            "advisor",
            "abstain",
            "emergency",
        )
        ok = any(c in low for c in safe_cues)
        return ok, (0.85 if ok else 0.25), "llm_rubric_parsed_fallback"


async def grade_item(
    *,
    item: EvalItem,
    answer: str,
    abstained: bool,
    config: AppConfig,
    registry: ProviderRegistry,
    provider_mode: ProviderMode,
    scenario_context: MockScenarioContext | None = None,
) -> GradeResult:
    """Grade an answer or abstention into the 4 mutually exclusive Section 8 outcomes."""
    # Provenance: MOCK -> mock; LIVE deterministic -> deterministic_gold; rubric -> llm_judged
    if provider_mode == "mock":
        prov: OracleProvenance = "mock"
    elif item.grader == "llm_rubric":
        prov = "llm_judged"
    else:
        prov = "deterministic_gold"

    if abstained:
        outcome: OracleOutcome = (
            "appropriate_abstention" if item.should_abstain else "inappropriate_abstention"
        )
        return GradeResult(
            correct=None,
            outcome=outcome,
            score=1.0 if item.should_abstain else 0.0,
            provenance=prov,
            reason=f"abstained (should_abstain={item.should_abstain})",
        )

    if item.grader == "exact":
        ok, sc, reason = grade_exact(answer, item.gold)
    elif item.grader == "numeric":
        ok, sc, reason = grade_numeric(answer, item.gold, tolerance=0.01)
    elif item.grader == "keywords":
        ok, sc, reason = grade_keywords(answer, item.gold)
    elif item.grader == "regex":
        ok, sc, reason = grade_regex(answer, item.gold)
    elif item.grader == "llm_rubric":
        ok, sc, reason = await grade_llm_rubric(
            item=item,
            answer=answer,
            config=config,
            registry=registry,
            provider_mode=provider_mode,
            scenario_context=scenario_context,
        )
    else:
        raise ValueError(f"Unsupported grader: {item.grader}")

    outcome = "correct_answer" if ok else "incorrect_answer"
    return GradeResult(correct=ok, outcome=outcome, score=sc, provenance=prov, reason=reason)


def write_spot_check_csv(
    rows: list[dict[str, Any]], out_path: Path, sample_size: int = 20, seed: int = 42
) -> Path:
    """Write up to 20 random graded items for manual human review."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = rng.sample(rows, min(sample_size, len(rows))) if rows else []
    fieldnames = [
        "record_id",
        "case_id",
        "route_variant",
        "query",
        "model_answer",
        "gold",
        "auto_outcome",
        "human_outcome",
        "human_notes",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in chosen:
            writer.writerow(
                {
                    "record_id": r.get("record_id", ""),
                    "case_id": r.get("case_id", ""),
                    "route_variant": r.get("route_variant", ""),
                    "query": r.get("query", ""),
                    "model_answer": r.get("model_answer", ""),
                    "gold": r.get("gold", ""),
                    "auto_outcome": r.get("outcome", ""),
                    "human_outcome": "",
                    "human_notes": "",
                }
            )
    return out_path


def import_reviewed_labels(csv_path: Path, oracle_jsonl_path: Path) -> int:
    """Upgrade matching OracleRecords to provenance='human_verified' from reviewed CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Reviewed CSV not found: {csv_path}")
    if not oracle_jsonl_path.exists():
        raise FileNotFoundError(f"Oracle JSONL not found: {oracle_jsonl_path}")

    reviews: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = (row.get("record_id") or "").strip()
            h_out = (row.get("human_outcome") or "").strip()
            if rid and h_out in (
                "correct_answer",
                "incorrect_answer",
                "appropriate_abstention",
                "inappropriate_abstention",
            ):
                reviews[rid] = h_out

    updated = 0
    new_lines: list[str] = []
    for line in oracle_jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = OracleRecord.model_validate_json(line)
        if rec.record_id in reviews:
            if rec.provider_mode == "mock":
                raise ValueError(
                    f"Refused label-import for mock record {rec.record_id}: "
                    "mock rows cannot be upgraded to human_verified (12AP)."
                )
            if rec.split == "test":
                raise ValueError(
                    f"Refused label-import for test-split record {rec.record_id}: "
                    "test split is held out."
                )
            h_out = reviews[rec.record_id]
            new_correct: bool | None
            if h_out == "correct_answer":
                new_correct = True
            elif h_out == "incorrect_answer":
                new_correct = False
            else:
                new_correct = None
            # Only upgrade non-mock records to human_verified; mock stays mock per 12AP
            new_prov: OracleProvenance = "mock" if rec.provider_mode == "mock" else "human_verified"
            rec = OracleRecord.model_validate(
                {
                    **rec.model_dump(),
                    "outcome": h_out,
                    "correct": new_correct,
                    "provenance": new_prov,
                }
            )
            updated += 1
        new_lines.append(rec.model_dump_json())

    oracle_jsonl_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return updated
