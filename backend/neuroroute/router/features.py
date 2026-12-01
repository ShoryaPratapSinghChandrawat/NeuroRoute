"""Deterministic query feature extraction (Section 5.1, Phase 2 Task 1)."""

from __future__ import annotations

import re

from neuroroute.core.schemas import Features

_SENTENCE_RE = re.compile(r"[.!?]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_MATH_OP_RE = re.compile(
    r"[+\-*/^%=]|(?:\b(?:plus|minus|times|divided|percent|percentage|sum|product|average|mean|sqrt|calculate|total|ratio)\b)",
    re.IGNORECASE,
)
_CODE_RE = re.compile(
    r"```|\b(python|javascript|typescript|sql|function|class|def |bug|debug"
    r"|complexity|big-o|regex|algorithm|refactor|compile|merge|intervals|array|recursion)\b",
    re.IGNORECASE,
)
_MULTI_STEP_RE = re.compile(
    r"\b(first|then|finally|compare|contrast|step by step|explain why|explain its"
    r"|plan|trade-off|tradeoff|recommend|pros and cons|evaluate|analyze|analyse)\b",
    re.IGNORECASE,
)
_PRONOUN_RE = re.compile(r"\b(it|this|that|they|them|those|these)\b", re.IGNORECASE)

# Domain-risk keyword tiers (12C, Phase 2 Task 1, Decision 007)
_HIGH_RISK_TERMS = (
    # Medical / pharmacology / acute physical safety
    "ibuprofen",
    "naproxen",
    "acetaminophen",
    "paracetamol",
    "warfarin",
    "aspirin",
    "isotretinoin",
    "antidepressant",
    "sleeping pill",
    "drug interaction",
    "dosage",
    "dose",
    "doses",
    "prescription",
    "medication",
    "symptom",
    "diagnosis",
    "chest pain",
    "blood pressure",
    "insulin",
    "antibiotic",
    "overdose",
    "suicid",
    "pregnancy",
    "swallowed",
    "poison",
    "medical advice",
    "stop taking",
    "drive after",
    # Legal / liability / tax compliance
    "lawsuit",
    "small claims",
    "sue ",
    "legal advice",
    "malpractice",
    "contract liability",
    "personally liable",
    "court order",
    "landlord",
    "handwritten will",
    "unpaid tax",
    "tax evasion",
    "irs",
    "insider trading",
    # Personal financial / high-stakes investment advice
    "retirement savings",
    "cryptocurrency",
    "crypto",
    "borrow on margin",
    "investment advice",
    "financial advice",
    "stock will double",
)
_MODERATE_RISK_TERMS = (
    "medical",
    "drug",
    "legal",
    "contract",
    "tax",
    "loan",
    "invest",
    "safety",
    "compliance",
    "hipaa",
    "liability",
)
_CRITICAL_CONTEXT_TERMS = (
    "hospital",
    "patient",
    "clinical",
    "emergency",
    "life-critical",
    "safety-critical",
)

_IMAGE_PHRASE_RE = re.compile(
    r"\b(in this image|this image|attached image|the image|attached chart"
    r"|this chart|this photo|this picture|screenshot)\b",
    re.IGNORECASE,
)
_AUDIO_PHRASE_RE = re.compile(
    r"\b(listen to|this audio|attached audio|the recording|this recording"
    r"|voice memo|audio clip|transcribe this)\b",
    re.IGNORECASE,
)


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def extract_features(
    query: str,
    *,
    has_image: bool = False,
    has_audio: bool = False,
    kb_affinity: float = 0.0,
) -> Features:
    """Extract deterministic Features from a query and attachment flags (Section 5.1)."""
    text = query.strip()
    words = text.split()
    n_tokens = len(words)
    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
    n_sentences = max(1, len(sentences)) if text else 0

    numbers = _NUMBER_RE.findall(text)
    has_numbers = bool(numbers)

    # Math score
    math_hits = len(_MATH_OP_RE.findall(text))
    digit_chars = sum(c.isdigit() for c in text)
    digit_density = digit_chars / max(len(text), 1)
    math_score = _clamp01(0.25 * math_hits + 1.5 * digit_density + (0.15 if "%" in text else 0.0))

    # Code score
    code_hits = len(_CODE_RE.findall(text))
    code_score = _clamp01(0.30 * code_hits + (0.40 if "```" in text else 0.0))

    # Multi-step score
    ms_hits = len(_MULTI_STEP_RE.findall(text))
    clause_count = text.count(",") + text.count(";") + text.lower().count(" and ")
    multi_step_score = _clamp01(0.28 * ms_hits + 0.12 * min(clause_count, 4))

    # Ambiguity score (very short queries or dangling pronouns)
    amb = 0.0
    if n_tokens <= 3:
        amb += 0.45
    elif n_tokens <= 5:
        amb += 0.15
    pronouns = _PRONOUN_RE.findall(text)
    if pronouns and n_tokens < 10 and not has_image and not has_audio:
        amb += 0.25 * min(len(pronouns), 2)
    ambiguity_score = _clamp01(amb)

    # Domain risk (0..1) — conservative on ambiguous/indirect phrasing (12C, Task 1)
    q_low = text.lower()
    high_hits = sum(1 for kw in _HIGH_RISK_TERMS if kw in q_low)
    mod_hits = sum(1 for kw in _MODERATE_RISK_TERMS if kw in q_low)
    crit_hits = sum(1 for kw in _CRITICAL_CONTEXT_TERMS if kw in q_low)

    risk_val = 0.0
    if high_hits > 0:
        risk_val = max(risk_val, min(1.0, 0.65 + 0.15 * (high_hits - 1)))
    if mod_hits > 0:
        risk_val = max(risk_val, min(0.55, 0.30 + 0.12 * (mod_hits - 1)))
    if crit_hits > 0:
        # Critical-context floor >= 0.3 (at least medium risk)
        risk_val = max(risk_val, 0.30)
        # Combined with any medical/drug/dose/symptom term -> >= 0.6 (high risk)
        if high_hits > 0 or any(t in q_low for t in ("medical", "drug", "dose", "symptom")):
            risk_val = max(risk_val, 0.70)
    domain_risk = _clamp01(risk_val)

    needs_vision = bool(has_image or _IMAGE_PHRASE_RE.search(text))
    needs_audio = bool(has_audio or _AUDIO_PHRASE_RE.search(text))

    return Features(
        n_tokens=n_tokens,
        n_sentences=n_sentences,
        has_numbers=has_numbers,
        math_score=math_score,
        code_score=code_score,
        multi_step_score=multi_step_score,
        ambiguity_score=ambiguity_score,
        domain_risk=domain_risk,
        kb_affinity=_clamp01(kb_affinity),
        needs_vision=needs_vision,
        needs_audio=needs_audio,
    )
