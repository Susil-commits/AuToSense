"""Deterministic validator and template fallback for LLM-drafted agent explanations.

Checks performed deterministically (zero LLM involvement):
(a) Citation validity: every cited fact_id and chunk_id must exist.
(b) Numeric fidelity: every numeric value in the prose must match a value in Facts
    (tolerant rounding) — excluding citation tokens, sensor labels (e.g., "sensor 3"),
    and capped-display markers.
(c) Tier consistency: output tier must match the deterministic rule engine's tier.
(d) Forbidden claims: no invented regulatory ADs, part numbers, or maintenance intervals.
(e) Cap handling: when RUL is capped (125+), bare "125 cycles" without "+" / "cap" fails.
"""

from __future__ import annotations

import re

from agent.schemas import (
    DecisionResult,
    EvidenceRef,
    ExplanationDraft,
    Facts,
    KeyDriverRef,
    RetrievedEvidenceChunk,
    ValidationResult,
)

# Strip structured tokens so their ID digits aren't falsely flagged as invented numbers
_ID_TOKEN_RE = re.compile(
    r"\b(?:chunk:\d+|shap:\d+:[a-z0-9_]+|trend:[a-z0-9_]+|engine:[a-z0-9_]+|"
    r"model:[a-z0-9_]+|window:[a-z0-9_]+|R-[A-Z-]+|FD\d+-[UT]\d+|"
    r"s\d{1,2}(?:_roll_(?:mean|std))?|op\d|"
    r"sensor\s+\d{1,2}|page\s+\d+|p\.\s*\d+)\b",
    re.I,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?![A-Za-z_])")

_FORBIDDEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(?:FAA|EASA)\s+(?:AD|SB)[-\s]?\d{2,4}[-–]\d+", re.I),
        "invented AD/SB citation",
    ),
    (re.compile(r"\bP/?N\s*[:#]?\s*[A-Z0-9-]{4,}", re.I), "invented part number"),
    (
        re.compile(
            r"\b(?:within|every|next)\s+\d+\s*(?:flight\s+hours?|hours?|days?|weeks?|months?|cycles?)\b",
            re.I,
        ),
        "invented maintenance interval",
    ),
    (
        re.compile(
            r"\bborescope\s+inspection\b|\bground\s+the\s+aircraft\b|\breplace\s+the\s+(?:HPC|HPT|LPT|fan)\b",
            re.I,
        ),
        "invented maintenance procedure",
    ),
]

_BARE_CAPPED_125_RE = re.compile(r"\b125(?:\.0+)?\s+cycles?\b(?!\s*(?:\+|cap|plateau|limit))", re.I)


def _matches_allowed(num: float, allowed: list[float]) -> bool:
    for ref in allowed:
        if abs(num - ref) <= 0.15:
            return True
        if abs(ref) >= 1.0 and abs(num - ref) / abs(ref) <= 0.015:
            return True
        if round(ref) == num or round(ref, 1) == num:
            return True
    return False


def _extract_prose_numbers(text: str) -> list[float]:
    scrubbed = _ID_TOKEN_RE.sub(" ", text)
    # Remove 0-100 / 0-1 range notations and "125+" marker text cleanly after recording 125
    scrubbed = re.sub(r"\b0\s*[-–/]\s*(?:100|1)\b", " ", scrubbed)
    scrubbed = re.sub(r"\b\d+/\d+\b", lambda m: m.group(0).replace("/", " "), scrubbed)
    vals: list[float] = []
    for match in _NUMBER_RE.findall(scrubbed):
        try:
            vals.append(float(match))
        except ValueError:
            continue
    return vals


def validate_prose_answer(
    text: str,
    facts: Facts,
    chunks: list[RetrievedEvidenceChunk],
    cited_fact_ids: list[str] | None = None,
    cited_chunk_ids: list[str] | None = None,
    *,
    expected_tier_label: str | None = None,
    actual_tier_label: str | None = None,
    retry_count: int = 0,
) -> ValidationResult:
    """Validate arbitrary agent prose (used for both full drafts and follow-up Q&A)."""
    errors: list[str] = []
    valid_facts = set(facts.fact_items.keys())
    valid_chunks = {c.chunk_id for c in chunks}

    bad_facts = [fid for fid in (cited_fact_ids or []) if fid not in valid_facts]
    bad_chunks = [cid for cid in (cited_chunk_ids or []) if cid not in valid_chunks]
    if bad_facts:
        errors.append(f"Invalid fact_ids cited: {bad_facts}")
    if bad_chunks:
        errors.append(f"Invalid chunk_ids cited: {bad_chunks}")

    allowed = list(facts.allowed_numbers)
    for c in chunks:
        allowed.append(float(c.page))

    checked = _extract_prose_numbers(text)
    unknown = [n for n in checked if not _matches_allowed(n, allowed)]
    if unknown:
        errors.append(f"Unverified numbers not found in Facts: {unknown[:8]}")

    forbidden_hits: list[str] = []
    for pattern, label in _FORBIDDEN_PATTERNS:
        m = pattern.search(text)
        if m:
            forbidden_hits.append(f"{label}: '{m.group(0)}'")
    if forbidden_hits:
        errors.append(f"Forbidden claims detected: {forbidden_hits}")

    if expected_tier_label and actual_tier_label and expected_tier_label != actual_tier_label:
        errors.append(
            f"Tier mismatch: output '{actual_tier_label}' != rules '{expected_tier_label}'"
        )

    if facts.engine_state.is_rul_capped and _BARE_CAPPED_125_RE.search(text):
        errors.append("Capped RUL must be written as '125+' (not an exact '125 cycles').")

    return ValidationResult(
        passed=len(errors) == 0,
        errors=errors,
        checked_numbers=checked,
        unknown_numbers=unknown,
        invalid_fact_ids=bad_facts,
        invalid_chunk_ids=bad_chunks,
        forbidden_claims=forbidden_hits,
        used_template_fallback=False,
        retry_count=retry_count,
    )


def validate_explanation(
    draft: ExplanationDraft,
    facts: Facts,
    decision: DecisionResult,
    chunks: list[RetrievedEvidenceChunk],
    retry_count: int = 0,
) -> ValidationResult:
    """Validate a structured ExplanationDraft against deterministic Facts and rules."""
    cited_facts = [fid for d in draft.key_drivers for fid in d.fact_ids]
    cited_chunks = [cid for e in draft.evidence for cid in e.chunk_ids]

    all_text = " ".join(
        [
            draft.risk_summary,
            *[d.statement for d in draft.key_drivers],
            *[e.statement for e in draft.evidence],
            *draft.caveats,
        ]
    )
    return validate_prose_answer(
        all_text,
        facts,
        chunks,
        cited_fact_ids=cited_facts,
        cited_chunk_ids=cited_chunks,
        expected_tier_label=decision.tier.value,
        actual_tier_label=draft.tier.value,
        retry_count=retry_count,
    )


def build_template_explanation(
    facts: Facts,
    decision: DecisionResult,
    chunks: list[RetrievedEvidenceChunk],
) -> ExplanationDraft:
    """Pure deterministic template explanation built solely from Facts + rules + chunk metadata."""
    st = facts.engine_state
    rule_ids = ", ".join(r.rule_id for r in decision.triggered_rules)
    cap_note = (
        " (at the 125+ cycle piecewise-linear training cap, not an exact remaining-life value)"
        if st.is_rul_capped
        else ""
    )

    risk_summary = (
        f"Engine {st.engine_id} at cycle {st.cycle} is assigned internal triage tier "
        f"{decision.tier.value} based on rule(s) {rule_ids}. "
        f"Predicted RUL is {st.rul_display} cycles{cap_note}, "
        f"heuristic health index is {st.health_index:.1f}/100, "
        f"and anomaly score is {st.anomaly_score:.3f}."
    )

    key_drivers: list[KeyDriverRef] = []
    for d in facts.shap_drivers[:3]:
        effect = "lower" if d.direction == "risk_increasing" else "raise"
        key_drivers.append(
            KeyDriverRef(
                statement=(
                    f"The {d.physical_name} tends to {effect} the RUL estimate "
                    f"(SHAP {d.shap_value:+.2f} cycles)."
                ),
                fact_ids=[d.fact_id],
            )
        )
    if not key_drivers:
        key_drivers.append(
            KeyDriverRef(
                statement=(
                    f"Predicted RUL is {st.rul_display} cycles with health index "
                    f"{st.health_index:.1f}/100."
                ),
                fact_ids=["engine:rul", "engine:health_index"],
            )
        )

    evidence: list[EvidenceRef] = []
    for c in chunks[:2]:
        evidence.append(
            EvidenceRef(
                statement=(
                    f"Research context: '{c.document_title}' (page {c.page}, {c.license}) "
                    "provides related prognostics background."
                ),
                chunk_ids=[c.chunk_id],
            )
        )

    unc = facts.model_uncertainty
    caveats = [
        (
            f"Model uncertainty on FD001 test raw RUL: RMSE {unc.test_raw_rmse:.2f} cycles, "
            f"MAE {unc.test_raw_mae:.2f} cycles (training target capped at {unc.rul_clip})."
        ),
        (
            "Triage tiers and health index weights are heuristic internal labels, "
            "not validated maintenance policies or regulatory guidance."
        ),
        "LLM validation failed, template used.",
    ]
    return ExplanationDraft(
        tier=decision.tier,
        risk_summary=risk_summary,
        key_drivers=key_drivers,
        evidence=evidence,
        caveats=caveats,
    )
