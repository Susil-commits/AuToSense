"""Tests for Step 1 (Facts tools), Step 2 (decision_rules), and validator."""

from __future__ import annotations

import pytest

from agent.decision_rules import evaluate_decision
from agent.schemas import (
    ActionTier,
    EngineStateFact,
    EvidenceRef,
    ExplanationDraft,
    FactItem,
    Facts,
    KeyDriverRef,
    ModelUncertainty,
    RetrievedEvidenceChunk,
)
from agent.tools import EngineDataMissingError, assemble_facts, get_engine_state
from agent.validator import build_template_explanation, validate_explanation


def _make_facts(
    rul: float,
    health: float,
    anomaly: float,
    *,
    is_capped: bool = False,
    status: str = "healthy",
) -> Facts:
    rul_display = f"{int(round(rul))}+" if is_capped else f"{rul:.1f}"
    state = EngineStateFact(
        engine_id="FD001-T001",
        dataset="FD001",
        split="test",
        cycle=100,
        predicted_rul=rul,
        rul_display=rul_display,
        is_rul_capped=is_capped,
        health_index=health,
        anomaly_score=anomaly,
        status=status,
        model_version="test-v1",
    )
    unc = ModelUncertainty(
        model_version="test-v1",
        test_raw_rmse=17.50,
        test_raw_mae=13.01,
        test_clipped_rmse=16.22,
        test_clipped_mae=11.94,
        rul_clip=125,
    )
    items = {
        "engine:rul": FactItem(fact_id="engine:rul", label="RUL", value=rul, display=rul_display),
        "engine:health_index": FactItem(
            fact_id="engine:health_index", label="Health", value=health, display=f"{health:.1f}"
        ),
        "engine:anomaly_score": FactItem(
            fact_id="engine:anomaly_score", label="Anomaly", value=anomaly, display=f"{anomaly:.3f}"
        ),
        "engine:cycle": FactItem(fact_id="engine:cycle", label="Cycle", value=100, display="100"),
    }
    return Facts(
        engine_state=state,
        model_uncertainty=unc,
        fact_items=items,
        allowed_numbers=[
            rul,
            health,
            anomaly,
            100.0,
            17.50,
            13.01,
            125.0,
            30.0,
            40.0,
            70.0,
            75.0,
            0.4,
            0.7,
        ],
    )


@pytest.mark.parametrize(
    ("rul", "health", "anomaly", "capped", "expected_tier", "expected_approval", "rule_id"),
    [
        # Urgent boundaries
        (29.9, 55.0, 0.30, False, ActionTier.URGENT_REVIEW, True, "R-URGENT-RUL"),
        (50.0, 39.9, 0.30, False, ActionTier.URGENT_REVIEW, True, "R-URGENT-HEALTH"),
        (10.0, 10.0, 0.90, False, ActionTier.URGENT_REVIEW, True, "R-URGENT-RUL"),
        # Schedule inspection boundaries
        (30.0, 40.0, 0.30, False, ActionTier.SCHEDULE_INSPECTION, True, "R-INSPECT-RUL"),
        (74.9, 75.0, 0.20, False, ActionTier.SCHEDULE_INSPECTION, True, "R-INSPECT-RUL"),
        (80.0, 69.9, 0.20, False, ActionTier.SCHEDULE_INSPECTION, True, "R-INSPECT-HEALTH"),
        (100.0, 80.0, 0.70, False, ActionTier.SCHEDULE_INSPECTION, True, "R-INSPECT-ANOMALY"),
        # Increased monitoring boundary
        (90.0, 80.0, 0.40, False, ActionTier.INCREASED_MONITORING, False, "R-WATCH-ANOMALY"),
        (125.0, 88.0, 0.45, True, ActionTier.INCREASED_MONITORING, False, "R-WATCH-ANOMALY"),
        # Monitor & capped RUL explicit rule
        (75.0, 70.0, 0.39, False, ActionTier.MONITOR, False, "R-MONITOR-NORMAL"),
        (125.0, 98.9, 0.04, True, ActionTier.MONITOR, False, "R-MONITOR-CAPPED"),
    ],
)
def test_decision_rules_table_driven(
    rul: float,
    health: float,
    anomaly: float,
    capped: bool,
    expected_tier: ActionTier,
    expected_approval: bool,
    rule_id: str,
) -> None:
    facts = _make_facts(rul, health, anomaly, is_capped=capped)
    result = evaluate_decision(facts)
    assert result.tier == expected_tier
    assert result.requires_approval is expected_approval
    assert rule_id in [r.rule_id for r in result.triggered_rules]


def test_validator_catches_bad_numbers_citations_tier_and_forbidden_claims() -> None:
    facts = _make_facts(125.0, 98.9, 0.04, is_capped=True)
    decision = evaluate_decision(facts)
    chunks = [
        RetrievedEvidenceChunk(
            chunk_id="chunk:10",
            db_chunk_id=10,
            doc_key="arxiv_2401.07590",
            document_title="LSTM RUL",
            page=2,
            license="arXiv perpetual non-exclusive 1.0",
            source_url="https://arxiv.org/abs/2401.07590",
            excerpt="Sample excerpt",
            retrieval_stage="hybrid_rerank",
        )
    ]

    bad_draft = ExplanationDraft(
        tier=ActionTier.URGENT_REVIEW,  # mismatch vs MONITOR
        risk_summary=(
            "Engine has exactly 125 cycles left. Perform borescope inspection within 20 cycles "
            "per FAA AD-2024-99 and P/N ABC-1234. Extra fake stat 777.3."
        ),
        key_drivers=[KeyDriverRef(statement="Driver check.", fact_ids=["engine:does_not_exist"])],
        evidence=[EvidenceRef(statement="Evidence check.", chunk_ids=["chunk:999"])],
        caveats=[],
    )
    res = validate_explanation(bad_draft, facts, decision, chunks)
    assert res.passed is False
    assert "engine:does_not_exist" in res.invalid_fact_ids
    assert "chunk:999" in res.invalid_chunk_ids
    assert 777.3 in res.unknown_numbers
    assert len(res.forbidden_claims) >= 3
    assert any("Tier mismatch" in e for e in res.errors)
    assert any("125+" in e for e in res.errors)

    # Template fallback MUST always pass validation cleanly
    tpl = build_template_explanation(facts, decision, chunks)
    tpl_res = validate_explanation(tpl, facts, decision, chunks)
    assert tpl_res.passed is True, tpl_res.errors


@pytest.mark.integration
def test_tools_against_live_postgres_capped_and_missing() -> None:
    # FD001-T001 is a real capped engine in our scored Postgres DB
    capped_state = get_engine_state("FD001-T001")
    assert capped_state.is_rul_capped is True
    assert capped_state.rul_display == "125+"

    facts = assemble_facts("FD001-T020")
    assert facts.engine_state.engine_id == "FD001-T020"
    assert facts.model_uncertainty.test_raw_rmse > 0
    assert len(facts.shap_drivers) >= 1
    assert len(facts.recent_trends) >= 1

    with pytest.raises(EngineDataMissingError):
        get_engine_state("FD001-T999")
