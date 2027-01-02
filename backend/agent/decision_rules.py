"""Deterministic rule-based triage engine: Facts -> ActionTier + triggered rule IDs.

CRITICAL:
- These thresholds are heuristic internal triage labels, NOT validated maintenance
  policies, maintenance intervals, part replacements, or regulatory directives.
- The LLM can NEVER change the ActionTier returned by `evaluate_decision`.
- Capped RUL predictions (`125+`) are handled explicitly and never treated as an exact 125.
"""

from __future__ import annotations

from agent.schemas import ActionTier, DecisionResult, Facts, TriggeredRule, requires_human_approval
from ml.config import (
    CRITICAL_HEALTH_THRESHOLD,
    CRITICAL_RUL_THRESHOLD,
    WARNING_HEALTH_THRESHOLD,
    WARNING_RUL_THRESHOLD,
)

# Heuristic internal triage thresholds (logged in D-027 — NOT validated policy)
ANOMALY_HIGH_THRESHOLD = 0.70
ANOMALY_ELEVATED_THRESHOLD = 0.40


def evaluate_decision(facts: Facts) -> DecisionResult:
    """Map deterministic `Facts` to an immutable `ActionTier` and triggered rule list."""
    state = facts.engine_state
    triggered: list[TriggeredRule] = []

    # 1. Urgent review rules (critical status / severe RUL / severe health)
    if not state.is_rul_capped and state.predicted_rul < CRITICAL_RUL_THRESHOLD:
        triggered.append(
            TriggeredRule(
                rule_id="R-URGENT-RUL",
                description=(
                    f"Predicted RUL ({state.rul_display} cycles) is below the "
                    f"{int(CRITICAL_RUL_THRESHOLD)}-cycle urgent triage threshold."
                ),
                threshold_summary=f"predicted_rul < {int(CRITICAL_RUL_THRESHOLD)}",
                tier=ActionTier.URGENT_REVIEW,
            )
        )
    if state.health_index < CRITICAL_HEALTH_THRESHOLD:
        triggered.append(
            TriggeredRule(
                rule_id="R-URGENT-HEALTH",
                description=(
                    f"Heuristic health index ({state.health_index:.1f}/100) is below "
                    f"{int(CRITICAL_HEALTH_THRESHOLD)}."
                ),
                threshold_summary=f"health_index < {int(CRITICAL_HEALTH_THRESHOLD)}",
                tier=ActionTier.URGENT_REVIEW,
            )
        )
    if any(r.tier == ActionTier.URGENT_REVIEW for r in triggered):
        return DecisionResult(
            tier=ActionTier.URGENT_REVIEW,
            triggered_rules=triggered,
            requires_approval=requires_human_approval(ActionTier.URGENT_REVIEW),
            rule_strength="strong_multi_signal" if len(triggered) >= 2 else "single_threshold",
        )

    # 2. Schedule inspection rules (warning RUL / warning health / high anomaly with non-capped RUL)
    if not state.is_rul_capped and state.predicted_rul < WARNING_RUL_THRESHOLD:
        triggered.append(
            TriggeredRule(
                rule_id="R-INSPECT-RUL",
                description=(
                    f"Predicted RUL ({state.rul_display} cycles) is below the "
                    f"{int(WARNING_RUL_THRESHOLD)}-cycle inspection triage threshold."
                ),
                threshold_summary=f"predicted_rul < {int(WARNING_RUL_THRESHOLD)}",
                tier=ActionTier.SCHEDULE_INSPECTION,
            )
        )
    if state.health_index < WARNING_HEALTH_THRESHOLD:
        triggered.append(
            TriggeredRule(
                rule_id="R-INSPECT-HEALTH",
                description=(
                    f"Heuristic health index ({state.health_index:.1f}/100) is below "
                    f"{int(WARNING_HEALTH_THRESHOLD)}."
                ),
                threshold_summary=f"health_index < {int(WARNING_HEALTH_THRESHOLD)}",
                tier=ActionTier.SCHEDULE_INSPECTION,
            )
        )
    if state.anomaly_score >= ANOMALY_HIGH_THRESHOLD:
        triggered.append(
            TriggeredRule(
                rule_id="R-INSPECT-ANOMALY",
                description=(
                    f"Anomaly score ({state.anomaly_score:.3f}) meets or exceeds the "
                    f"{ANOMALY_HIGH_THRESHOLD:.2f} high-anomaly triage threshold."
                ),
                threshold_summary=f"anomaly_score >= {ANOMALY_HIGH_THRESHOLD:.2f}",
                tier=ActionTier.SCHEDULE_INSPECTION,
            )
        )
    if triggered:
        return DecisionResult(
            tier=ActionTier.SCHEDULE_INSPECTION,
            triggered_rules=triggered,
            requires_approval=requires_human_approval(ActionTier.SCHEDULE_INSPECTION),
            rule_strength="strong_multi_signal" if len(triggered) >= 2 else "single_threshold",
        )

    # 3. Increased monitoring rules (elevated anomaly OR capped RUL with elevated anomaly)
    if state.anomaly_score >= ANOMALY_ELEVATED_THRESHOLD:
        triggered.append(
            TriggeredRule(
                rule_id="R-WATCH-ANOMALY",
                description=(
                    f"Anomaly score ({state.anomaly_score:.3f}) is elevated "
                    f"(>= {ANOMALY_ELEVATED_THRESHOLD:.2f}) while RUL remains above "
                    f"the inspection threshold."
                ),
                threshold_summary=f"anomaly_score >= {ANOMALY_ELEVATED_THRESHOLD:.2f}",
                tier=ActionTier.INCREASED_MONITORING,
            )
        )
        return DecisionResult(
            tier=ActionTier.INCREASED_MONITORING,
            triggered_rules=triggered,
            requires_approval=False,
            rule_strength="single_threshold",
        )

    # 4. Monitor (explicit branch for capped 125+ RUL vs uncapped healthy)
    if state.is_rul_capped:
        triggered.append(
            TriggeredRule(
                rule_id="R-MONITOR-CAPPED",
                description=(
                    "Predicted RUL is at the 125+ cycle training plateau cap (not an exact "
                    "125-cycle estimate) with low anomaly score and healthy composite index."
                ),
                threshold_summary="is_rul_capped=True and anomaly_score < 0.40",
                tier=ActionTier.MONITOR,
            )
        )
    else:
        triggered.append(
            TriggeredRule(
                rule_id="R-MONITOR-NORMAL",
                description=(
                    f"Predicted RUL ({state.rul_display} cycles), health index "
                    f"({state.health_index:.1f}/100), and anomaly score "
                    f"({state.anomaly_score:.3f}) are within baseline monitor bounds."
                ),
                threshold_summary="all thresholds within normal bounds",
                tier=ActionTier.MONITOR,
            )
        )

    return DecisionResult(
        tier=ActionTier.MONITOR,
        triggered_rules=triggered,
        requires_approval=False,
        rule_strength="baseline_normal",
    )
