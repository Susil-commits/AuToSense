"""Deterministic, explainable Health Index (0-100) and rule-based status mapping."""

from __future__ import annotations

from etl.config import RUL_CLIP
from ml.config import (
    CRITICAL_HEALTH_THRESHOLD,
    CRITICAL_RUL_THRESHOLD,
    HEALTH_ANOMALY_WEIGHT,
    HEALTH_RUL_WEIGHT,
    WARNING_HEALTH_THRESHOLD,
    WARNING_RUL_THRESHOLD,
)


def normalize_anomaly_score(raw_score: float, healthy_ref: float, degraded_ref: float) -> float:
    """Map raw anomaly score (higher = MORE anomalous) monotonically into [0.0, 1.0]."""
    denom = degraded_ref - healthy_ref
    if denom <= 1e-12:
        return 0.0
    normalized = (float(raw_score) - float(healthy_ref)) / denom
    return max(0.0, min(1.0, normalized))


def compute_health_index(
    predicted_rul: float,
    anomaly_score: float,
    rul_clip: float = float(RUL_CLIP),
) -> float:
    """Compute composite 0-100 health index.

    Formula:
        rul_component     = clip(predicted_rul / rul_clip, 0, 1)
        anomaly_component = 1 - clip(anomaly_score, 0, 1)
        health_index      = round(100 * (0.70 * rul_component + 0.30 * anomaly_component), 2)
    """
    rul_comp = max(0.0, min(1.0, float(predicted_rul) / rul_clip))
    anom_comp = 1.0 - max(0.0, min(1.0, float(anomaly_score)))
    score = 100.0 * (HEALTH_RUL_WEIGHT * rul_comp + HEALTH_ANOMALY_WEIGHT * anom_comp)
    return round(max(0.0, min(100.0, score)), 2)


def classify_engine_status(predicted_rul: float, health_index: float) -> str:
    """Rule-based operational health status (thresholds in ml/config.py, not learned).

    - critical: predicted_rul < 30 OR health_index < 40
    - warning:  predicted_rul < 75 OR health_index < 70
    - healthy:  otherwise
    """
    if predicted_rul < CRITICAL_RUL_THRESHOLD or health_index < CRITICAL_HEALTH_THRESHOLD:
        return "critical"
    if predicted_rul < WARNING_RUL_THRESHOLD or health_index < WARNING_HEALTH_THRESHOLD:
        return "warning"
    return "healthy"
