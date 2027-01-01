"""Evaluation metrics and prediction clipping helpers for RUL regression."""

from __future__ import annotations

import numpy as np

from etl.config import RUL_CLIP
from ml.config import RUL_CAP_EPSILON


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(np.square(diff))))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.mean(np.abs(diff)))


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Standard PHM08 / NASA C-MAPSS asymmetric scoring function.

    d = y_pred - y_true
    - early prediction (d < 0): exp(-d / 13) - 1
    - late  prediction (d >= 0): exp(d / 10) - 1  (penalized more heavily)
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    penalties = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(penalties))


def clip_rul_predictions(y_pred: np.ndarray, rul_clip: float = float(RUL_CLIP)) -> np.ndarray:
    """Clip RUL predictions to physically valid [0, rul_clip] bounds."""
    return np.clip(np.asarray(y_pred, dtype=float), 0.0, rul_clip)


def is_rul_capped(predicted_rul: float, rul_clip: float = float(RUL_CLIP)) -> bool:
    """Return True when predicted RUL sits at the piecewise-linear cap (e.g. '125+')."""
    return float(predicted_rul) >= (rul_clip - RUL_CAP_EPSILON)
