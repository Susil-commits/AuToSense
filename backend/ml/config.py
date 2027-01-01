"""Central configuration for Sprint 2 ML, anomaly detection, health index, and status rules."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from etl.config import GOLD_DIR, METADATA_DIR, REPO_ROOT, SUBSET

BACKEND_DIR = REPO_ROOT / "backend"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
MLFLOW_DIR = REPO_ROOT / "mlflow_tracking"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}",
)
MLFLOW_EXPERIMENT_NAME = f"autosense-{SUBSET.lower()}-sprint2"

SPLITS_PATH = METADATA_DIR / f"{SUBSET.lower()}_splits.json"
METADATA_PATH = METADATA_DIR / f"{SUBSET.lower()}_metadata.json"
TRAIN_GOLD_PATH = GOLD_DIR / f"{SUBSET.lower()}_train.parquet"
TEST_GOLD_PATH = GOLD_DIR / f"{SUBSET.lower()}_test.parquet"

# Anomaly training definition: early-life healthy cycles only (logged in D-014)
HEALTHY_MAX_CYCLE = 30
LATE_LIFE_WINDOW = 30
RANDOM_SEED = 42

# Health Index weights (deterministic, explainable formula — logged in D-015)
# health_index = 100 * (0.70 * clip(pred_rul / RUL_CLIP, 0, 1) + 0.30 * (1 - clip(anom, 0, 1)))
HEALTH_RUL_WEIGHT = 0.70
HEALTH_ANOMALY_WEIGHT = 0.30

# Rule-based status thresholds (explicitly NOT learned — logged in D-016)
CRITICAL_RUL_THRESHOLD = 30.0
CRITICAL_HEALTH_THRESHOLD = 40.0
WARNING_RUL_THRESHOLD = 75.0
WARNING_HEALTH_THRESHOLD = 70.0

# Prediction cap detection (raw >= RUL_CLIP - EPS is flagged is_rul_capped=True -> UI shows "125+")
RUL_CAP_EPSILON = 0.5
SHAP_TOP_K = 10


def get_git_commit_hash() -> str:
    """Return short current git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def get_feature_columns(all_columns: list[str], drop_s6: bool = False) -> list[str]:
    """Select deterministic Gold feature columns (exclude identifiers and target)."""
    exclude = {"engine_id", "dataset", "split", "unit_id", "cycle", "rul"}
    if drop_s6:
        exclude.update({"s6", "s6_roll_mean", "s6_roll_std"})
    return [c for c in all_columns if c not in exclude]


def ensure_dirs() -> None:
    Path(ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
    Path(MLFLOW_DIR).mkdir(parents=True, exist_ok=True)
