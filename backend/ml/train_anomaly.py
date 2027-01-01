"""Train early-life anomaly detector (Isolation Forest vs One-Class SVM) and log to MLflow.

Definition of 'healthy' (logged in D-014):
- First HEALTHY_MAX_CYCLE (30) cycles of all 100 FD001 train engines ONLY.
- Compared against One-Class SVM on separating early-life (cycles 1..30) from
  late-life degradation cycles (final 30 cycles of each train engine) via ROC-AUC.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import mlflow
import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from ml.config import (
    ARTIFACTS_DIR,
    HEALTHY_MAX_CYCLE,
    LATE_LIFE_WINDOW,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    RANDOM_SEED,
    TRAIN_GOLD_PATH,
    ensure_dirs,
    get_git_commit_hash,
)


def _select_anomaly_features(rul_report_path) -> list[str]:
    """Use the exact sensor features selected by the RUL model winner."""
    bundle = joblib.load(rul_report_path)
    return list(bundle["features"])


def main() -> dict[str, Any]:
    ensure_dirs()
    commit_hash = get_git_commit_hash()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    train_df = pl.read_parquet(TRAIN_GOLD_PATH)
    features = _select_anomaly_features(ARTIFACTS_DIR / "rul_model.joblib")

    # Early-life healthy cycles ONLY for fitting
    min_traj_len = int(train_df.group_by("engine_id").len()["len"].min())  # type: ignore[arg-type]
    if min_traj_len < HEALTHY_MAX_CYCLE * 2:
        raise ValueError(
            f"Shortest train engine has only {min_traj_len} cycles; cannot safely assume "
            f"first {HEALTHY_MAX_CYCLE} cycles are healthy."
        )

    healthy_df = train_df.filter(pl.col("cycle") <= HEALTHY_MAX_CYCLE)
    late_df = (
        train_df.with_columns(pl.col("cycle").max().over("engine_id").alias("_max_cycle"))
        .filter(pl.col("cycle") > pl.col("_max_cycle") - LATE_LIFE_WINDOW)
        .drop("_max_cycle")
    )

    X_healthy = healthy_df.select(features).to_pandas()
    X_late = late_df.select(features).to_pandas()
    y_eval = np.concatenate([np.zeros(len(X_healthy)), np.ones(len(X_late))])

    candidates = {
        "isolation_forest": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        IsolationForest(
                            n_estimators=200,
                            contamination="auto",
                            random_state=RANDOM_SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {"n_estimators": 200, "contamination": "auto", "random_state": RANDOM_SEED},
        ),
        "one_class_svm": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")),
                ]
            ),
            {"kernel": "rbf", "nu": 0.05, "gamma": "scale"},
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, (pipe, params) in candidates.items():
        with mlflow.start_run(run_name=f"anomaly__{name}") as run:
            pipe.fit(X_healthy)
            # Invert decision_function so HIGHER score = MORE anomalous
            s_healthy = -pipe.decision_function(X_healthy)
            s_late = -pipe.decision_function(X_late)
            scores_eval = np.concatenate([s_healthy, s_late])
            auc = float(roc_auc_score(y_eval, scores_eval))
            gap = float(np.mean(s_late) - np.mean(s_healthy))

            healthy_ref = float(np.percentile(s_healthy, 5))
            degraded_ref = float(np.percentile(s_late, 95))

            mlflow.log_params(
                {
                    "stage": "anomaly_detection",
                    "model_name": name,
                    "healthy_max_cycle": HEALTHY_MAX_CYCLE,
                    "late_life_window": LATE_LIFE_WINDOW,
                    "n_healthy_rows": len(X_healthy),
                    "n_late_rows": len(X_late),
                    "n_features": len(features),
                    "git_commit": commit_hash,
                    **params,
                }
            )
            mlflow.log_metrics(
                {
                    "early_vs_late_roc_auc": round(auc, 4),
                    "mean_score_gap": round(gap, 4),
                    "healthy_raw_p5": round(healthy_ref, 6),
                    "late_raw_p95": round(degraded_ref, 6),
                }
            )
            trusted = (
                ["sklearn.tree._tree.Tree", "sklearn.ensemble._iforest.IsolationForest"]
                if name == "isolation_forest"
                else None
            )
            mlflow.sklearn.log_model(pipe, name="model", skops_trusted_types=trusted)

            results[name] = {
                "run_id": run.info.run_id,
                "pipeline": pipe,
                "roc_auc": round(auc, 4),
                "mean_score_gap": round(gap, 4),
                "healthy_ref": healthy_ref,
                "degraded_ref": degraded_ref,
                "min_train_traj_len": min_traj_len,
            }
            print(
                f"  [anomaly__{name}] early_vs_late_roc_auc={auc:.4f} "
                f"gap={gap:.4f} (run_id={run.info.run_id[:8]})"
            )

    # Save Isolation Forest as primary model per plan (report comparison transparently)
    primary = results["isolation_forest"]
    bundle = {
        "model": primary["pipeline"],
        "model_name": "isolation_forest",
        "features": features,
        "healthy_max_cycle": HEALTHY_MAX_CYCLE,
        "late_life_window": LATE_LIFE_WINDOW,
        "healthy_ref_p5": primary["healthy_ref"],
        "degraded_ref_p95": primary["degraded_ref"],
        "mlflow_run_id": primary["run_id"],
        "git_commit": commit_hash,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "anomaly_model.joblib")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_model": "isolation_forest",
        "healthy_max_cycle": HEALTHY_MAX_CYCLE,
        "late_life_window": LATE_LIFE_WINDOW,
        "min_train_trajectory_length": min_traj_len,
        "comparison": {
            k: {key: val for key, val in v.items() if key != "pipeline"} for k, v in results.items()
        },
    }
    (ARTIFACTS_DIR / "anomaly_training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    main()
