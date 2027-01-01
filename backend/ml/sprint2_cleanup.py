"""Sprint 2 robustness & cleanup script:

1. 5-fold GroupKFold (by engine_id) for LightGBM vs XGBoost x keep_s6/drop_s6.
2. Held-out Spearman correlation between anomaly score and true RUL on FD001 test
   last-cycles (and full train->test separation) for IsolationForest vs OneClassSVM.
3. Exports all Sprint 2 metrics + MLflow run IDs cleanly to committed
   `results/sprint2_metrics.json`.

Reproduce:
    uv run --directory backend python -m ml.sprint2_cleanup
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import polars as pl
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from etl.config import RAW_DIR, REPO_ROOT, RUL_CLIP, SUBSET
from etl.pipeline import read_raw_rul
from ml.config import (
    ARTIFACTS_DIR,
    HEALTHY_MAX_CYCLE,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    RANDOM_SEED,
    TEST_GOLD_PATH,
    TRAIN_GOLD_PATH,
    ensure_dirs,
    get_feature_columns,
    get_git_commit_hash,
)
from ml.metrics import clip_rul_predictions, mae, nasa_asymmetric_score, rmse

RESULTS_DIR = REPO_ROOT / "results"


def _make_rul_estimator(model_name: str, seed: int = RANDOM_SEED) -> Any:
    if model_name == "lightgbm":
        return lgb.LGBMRegressor(
            n_estimators=300,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if model_name == "xgboost":
        return xgb.XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            objective="reg:squarederror",
        )
    raise ValueError(f"Unsupported model: {model_name}")


def run_group_kfold(train_df: pl.DataFrame, commit_hash: str) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    groups = train_df["engine_id"].to_numpy()
    y = train_df["rul"].to_numpy().astype(float)

    cv_results: dict[str, Any] = {}
    for model_name in ("lightgbm", "xgboost"):
        for drop_s6 in (False, True):
            s6_label = "drop_s6" if drop_s6 else "keep_s6"
            key = f"{model_name}__{s6_label}"
            features = get_feature_columns(train_df.columns, drop_s6=drop_s6)
            X = train_df.select(features).to_pandas()

            fold_rmse: list[float] = []
            fold_mae: list[float] = []
            fold_nasa: list[float] = []

            for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=groups)):
                est = _make_rul_estimator(model_name, RANDOM_SEED + fold_idx)
                est.fit(X.iloc[tr_idx], y[tr_idx])
                preds = clip_rul_predictions(est.predict(X.iloc[va_idx]), float(RUL_CLIP))
                fold_rmse.append(rmse(y[va_idx], preds))
                fold_mae.append(mae(y[va_idx], preds))
                fold_nasa.append(nasa_asymmetric_score(y[va_idx], preds))

            summary = {
                "model_name": model_name,
                "s6_variant": s6_label,
                "n_splits": 5,
                "rmse_mean": round(float(np.mean(fold_rmse)), 4),
                "rmse_std": round(float(np.std(fold_rmse, ddof=1)), 4),
                "mae_mean": round(float(np.mean(fold_mae)), 4),
                "mae_std": round(float(np.std(fold_mae, ddof=1)), 4),
                "nasa_mean": round(float(np.mean(fold_nasa)), 2),
                "nasa_std": round(float(np.std(fold_nasa, ddof=1)), 2),
                "fold_rmse": [round(v, 4) for v in fold_rmse],
            }

            with mlflow.start_run(run_name=f"cv5__{key}") as run:
                mlflow.log_params(
                    {
                        "stage": "group_kfold_cv",
                        "model_name": model_name,
                        "s6_variant": s6_label,
                        "n_splits": 5,
                        "n_features": len(features),
                        "rul_clip": RUL_CLIP,
                        "git_commit": commit_hash,
                    }
                )
                mlflow.log_metrics(
                    {
                        "cv_rmse_mean": summary["rmse_mean"],
                        "cv_rmse_std": summary["rmse_std"],
                        "cv_mae_mean": summary["mae_mean"],
                        "cv_mae_std": summary["mae_std"],
                        "cv_nasa_mean": summary["nasa_mean"],
                        "cv_nasa_std": summary["nasa_std"],
                    }
                )
                summary["mlflow_run_id"] = run.info.run_id

            cv_results[key] = summary
            print(
                f"  [cv5__{key}] RMSE={summary['rmse_mean']:.4f} +/- {summary['rmse_std']:.4f} "
                f"| MAE={summary['mae_mean']:.4f} +/- {summary['mae_std']:.4f} "
                f"(run_id={run.info.run_id[:8]})"
            )
    return cv_results


def run_heldout_anomaly_spearman(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    commit_hash: str,
) -> dict[str, Any]:
    """Compute Spearman correlation between anomaly score and true RUL on held-out test engines."""
    rul_bundle = joblib.load(ARTIFACTS_DIR / "rul_model.joblib")
    features: list[str] = rul_bundle["features"]

    healthy_df = train_df.filter(pl.col("cycle") <= HEALTHY_MAX_CYCLE)
    X_healthy = healthy_df.select(features).to_pandas()

    raw_rul = read_raw_rul(RAW_DIR / f"RUL_{SUBSET}.txt")
    test_last = (
        test_df.sort(["engine_id", "cycle"])
        .group_by("engine_id", maintain_order=True)
        .last()
        .join(raw_rul, on="unit_id", how="left")
        .sort("unit_id")
    )
    X_test_last = test_last.select(features).to_pandas()
    y_test_raw = test_last["true_end_rul"].to_numpy().astype(float)
    y_test_clipped = np.clip(y_test_raw, 0.0, float(RUL_CLIP))

    # Full held-out test trajectories (using true_end_rul to reconstruct per-cycle RUL)
    test_full = (
        test_df.sort(["engine_id", "cycle"])
        .with_columns(pl.col("cycle").max().over("engine_id").alias("_max_cycle"))
        .join(raw_rul, on="unit_id", how="left")
        .with_columns(
            (pl.col("_max_cycle") - pl.col("cycle") + pl.col("true_end_rul")).alias("raw_rul")
        )
    )
    X_test_full = test_full.select(features).to_pandas()
    y_test_full_raw = test_full["raw_rul"].to_numpy().astype(float)

    candidates = {
        "isolation_forest": Pipeline(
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
        "one_class_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")),
            ]
        ),
    }

    results: dict[str, Any] = {}
    for name, pipe in candidates.items():
        pipe.fit(X_healthy)
        s_last = -pipe.decision_function(X_test_last)
        s_full = -pipe.decision_function(X_test_full)

        rho_last_raw, p_last_raw = spearmanr(s_last, y_test_raw)
        rho_last_clip, p_last_clip = spearmanr(s_last, y_test_clipped)
        rho_full_raw, p_full_raw = spearmanr(s_full, y_test_full_raw)

        record = {
            "model_name": name,
            "fit_subset": f"train cycles <= {HEALTHY_MAX_CYCLE} only",
            "eval_subset": "held-out FD001 test engines (100 engines, 13,096 cycles)",
            "spearman_test_last_raw_rul": round(float(rho_last_raw), 4),
            "pvalue_test_last_raw_rul": float(f"{p_last_raw:.3e}"),
            "spearman_test_last_clipped125_rul": round(float(rho_last_clip), 4),
            "pvalue_test_last_clipped125_rul": float(f"{p_last_clip:.3e}"),
            "spearman_test_all_cycles_raw_rul": round(float(rho_full_raw), 4),
            "pvalue_test_all_cycles_raw_rul": float(f"{p_full_raw:.3e}"),
        }

        with mlflow.start_run(run_name=f"anomaly_spearman__{name}") as run:
            mlflow.log_params(
                {
                    "stage": "anomaly_heldout_eval",
                    "model_name": name,
                    "healthy_max_cycle": HEALTHY_MAX_CYCLE,
                    "n_features": len(features),
                    "git_commit": commit_hash,
                }
            )
            mlflow.log_metrics(
                {
                    "spearman_test_last_raw_rul": record["spearman_test_last_raw_rul"],
                    "spearman_test_last_clipped125_rul": record[
                        "spearman_test_last_clipped125_rul"
                    ],
                    "spearman_test_all_cycles_raw_rul": record["spearman_test_all_cycles_raw_rul"],
                }
            )
            record["mlflow_run_id"] = run.info.run_id

        results[name] = record
        print(
            f"  [anomaly_spearman__{name}] last_raw_rho={record['spearman_test_last_raw_rul']:.4f} "
            f"| all_cycles_raw_rho={record['spearman_test_all_cycles_raw_rul']:.4f} "
            f"(p={record['pvalue_test_last_raw_rul']:.2e})"
        )
    return results


def main() -> None:
    ensure_dirs()
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    commit_hash = get_git_commit_hash()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    train_df = pl.read_parquet(TRAIN_GOLD_PATH)
    test_df = pl.read_parquet(TEST_GOLD_PATH)

    print(f"[info] Running Sprint 2 cleanup & robustness checks (commit={commit_hash})")
    cv_results = run_group_kfold(train_df, commit_hash)
    anomaly_spearman = run_heldout_anomaly_spearman(train_df, test_df, commit_hash)

    rul_report = json.loads(
        (ARTIFACTS_DIR / "rul_training_report.json").read_text(encoding="utf-8")
    )
    anom_report = json.loads(
        (ARTIFACTS_DIR / "anomaly_training_report.json").read_text(encoding="utf-8")
    )
    scoring_summary = json.loads(
        (ARTIFACTS_DIR / "scoring_summary.json").read_text(encoding="utf-8")
    )

    export = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduce_command": (
            "uv run --directory backend python -m ml.train_rul && "
            "uv run --directory backend python -m ml.train_anomaly && "
            "uv run --directory backend python -m ml.sprint2_cleanup"
        ),
        "dataset": SUBSET,
        "rul_clip": RUL_CLIP,
        "mlflow_experiment": MLFLOW_EXPERIMENT_NAME,
        "sprint2_git_commit": rul_report["git_commit"],
        "cleanup_git_commit": commit_hash,
        "headline_test_metrics_raw_rul": {
            "rmse": rul_report["final_refit"]["test_metrics"]["test_last_raw_rmse"],
            "mae": rul_report["final_refit"]["test_metrics"]["test_last_raw_mae"],
            "nasa_score": rul_report["final_refit"]["test_metrics"]["test_last_raw_nasa_score"],
            "model_version": rul_report["final_refit"]["model_version"],
            "mlflow_run_id": rul_report["final_refit"]["mlflow_run_id"],
        },
        "secondary_test_metrics_clipped125": {
            "rmse": rul_report["final_refit"]["test_metrics"]["test_last_clipped125_rmse"],
            "mae": rul_report["final_refit"]["test_metrics"]["test_last_clipped125_mae"],
            "nasa_score": rul_report["final_refit"]["test_metrics"][
                "test_last_clipped125_nasa_score"
            ],
            "note": "Evaluated against min(true_end_rul, 125) to match training target cap.",
        },
        "val_selection_runs": rul_report["all_val_runs"],
        "s6_ablation_single_split": rul_report["s6_ablation"],
        "group_kfold_5_cv": cv_results,
        "anomaly_early_vs_late_circular_check": anom_report["comparison"],
        "anomaly_heldout_spearman_vs_rul": anomaly_spearman,
        "scoring_summary": scoring_summary,
        "health_index_note": (
            "Heuristic weighted combination (70% RUL / 30% anomaly), NOT calibrated or validated."
        ),
    }

    out_path = RESULTS_DIR / "sprint2_metrics.json"
    out_path.write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(f"[ok] wrote {out_path}")


if __name__ == "__main__":
    main()
