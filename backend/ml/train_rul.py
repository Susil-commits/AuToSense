"""Train baseline RUL models on FD001, run s6 ablation, refit winner, and log to MLflow.

Strict hygiene:
- Train on 80 train-fit engines ONLY, evaluate/select on 20 train-val engines (D-008).
- NEVER tune on the test set.
- After selecting best (model_name, s6_variant) strictly by val RMSE, refit on all
  100 train engines and evaluate ONCE on the official FD001 test set (last cycle per
  engine vs RUL_FD001.txt).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from etl.config import RAW_DIR, RUL_CLIP, SUBSET
from etl.pipeline import read_raw_rul
from ml.config import (
    ARTIFACTS_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    RANDOM_SEED,
    SPLITS_PATH,
    TEST_GOLD_PATH,
    TRAIN_GOLD_PATH,
    ensure_dirs,
    get_feature_columns,
    get_git_commit_hash,
)
from ml.metrics import clip_rul_predictions, mae, nasa_asymmetric_score, rmse


def build_model_registry(seed: int = RANDOM_SEED) -> dict[str, tuple[Any, dict[str, Any]]]:
    """Fixed, reproducible baseline model configurations (no test-set tuning)."""
    return {
        "linear_regression": (
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            {"scaler": "StandardScaler"},
        ),
        "random_forest": (
            RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=4,
                random_state=seed,
                n_jobs=-1,
            ),
            {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 4, "random_state": seed},
        ),
        "xgboost": (
            xgb.XGBRegressor(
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
            ),
            {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "random_state": seed,
            },
        ),
        "lightgbm": (
            lgb.LGBMRegressor(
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
            ),
            {
                "n_estimators": 300,
                "max_depth": 6,
                "num_leaves": 31,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "random_state": seed,
            },
        ),
    }


def _load_data() -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    train_df = pl.read_parquet(TRAIN_GOLD_PATH)
    test_df = pl.read_parquet(TEST_GOLD_PATH)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    return train_df, test_df, splits


def _build_official_test_last_cycles(test_df: pl.DataFrame) -> pl.DataFrame:
    """Select the final observed cycle per test engine and join raw RUL_FD001.txt."""
    raw_rul = read_raw_rul(RAW_DIR / f"RUL_{SUBSET}.txt")
    last_rows = (
        test_df.sort(["engine_id", "cycle"])
        .group_by("engine_id", maintain_order=True)
        .last()
        .join(raw_rul, on="unit_id", how="left")
        .sort("unit_id")
    )
    if last_rows["true_end_rul"].null_count() > 0:
        raise ValueError("Missing raw RUL_FD001 values after joining test last cycles")
    return last_rows


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_rmse": round(rmse(y_true, y_pred), 4),
        f"{prefix}_mae": round(mae(y_true, y_pred), 4),
        f"{prefix}_nasa_score": round(nasa_asymmetric_score(y_true, y_pred), 2),
    }


def _log_model_artifact(estimator: Any, model_name: str) -> None:
    """Log model using native MLflow 3 flavor and explicit skops trusted types."""
    if model_name == "xgboost":
        mlflow.xgboost.log_model(estimator, name="model")
    elif model_name == "lightgbm":
        mlflow.lightgbm.log_model(estimator, name="model")
    elif model_name == "random_forest":
        mlflow.sklearn.log_model(
            estimator,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    else:
        mlflow.sklearn.log_model(estimator, name="model")


def main() -> dict[str, Any]:
    ensure_dirs()
    commit_hash = get_git_commit_hash()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    train_df, test_df, splits = _load_data()
    fit_ids = set(splits["train_fit_engine_ids"])
    val_ids = set(splits["train_val_engine_ids"])

    fit_df = train_df.filter(pl.col("engine_id").is_in(list(fit_ids)))
    val_df = train_df.filter(pl.col("engine_id").is_in(list(val_ids)))
    val_last_df = val_df.sort(["engine_id", "cycle"]).group_by("engine_id").last().sort("engine_id")
    test_last_df = _build_official_test_last_cycles(test_df)

    all_cols = train_df.columns
    experiments: list[dict[str, Any]] = []

    print(
        f"[info] FD001 RUL benchmark | fit={fit_df['engine_id'].n_unique()} engines "
        f"({fit_df.height} rows) | val={val_df['engine_id'].n_unique()} engines "
        f"({val_df.height} rows) | test={test_last_df.height} last-cycles | commit={commit_hash}"
    )

    for drop_s6 in (False, True):
        s6_label = "drop_s6" if drop_s6 else "keep_s6"
        features = get_feature_columns(all_cols, drop_s6=drop_s6)

        X_fit = fit_df.select(features).to_pandas()
        y_fit = fit_df["rul"].to_numpy().astype(float)
        X_val = val_df.select(features).to_pandas()
        y_val = val_df["rul"].to_numpy().astype(float)
        X_val_last = val_last_df.select(features).to_pandas()
        y_val_last = val_last_df["rul"].to_numpy().astype(float)

        registry = build_model_registry(RANDOM_SEED)
        for model_name, (estimator, params) in registry.items():
            run_name = f"{model_name}__{s6_label}"
            with mlflow.start_run(run_name=run_name) as run:
                estimator.fit(X_fit, y_fit)
                pred_val = clip_rul_predictions(estimator.predict(X_val), float(RUL_CLIP))
                pred_val_last = clip_rul_predictions(estimator.predict(X_val_last), float(RUL_CLIP))

                metrics = {
                    **_eval_metrics(y_val, pred_val, "val_all"),
                    **_eval_metrics(y_val_last, pred_val_last, "val_last"),
                }

                mlflow.log_params(
                    {
                        "stage": "val_selection",
                        "model_name": model_name,
                        "s6_variant": s6_label,
                        "drop_s6": drop_s6,
                        "rul_clip": RUL_CLIP,
                        "n_features": len(features),
                        "n_fit_engines": len(fit_ids),
                        "n_val_engines": len(val_ids),
                        "git_commit": commit_hash,
                        **params,
                    }
                )
                mlflow.log_metrics(metrics)
                mlflow.log_dict({"features": features}, "features.json")
                _log_model_artifact(estimator, model_name)

                record = {
                    "run_id": run.info.run_id,
                    "run_name": run_name,
                    "model_name": model_name,
                    "s6_variant": s6_label,
                    "drop_s6": drop_s6,
                    "n_features": len(features),
                    "metrics": metrics,
                }
                experiments.append(record)
                print(
                    f"  [{run_name}] val_all_rmse={metrics['val_all_rmse']:.4f} "
                    f"val_all_mae={metrics['val_all_mae']:.4f} "
                    f"val_all_nasa={metrics['val_all_nasa_score']:.2f} "
                    f"val_last_rmse={metrics['val_last_rmse']:.4f} "
                    f"(run_id={run.info.run_id[:8]})"
                )

    # Select winner strictly on val_all_rmse (tie-break: val_all_nasa_score)
    experiments.sort(
        key=lambda r: (r["metrics"]["val_all_rmse"], r["metrics"]["val_all_nasa_score"])
    )
    winner = experiments[0]
    best_model_name = winner["model_name"]
    best_drop_s6 = winner["drop_s6"]
    best_features = get_feature_columns(all_cols, drop_s6=best_drop_s6)

    # Compute s6 ablation summary (val_all_rmse delta per model)
    ablation_summary: dict[str, dict[str, float]] = {}
    for model_name in build_model_registry(RANDOM_SEED):
        kept = next(e for e in experiments if e["model_name"] == model_name and not e["drop_s6"])
        dropped = next(e for e in experiments if e["model_name"] == model_name and e["drop_s6"])
        ablation_summary[model_name] = {
            "keep_s6_val_rmse": kept["metrics"]["val_all_rmse"],
            "drop_s6_val_rmse": dropped["metrics"]["val_all_rmse"],
            "delta_drop_minus_keep": round(
                dropped["metrics"]["val_all_rmse"] - kept["metrics"]["val_all_rmse"], 4
            ),
        }

    # Refit winner on ALL 100 train engines, then evaluate ONCE on official FD001 test set
    final_estimator, final_params = build_model_registry(RANDOM_SEED)[best_model_name]
    X_full_train = train_df.select(best_features).to_pandas()
    y_full_train = train_df["rul"].to_numpy().astype(float)
    X_test_last = test_last_df.select(best_features).to_pandas()
    y_test_raw = test_last_df["true_end_rul"].to_numpy().astype(float)
    y_test_clipped = np.clip(y_test_raw, 0.0, float(RUL_CLIP))

    model_version = f"{SUBSET.lower()}-{best_model_name}-{winner['s6_variant']}-{commit_hash}"

    with mlflow.start_run(
        run_name=f"FINAL_REFIT__{best_model_name}__{winner['s6_variant']}"
    ) as run:
        final_estimator.fit(X_full_train, y_full_train)
        pred_test_last = clip_rul_predictions(final_estimator.predict(X_test_last), float(RUL_CLIP))

        # Report BOTH clipped (125-cap, matching training target) AND raw unclipped RUL_FD001.txt
        test_metrics = {
            **_eval_metrics(y_test_clipped, pred_test_last, "test_last_clipped125"),
            **_eval_metrics(y_test_raw, pred_test_last, "test_last_raw"),
        }

        mlflow.log_params(
            {
                "stage": "final_refit_all_train",
                "model_version": model_version,
                "model_name": best_model_name,
                "s6_variant": winner["s6_variant"],
                "drop_s6": best_drop_s6,
                "rul_clip": RUL_CLIP,
                "n_features": len(best_features),
                "n_train_engines": int(train_df["engine_id"].n_unique()),
                "n_test_engines": int(test_last_df.height),
                "selected_from_val_run_id": winner["run_id"],
                "git_commit": commit_hash,
                **final_params,
            }
        )
        mlflow.log_metrics(test_metrics)
        mlflow.log_dict({"features": best_features}, "features.json")
        _log_model_artifact(final_estimator, best_model_name)

        final_run_id = run.info.run_id

    # Persist winning model bundle for anomaly/SHAP/scoring
    model_bundle = {
        "model": final_estimator,
        "model_name": best_model_name,
        "model_version": model_version,
        "features": best_features,
        "drop_s6": best_drop_s6,
        "rul_clip": RUL_CLIP,
        "mlflow_run_id": final_run_id,
        "selected_val_run_id": winner["run_id"],
        "git_commit": commit_hash,
    }
    joblib.dump(model_bundle, ARTIFACTS_DIR / "rul_model.joblib")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
        "mlflow_experiment_name": MLFLOW_EXPERIMENT_NAME,
        "git_commit": commit_hash,
        "rul_clip": RUL_CLIP,
        "selection_metric": "val_all_rmse (tie-break: val_all_nasa_score)",
        "winner": winner,
        "s6_ablation": ablation_summary,
        "final_refit": {
            "model_version": model_version,
            "model_name": best_model_name,
            "s6_variant": winner["s6_variant"],
            "n_features": len(best_features),
            "mlflow_run_id": final_run_id,
            "test_metrics": test_metrics,
        },
        "all_val_runs": experiments,
    }
    (ARTIFACTS_DIR / "rul_training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("\n[winner selected on val]", winner["run_name"], winner["metrics"])
    print("[final refit test metrics]", f"run_id={final_run_id}", test_metrics)
    return report


if __name__ == "__main__":
    main()
