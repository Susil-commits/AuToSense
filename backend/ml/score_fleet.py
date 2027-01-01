"""Score all 100 FD001 test engines (RUL + anomaly + health + SHAP) into Postgres idempotently.

Key guarantees:
- Only scores the 100 official TEST engines (no in-sample train-set scoring illusion).
- Idempotent & versioned by (engine_id, cycle, model_version).
- Uses shap.TreeExplainer for tree winners (or LinearExplainer if LinearRegression wins).
- Sanity-checks SHAP attributions to confirm dropped/noisy sensors are absent / don't dominate.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import polars as pl
import shap
from sqlalchemy.dialects.postgresql import insert as pg_insert

from db.models import Base, Engine, EngineExplanation, Prediction
from db.session import SessionLocal, engine
from domain.sensor_names import describe_feature
from etl.config import RUL_CLIP, SUBSET
from ml.config import (
    ARTIFACTS_DIR,
    METADATA_PATH,
    SHAP_TOP_K,
    TEST_GOLD_PATH,
    TRAIN_GOLD_PATH,
)
from ml.health_index import (
    classify_engine_status,
    compute_health_index,
    normalize_anomaly_score,
)
from ml.metrics import clip_rul_predictions, is_rul_capped


def _compute_shap_matrix(
    model: Any, model_name: str, X_target: Any, X_bg: Any
) -> tuple[np.ndarray, float]:
    """Compute per-row SHAP values and expected base value."""
    if model_name in ("xgboost", "lightgbm", "random_forest"):
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_target)
        expected = explainer.expected_value
        base = float(np.ravel(expected)[0])
        return np.asarray(vals, dtype=float), base

    # Fallback if linear pipeline won
    scaler = model.named_steps["scaler"]
    reg = model.named_steps["model"]
    explainer = shap.LinearExplainer(reg, scaler.transform(X_bg))
    vals = explainer.shap_values(scaler.transform(X_target))
    return np.asarray(vals, dtype=float), float(np.ravel(explainer.expected_value)[0])


def _build_caption(top_features: list[dict[str, Any]], predicted_rul: float, capped: bool) -> str:
    if not top_features:
        return "No feature attributions available for this prediction."
    f1 = describe_feature(top_features[0]["feature"])
    f2 = describe_feature(top_features[1]["feature"]) if len(top_features) > 1 else None
    rul_label = f"{int(round(predicted_rul))}+" if capped else f"{predicted_rul:.1f}"
    if f2:
        return (
            f"The {f1} and the {f2} are the largest contributors "
            f"to this {rul_label}-cycle RUL estimate."
        )
    return f"The {f1} is the largest contributor to this {rul_label}-cycle RUL estimate."


def main() -> dict[str, Any]:
    Base.metadata.create_all(bind=engine)

    rul_bundle = joblib.load(ARTIFACTS_DIR / "rul_model.joblib")
    anom_bundle = joblib.load(ARTIFACTS_DIR / "anomaly_model.joblib")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    dropped_sensors = set(metadata["dropped_sensors"])

    rul_model = rul_bundle["model"]
    model_name = rul_bundle["model_name"]
    model_version = rul_bundle["model_version"]
    features: list[str] = rul_bundle["features"]
    rul_clip = float(rul_bundle.get("rul_clip", RUL_CLIP))

    anom_model = anom_bundle["model"]
    healthy_ref = float(anom_bundle["healthy_ref_p5"])
    degraded_ref = float(anom_bundle["degraded_ref_p95"])

    test_df = pl.read_parquet(TEST_GOLD_PATH)
    train_df = pl.read_parquet(TRAIN_GOLD_PATH)
    test_last_df = (
        test_df.sort(["engine_id", "cycle"])
        .group_by("engine_id", maintain_order=True)
        .last()
        .sort("engine_id")
    )

    X_test_last = test_last_df.select(features).to_pandas()
    X_bg = (
        train_df.select(features).to_pandas().sample(n=min(500, train_df.height), random_state=42)
    )

    raw_rul_preds = np.asarray(rul_model.predict(X_test_last), dtype=float)
    clipped_rul_preds = clip_rul_predictions(raw_rul_preds, rul_clip=rul_clip)
    raw_anom_scores = -anom_model.decision_function(X_test_last)

    shap_matrix, base_value = _compute_shap_matrix(rul_model, model_name, X_test_last, X_bg)

    prediction_rows: list[dict[str, Any]] = []
    explanation_rows: list[dict[str, Any]] = []
    status_updates: dict[str, str] = {}
    status_counts = {"healthy": 0, "warning": 0, "critical": 0}
    capped_count = 0
    feature_top1_counts: dict[str, int] = {}
    s6_abs_share_sum = 0.0

    for idx, row in enumerate(test_last_df.iter_rows(named=True)):
        engine_id = str(row["engine_id"])
        cycle = int(row["cycle"])
        pred_rul = round(float(clipped_rul_preds[idx]), 2)
        capped = is_rul_capped(float(raw_rul_preds[idx]), rul_clip=rul_clip) or is_rul_capped(
            pred_rul, rul_clip=rul_clip
        )
        if capped:
            capped_count += 1

        norm_anom = round(
            normalize_anomaly_score(float(raw_anom_scores[idx]), healthy_ref, degraded_ref), 4
        )
        health = compute_health_index(pred_rul, norm_anom, rul_clip=rul_clip)
        status = classify_engine_status(pred_rul, health)
        status_counts[status] += 1
        status_updates[engine_id] = status

        prediction_rows.append(
            {
                "engine_id": engine_id,
                "cycle": cycle,
                "predicted_rul": pred_rul,
                "is_rul_capped": capped,
                "anomaly_score": norm_anom,
                "health_index": health,
                "model_version": model_version,
            }
        )

        # Build top-k SHAP attributions sorted by |shap_value|
        row_shap = shap_matrix[idx]
        total_abs = float(np.sum(np.abs(row_shap))) or 1.0
        s6_abs = sum(abs(float(row_shap[i])) for i, f in enumerate(features) if f.startswith("s6"))
        s6_abs_share_sum += s6_abs / total_abs

        order = np.argsort(np.abs(row_shap))[::-1][:SHAP_TOP_K]
        top_features = [
            {
                "feature": features[j],
                "shap_value": round(float(row_shap[j]), 4),
                "feature_value": round(float(X_test_last.iloc[idx, j]), 6),
                "direction": "protective" if float(row_shap[j]) >= 0 else "risk_increasing",
            }
            for j in order
        ]
        top1_name = top_features[0]["feature"]
        feature_top1_counts[top1_name] = feature_top1_counts.get(top1_name, 0) + 1

        explanation_rows.append(
            {
                "engine_id": engine_id,
                "cycle": cycle,
                "model_version": model_version,
                "base_value": round(base_value, 4),
                "top_features": top_features,
                "caption": _build_caption(top_features, pred_rul, capped),
            }
        )

    # Sanity check: ensure no dropped constant sensors appear in features or SHAP
    leaked = [f for f in features if f.split("_")[0] in dropped_sensors]
    if leaked:
        raise RuntimeError(f"Dropped sensors leaked into model features: {leaked}")

    with SessionLocal() as session:
        pred_stmt = pg_insert(Prediction).values(prediction_rows)
        pred_stmt = pred_stmt.on_conflict_do_update(
            constraint="uq_predictions_engine_cycle_version",
            set_={
                "predicted_rul": pred_stmt.excluded.predicted_rul,
                "is_rul_capped": pred_stmt.excluded.is_rul_capped,
                "anomaly_score": pred_stmt.excluded.anomaly_score,
                "health_index": pred_stmt.excluded.health_index,
            },
        )
        session.execute(pred_stmt)

        expl_stmt = pg_insert(EngineExplanation).values(explanation_rows)
        expl_stmt = expl_stmt.on_conflict_do_update(
            constraint="uq_engine_explanations_engine_cycle_version",
            set_={
                "base_value": expl_stmt.excluded.base_value,
                "top_features": expl_stmt.excluded.top_features,
                "caption": expl_stmt.excluded.caption,
            },
        )
        session.execute(expl_stmt)

        for eng_id, status in status_updates.items():
            eng = session.get(Engine, eng_id)
            if eng is not None:
                eng.status = status

        session.commit()

    mean_s6_share = round(100.0 * s6_abs_share_sum / len(test_last_df), 3)
    top_overall = sorted(feature_top1_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]

    summary = {
        "dataset": SUBSET,
        "model_version": model_version,
        "scored_engines": len(prediction_rows),
        "capped_rul_engines": capped_count,
        "status_counts": status_counts,
        "dropped_sensor_leak_check": "PASS (0 dropped sensors in feature set)",
        "mean_s6_shap_abs_share_pct": mean_s6_share,
        "top_1_shap_feature_counts": top_overall,
    }
    (ARTIFACTS_DIR / "scoring_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[ok] scored {len(prediction_rows)} {SUBSET} test engines ({model_version})")
    print(f"[ok] status counts: {status_counts} | capped (125+): {capped_count}")
    print(f"[ok] SHAP top-1 features: {top_overall} | mean s6 share: {mean_s6_share}%")
    return summary


if __name__ == "__main__":
    main()
