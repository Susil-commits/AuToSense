"""Pandera validation and ETL transformation tests for FD001."""

from __future__ import annotations

import pandera.errors
import polars as pl
import pytest

from etl.config import OP_COLUMNS, SENSOR_COLUMNS
from etl.pipeline import audit_and_select_features, build_gold, build_silver, create_unit_splits
from etl.schemas import build_bronze_schema, build_gold_schema, build_silver_schema


def _make_valid_bronze_df(n_cycles: int = 5) -> pl.DataFrame:
    data: dict[str, list] = {
        "engine_id": ["FD001-U001"] * n_cycles,
        "dataset": ["FD001"] * n_cycles,
        "split": ["train"] * n_cycles,
        "unit_id": [1] * n_cycles,
        "cycle": list(range(1, n_cycles + 1)),
    }
    for op in OP_COLUMNS:
        # Make op3 constant to verify constant op column detection too
        data[op] = [100.0] * n_cycles if op == "op3" else [0.001 * i for i in range(n_cycles)]
    for idx, s in enumerate(SENSOR_COLUMNS, start=1):
        # Make s1 and s5 constant
        if s in ("s1", "s5"):
            data[s] = [518.67] * n_cycles
        else:
            data[s] = [float(idx) + 0.1 * i for i in range(n_cycles)]
    return pl.DataFrame(data)


def test_bronze_schema_accepts_valid_data() -> None:
    df = _make_valid_bronze_df()
    validated = build_bronze_schema("FD001").validate(df)
    assert validated.shape == df.shape


def test_bronze_schema_rejects_null_sensor() -> None:
    df = _make_valid_bronze_df().with_columns(
        pl.when(pl.col("cycle") == 2).then(None).otherwise(pl.col("s2")).alias("s2")
    )
    with pytest.raises(pandera.errors.SchemaError):
        build_bronze_schema("FD001").validate(df)


def test_bronze_schema_rejects_duplicate_engine_cycle() -> None:
    df = _make_valid_bronze_df(3)
    dup = pl.concat([df, df.head(1)])
    with pytest.raises(pandera.errors.SchemaError):
        build_bronze_schema("FD001").validate(dup)


def test_bronze_schema_rejects_invalid_cycle_range() -> None:
    df = _make_valid_bronze_df().with_columns(
        pl.when(pl.col("cycle") == 1).then(0).otherwise(pl.col("cycle")).alias("cycle")
    )
    with pytest.raises(pandera.errors.SchemaError):
        build_bronze_schema("FD001").validate(df)


def test_audit_drops_constant_sensors_and_silver_validates() -> None:
    bronze = _make_valid_bronze_df(6)
    kept_sensors, dropped_sensors, kept_ops, dropped_ops, stats = audit_and_select_features(bronze)
    assert "s1" in dropped_sensors
    assert "s5" in dropped_sensors
    assert "s2" in kept_sensors
    assert "op3" in dropped_ops
    assert stats["s1"]["dropped"] is True

    silver = build_silver(bronze, kept_sensors, kept_ops, "FD001")
    assert "s1" not in silver.columns
    assert "op3" not in silver.columns
    build_silver_schema(kept_sensors, subset="FD001", kept_op_cols=kept_ops).validate(silver)


def test_gold_clips_rul_and_computes_rolling_features() -> None:
    bronze = _make_valid_bronze_df(10)
    kept_sensors, _, kept_ops, _, _ = audit_and_select_features(bronze)
    silver = build_silver(bronze, kept_sensors, kept_ops, "FD001")

    gold = build_gold(
        silver,
        kept_sensors=kept_sensors,
        kept_ops=kept_ops,
        rul_clip=4,
        rolling_window=3,
        subset="FD001",
    )
    assert gold["rul"].max() == 4
    assert gold["rul"].min() == 0
    assert "s2_roll_mean" in gold.columns
    assert "s2_roll_std" in gold.columns
    build_gold_schema(kept_sensors, rul_clip=4, subset="FD001", kept_op_cols=kept_ops).validate(
        gold
    )


def test_gold_schema_rejects_out_of_range_rul() -> None:
    bronze = _make_valid_bronze_df(6)
    kept_sensors, _, kept_ops, _, _ = audit_and_select_features(bronze)
    silver = build_silver(bronze, kept_sensors, kept_ops, "FD001")
    gold = build_gold(silver, kept_sensors, kept_ops, rul_clip=4, rolling_window=3, subset="FD001")
    bad_gold = gold.with_columns(pl.lit(99).cast(pl.Int64).alias("rul"))

    with pytest.raises(pandera.errors.SchemaError):
        build_gold_schema(kept_sensors, rul_clip=4, subset="FD001", kept_op_cols=kept_ops).validate(
            bad_gold
        )


def test_unit_splits_are_disjoint() -> None:
    train_ids = [f"FD001-U{i:03d}" for i in range(1, 11)]
    test_ids = [f"FD001-T{i:03d}" for i in range(1, 6)]
    splits = create_unit_splits(train_ids, test_ids, val_fraction=0.2, seed=42)
    fit = set(splits["train_fit_engine_ids"])
    val = set(splits["train_val_engine_ids"])
    assert fit.isdisjoint(val)
    assert len(fit | val) == 10
    assert len(splits["test_engine_ids"]) == 5
