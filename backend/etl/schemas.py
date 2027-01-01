"""Pandera schemas for Polars DataFrames across Bronze, Silver, and Gold layers."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from etl.config import OP_COLUMNS, SENSOR_COLUMNS


def _unique_engine_cycle(data: pa.PolarsData) -> pl.LazyFrame:
    """Ensure (engine_id, cycle) pairs are unique across the entire DataFrame."""
    return data.lazyframe.select(
        pl.len().eq(pl.struct(["engine_id", "cycle"]).n_unique()).alias("is_unique")
    )


def _finite_check(name: str = "all_finite") -> pa.Check:
    return pa.Check(
        lambda data: data.lazyframe.select(pl.col(data.key).is_finite().all()),
        name=name,
        error="Column contains non-finite values (NaN or inf)",
    )


def build_bronze_schema(subset: str = "FD001") -> pa.DataFrameSchema:
    """Validate raw C-MAPSS rows after typing and adding provenance columns."""
    columns: dict[str, pa.Column] = {
        "engine_id": pa.Column(
            pl.String,
            nullable=False,
            checks=pa.Check.str_matches(rf"^{subset}-[UT]\d{{3}}$"),
        ),
        "dataset": pa.Column(pl.String, nullable=False, checks=pa.Check.equal_to(subset)),
        "split": pa.Column(pl.String, nullable=False, checks=pa.Check.isin(["train", "test"])),
        "unit_id": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(1)),
        "cycle": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(1)),
    }
    for col in OP_COLUMNS:
        columns[col] = pa.Column(pl.Float64, nullable=False, checks=_finite_check())
    for col in SENSOR_COLUMNS:
        columns[col] = pa.Column(pl.Float64, nullable=False, checks=_finite_check())

    return pa.DataFrameSchema(
        columns=columns,
        strict=True,
        checks=pa.Check(_unique_engine_cycle, name="unique_engine_cycle"),
    )


def build_silver_schema(
    kept_sensors: list[str],
    subset: str = "FD001",
    kept_op_cols: list[str] | None = None,
) -> pa.DataFrameSchema:
    """Validate cleaned Silver layer with constant/near-constant columns removed."""
    op_cols = OP_COLUMNS if kept_op_cols is None else kept_op_cols
    columns: dict[str, pa.Column] = {
        "engine_id": pa.Column(
            pl.String,
            nullable=False,
            checks=pa.Check.str_matches(rf"^{subset}-[UT]\d{{3}}$"),
        ),
        "dataset": pa.Column(pl.String, nullable=False, checks=pa.Check.equal_to(subset)),
        "split": pa.Column(pl.String, nullable=False, checks=pa.Check.isin(["train", "test"])),
        "unit_id": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(1)),
        "cycle": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(1)),
    }
    for col in op_cols:
        columns[col] = pa.Column(pl.Float64, nullable=False, checks=_finite_check())
    for col in kept_sensors:
        columns[col] = pa.Column(pl.Float64, nullable=False, checks=_finite_check())

    return pa.DataFrameSchema(
        columns=columns,
        strict=True,
        checks=pa.Check(_unique_engine_cycle, name="unique_engine_cycle"),
    )


def build_gold_schema(
    kept_sensors: list[str],
    rul_clip: int,
    subset: str = "FD001",
    kept_op_cols: list[str] | None = None,
) -> pa.DataFrameSchema:
    """Validate ML-ready Gold layer with rolling-window features and clipped RUL."""
    op_cols = OP_COLUMNS if kept_op_cols is None else kept_op_cols
    columns: dict[str, pa.Column] = {
        "engine_id": pa.Column(
            pl.String,
            nullable=False,
            checks=pa.Check.str_matches(rf"^{subset}-[UT]\d{{3}}$"),
        ),
        "dataset": pa.Column(pl.String, nullable=False, checks=pa.Check.equal_to(subset)),
        "split": pa.Column(pl.String, nullable=False, checks=pa.Check.isin(["train", "test"])),
        "unit_id": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(1)),
        "cycle": pa.Column(pl.Int64, nullable=False, checks=pa.Check.ge(1)),
        "rul": pa.Column(
            pl.Int64,
            nullable=False,
            checks=[pa.Check.ge(0), pa.Check.le(rul_clip)],
        ),
    }
    for col in op_cols:
        columns[col] = pa.Column(pl.Float64, nullable=False, checks=_finite_check())
    for col in kept_sensors:
        columns[col] = pa.Column(pl.Float64, nullable=False, checks=_finite_check())
        columns[f"{col}_roll_mean"] = pa.Column(pl.Float64, nullable=False, checks=_finite_check())
        columns[f"{col}_roll_std"] = pa.Column(
            pl.Float64,
            nullable=False,
            checks=[_finite_check(), pa.Check.ge(0.0)],
        )

    return pa.DataFrameSchema(
        columns=columns,
        strict=True,
        checks=pa.Check(_unique_engine_cycle, name="unique_engine_cycle"),
    )
