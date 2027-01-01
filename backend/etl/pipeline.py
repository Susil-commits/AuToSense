"""Polars ETL pipeline for NASA C-MAPSS FD001: Raw -> Bronze -> Silver -> Gold.

Key engineering choices:
- Constant/near-constant feature detection runs on the train split ONLY (no leakage).
- RUL labels are piecewise-linearly clipped to [0, RUL_CLIP] (default: 125 cycles).
- Rolling-window features are computed strictly within each engine_id ordered by cycle.
- Pandera validates every layer before Parquet output is written.
- Only metadata and unit-ID split definitions are written to data/metadata/ (committed).
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from etl.config import (
    BRONZE_DIR,
    GOLD_DIR,
    METADATA_DIR,
    OP_COLUMNS,
    RAW_COLUMNS,
    RAW_DIR,
    ROLLING_WINDOW,
    RUL_CLIP,
    SENSOR_COLUMNS,
    SILVER_DIR,
    SPLIT_SEED,
    STD_DROP_THRESHOLD,
    SUBSET,
    VAL_FRACTION,
)
from etl.schemas import build_bronze_schema, build_gold_schema, build_silver_schema


def read_raw_cmapss(path: Path, split: str, subset: str = SUBSET) -> pl.DataFrame:
    """Parse a space-delimited NASA C-MAPSS file into a typed Bronze DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Raw C-MAPSS file not found: {path}")

    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [line.split() for line in lines]
    if not rows:
        raise ValueError(f"Raw file is empty: {path}")

    expected_cols = len(RAW_COLUMNS)
    bad_rows = [i + 1 for i, r in enumerate(rows) if len(r) != expected_cols]
    if bad_rows:
        raise ValueError(
            f"{path.name} has rows with != {expected_cols} columns at lines: {bad_rows[:5]}"
        )

    columns: dict[str, list[str]] = {
        name: [r[idx] for r in rows] for idx, name in enumerate(RAW_COLUMNS)
    }
    raw_df = pl.DataFrame(columns)

    prefix = "U" if split == "train" else "T"
    df = raw_df.with_columns(
        pl.col("unit_id").cast(pl.Int64),
        pl.col("cycle").cast(pl.Int64),
        *[pl.col(c).cast(pl.Float64) for c in [*OP_COLUMNS, *SENSOR_COLUMNS]],
    ).with_columns(
        pl.format(
            "{}-{}{}",
            pl.lit(subset),
            pl.lit(prefix),
            pl.col("unit_id").cast(pl.String).str.zfill(3),
        ).alias("engine_id"),
        pl.lit(subset).alias("dataset"),
        pl.lit(split).alias("split"),
    )

    ordered = ["engine_id", "dataset", "split", *RAW_COLUMNS]
    return df.select(ordered).sort(["engine_id", "cycle"])


def read_raw_rul(path: Path) -> pl.DataFrame:
    """Read RUL_FD001.txt (one integer per test engine in ascending unit_id order)."""
    if not path.exists():
        raise FileNotFoundError(f"Raw RUL file not found: {path}")

    values = [
        int(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return pl.DataFrame(
        {
            "unit_id": list(range(1, len(values) + 1)),
            "true_end_rul": values,
        }
    ).cast({"unit_id": pl.Int64, "true_end_rul": pl.Int64})


def audit_and_select_features(
    train_bronze: pl.DataFrame,
    std_threshold: float = STD_DROP_THRESHOLD,
) -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, Any]]]:
    """Audit variance/nunique on TRAIN split only and separate kept vs dropped columns."""
    stats: dict[str, dict[str, Any]] = {}
    kept_sensors: list[str] = []
    dropped_sensors: list[str] = []
    kept_ops: list[str] = []
    dropped_ops: list[str] = []

    for col in [*OP_COLUMNS, *SENSOR_COLUMNS]:
        s = train_bronze[col]
        std_val = float(s.std() or 0.0)
        min_val = float(s.min())  # type: ignore[arg-type]
        max_val = float(s.max())  # type: ignore[arg-type]
        mean_val = float(s.mean())  # type: ignore[arg-type]
        n_unique = int(s.n_unique())
        is_constant = (n_unique <= 1) or (std_val <= std_threshold)

        stats[col] = {
            "min": round(min_val, 6),
            "max": round(max_val, 6),
            "mean": round(mean_val, 6),
            "std": float(f"{std_val:.6e}"),
            "n_unique": n_unique,
            "dropped": is_constant,
            "reason": (
                "constant (n_unique <= 1)"
                if n_unique <= 1
                else f"near-constant (std <= {std_threshold:.0e})"
                if std_val <= std_threshold
                else "kept"
            ),
        }

        if col in SENSOR_COLUMNS:
            (dropped_sensors if is_constant else kept_sensors).append(col)
        else:
            (dropped_ops if is_constant else kept_ops).append(col)

    return kept_sensors, dropped_sensors, kept_ops, dropped_ops, stats


def build_silver(
    bronze_df: pl.DataFrame,
    kept_sensors: list[str],
    kept_ops: list[str],
    subset: str = SUBSET,
) -> pl.DataFrame:
    """Drop constant/near-constant columns, enforce ordering, and validate Silver schema."""
    selected_cols = ["engine_id", "dataset", "split", "unit_id", "cycle", *kept_ops, *kept_sensors]
    silver_df = bronze_df.select(selected_cols).sort(["engine_id", "cycle"])
    return build_silver_schema(kept_sensors, subset=subset, kept_op_cols=kept_ops).validate(
        silver_df
    )


def build_gold(
    silver_df: pl.DataFrame,
    kept_sensors: list[str],
    kept_ops: list[str],
    rul_clip: int = RUL_CLIP,
    rolling_window: int = ROLLING_WINDOW,
    test_rul_df: pl.DataFrame | None = None,
    subset: str = SUBSET,
) -> pl.DataFrame:
    """Compute clipped RUL labels and per-engine rolling-window features."""
    df = silver_df.sort(["engine_id", "cycle"]).with_columns(
        pl.col("cycle").max().over("engine_id").alias("_max_cycle")
    )

    if test_rul_df is not None:
        df = df.join(test_rul_df, on="unit_id", how="left")
        if df["true_end_rul"].null_count() > 0:
            raise ValueError("Missing true_end_rul values after joining test RUL labels")
        rul_expr = (pl.col("_max_cycle") - pl.col("cycle") + pl.col("true_end_rul")).clip(
            0, rul_clip
        )
    else:
        rul_expr = (pl.col("_max_cycle") - pl.col("cycle")).clip(0, rul_clip)

    rolling_exprs: list[pl.Expr] = []
    for col in kept_sensors:
        rolling_exprs.append(
            pl.col(col)
            .rolling_mean(window_size=rolling_window, min_samples=1)
            .over("engine_id")
            .alias(f"{col}_roll_mean")
        )
        rolling_exprs.append(
            pl.col(col)
            .rolling_std(window_size=rolling_window, min_samples=1)
            .fill_null(0.0)
            .over("engine_id")
            .alias(f"{col}_roll_std")
        )

    gold_df = df.with_columns(rul_expr.cast(pl.Int64).alias("rul"), *rolling_exprs)

    drop_cols = [c for c in ("_max_cycle", "true_end_rul") if c in gold_df.columns]
    if drop_cols:
        gold_df = gold_df.drop(drop_cols)

    return build_gold_schema(
        kept_sensors,
        rul_clip=rul_clip,
        subset=subset,
        kept_op_cols=kept_ops,
    ).validate(gold_df)


def create_unit_splits(
    train_engine_ids: list[str],
    test_engine_ids: list[str],
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Deterministic engine-unit-level train/val split (never split by cycle row)."""
    rng = random.Random(seed)
    ids = sorted(set(train_engine_ids))
    rng.shuffle(ids)
    val_count = max(1, int(round(len(ids) * val_fraction)))
    val_ids = sorted(ids[:val_count])
    fit_ids = sorted(ids[val_count:])
    return {
        "dataset": SUBSET,
        "split_strategy": "engine_unit_id",
        "seed": seed,
        "val_fraction": val_fraction,
        "train_fit_engine_ids": fit_ids,
        "train_val_engine_ids": val_ids,
        "test_engine_ids": sorted(set(test_engine_ids)),
    }


def run_pipeline() -> dict[str, Any]:
    for directory in (BRONZE_DIR, SILVER_DIR, GOLD_DIR, METADATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    train_raw_path = RAW_DIR / f"train_{SUBSET}.txt"
    test_raw_path = RAW_DIR / f"test_{SUBSET}.txt"
    rul_raw_path = RAW_DIR / f"RUL_{SUBSET}.txt"

    bronze_schema = build_bronze_schema(subset=SUBSET)
    train_bronze = bronze_schema.validate(read_raw_cmapss(train_raw_path, "train", SUBSET))
    test_bronze = bronze_schema.validate(read_raw_cmapss(test_raw_path, "test", SUBSET))
    test_rul_df = read_raw_rul(rul_raw_path)

    train_bronze.write_parquet(BRONZE_DIR / f"{SUBSET.lower()}_train.parquet")
    test_bronze.write_parquet(BRONZE_DIR / f"{SUBSET.lower()}_test.parquet")

    kept_sensors, dropped_sensors, kept_ops, dropped_ops, feature_stats = audit_and_select_features(
        train_bronze
    )

    train_silver = build_silver(train_bronze, kept_sensors, kept_ops, SUBSET)
    test_silver = build_silver(test_bronze, kept_sensors, kept_ops, SUBSET)
    train_silver.write_parquet(SILVER_DIR / f"{SUBSET.lower()}_train.parquet")
    test_silver.write_parquet(SILVER_DIR / f"{SUBSET.lower()}_test.parquet")

    train_gold = build_gold(
        train_silver,
        kept_sensors=kept_sensors,
        kept_ops=kept_ops,
        rul_clip=RUL_CLIP,
        rolling_window=ROLLING_WINDOW,
        test_rul_df=None,
        subset=SUBSET,
    )
    test_gold = build_gold(
        test_silver,
        kept_sensors=kept_sensors,
        kept_ops=kept_ops,
        rul_clip=RUL_CLIP,
        rolling_window=ROLLING_WINDOW,
        test_rul_df=test_rul_df,
        subset=SUBSET,
    )
    train_gold.write_parquet(GOLD_DIR / f"{SUBSET.lower()}_train.parquet")
    test_gold.write_parquet(GOLD_DIR / f"{SUBSET.lower()}_test.parquet")

    metadata: dict[str, Any] = {
        "dataset": SUBSET,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rul_clip": RUL_CLIP,
        "rolling_window": ROLLING_WINDOW,
        "std_drop_threshold": STD_DROP_THRESHOLD,
        "train_rows": train_bronze.height,
        "train_engines": int(train_bronze["engine_id"].n_unique()),
        "test_rows": test_bronze.height,
        "test_engines": int(test_bronze["engine_id"].n_unique()),
        "kept_op_columns": kept_ops,
        "dropped_op_columns": dropped_ops,
        "kept_sensors": kept_sensors,
        "dropped_sensors": dropped_sensors,
        "feature_stats_train": feature_stats,
    }
    splits = create_unit_splits(
        train_engine_ids=train_bronze["engine_id"].unique().to_list(),
        test_engine_ids=test_bronze["engine_id"].unique().to_list(),
    )

    (METADATA_DIR / f"{SUBSET.lower()}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (METADATA_DIR / f"{SUBSET.lower()}_splits.json").write_text(
        json.dumps(splits, indent=2), encoding="utf-8"
    )

    print(
        f"[ok] {SUBSET} ETL complete: "
        f"train={train_gold.height:,} rows ({metadata['train_engines']} engines), "
        f"test={test_gold.height:,} rows ({metadata['test_engines']} engines)"
    )
    print(f"[ok] kept_sensors ({len(kept_sensors)}): {kept_sensors}")
    print(f"[ok] dropped_sensors ({len(dropped_sensors)}): {dropped_sensors}")
    print(f"[ok] dropped_op_columns ({len(dropped_ops)}): {dropped_ops}")
    return metadata


if __name__ == "__main__":
    run_pipeline()
