"""Idempotently load FD001 Silver Parquet files into PostgreSQL 16."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from sqlalchemy.dialects.postgresql import insert as pg_insert

from db.models import Base, Engine, SensorReading
from db.session import SessionLocal, engine
from etl.config import OP_COLUMNS, SENSOR_COLUMNS, SILVER_DIR, SUBSET

BATCH_SIZE = 2000


def _load_parquet_split(parquet_path: Path) -> tuple[int, int]:
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Silver Parquet not found: {parquet_path}. Run `python -m etl.pipeline` first."
        )

    df = pl.read_parquet(parquet_path)
    engine_summary = (
        df.group_by(["engine_id", "dataset", "split", "unit_id"])
        .agg(pl.col("cycle").max().alias("last_cycle"))
        .sort("engine_id")
    )

    engine_rows = [
        {
            "id": row["engine_id"],
            "dataset": row["dataset"],
            "split": row["split"],
            "unit_id": int(row["unit_id"]),
            "status": "unscored",
            "last_cycle": int(row["last_cycle"]),
        }
        for row in engine_summary.to_dicts()
    ]

    keep_cols = [c for c in [*OP_COLUMNS, *SENSOR_COLUMNS] if c in df.columns]
    reading_rows = []
    for row in df.select(["engine_id", "cycle", *keep_cols]).to_dicts():
        payload: dict[str, object] = {
            "engine_id": row["engine_id"],
            "cycle": int(row["cycle"]),
        }
        for col in [*OP_COLUMNS, *SENSOR_COLUMNS]:
            payload[col] = float(row[col]) if col in row and row[col] is not None else None
        reading_rows.append(payload)

    with SessionLocal() as session:
        eng_stmt = pg_insert(Engine).values(engine_rows)
        eng_stmt = eng_stmt.on_conflict_do_update(
            index_elements=[Engine.id],
            set_={
                "last_cycle": eng_stmt.excluded.last_cycle,
                "dataset": eng_stmt.excluded.dataset,
                "split": eng_stmt.excluded.split,
                "unit_id": eng_stmt.excluded.unit_id,
            },
        )
        session.execute(eng_stmt)

        for start in range(0, len(reading_rows), BATCH_SIZE):
            chunk = reading_rows[start : start + BATCH_SIZE]
            read_stmt = (
                pg_insert(SensorReading)
                .values(chunk)
                .on_conflict_do_nothing(constraint="uq_sensor_readings_engine_cycle")
            )
            session.execute(read_stmt)

        session.commit()

    return len(engine_rows), len(reading_rows)


def main() -> None:
    Base.metadata.create_all(bind=engine)
    total_engines = 0
    total_readings = 0
    for split in ("train", "test"):
        path = SILVER_DIR / f"{SUBSET.lower()}_{split}.parquet"
        n_eng, n_read = _load_parquet_split(path)
        print(f"[ok] loaded {split}: {n_eng} engines, {n_read:,} sensor readings")
        total_engines += n_eng
        total_readings += n_read
    print(f"[ok] Postgres load complete: {total_engines} engines, {total_readings:,} readings")


if __name__ == "__main__":
    main()
