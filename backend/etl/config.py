"""Shared configuration and column definitions for NASA C-MAPSS FD001 ETL."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_dir() -> Path:
    raw = os.getenv("DATA_DIR", "data")
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


DATA_DIR = resolve_data_dir()
RAW_DIR = DATA_DIR / "raw"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
METADATA_DIR = DATA_DIR / "metadata"

SUBSET = os.getenv("CMAPSS_SUBSET", "FD001")
RUL_CLIP = int(os.getenv("RUL_CLIP", "125"))
ROLLING_WINDOW = int(os.getenv("ROLLING_WINDOW", "30"))
STD_DROP_THRESHOLD = 1e-6
VAL_FRACTION = 0.2
SPLIT_SEED = 42

OP_COLUMNS = ["op1", "op2", "op3"]
SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
RAW_COLUMNS = ["unit_id", "cycle", *OP_COLUMNS, *SENSOR_COLUMNS]


def format_engine_id(subset: str, split: str, unit_id: int) -> str:
    """Create globally unique engine IDs across dataset subsets and splits.

    Avoids colliding with dataset subset names (e.g., FD001) or overlapping unit IDs
    between train (U001..U100) and test (T001..T100).
    """
    prefix = "U" if split == "train" else "T"
    return f"{subset}-{prefix}{unit_id:03d}"
