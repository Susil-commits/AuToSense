"""Tests verifying every FD001 model feature resolves to a readable physical label."""

from __future__ import annotations

import json

import pytest

from domain.sensor_names import ALL_CHANNEL_INFO, describe_feature
from etl.config import METADATA_DIR, OP_COLUMNS, SENSOR_COLUMNS
from ml.score_fleet import _build_caption


def test_all_raw_channels_have_physical_names() -> None:
    for col in [*OP_COLUMNS, *SENSOR_COLUMNS]:
        assert col in ALL_CHANNEL_INFO
        label = describe_feature(col)
        assert label != col
        assert len(label) > 10


def test_rolling_features_resolve_cleanly() -> None:
    assert describe_feature("s3_roll_mean") == "recent average of HPC outlet temperature (sensor 3)"
    assert (
        describe_feature("s11_roll_std")
        == "recent variability of HPC outlet static pressure (sensor 11)"
    )
    assert "[°R]" in describe_feature("s3", include_unit=True)


def test_every_model_feature_in_metadata_resolves() -> None:
    metadata = json.loads((METADATA_DIR / "fd001_metadata.json").read_text(encoding="utf-8"))
    features = [*metadata["kept_op_columns"], *metadata["kept_sensors"]]
    for sensor in metadata["kept_sensors"]:
        features.extend([f"{sensor}_roll_mean", f"{sensor}_roll_std"])

    for feat in features:
        resolved = describe_feature(feat)
        assert resolved and resolved != feat


def test_unknown_feature_raises_key_error() -> None:
    with pytest.raises(KeyError):
        describe_feature("s99_roll_mean")


def test_caption_uses_plain_language_names() -> None:
    caption = _build_caption(
        [
            {"feature": "s3_roll_mean", "shap_value": -12.0},
            {"feature": "s11", "shap_value": -6.0},
        ],
        predicted_rul=10.3,
        capped=False,
    )
    assert "recent average of HPC outlet temperature (sensor 3)" in caption
    assert "HPC outlet static pressure (sensor 11)" in caption
    assert "s3_roll_mean" not in caption
