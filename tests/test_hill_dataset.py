"""Schema and integrity tests for the combined crop + hill dataset."""

import pandas as pd

import config


def test_crop_hill_dataset_schema_if_present() -> None:
    if not config.CROP_HILL_CSV.exists():
        return
    df = pd.read_csv(config.CROP_HILL_CSV)
    expected_cols = (
        config.SOIL_AND_CLIMATE_COLS
        + [config.CROP_TARGET_COL, config.SOURCE_COL]
        + config.TERRAIN_COLS
    )
    assert list(df.columns) == expected_cols
    assert len(df) == 3700
    assert df["label"].nunique() == 32
    assert set(df["source"].unique()) == {"kaggle", "synthetic_hill"}
    assert int(df.isna().sum().sum()) == 0
