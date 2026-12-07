"""Unit tests for preprocessing, physical limits, and leak-free fold scaling."""

import numpy as np
import pandas as pd

from src.data.preprocess import (
    clean_physical_limits,
    fit_scale_fold,
    get_feature_columns,
    load_crop_hill_dataset,
)


def test_clean_physical_limits_drops_invalid() -> None:
    df = pd.DataFrame(
        {
            "N": [50, 50, 50],
            "P": [40, 40, 40],
            "K": [40, 40, 40],
            "temperature": [22.0, 22.0, 22.0],
            "humidity": [70.0, 120.0, 70.0],  # row 1 invalid
            "ph": [6.5, 6.5, 1.5],  # row 2 invalid
            "rainfall": [200.0, 200.0, 200.0],
            "elevation_m": [500.0, 500.0, 500.0],
            "slope_deg": [5.0, 5.0, 5.0],
        }
    )
    cleaned, affected = clean_physical_limits(df)
    assert affected == 2
    assert len(cleaned) == 1


def test_fit_scale_fold_no_leakage() -> None:
    X_tr = np.array([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]])
    X_va = np.array([[100.0, 100.0]])
    X_tr_s, X_va_s, _ = fit_scale_fold(X_tr, X_va)
    assert np.allclose(X_tr_s.mean(axis=0), 0.0)
    # Validation mean should NOT be zero because scaler was fitted only on train
    assert X_va_s[0, 0] > 10.0


def test_load_crop_hill_dataset_and_feature_sets() -> None:
    df, affected = load_crop_hill_dataset()
    assert affected == 0
    assert len(df) == 3700
    assert len(get_feature_columns("base")) == 7
    assert len(get_feature_columns("terrain")) == 11
