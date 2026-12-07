"""Tests for SHAP shape handling and local plain-language explanations."""

import numpy as np
import pytest

import config
from src.explain.shap_utils import (
    explain_crop_local,
    extract_class_shap_values,
    verify_shap_additivity,
)


def test_verify_shap_additivity_can_fail() -> None:
    actual = np.array([0.8, 0.2])
    recon_ok = np.array([0.8 + 1e-12, 0.2 - 1e-12])
    assert verify_shap_additivity(actual, recon_ok, tol=1e-4) < 1e-4

    recon_bad = np.array([0.8, 0.25])
    with pytest.raises(AssertionError, match="SHAP additivity check failed"):
        verify_shap_additivity(actual, recon_bad, tol=1e-4)


def test_extract_class_shap_values_handles_list_and_3d() -> None:
    list_sv = [np.ones((2, 5)) * i for i in range(3)]
    assert np.allclose(extract_class_shap_values(list_sv, 2), 2.0)

    arr3d = np.zeros((2, 5, 3))
    arr3d[:, :, 1] = 5.0
    assert np.allclose(extract_class_shap_values(arr3d, 1), 5.0)


def test_explain_crop_local() -> None:
    if not (config.MODELS_DIR / "crop_recommender.joblib").exists():
        return
    exp = explain_crop_local(
        {
            "N": 100,
            "P": 110,
            "K": 110,
            "temperature": 17.5,
            "humidity": 75.0,
            "ph": 5.8,
            "rainfall": 550.0,
            "elevation_m": 2000.0,
            "slope_deg": 12.0,
        },
        target_crop="potato",
    )
    assert len(exp["factors"]) == 5
    assert len(exp["sentences"]) == 5
    assert len(exp["chartjs"]["labels"]) == 5
