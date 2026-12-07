"""Tests for crop_service: valid input, out-of-range error, and determinism."""

import pytest

import config
from src.services.crop_service import recommend_crop, validate_crop_features


def test_validate_crop_features_rejects_bad_input() -> None:
    bad = {
        "N": 80,
        "P": 50,
        "K": 50,
        "temperature": 20.0,
        "humidity": 150.0,  # invalid > 100
        "ph": 6.0,
        "rainfall": 400.0,
        "elevation_m": 1800.0,
        "slope_deg": 12.0,
    }
    with pytest.raises(ValueError, match="humidity"):
        validate_crop_features(bad)


def test_recommend_crop_valid_and_deterministic() -> None:
    if not (config.MODELS_DIR / "crop_recommender.joblib").exists():
        return
    sample = {
        "N": 100,
        "P": 110,
        "K": 110,
        "temperature": 17.5,
        "humidity": 75.0,
        "ph": 5.8,
        "rainfall": 550.0,
        "elevation_m": 2000.0,
        "slope_deg": 12.0,
    }
    r1 = recommend_crop(sample)
    r2 = recommend_crop(sample)
    assert len(r1) == 3
    assert r1 == r2
    assert r1[0]["weather_window_source"] == "synthetic_7day"
    assert 0.0 <= r1[0]["probability"] <= 1.0
