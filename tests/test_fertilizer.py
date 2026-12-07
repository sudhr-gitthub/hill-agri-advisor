"""Tests for fertilizer model and fertilizer_advice service."""

import config
from src.models.fertilizer import fertilizer_advice


def test_fertilizer_splits_and_rain_delay() -> None:
    if not (config.MODELS_DIR / "fertilizer_model.joblib").exists():
        return
    steep_dry = fertilizer_advice("potato", N=60, P=80, K=60, slope_class="steep", forecast=5.0)
    assert steep_dry["split_applications"] == 3
    assert steep_dry["delay_warning"] is False
    assert steep_dry["urea_kg_ha"] > 0

    gentle_rain = fertilizer_advice("potato", N=60, P=80, K=60, slope_class="gentle", forecast=30.0)
    assert gentle_rain["split_applications"] == 1
    assert gentle_rain["delay_warning"] is True
