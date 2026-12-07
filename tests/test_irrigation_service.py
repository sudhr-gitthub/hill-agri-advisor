"""Tests for irrigation_service: heavy rain skip, dry plot irrigation, steep slope bursts."""

import config
from src.services.irrigation_service import irrigation_advice


def test_heavy_rain_skips_irrigation() -> None:
    res = irrigation_advice(
        moisture=35.0,
        forecast={"rain_24h_mm": 18.0, "rain_72h_mm": 30.0, "et0_mm": 3.0},
        crop="potato",
        stage=0.5,
        slope_class="moderate",
        elevation_m=1800.0,
    )
    assert res["minutes"] == 0
    assert res["decided_by"] == "rain_rule"
    assert "18.0 mm" in res["reason"]


def test_dry_plot_and_steep_slope_and_missing_moisture() -> None:
    if not (config.MODELS_DIR / "dqn_best.pt").exists():
        return
    dry = irrigation_advice(
        moisture=30.0,
        forecast={"rain_24h_mm": 0.0, "rain_72h_mm": 0.0, "et0_mm": 5.0},
        crop="potato",
        stage=0.5,
        slope_class="steep",
        elevation_m=1900.0,
    )
    assert dry["decided_by"] == "dqn"
    assert dry["minutes"] > 0
    if dry["minutes"] >= 20:
        assert dry["bursts"] >= 2

    est = irrigation_advice(
        moisture=None,
        forecast={"rain_24h_mm": 1.0, "rain_72h_mm": 3.0, "et0_mm": 3.5},
        crop="cabbage",
        stage=0.4,
        slope_class="gentle",
        elevation_m=1500.0,
    )
    assert est["moisture_estimated"] is True
