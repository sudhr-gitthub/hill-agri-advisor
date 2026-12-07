"""Boundary tests for hill-specific alerts (erosion, frost, heavy rain, dry spell)."""

from src.services.alerts import compute_erosion_risk, evaluate_hill_alerts


def test_erosion_risk_bands() -> None:
    assert compute_erosion_risk(2.0, 5.0)["band"] == "low"
    assert compute_erosion_risk(10.0, 15.0)["band"] == "medium"
    assert compute_erosion_risk(25.0, 20.0)["band"] == "high"


def test_all_alert_triggers() -> None:
    wet_cold_days = [{"precip_mm": 25.0, "tmin_c": 1.5, "et0_mm": 2.0}] * 7
    res = evaluate_hill_alerts(
        "potato", elevation_m=1800.0, slope_deg=22.0, forecast_days=wet_cold_days
    )
    titles = {a["title"] for a in res["alerts"]}
    assert "High Soil Erosion Risk" in titles
    assert "Frost Risk Alert" in titles
    assert "Heavy Rain Alert" in titles

    dry_days = [{"precip_mm": 0.0, "tmin_c": 16.0, "et0_mm": 5.0}] * 7
    res_dry = evaluate_hill_alerts(
        "maize", elevation_m=500.0, slope_deg=2.0, forecast_days=dry_days
    )
    titles_dry = {a["title"] for a in res_dry["alerts"]}
    assert "Dry Spell & High Evaporation Alert" in titles_dry
