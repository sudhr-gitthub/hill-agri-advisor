"""Hill-specific agronomic alerts (erosion, frost, heavy rain, dry spell) and practices."""

from __future__ import annotations

from typing import Any

from src.services.knowledge import get_crop_info

# Thresholds documented in docs/SOURCES.md
HEAVY_RAIN_MM_DAY = 25.0
FROST_ELEV_M = 1500.0
FROST_HIGH_ALT_TEMP_C = 2.0
DRY_SPELL_7D_RAIN_MM = 2.0
DRY_SPELL_HIGH_ET0_MM = 4.5


def compute_erosion_risk(max_rain_mm_day: float, slope_deg: float) -> dict[str, Any]:
    """Compute simplified RUSLE-style erosion risk index and band (low/medium/high)."""
    index = round(max(0.0, float(max_rain_mm_day)) * max(0.0, float(slope_deg)) * 0.05, 2)
    if index >= 15.0:
        band = "high"
        practices = [
            "Maintain stone-pitched bench terraces and contour bunds.",
            "Apply thick organic mulching (5-7 cm) to break raindrop impact.",
            "Plant vetiver or legume cover strips along contours.",
        ]
    elif index >= 5.0:
        band = "medium"
        practices = [
            "Use contour ridges and earthing-up across the slope.",
            "Keep crop residue mulch between rows.",
        ]
    else:
        band = "low"
        practices = [
            "Maintain light straw mulch and grassed drainage channels.",
        ]
    return {"erosion_index": index, "band": band, "practices": practices}


def evaluate_hill_alerts(
    crop: str,
    elevation_m: float,
    slope_deg: float,
    forecast_days: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate erosion, frost, heavy-rain, and dry-spell alerts from 7-day forecast."""
    alerts: list[dict[str, str]] = []
    if not forecast_days:
        return {"alerts": alerts, "erosion": compute_erosion_risk(0.0, slope_deg)}

    max_rain = max(float(d.get("precip_mm", 0.0)) for d in forecast_days)
    total_rain_7d = sum(float(d.get("precip_mm", 0.0)) for d in forecast_days)
    min_tmin = min(float(d.get("tmin_c", 15.0)) for d in forecast_days)
    mean_et0 = sum(float(d.get("et0_mm", 3.0)) for d in forecast_days) / len(forecast_days)

    erosion = compute_erosion_risk(max_rain, slope_deg)
    if erosion["band"] in {"medium", "high"}:
        alerts.append(
            {
                "level": "danger" if erosion["band"] == "high" else "warning",
                "title": f"{erosion['band'].title()} Soil Erosion Risk",
                "reason": f"Slope ({slope_deg:.1f} deg) with up to {max_rain:.1f} mm/day rain gives erosion index {erosion['erosion_index']}.",
                "action": erosion["practices"][0],
            }
        )

    # Frost alert
    try:
        safe_min = float(get_crop_info(crop)["min_safe_temp_c"])
    except KeyError:
        safe_min = 4.0
    if min_tmin < safe_min or (elevation_m >= FROST_ELEV_M and min_tmin < FROST_HIGH_ALT_TEMP_C):
        alerts.append(
            {
                "level": "danger",
                "title": "Frost Risk Alert",
                "reason": f"Forecast minimum temperature ({min_tmin:.1f} C) drops below safe limit ({safe_min:.1f} C) at {elevation_m:.0f} m.",
                "action": "Apply light evening irrigation or cover young plants with straw mulch before nightfall.",
            }
        )

    # Heavy rain alert
    if max_rain >= HEAVY_RAIN_MM_DAY:
        alerts.append(
            {
                "level": "warning",
                "title": "Heavy Rain Alert",
                "reason": f"Heavy rainfall of {max_rain:.1f} mm/day is forecast within the next 7 days.",
                "action": "Postpone irrigation and fertilizer application, and clear contour drainage channels.",
            }
        )

    # Dry spell / high ET0 alert
    if total_rain_7d <= DRY_SPELL_7D_RAIN_MM and mean_et0 >= DRY_SPELL_HIGH_ET0_MM:
        alerts.append(
            {
                "level": "warning",
                "title": "Dry Spell & High Evaporation Alert",
                "reason": f"Only {total_rain_7d:.1f} mm rain is forecast over 7 days with high ET0 ({mean_et0:.1f} mm/day).",
                "action": "Follow split micro-irrigation bursts and apply surface mulch to conserve root moisture.",
            }
        )

    return {"alerts": alerts, "erosion": erosion}
