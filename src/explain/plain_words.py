"""Convert SHAP feature contributions into plain-language sentences for hill farmers."""

from __future__ import annotations

from typing import Any

FRIENDLY_FEATURES: dict[str, tuple[str, str]] = {
    "N": ("soil nitrogen", "kg/ha"),
    "P": ("soil phosphorus", "kg/ha"),
    "K": ("soil potassium", "kg/ha"),
    "temperature": ("plot temperature", "C"),
    "humidity": ("air humidity", "%"),
    "ph": ("soil pH", "pH"),
    "rainfall": ("seasonal rainfall", "mm"),
    "elevation_m": ("plot elevation", "m"),
    "slope_deg": ("slope angle", "deg"),
    "slope_class_code": ("slope steepness class", ""),
    "elevation_band_code": ("altitude zone", ""),
    "weather_pattern_last_week": ("weather pattern of the last week", ""),
    "soil_N": ("soil nitrogen", "kg/ha"),
    "soil_P": ("soil phosphorus", "kg/ha"),
    "soil_K": ("soil potassium", "kg/ha"),
    "req_N": ("crop nitrogen need", "kg/ha"),
    "req_P2O5": ("crop phosphorus need", "kg/ha"),
    "req_K2O": ("crop potassium need", "kg/ha"),
    "slope_code": ("slope class", ""),
    "rain_48h_mm": ("next 48h rain", "mm"),
}


def factor_to_sentence(
    feature: str,
    value: float,
    shap_value: float,
    crop_name: str,
) -> str:
    """Turn one SHAP factor into a short, plain-English sentence."""
    friendly, unit = FRIENDLY_FEATURES.get(feature, (feature.replace("_", " "), ""))
    val_str = f"{value:.1f} {unit}".strip() if unit else f"{value:.1f}"
    direction = "more likely" if shap_value >= 0 else "less likely"
    return f"Your {friendly} ({val_str}) made {crop_name} {direction}."


def explain_factors_in_plain_words(
    factors: list[dict[str, Any]],
    crop_name: str,
) -> list[str]:
    """Convert a list of top SHAP factor dicts into short farmer-friendly sentences."""
    return [
        factor_to_sentence(f["feature"], f["value"], f["shap_value"], crop_name)
        for f in factors
    ]
