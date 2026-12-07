"""Terrain classification and lapse-rate temperature correction utilities."""

from __future__ import annotations

import config

SLOPE_RUNOFF_COEFF: dict[str, float] = {
    "gentle": 0.15,
    "moderate": 0.30,
    "steep": 0.50,
}

ELEVATION_BANDS: list[str] = [
    "<500",
    "500-1000",
    "1000-1500",
    "1500-2000",
    ">2000",
]


def classify_slope(slope_deg: float) -> str:
    """Classify slope angle in degrees: gentle (<8), moderate (8-20), steep (>20)."""
    if slope_deg < 8.0:
        return "gentle"
    if slope_deg <= 20.0:
        return "moderate"
    return "steep"


def classify_elevation(elevation_m: float) -> str:
    """Classify elevation in metres into 5 bands."""
    if elevation_m < 500.0:
        return "<500"
    if elevation_m < 1000.0:
        return "500-1000"
    if elevation_m < 1500.0:
        return "1000-1500"
    if elevation_m <= 2000.0:
        return "1500-2000"
    return ">2000"


def lapse_rate_correct(
    temp_grid_c: float,
    z_grid_m: float,
    z_plot_m: float,
    lapse_rate: float = config.LAPSE_RATE_C_PER_M,
) -> float:
    """Adjust grid-level temperature to plot elevation using environmental lapse rate.

    Formula: T_plot = T_grid + 0.0065 * (z_grid - z_plot)
    """
    return float(temp_grid_c + lapse_rate * (z_grid_m - z_plot_m))


def runoff_coefficient(slope_class: str) -> float:
    """Return surface runoff coefficient rho_s for a slope class."""
    return SLOPE_RUNOFF_COEFF.get(slope_class, 0.30)
