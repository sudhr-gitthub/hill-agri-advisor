"""Irrigation advisory service combining rain-forecast rule, MoistureEstimator, and DQN."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch

import config
from src.data.terrain import ELEVATION_BANDS, classify_elevation
from src.models.dqn_agent import QNetwork
from src.models.irrigation_env import (
    ACTION_MINUTES,
    PUMP_RATE_MM_PER_MIN,
    SATURATION_MM,
    MoistureEstimator,
    effective_runoff_coeff,
)

RAIN_SKIP_THRESHOLD_MM = 10.0


@lru_cache(maxsize=1)
def _load_dqn() -> QNetwork:
    ckpt = torch.load(config.MODELS_DIR / "dqn_best.pt", map_location="cpu", weights_only=False)
    net = QNetwork()
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net


def _parse_forecast(forecast: dict[str, Any] | float) -> tuple[float, float, float]:
    if isinstance(forecast, (int, float)):
        r24 = float(forecast)
        return r24, r24 * 2.0, 3.5
    if "days" in forecast and forecast["days"]:
        days = forecast["days"]
        r24 = float(days[0].get("precip_mm", 0.0))
        r72 = float(sum(d.get("precip_mm", 0.0) for d in days[:3]))
        et0 = float(days[0].get("et0_mm", 3.5))
        return r24, r72, et0
    return (
        float(forecast.get("rain_24h_mm", 0.0)),
        float(forecast.get("rain_72h_mm", 0.0)),
        float(forecast.get("et0_mm", 3.5)),
    )


def irrigation_advice(
    moisture: float | None,
    forecast: dict[str, Any] | float,
    crop: str,
    stage: float,
    slope_class: str,
    elevation_m: float,
) -> dict[str, Any]:
    """Return irrigation schedule, water mm, burst count, reason, and decision source."""
    rain_24h, rain_72h, et0 = _parse_forecast(forecast)
    moisture_estimated = False
    if moisture is None:
        est = MoistureEstimator(crop=crop, slope_class=slope_class)
        moisture_mm = est.update(
            None, water_mm=0.0, rain_mm=rain_24h, et0_mm=et0, day_idx=int(stage * 120)
        )
        moisture_estimated = True
    else:
        moisture_mm = float(moisture)

    if rain_24h >= RAIN_SKIP_THRESHOLD_MM:
        return {
            "minutes": 0,
            "water_mm": 0.0,
            "bursts": 0,
            "minutes_per_burst": 0,
            "decided_by": "rain_rule",
            "moisture_mm_used": round(moisture_mm, 1),
            "moisture_estimated": moisture_estimated,
            "reason": f"Rain of {rain_24h:.1f} mm is forecast tomorrow, so skip irrigation.",
        }

    rho_s = effective_runoff_coeff(slope_class, rain_24h)
    elev_band = classify_elevation(float(elevation_m))
    elev_idx = ELEVATION_BANDS.index(elev_band)

    state = np.array(
        [
            min(1.0, max(0.0, moisture_mm / SATURATION_MM)),
            min(1.0, rain_24h / 50.0),
            min(1.0, rain_72h / 120.0),
            min(1.0, max(0.0, float(stage))),
            min(1.0, et0 / 8.0),
            rho_s,
            elev_idx / 4.0,
        ],
        dtype=np.float32,
    )

    net = _load_dqn()
    with torch.no_grad():
        act_idx = int(net(torch.from_numpy(state).unsqueeze(0)).argmax(dim=1).item())

    minutes = ACTION_MINUTES[act_idx]
    water_mm = round(minutes * PUMP_RATE_MM_PER_MIN, 1)

    if minutes == 0:
        bursts, per_burst = 0, 0
        reason = f"Soil moisture ({moisture_mm:.1f} mm) is adequate; no irrigation needed today."
    elif slope_class == "steep" and minutes >= 20:
        bursts = 2
        per_burst = minutes // 2
        reason = (
            f"Soil moisture is low ({moisture_mm:.1f} mm) on a steep slope; "
            f"split {minutes} min ({water_mm} mm) into {bursts} short bursts of {per_burst} min to reduce runoff."
        )
    else:
        bursts = 1
        per_burst = minutes
        reason = (
            f"Soil moisture is {moisture_mm:.1f} mm with low rain forecast ({rain_24h:.1f} mm); "
            f"irrigate for {minutes} min ({water_mm} mm)."
        )

    return {
        "minutes": minutes,
        "water_mm": water_mm,
        "bursts": bursts,
        "minutes_per_burst": per_burst,
        "decided_by": "dqn",
        "moisture_mm_used": round(moisture_mm, 1),
        "moisture_estimated": moisture_estimated,
        "reason": reason,
    }
