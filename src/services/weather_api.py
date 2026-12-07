"""Open-Meteo 7-day weather forecast service with elevation downscaling and SQLite cache."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import requests

import config
from src.services.cache import DEFAULT_CACHE_DB, get_cached, set_cached

DAILY_FIELDS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "precipitation_probability_max",
    "et0_fao_evapotranspiration",
    "relative_humidity_2m_mean",
]


def _fetch_with_retries(
    url: str, params: dict[str, Any], retries: int = 2, timeout: int = 10
) -> dict:
    last_exc: Exception | None = None
    for _ in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Weather API call failed after {retries + 1} attempts: {last_exc}")


def get_7day_forecast(
    lat: float,
    lon: float,
    elevation_m: float | None = None,
    location_id: str | None = None,
    db_path: Path = DEFAULT_CACHE_DB,
    use_cache_only: bool = False,
) -> dict[str, Any]:
    """Fetch 7-day daily forecast from Open-Meteo (with elevation downscaling & SQLite cache)."""
    loc_key = location_id or f"{lat:.4f},{lon:.4f}"
    today = date.today().isoformat()
    cache_key = f"forecast:{loc_key}:{today}"

    if use_cache_only:
        cached = get_cached(cache_key, db_path=db_path)
        if cached is not None:
            payload, age_s = cached
            return {**payload, "stale": True, "cache_age_s": age_s, "source": "cache"}

    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(DAILY_FIELDS),
        "forecast_days": 7,
        "timezone": "auto",
    }
    if elevation_m is not None:
        params["elevation"] = float(elevation_m)

    try:
        data = _fetch_with_retries(config.OPEN_METEO_FORECAST_URL, params=params)
        daily = data.get("daily", {})
        dates = daily.get("time", [])
        days: list[dict[str, Any]] = []
        for i, d_str in enumerate(dates):
            tmax = float(daily["temperature_2m_max"][i])
            tmin = float(daily["temperature_2m_min"][i])
            days.append(
                {
                    "date": d_str,
                    "tmax_c": tmax,
                    "tmin_c": tmin,
                    "tmean_c": round(0.5 * (tmax + tmin), 2),
                    "precip_mm": float(daily["precipitation_sum"][i] or 0.0),
                    "precip_prob_pct": float(daily["precipitation_probability_max"][i] or 0.0),
                    "et0_mm": float(daily["et0_fao_evapotranspiration"][i] or 3.0),
                    "humidity_pct": float(daily["relative_humidity_2m_mean"][i] or 70.0),
                }
            )
        result = {
            "location_id": loc_key,
            "elevation_used_m": data.get("elevation", elevation_m),
            "days": days,
            "stale": False,
            "cache_age_s": 0.0,
            "source": "open_meteo_forecast",
        }
        set_cached(cache_key, loc_key, today, "forecast", result, db_path=db_path)
        return result
    except Exception:
        cached = get_cached(cache_key, db_path=db_path)
        if cached is not None:
            payload, age_s = cached
            return {**payload, "stale": True, "cache_age_s": age_s, "source": "cache"}
        raise
