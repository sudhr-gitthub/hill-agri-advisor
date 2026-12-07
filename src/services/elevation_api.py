"""Open-Meteo Elevation & 4-neighbour slope service with SQLite cache and manual fallback."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import requests

import config
from src.services.cache import DEFAULT_CACHE_DB, get_cached, set_cached


def compute_slope_from_neighbours(
    z_north: float,
    z_south: float,
    z_east: float,
    z_west: float,
    spacing_m: float = 100.0,
) -> float:
    """Compute slope angle in degrees using central-difference gradient."""
    dz_dx = (z_east - z_west) / (2.0 * spacing_m)
    dz_dy = (z_north - z_south) / (2.0 * spacing_m)
    slope_rad = math.atan(math.sqrt(dz_dx * dz_dx + dz_dy * dz_dy))
    return round(math.degrees(slope_rad), 2)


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
    raise RuntimeError(f"API call failed after {retries + 1} attempts: {last_exc}")


def get_elevation_and_slope(
    lat: float,
    lon: float,
    manual_elevation: float | None = None,
    manual_slope: float | None = None,
    location_id: str | None = None,
    db_path: Path = DEFAULT_CACHE_DB,
    use_cache_only: bool = False,
) -> dict[str, Any]:
    """Fetch plot elevation and 100 m 4-neighbour slope from Open-Meteo, with cache & manual fallback."""
    loc_key = location_id or f"{lat:.4f},{lon:.4f}"
    today = date.today().isoformat()
    cache_key = f"elevation:{loc_key}"

    if use_cache_only:
        cached = get_cached(cache_key, db_path=db_path)
        if cached is not None:
            payload, age_s = cached
            return {**payload, "stale": True, "cache_age_s": age_s, "source": "cache"}

    d_lat = 100.0 / 111320.0
    d_lon = 100.0 / (111320.0 * max(0.1, math.cos(math.radians(lat))))
    lats = [lat, lat + d_lat, lat - d_lat, lat, lat]
    lons = [lon, lon, lon, lon + d_lon, lon - d_lon]

    try:
        data = _fetch_with_retries(
            config.OPEN_METEO_ELEVATION_URL,
            params={
                "latitude": ",".join(f"{v:.6f}" for v in lats),
                "longitude": ",".join(f"{v:.6f}" for v in lons),
            },
        )
        elevs = data.get("elevation", [])
        if len(elevs) < 5:
            raise ValueError(f"Expected 5 elevations, got {elevs}")
        z_center, z_n, z_s, z_e, z_w = [float(x) for x in elevs[:5]]
        slope_deg = compute_slope_from_neighbours(z_n, z_s, z_e, z_w, spacing_m=100.0)
        result = {
            "elevation_m": round(z_center, 1),
            "slope_deg": slope_deg,
            "stale": False,
            "cache_age_s": 0.0,
            "source": "open_meteo_elevation",
        }
        set_cached(cache_key, loc_key, today, "elevation", result, db_path=db_path)
        return result
    except Exception as exc:
        cached = get_cached(cache_key, db_path=db_path)
        if cached is not None:
            payload, age_s = cached
            return {**payload, "stale": True, "cache_age_s": age_s, "source": "cache"}
        if manual_elevation is not None and manual_slope is not None:
            return {
                "elevation_m": round(float(manual_elevation), 1),
                "slope_deg": round(float(manual_slope), 2),
                "stale": True,
                "cache_age_s": None,
                "source": "manual_fallback",
                "error": str(exc),
            }
        raise
