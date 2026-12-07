"""Tests for weather_api, elevation_api, and SQLite stale-cache fallback."""

from pathlib import Path

import pytest
import requests

from src.services.elevation_api import compute_slope_from_neighbours, get_elevation_and_slope
from src.services.weather_api import get_7day_forecast


def test_compute_slope_from_neighbours() -> None:
    # 20 m rise over 200 m -> ~5.71 deg (gentle)
    assert compute_slope_from_neighbours(1020.0, 1000.0, 1010.0, 1010.0, 100.0) == pytest.approx(
        5.71, abs=0.05
    )


def test_weather_api_stale_cache_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "test_cache.db"

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "elevation": 2236.0,
                "daily": {
                    "time": [f"2026-12-0{i}" for i in range(1, 8)],
                    "temperature_2m_max": [18.0] * 7,
                    "temperature_2m_min": [10.0] * 7,
                    "precipitation_sum": [2.0] * 7,
                    "precipitation_probability_max": [40.0] * 7,
                    "et0_fao_evapotranspiration": [2.5] * 7,
                    "relative_humidity_2m_mean": [75.0] * 7,
                },
            }

    monkeypatch.setattr(requests, "get", lambda *a, **kw: FakeResp())
    live = get_7day_forecast(
        11.4064, 76.6932, elevation_m=2236.0, location_id="ooty", db_path=db_path
    )
    assert live["stale"] is False
    assert len(live["days"]) == 7

    def fail_get(*args, **kwargs):
        raise requests.ConnectionError("Simulated network outage")

    monkeypatch.setattr(requests, "get", fail_get)
    cached = get_7day_forecast(
        11.4064, 76.6932, elevation_m=2236.0, location_id="ooty", db_path=db_path
    )
    assert cached["stale"] is True
    assert cached["cache_age_s"] >= 0.0
    assert len(cached["days"]) == 7


def test_elevation_manual_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_path = tmp_path / "empty_cache.db"

    def fail_get(*args, **kwargs):
        raise requests.ConnectionError("Offline")

    monkeypatch.setattr(requests, "get", fail_get)
    res = get_elevation_and_slope(
        11.4064,
        76.6932,
        manual_elevation=2200.0,
        manual_slope=15.0,
        location_id="ooty",
        db_path=db_path,
    )
    assert res["source"] == "manual_fallback"
    assert res["elevation_m"] == 2200.0
    assert res["slope_deg"] == 15.0
