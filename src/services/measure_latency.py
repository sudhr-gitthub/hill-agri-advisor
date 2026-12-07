"""Measure live vs cache-hit API latency for 3 locations (Reviewer R7)."""

from __future__ import annotations

import json
import time

import numpy as np

import config
from src.data.locations import load_locations
from src.services.elevation_api import get_elevation_and_slope
from src.services.weather_api import get_7day_forecast


def measure_latency() -> dict:
    locs = [loc for loc in load_locations() if loc["id"] in {"coimbatore", "ooty", "kodaikanal"}]
    results: dict[str, dict] = {}

    for api_name in ["weather_forecast", "elevation_and_slope"]:
        live_ms: list[float] = []
        cache_ms: list[float] = []
        for loc in locs:
            for _ in range(10):
                t0 = time.perf_counter()
                if api_name == "weather_forecast":
                    get_7day_forecast(
                        loc["lat"],
                        loc["lon"],
                        elevation_m=loc["elevation_m"],
                        location_id=loc["id"],
                    )
                else:
                    get_elevation_and_slope(loc["lat"], loc["lon"], location_id=loc["id"])
                live_ms.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                if api_name == "weather_forecast":
                    get_7day_forecast(
                        loc["lat"],
                        loc["lon"],
                        elevation_m=loc["elevation_m"],
                        location_id=loc["id"],
                        use_cache_only=True,
                    )
                else:
                    get_elevation_and_slope(
                        loc["lat"], loc["lon"], location_id=loc["id"], use_cache_only=True
                    )
                cache_ms.append((time.perf_counter() - t1) * 1000.0)

        results[api_name] = {
            "n_calls": len(live_ms),
            "live_mean_ms": round(float(np.mean(live_ms)), 2),
            "live_p95_ms": round(float(np.percentile(live_ms, 95)), 2),
            "cache_mean_ms": round(float(np.mean(cache_ms)), 2),
            "cache_p95_ms": round(float(np.percentile(cache_ms, 95)), 2),
        }

    out_path = config.RESULTS_DIR / "api_latency.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(results, indent=2))
    return results


def main() -> int:
    measure_latency()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
