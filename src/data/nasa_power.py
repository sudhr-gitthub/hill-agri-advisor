"""Download and clean 2015-2024 daily climate history from NASA POWER."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config
from src.data.locations import load_locations


def download_location_nasa_power(
    loc: dict,
    start: str = "20150101",
    end: str = "20241231",
    out_dir: Path = config.NASA_POWER_DIR,
) -> tuple[pd.DataFrame, dict]:
    """Fetch (or load cached) NASA POWER daily climate data for one location."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{loc['id']}.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["date"])
        print(f"[CACHED] {loc['id']} -> {csv_path}")
        quality = compute_quality_row(
            loc["id"], df, raw_missing=int(df.get("was_long_gap", pd.Series(dtype=bool)).sum())
        )
        return df, quality

    params = {
        "parameters": ",".join(config.NASA_POWER_PARAMS),
        "community": "AG",
        "longitude": loc["lon"],
        "latitude": loc["lat"],
        "start": start,
        "end": end,
        "format": "JSON",
    }
    resp = requests.get(config.NASA_POWER_URL, params=params, timeout=90)
    resp.raise_for_status()
    payload = resp.json()
    param_data = payload["properties"]["parameter"]

    dates = sorted(next(iter(param_data.values())).keys())
    rows: dict[str, list] = {"date": pd.to_datetime(dates, format="%Y%m%d")}
    for p in config.NASA_POWER_PARAMS:
        rows[p] = [param_data[p][d] for d in dates]

    df = pd.DataFrame(rows)
    # Replace -999 sentinel values with NaN
    for p in config.NASA_POWER_PARAMS:
        df[p] = df[p].replace(-999.0, np.nan).replace(-999, np.nan)
        df.loc[df[p] <= -990.0, p] = np.nan

    raw_missing = int(df[config.NASA_POWER_PARAMS].isna().sum().sum())

    # Interpolate gaps up to 3 consecutive days; flag longer gaps
    df["was_long_gap"] = False
    for p in config.NASA_POWER_PARAMS:
        is_na = df[p].isna()
        if is_na.any():
            # Identify runs of NaN longer than 3
            groups = (is_na != is_na.shift()).cumsum()
            run_lengths = is_na.groupby(groups).transform("sum")
            long_mask = is_na & (run_lengths > 3)
            df.loc[long_mask, "was_long_gap"] = True
            df[p] = df[p].interpolate(method="linear", limit=3, limit_area="inside")

    df.to_csv(csv_path, index=False)
    print(f"[OK] Saved {loc['id']} ({len(df)} rows) -> {csv_path}")
    quality = compute_quality_row(loc["id"], df, raw_missing=raw_missing)
    return df, quality


def compute_quality_row(location_id: str, df: pd.DataFrame, raw_missing: int) -> dict:
    """Summarize data quality for a location's NASA POWER series."""
    remaining_na = int(df[config.NASA_POWER_PARAMS].isna().sum().sum())
    long_gap_days = int(df["was_long_gap"].sum()) if "was_long_gap" in df.columns else 0
    return {
        "location_id": location_id,
        "total_days": int(len(df)),
        "start_date": str(pd.to_datetime(df["date"]).min().date()),
        "end_date": str(pd.to_datetime(df["date"]).max().date()),
        "raw_missing_cells": raw_missing,
        "interpolated_cells": max(0, raw_missing - remaining_na),
        "remaining_missing_cells": remaining_na,
        "long_gap_days_flagged": long_gap_days,
    }


def download_all_locations() -> pd.DataFrame:
    """Download NASA POWER data for all locations in locations.json and save quality CSV."""
    locations = load_locations()
    quality_rows: list[dict] = []
    for loc in locations:
        _, q = download_location_nasa_power(loc)
        quality_rows.append(q)

    quality_df = pd.DataFrame(quality_rows)
    config.NASA_QUALITY_CSV.parent.mkdir(parents=True, exist_ok=True)
    quality_df.to_csv(config.NASA_QUALITY_CSV, index=False)
    print(f"Saved quality summary -> {config.NASA_QUALITY_CSV}")
    return quality_df


def main() -> int:
    q_df = download_all_locations()
    print(q_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
