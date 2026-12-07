"""Generate synthetic hill-crop rows and add terrain features to the crop dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

import config
from src.data.terrain import classify_elevation, classify_slope

# Wide, overlapping altitude (m) and slope (deg) ranges for Kaggle crops from agronomy literature
KAGGLE_TERRAIN_RANGES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "rice": ((0.0, 1200.0), (0.0, 6.0)),
    "maize": ((0.0, 1800.0), (1.0, 14.0)),
    "chickpea": ((50.0, 1200.0), (0.0, 9.0)),
    "kidneybeans": ((400.0, 2000.0), (4.0, 18.0)),
    "pigeonpeas": ((50.0, 1400.0), (1.0, 12.0)),
    "mothbeans": ((0.0, 900.0), (0.0, 8.0)),
    "mungbean": ((0.0, 1000.0), (0.0, 8.0)),
    "blackgram": ((0.0, 1100.0), (0.0, 9.0)),
    "lentil": ((50.0, 1500.0), (1.0, 12.0)),
    "pomegranate": ((100.0, 1500.0), (2.0, 14.0)),
    "banana": ((0.0, 1000.0), (0.0, 10.0)),
    "mango": ((0.0, 1100.0), (0.0, 10.0)),
    "grapes": ((100.0, 1400.0), (2.0, 14.0)),
    "watermelon": ((0.0, 700.0), (0.0, 5.0)),
    "muskmelon": ((0.0, 700.0), (0.0, 5.0)),
    "apple": ((1200.0, 2600.0), (6.0, 22.0)),
    "orange": ((100.0, 1500.0), (2.0, 15.0)),
    "papaya": ((0.0, 900.0), (0.0, 8.0)),
    "coconut": ((0.0, 600.0), (0.0, 8.0)),
    "cotton": ((0.0, 800.0), (0.0, 6.0)),
    "jute": ((0.0, 500.0), (0.0, 4.0)),
    "coffee": ((600.0, 1600.0), (6.0, 22.0)),
}


def _sample_truncnorm(
    rng: np.random.Generator,
    low: float,
    high: float,
    size: int,
) -> np.ndarray:
    """Sample from a truncated normal distribution on [low, high]."""
    loc = 0.5 * (low + high)
    scale = max(1e-6, (high - low) / 4.0)
    a, b = (low - loc) / scale, (high - loc) / scale
    return truncnorm.rvs(a, b, loc=loc, scale=scale, size=size, random_state=rng)


def build_crop_hill_dataset(
    raw_csv: Path = config.CROP_RAW_CSV,
    ranges_json: Path = config.HILL_CROP_RANGES_JSON,
    out_csv: Path = config.CROP_HILL_CSV,
    rows_per_hill_crop: int = 150,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Combine Kaggle crop dataset with synthetic hill-crop rows and terrain columns."""
    rng = np.random.default_rng(seed)

    kaggle_df = pd.read_csv(raw_csv)
    kaggle_df[config.SOURCE_COL] = "kaggle"

    elev_vals = np.zeros(len(kaggle_df), dtype=float)
    slope_vals = np.zeros(len(kaggle_df), dtype=float)
    for crop, idx in kaggle_df.groupby("label").groups.items():
        elev_range, slope_range = KAGGLE_TERRAIN_RANGES.get(str(crop), ((0.0, 1000.0), (0.0, 10.0)))
        n = len(idx)
        elev_vals[list(idx)] = np.round(_sample_truncnorm(rng, elev_range[0], elev_range[1], n), 1)
        slope_vals[list(idx)] = np.round(
            _sample_truncnorm(rng, slope_range[0], slope_range[1], n), 2
        )

    kaggle_df["elevation_m"] = elev_vals
    kaggle_df["slope_deg"] = slope_vals

    # Generate synthetic hill-crop rows
    hill_ranges = json.loads(ranges_json.read_text(encoding="utf-8"))
    synth_frames: list[pd.DataFrame] = []
    for crop_name, spec in hill_ranges.items():
        row_data: dict[str, np.ndarray | list[str]] = {}
        for col in ["N", "P", "K"]:
            low, high = spec[col]
            row_data[col] = np.round(_sample_truncnorm(rng, low, high, rows_per_hill_crop)).astype(
                int
            )
        for col in ["temperature", "humidity", "ph", "rainfall"]:
            low, high = spec[col]
            row_data[col] = np.round(_sample_truncnorm(rng, low, high, rows_per_hill_crop), 2)
        row_data["label"] = [crop_name] * rows_per_hill_crop
        row_data[config.SOURCE_COL] = ["synthetic_hill"] * rows_per_hill_crop
        row_data["elevation_m"] = np.round(
            _sample_truncnorm(
                rng, spec["elevation_m"][0], spec["elevation_m"][1], rows_per_hill_crop
            ),
            1,
        )
        row_data["slope_deg"] = np.round(
            _sample_truncnorm(rng, spec["slope_deg"][0], spec["slope_deg"][1], rows_per_hill_crop),
            2,
        )
        synth_frames.append(pd.DataFrame(row_data))

    combined = pd.concat([kaggle_df, *synth_frames], ignore_index=True)
    combined["slope_class"] = combined["slope_deg"].apply(classify_slope)
    combined["elevation_band"] = combined["elevation_m"].apply(classify_elevation)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} with shape={combined.shape}, crops={combined['label'].nunique()}")
    return combined


def main() -> int:
    df = build_crop_hill_dataset()
    print(df[config.SOURCE_COL].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
