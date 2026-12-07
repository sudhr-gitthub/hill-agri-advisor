"""Preprocessing utilities: physical range checks, encoding, and fold-safe scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config
from src.data.terrain import ELEVATION_BANDS, classify_elevation, classify_slope

PHYSICAL_LIMITS: dict[str, tuple[float, float]] = {
    "N": (0.0, 500.0),
    "P": (0.0, 500.0),
    "K": (0.0, 500.0),
    "temperature": (-10.0, 55.0),
    "humidity": (0.0, 100.0),
    "ph": (3.0, 10.0),
    "rainfall": (0.0, 5000.0),
    "elevation_m": (0.0, 6000.0),
    "slope_deg": (0.0, 90.0),
}

SLOPE_CLASS_MAP: dict[str, int] = {"gentle": 0, "moderate": 1, "steep": 2}
ELEVATION_BAND_MAP: dict[str, int] = {band: idx for idx, band in enumerate(ELEVATION_BANDS)}

BASE_FEATURES: list[str] = list(config.SOIL_AND_CLIMATE_COLS)
TERRAIN_FEATURES: list[str] = BASE_FEATURES + [
    "elevation_m",
    "slope_deg",
    "slope_class_code",
    "elevation_band_code",
]


def clean_physical_limits(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows outside physical limits and report how many rows were affected."""
    mask = pd.Series(True, index=df.index)
    for col, (low, high) in PHYSICAL_LIMITS.items():
        if col in df.columns:
            mask &= df[col].between(low, high, inclusive="both")
    affected = int((~mask).sum())
    cleaned = df.loc[mask].reset_index(drop=True)
    return cleaned, affected


def add_encoded_terrain_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure slope_class_code and elevation_band_code exist on df."""
    out = df.copy()
    if "slope_class" not in out.columns and "slope_deg" in out.columns:
        out["slope_class"] = out["slope_deg"].apply(classify_slope)
    if "elevation_band" not in out.columns and "elevation_m" in out.columns:
        out["elevation_band"] = out["elevation_m"].apply(classify_elevation)
    out["slope_class_code"] = out["slope_class"].map(SLOPE_CLASS_MAP).fillna(1).astype(int)
    out["elevation_band_code"] = out["elevation_band"].map(ELEVATION_BAND_MAP).fillna(1).astype(int)
    return out


def load_crop_hill_dataset(path: Path = config.CROP_HILL_CSV) -> tuple[pd.DataFrame, int]:
    """Load crop_hill_dataset.csv, apply physical limits, and add terrain codes."""
    df = pd.read_csv(path)
    df, affected = clean_physical_limits(df)
    df = add_encoded_terrain_cols(df)
    return df, affected


def get_feature_columns(feature_set: str) -> list[str]:
    """Return ordered feature column names for 'base' or 'terrain'."""
    if feature_set == "base":
        return list(BASE_FEATURES)
    if feature_set == "terrain":
        return list(TERRAIN_FEATURES)
    raise ValueError(f"Unknown feature_set: {feature_set}")


def encode_labels(labels: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
    """Label-encode crop names."""
    le = LabelEncoder()
    y = le.fit_transform(labels.astype(str))
    return y, le


def fit_scale_fold(
    X_train: np.ndarray, X_val: np.ndarray
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on training fold only and transform train and val."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    return X_train_s, X_val_s, scaler


def main() -> int:
    df, affected = load_crop_hill_dataset()
    print(f"Loaded {len(df)} rows (dropped {affected} out-of-range rows).")
    print(f"Base features ({len(BASE_FEATURES)}): {BASE_FEATURES}")
    print(f"Terrain features ({len(TERRAIN_FEATURES)}): {TERRAIN_FEATURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
