"""Crop recommendation service with input validation and live/synthetic 7-day weather support."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

import config
from src.data.preprocess import PHYSICAL_LIMITS, add_encoded_terrain_cols, get_feature_columns
from src.models.bilstm_stack import (
    TERRAIN_BRANCH_COLS,
    TerrainBiLSTMNet,
    build_synthetic_weather_windows,
)

REQUIRED_INPUT_KEYS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
    "elevation_m",
    "slope_deg",
]


@lru_cache(maxsize=1)
def _load_crop_bundle() -> tuple[dict[str, Any], TerrainBiLSTMNet | None]:
    bundle = joblib.load(config.MODELS_DIR / "crop_recommender.joblib")
    pt_path = config.MODELS_DIR / "crop_bilstm.pt"
    bilstm = None
    if pt_path.exists():
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        bilstm = TerrainBiLSTMNet(
            tab_dim=ckpt["tab_dim"],
            num_classes=ckpt["num_classes"],
            num_layers=ckpt["num_layers"],
            units=ckpt["units"],
            dropout=ckpt["dropout"],
        )
        bilstm.load_state_dict(ckpt["state_dict"])
        bilstm.eval()
    return bundle, bilstm


def validate_crop_features(features: dict[str, Any]) -> dict[str, float]:
    """Validate required crop features against physical limits."""
    cleaned: dict[str, float] = {}
    for key in REQUIRED_INPUT_KEYS:
        if key not in features or features[key] is None:
            raise ValueError(f"Missing required feature: '{key}'")
        try:
            val = float(features[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{key}' must be numeric, got {features[key]!r}") from exc
        if np.isnan(val) or np.isinf(val):
            raise ValueError(f"Feature '{key}' must be finite.")
        low, high = PHYSICAL_LIMITS[key]
        if not (low <= val <= high):
            raise ValueError(f"Feature '{key}'={val} is outside physical limits [{low}, {high}].")
        cleaned[key] = val
    return cleaned


def recommend_crop(features: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
    """Return top-k crop recommendations [{crop, probability, weather_window_source}]."""
    cleaned = validate_crop_features(features)
    bundle, bilstm = _load_crop_bundle()

    row_df = pd.DataFrame([cleaned])
    row_df = add_encoded_terrain_cols(row_df)
    feat_cols = bundle.get("feature_order", get_feature_columns("terrain"))
    X_tab = row_df[feat_cols].to_numpy(dtype=float)

    live_window = features.get("weather_window")
    if live_window is not None:
        seq = np.asarray(live_window, dtype=np.float32)
        if seq.shape != (7, 3):
            raise ValueError(f"weather_window must have shape (7, 3), got {seq.shape}")
        seq = seq[None, :, :]
        window_source = "live_7day"
    else:
        seq = build_synthetic_weather_windows(row_df, seed=config.SEED)
        window_source = "synthetic_7day"

    if bundle["model_kind"] == "bilstm_stack" and bilstm is not None:
        seq_s = (
            bundle["seq_scaler"].transform(seq.reshape(-1, 3)).reshape(1, 7, 3).astype(np.float32)
        )
        tab_b = (
            bundle["tab_scaler"]
            .transform(row_df[TERRAIN_BRANCH_COLS].to_numpy(dtype=float))
            .astype(np.float32)
        )
        with torch.no_grad():
            bilstm_probs = torch.softmax(
                bilstm(torch.from_numpy(seq_s), torch.from_numpy(tab_b)), dim=1
            ).numpy()
        X_meta = np.hstack([X_tab, bilstm_probs])
        X_in = bundle["scaler"].transform(X_meta)
    else:
        X_in = bundle["scaler"].transform(X_tab)

    probs = bundle["model"].predict_proba(X_in)[0]
    le = bundle["label_encoder"]
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [
        {
            "crop": str(le.classes_[i]),
            "probability": round(float(probs[i]), 4),
            "weather_window_source": window_source,
        }
        for i in top_idx
    ]
