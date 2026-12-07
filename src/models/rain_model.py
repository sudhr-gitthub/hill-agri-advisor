"""Rain-tomorrow binary classifier trained on 2015-2022 NASA POWER hill-location history."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config
from src.data.locations import load_locations

RAIN_THRESHOLD_MM = 2.5

RAIN_FEATURE_COLS = [
    "T2M",
    "RH2M",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
    "PRECTOTCORR_lag1",
    "PRECTOTCORR_lag2",
    "PRECTOTCORR_lag3",
    "RH2M_lag1",
    "RH2M_lag2",
    "RH2M_lag3",
    "T2M_lag1",
    "T2M_lag2",
    "T2M_lag3",
    "month",
    "elevation_m",
]


def build_rain_dataset() -> pd.DataFrame:
    """Build supervised rain-tomorrow table from hill locations in NASA POWER."""
    hill_locs = [loc for loc in load_locations() if loc["type"] == "hill"]
    frames: list[pd.DataFrame] = []
    for loc in hill_locs:
        df = pd.read_csv(config.NASA_POWER_DIR / f"{loc['id']}.csv", parse_dates=["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
        df["elevation_m"] = float(loc["elevation_m"])
        for col in ["PRECTOTCORR", "RH2M", "T2M"]:
            for lag in [1, 2, 3]:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)
        df["rain_tomorrow"] = (df["PRECTOTCORR"].shift(-1) >= RAIN_THRESHOLD_MM).astype(int)
        df = df.dropna(subset=RAIN_FEATURE_COLS + ["rain_tomorrow"]).iloc[:-1].copy()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def train_and_evaluate_rain_models() -> pd.DataFrame:
    """Train on 2015-2022, evaluate on 2023-2024 against persistence baseline."""
    df = build_rain_dataset()
    train_df = df[df["year"] <= 2022].reset_index(drop=True)
    test_df = df[df["year"] >= 2023].reset_index(drop=True)

    X_train = train_df[RAIN_FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df["rain_tomorrow"].to_numpy(dtype=int)
    X_test = test_df[RAIN_FEATURE_COLS].to_numpy(dtype=float)
    y_test = test_df["rain_tomorrow"].to_numpy(dtype=int)

    rows: list[dict] = []

    # Persistence baseline: tomorrow = today >= 2.5 mm
    pers_pred = (test_df["PRECTOTCORR"].to_numpy(dtype=float) >= RAIN_THRESHOLD_MM).astype(int)
    rows.append(
        {
            "model": "Persistence",
            "accuracy": round(float(accuracy_score(y_test, pers_pred)), 4),
            "f1": round(float(f1_score(y_test, pers_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, pers_pred)), 4),
        }
    )

    models: dict[str, Any] = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=config.SEED)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=12, random_state=config.SEED, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            tree_method="hist",
            eval_metric="logloss",
            random_state=config.SEED,
            n_jobs=1,
        ),
    }

    best_auc = -1.0
    best_name = ""
    best_model = None

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        auc = float(roc_auc_score(y_test, probs))
        rows.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "roc_auc": round(auc, 4),
            }
        )
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = clf

    res_df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "rain_model.csv"
    res_df.to_csv(out_csv, index=False)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": best_model, "model_name": best_name, "feature_order": RAIN_FEATURE_COLS},
        config.MODELS_DIR / "rain_model.joblib",
    )
    print(f"Saved {out_csv} and models/rain_model.joblib (best={best_name}, AUC={best_auc:.4f})")
    print(res_df.to_string(index=False))
    return res_df


@lru_cache(maxsize=1)
def load_rain_model() -> dict[str, Any]:
    """Load saved backup rain-tomorrow classifier."""
    return joblib.load(config.MODELS_DIR / "rain_model.joblib")


def predict_rain_tomorrow(features: dict[str, float]) -> dict[str, Any]:
    """Predict probability of rain >= 2.5 mm tomorrow from today's + lag features."""
    bundle = load_rain_model()
    x = np.array([[float(features.get(col, 0.0)) for col in bundle["feature_order"]]], dtype=float)
    prob = float(bundle["model"].predict_proba(x)[0, 1])
    return {
        "rain_tomorrow": bool(prob >= 0.5),
        "rain_probability": round(prob, 4),
        "model_name": bundle["model_name"],
    }


def main() -> int:
    train_and_evaluate_rain_models()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
