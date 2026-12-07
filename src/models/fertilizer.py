"""Fertilizer dose regression model (surrogate of agronomic deficit/efficiency rule)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

import config
from src.services.knowledge import get_crop_info, load_crop_knowledge

SLOPE_EFFICIENCY_FACTOR: dict[str, float] = {
    "gentle": 1.00,
    "moderate": 0.88,
    "steep": 0.75,
}
SLOPE_SPLITS: dict[str, int] = {"gentle": 1, "moderate": 2, "steep": 3}
BASE_UPTAKE_EFFICIENCY: float = 0.70

FERT_FEATURE_COLS = [
    "soil_N",
    "soil_P",
    "soil_K",
    "req_N",
    "req_P2O5",
    "req_K2O",
    "slope_code",
    "rain_48h_mm",
]
FERT_TARGET_COLS = ["dose_N_kg_ha", "dose_P2O5_kg_ha", "dose_K2O_kg_ha"]


def compute_rule_dose(
    req_n: float,
    req_p: float,
    req_k: float,
    soil_n: float,
    soil_p: float,
    soil_k: float,
    slope_class: str,
    rain_48h_mm: float,
) -> tuple[float, float, float]:
    """Compute N, P2O5, K2O dose (kg/ha) from deficit / slope-and-rain efficiency."""
    slope_f = SLOPE_EFFICIENCY_FACTOR.get(slope_class, 0.88)
    rain_f = 0.78 if rain_48h_mm >= 25.0 else (0.90 if rain_48h_mm >= 15.0 else 1.00)
    eff = BASE_UPTAKE_EFFICIENCY * slope_f * rain_f
    d_n = max(0.0, req_n - soil_n) / eff
    d_p = max(0.0, req_p - soil_p) / eff
    d_k = max(0.0, req_k - soil_k) / eff
    return round(d_n, 2), round(d_p, 2), round(d_k, 2)


def generate_fertilizer_dataset(n_rows: int = 20000, seed: int = config.SEED) -> pd.DataFrame:
    """Generate 20,000 synthetic rows from the explicit agronomic rule."""
    rng = np.random.default_rng(seed)
    kb = load_crop_knowledge()
    crops = sorted(kb.keys())
    slope_names = ["gentle", "moderate", "steep"]
    slope_code_map = {"gentle": 0, "moderate": 1, "steep": 2}

    chosen_crops = rng.choice(crops, size=n_rows)
    chosen_slopes = rng.choice(slope_names, size=n_rows)
    soil_n = rng.uniform(5.0, 160.0, size=n_rows)
    soil_p = rng.uniform(5.0, 160.0, size=n_rows)
    soil_k = rng.uniform(5.0, 220.0, size=n_rows)
    rain_48h = rng.exponential(scale=10.0, size=n_rows).clip(0.0, 80.0)

    records: list[dict[str, Any]] = []
    for i in range(n_rows):
        c = str(chosen_crops[i])
        sc = str(chosen_slopes[i])
        info = kb[c]
        req_n, req_p, req_k = (
            float(info["N_req_kg_ha"]),
            float(info["P2O5_req_kg_ha"]),
            float(info["K2O_req_kg_ha"]),
        )
        dn, dp, dk = compute_rule_dose(
            req_n, req_p, req_k, soil_n[i], soil_p[i], soil_k[i], sc, rain_48h[i]
        )
        records.append(
            {
                "crop": c,
                "soil_N": round(float(soil_n[i]), 2),
                "soil_P": round(float(soil_p[i]), 2),
                "soil_K": round(float(soil_k[i]), 2),
                "req_N": req_n,
                "req_P2O5": req_p,
                "req_K2O": req_k,
                "slope_class": sc,
                "slope_code": slope_code_map[sc],
                "rain_48h_mm": round(float(rain_48h[i]), 2),
                "dose_N_kg_ha": dn,
                "dose_P2O5_kg_ha": dp,
                "dose_K2O_kg_ha": dk,
            }
        )
    return pd.DataFrame(records)


def _eval_preds(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def train_and_evaluate_fertilizer() -> pd.DataFrame:
    """Train RF and XGBoost fertilizer regressors (holdout + 5-fold CV) and save best model."""
    df = generate_fertilizer_dataset()
    X = df[FERT_FEATURE_COLS].to_numpy(dtype=float)
    y = df[FERT_TARGET_COLS].to_numpy(dtype=float)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=config.SEED)

    rows: list[dict[str, Any]] = [
        {
            "model": "Agronomic_Rule_Reference",
            "holdout_mae": 0.0,
            "holdout_rmse": 0.0,
            "holdout_r2": 1.0,
            "cv5_mae_mean": 0.0,
            "cv5_rmse_mean": 0.0,
            "cv5_r2_mean": 1.0,
        }
    ]

    candidates = {
        "RandomForest": MultiOutputRegressor(
            RandomForestRegressor(n_estimators=80, max_depth=16, random_state=config.SEED, n_jobs=1)
        ),
        "XGBoost": MultiOutputRegressor(
            XGBRegressor(
                n_estimators=120,
                max_depth=6,
                learning_rate=0.1,
                tree_method="hist",
                random_state=config.SEED,
                n_jobs=1,
            )
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=config.SEED)
    best_r2 = -float("inf")
    best_name = ""
    best_model = None

    for name, reg in candidates.items():
        from sklearn.base import clone

        m_hold = clone(reg)
        m_hold.fit(X_tr, y_tr)
        h_mae, h_rmse, h_r2 = _eval_preds(y_te, m_hold.predict(X_te))

        cv_maes, cv_rmses, cv_r2s = [], [], []
        for tr_i, va_i in kf.split(X):
            m_cv = clone(reg)
            m_cv.fit(X[tr_i], y[tr_i])
            c_mae, c_rmse, c_r2 = _eval_preds(y[va_i], m_cv.predict(X[va_i]))
            cv_maes.append(c_mae)
            cv_rmses.append(c_rmse)
            cv_r2s.append(c_r2)

        rows.append(
            {
                "model": name,
                "holdout_mae": round(h_mae, 3),
                "holdout_rmse": round(h_rmse, 3),
                "holdout_r2": round(h_r2, 4),
                "cv5_mae_mean": round(float(np.mean(cv_maes)), 3),
                "cv5_rmse_mean": round(float(np.mean(cv_rmses)), 3),
                "cv5_r2_mean": round(float(np.mean(cv_r2s)), 4),
            }
        )

        if h_r2 > best_r2:
            best_r2 = h_r2
            best_name = name
            best_model = clone(reg)
            best_model.fit(X, y)

    res_df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "fertilizer_results.csv"
    res_df.to_csv(out_csv, index=False)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": best_model, "model_name": best_name, "feature_order": FERT_FEATURE_COLS},
        config.MODELS_DIR / "fertilizer_model.joblib",
    )
    print(
        f"Saved {out_csv} and models/fertilizer_model.joblib (best={best_name}, R2={best_r2:.4f})"
    )
    print(res_df.to_string(index=False))
    return res_df


@lru_cache(maxsize=1)
def _load_fertilizer_bundle() -> dict[str, Any]:
    return joblib.load(config.MODELS_DIR / "fertilizer_model.joblib")


def _extract_rain_48h(forecast: dict[str, Any] | float) -> float:
    if isinstance(forecast, (int, float)):
        return float(forecast)
    if "days" in forecast and forecast["days"]:
        return float(sum(d.get("precip_mm", 0.0) for d in forecast["days"][:2]))
    return float(forecast.get("rain_48h_mm", forecast.get("rain_24h_mm", 0.0)))


def fertilizer_advice(
    crop: str,
    N: float,
    P: float,
    K: float,
    slope_class: str,
    forecast: dict[str, Any] | float,
) -> dict[str, Any]:
    """Predict N/P2O5/K2O doses, product weights (Urea/SSP/MOP), splits, and rain delay warning."""
    info = get_crop_info(crop)
    rain_48h = _extract_rain_48h(forecast)
    slope_code = {"gentle": 0, "moderate": 1, "steep": 2}.get(slope_class, 1)

    x = np.array(
        [
            [
                float(N),
                float(P),
                float(K),
                float(info["N_req_kg_ha"]),
                float(info["P2O5_req_kg_ha"]),
                float(info["K2O_req_kg_ha"]),
                float(slope_code),
                rain_48h,
            ]
        ],
        dtype=float,
    )
    bundle = _load_fertilizer_bundle()
    pred = np.maximum(0.0, bundle["model"].predict(x)[0])
    d_n, d_p, d_k = round(float(pred[0]), 1), round(float(pred[1]), 1), round(float(pred[2]), 1)

    urea_kg = round(d_n / 0.46, 1)
    ssp_kg = round(d_p / 0.16, 1)
    mop_kg = round(d_k / 0.60, 1)

    splits = SLOPE_SPLITS.get(slope_class, 2)
    delay = rain_48h >= 25.0
    warning = (
        f"Delay fertilizer application: {rain_48h:.1f} mm rain forecast in next 48 h (high leaching risk)."
        if delay
        else f"Apply in {splits} split(s) for {slope_class} slope to reduce runoff loss."
    )

    return {
        "crop": crop,
        "dose_N_kg_ha": d_n,
        "dose_P2O5_kg_ha": d_p,
        "dose_K2O_kg_ha": d_k,
        "urea_kg_ha": urea_kg,
        "ssp_kg_ha": ssp_kg,
        "mop_kg_ha": mop_kg,
        "split_applications": splits,
        "delay_warning": delay,
        "warning_message": warning,
        "rain_48h_mm": round(rain_48h, 1),
    }


def main() -> int:
    train_and_evaluate_fertilizer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
