"""SHAP global summaries, local explanations, Chart.js export, and sanity checks."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import config
from src.data.preprocess import (
    add_encoded_terrain_cols,
    get_feature_columns,
    load_crop_hill_dataset,
)
from src.explain.plain_words import FRIENDLY_FEATURES, explain_factors_in_plain_words
from src.models.fertilizer import FERT_FEATURE_COLS, generate_fertilizer_dataset


def extract_class_shap_values(shap_vals: Any, class_idx: int) -> np.ndarray:
    """Handle SHAP output shapes across versions (list per class, 3-D array, or 2-D array)."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[class_idx], dtype=float)
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, class_idx]
    return arr


def extract_class_base_value(expected_val: Any, class_idx: int) -> float:
    """Extract scalar base value for class_idx across SHAP versions."""
    arr = np.asarray(expected_val, dtype=float).ravel()
    if len(arr) == 1:
        return float(arr[0])
    return float(arr[class_idx])


@lru_cache(maxsize=1)
def _get_crop_explainer():
    bundle = joblib.load(config.MODELS_DIR / "crop_recommender.joblib")
    explainer = shap.TreeExplainer(bundle["model"])
    return bundle, explainer


@lru_cache(maxsize=1)
def _get_fert_explainer():
    bundle = joblib.load(config.MODELS_DIR / "fertilizer_model.joblib")
    # MultiOutputRegressor: explain estimator 0 (Nitrogen dose)
    explainer = shap.TreeExplainer(bundle["model"].estimators_[0])
    return bundle, explainer


def explain_crop_local(
    features: dict[str, Any], target_crop: str, top_k: int = 5
) -> dict[str, Any]:
    """Compute local SHAP explanation + plain-language sentences + Chart.js data."""
    bundle, explainer = _get_crop_explainer()
    le = bundle["label_encoder"]
    class_idx = int(np.where(le.classes_ == target_crop)[0][0])

    row_df = add_encoded_terrain_cols(pd.DataFrame([features]))
    feat_cols = bundle.get("feature_order", get_feature_columns("terrain"))
    X_raw = row_df[feat_cols].to_numpy(dtype=float)
    X_in = bundle["scaler"].transform(X_raw)

    shap_vals = explainer.shap_values(X_in)
    sv = extract_class_shap_values(shap_vals, class_idx)[0]

    # If stacked model, group Bi-LSTM prob columns into one factor
    n_tab = len(get_feature_columns("terrain"))
    if len(sv) > n_tab:
        tab_sv = sv[:n_tab]
        weather_sv = float(np.sum(sv[n_tab:]))
        names = list(get_feature_columns("terrain")) + ["weather_pattern_last_week"]
        vals = list(X_raw[0, :n_tab]) + [float(features.get("rainfall", 0.0))]
        sv_vec = np.append(tab_sv, weather_sv)
    else:
        names = feat_cols
        vals = list(X_raw[0])
        sv_vec = sv

    top_idx = np.argsort(np.abs(sv_vec))[::-1][:top_k]
    factors: list[dict[str, Any]] = []
    for i in top_idx:
        fname = names[i]
        friendly, unit = FRIENDLY_FEATURES.get(fname, (fname, ""))
        factors.append(
            {
                "feature": fname,
                "friendly_name": friendly,
                "unit": unit,
                "value": round(float(vals[i]), 2),
                "shap_value": round(float(sv_vec[i]), 4),
                "direction": "up" if sv_vec[i] >= 0 else "down",
            }
        )

    sentences = explain_factors_in_plain_words(factors, target_crop)
    chartjs = {
        "labels": [f["friendly_name"].title() for f in factors],
        "values": [f["shap_value"] for f in factors],
    }
    return {"crop": target_crop, "factors": factors, "sentences": sentences, "chartjs": chartjs}


def verify_shap_additivity(
    actual_probs: np.ndarray,
    reconstructed_probs: np.ndarray,
    tol: float = 1e-4,
) -> float:
    """Verify SHAP additivity (base + sum(shap) == model output) within tol; raise on failure."""
    max_diff = float(np.max(np.abs(actual_probs - reconstructed_probs)))
    if max_diff > tol:
        raise AssertionError(
            f"SHAP additivity check failed: max_abs_diff={max_diff:.6e} exceeds tol={tol:.1e}"
        )
    return max_diff


def generate_global_shap_plots_and_sanity(tol: float = 1e-4) -> pd.DataFrame:
    """Save global SHAP summary plots for crop & fertilizer models and 50-row sanity check."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bundle, explainer = _get_crop_explainer()
    df, _ = load_crop_hill_dataset()
    feat_cols = bundle.get("feature_order", get_feature_columns("terrain"))

    sample_df = df.sample(n=150, random_state=config.SEED).reset_index(drop=True)
    X_raw = sample_df[feat_cols].to_numpy(dtype=float)
    X_in = bundle["scaler"].transform(X_raw)
    shap_vals = explainer.shap_values(X_in)

    # Global crop importance: mean |SHAP| across samples and classes
    if isinstance(shap_vals, list):
        mean_abs = np.mean([np.abs(s) for s in shap_vals], axis=(0, 1))
    else:
        arr = np.asarray(shap_vals, dtype=float)
        mean_abs = np.abs(arr).mean(axis=(0, 2) if arr.ndim == 3 else 0)

    order = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feat_cols[i] for i in order], mean_abs[order], color="#3B7A57")
    ax.set_title("Global SHAP Feature Importance (Crop Recommender)")
    ax.set_xlabel("Mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "shap_crop_global.png", dpi=150)
    plt.close(fig)

    # Sanity check on 50 rows: base + sum(shap) == model.predict_proba
    sanity_rows: list[dict] = []
    probs = bundle["model"].predict_proba(X_in[:50])
    preds = probs.argmax(axis=1)
    for r in range(50):
        c_idx = int(preds[r])
        sv_r = extract_class_shap_values(shap_vals, c_idx)[r]
        base_r = extract_class_base_value(explainer.expected_value, c_idx)
        recon = float(base_r + np.sum(sv_r))
        actual = float(probs[r, c_idx])
        sanity_rows.append(
            {
                "row_idx": r,
                "pred_class": str(bundle["label_encoder"].classes_[c_idx]),
                "model_prob": actual,
                "shap_reconstructed": recon,
                "abs_diff": abs(actual - recon),
            }
        )
    sanity_df = pd.DataFrame(sanity_rows)
    sanity_csv = config.RESULTS_DIR / "shap_sanity.csv"
    sanity_df.to_csv(sanity_csv, index=False)
    max_diff = verify_shap_additivity(
        sanity_df["model_prob"].to_numpy(dtype=float),
        sanity_df["shap_reconstructed"].to_numpy(dtype=float),
        tol=tol,
    )

    # Global fertilizer SHAP plot (Nitrogen regressor)
    fert_bundle, fert_exp = _get_fert_explainer()
    fert_df = generate_fertilizer_dataset(n_rows=300, seed=config.SEED)
    X_f = fert_df[FERT_FEATURE_COLS].to_numpy(dtype=float)
    f_sv = np.asarray(fert_exp.shap_values(X_f), dtype=float)
    f_mean_abs = np.abs(f_sv).mean(axis=0)
    f_order = np.argsort(f_mean_abs)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.barh([FERT_FEATURE_COLS[i] for i in f_order], f_mean_abs[f_order], color="#1F4E79")
    ax2.set_title("Global SHAP Feature Importance (Fertilizer N Regressor)")
    ax2.set_xlabel("Mean |SHAP value| (kg N/ha)")
    fig2.tight_layout()
    fig2.savefig(config.FIGURES_DIR / "shap_fert_global.png", dpi=150)
    plt.close(fig2)

    print(f"Saved global SHAP plots and {sanity_csv} (max_abs_diff={max_diff:.3e}, tol={tol:.1e})")
    return sanity_df


def main() -> int:
    generate_global_shap_plots_and_sanity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
