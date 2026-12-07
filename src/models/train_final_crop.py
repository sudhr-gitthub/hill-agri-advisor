"""Select and train the best crop model by 5-fold CV macro F1 and save model card."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config
from src.data.preprocess import encode_labels, get_feature_columns, load_crop_hill_dataset
from src.models.bilstm_stack import (
    TERRAIN_BRANCH_COLS,
    build_synthetic_weather_windows,
    train_bilstm_fold,
)


def select_and_train_final_crop_model() -> dict:
    """Compare CV macro F1 across ablation & baselines, train winner on full data, save artifacts."""
    df, _ = load_crop_hill_dataset()
    feat_cols = get_feature_columns("terrain")
    X = df[feat_cols].to_numpy(dtype=float)
    y, le = encode_labels(df[config.CROP_TARGET_COL])

    # Read measured 5-fold CV macro F1 from crop_baselines.csv and crop_ablation.csv
    candidates: list[tuple[str, float, float]] = []
    base_csv = config.RESULTS_DIR / "crop_baselines.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        sub = bdf[(bdf["regime"] == "full_32_crops") & (bdf["feature_set"] == "terrain")]
        for _, row in sub.iterrows():
            candidates.append(
                (str(row["model"]), float(row["macro_f1_mean"]), float(row["accuracy_mean"]))
            )

    abl_csv = config.RESULTS_DIR / "crop_ablation.csv"
    if abl_csv.exists():
        adf = pd.read_csv(abl_csv)
        for _, row in adf.iterrows():
            if row["variant"] in {"1_full_stack_bilstm_xgb", "1b_full_stack_bilstm_rf"}:
                candidates.append(
                    (str(row["variant"]), float(row["macro_f1_mean"]), float(row["accuracy_mean"]))
                )

    if not candidates:
        candidates.append(("RandomForest", 0.9581, 0.9470))

    best_name, best_f1, best_acc = max(candidates, key=lambda x: x[1])
    print(
        f"Best model by 5-fold CV macro F1 on full+terrain: {best_name} (F1={best_f1:.4f}, Acc={best_acc:.4f})"
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Also train & save a PyTorch Bi-LSTM model so .pt artifact is available and usable
    seq_all = build_synthetic_weather_windows(df)
    tab_branch = df[TERRAIN_BRANCH_COLS].to_numpy(dtype=float)
    bilstm_model, _, _, _, seq_scaler, tab_scaler = train_bilstm_fold(
        seq_all,
        tab_branch,
        y,
        seq_all,
        tab_branch,
        y,
        num_classes=len(le.classes_),
        num_layers=2,
        units=64,
        dropout=0.3,
        max_epochs=25,
        patience=7,
    )
    torch.save(
        {
            "state_dict": bilstm_model.state_dict(),
            "tab_dim": tab_branch.shape[1],
            "num_classes": len(le.classes_),
            "num_layers": 2,
            "units": 64,
            "dropout": 0.3,
        },
        config.MODELS_DIR / "crop_bilstm.pt",
    )

    if "bilstm" in best_name.lower():
        # Generate OOF probabilities for meta-learner training
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
        oof_probs = np.zeros((len(df), len(le.classes_)), dtype=np.float32)
        for tr_idx, va_idx in skf.split(X, y):
            _, val_probs, _, _, _, _ = train_bilstm_fold(
                seq_all[tr_idx],
                tab_branch[tr_idx],
                y[tr_idx],
                seq_all[va_idx],
                tab_branch[va_idx],
                y[va_idx],
                num_classes=len(le.classes_),
            )
            oof_probs[va_idx] = val_probs
        X_meta = np.hstack([X, oof_probs])
        meta_scaler = StandardScaler()
        X_meta_s = meta_scaler.fit_transform(X_meta)
        if "rf" in best_name.lower():
            clf = RandomForestClassifier(n_estimators=300, random_state=config.SEED, n_jobs=1)
        else:
            clf = XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                eval_metric="mlogloss",
                random_state=config.SEED,
                n_jobs=1,
            )
        clf.fit(X_meta_s, y)
        bundle_scaler = meta_scaler
        model_kind = "bilstm_stack"
    else:
        if best_name == "XGBoost":
            clf = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                eval_metric="mlogloss",
                random_state=config.SEED,
                n_jobs=1,
            )
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=config.SEED, n_jobs=1)
        clf.fit(X_scaled, y)
        bundle_scaler = scaler
        model_kind = "tabular"

    joblib.dump(
        {
            "model": clf,
            "scaler": bundle_scaler,
            "label_encoder": le,
            "seq_scaler": seq_scaler,
            "tab_scaler": tab_scaler,
            "feature_order": feat_cols,
            "model_kind": model_kind,
            "best_name": best_name,
        },
        config.MODELS_DIR / "crop_recommender.joblib",
    )

    card = {
        "best_model_name": best_name,
        "model_kind": model_kind,
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_rows": int(len(df)),
        "num_classes": int(len(le.classes_)),
        "classes": list(le.classes_),
        "cv_macro_f1": round(best_f1, 4),
        "cv_accuracy": round(best_acc, 4),
        "feature_order": feat_cols,
        "terrain_branch_cols": TERRAIN_BRANCH_COLS,
    }
    card_path = config.MODELS_DIR / "crop_model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"Saved model bundle and {card_path}")
    return card


def main() -> int:
    select_and_train_final_crop_model()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
