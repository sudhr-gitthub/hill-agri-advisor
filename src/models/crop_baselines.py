"""Baseline ML crop recommendation models, CV evaluation, and hyperparameter tuning."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config
from src.data.preprocess import (
    encode_labels,
    fit_scale_fold,
    get_feature_columns,
    load_crop_hill_dataset,
)


def _make_models(num_classes: int) -> dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=config.SEED),
        "DecisionTree": DecisionTreeClassifier(random_state=config.SEED),
        "NaiveBayes": GaussianNB(),
        "SVM": SVC(kernel="rbf", random_state=config.SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=config.SEED, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="mlogloss",
            random_state=config.SEED,
            n_jobs=1,
        ),
    }


def evaluate_regime(df: pd.DataFrame, regime_name: str, feature_set: str) -> list[dict]:
    """Run 5-fold stratified CV for all 6 baseline models on a given subset/feature_set."""
    feat_cols = get_feature_columns(feature_set)
    X = df[feat_cols].to_numpy(dtype=float)
    y, le = encode_labels(df[config.CROP_TARGET_COL])
    num_classes = len(le.classes_)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    models = _make_models(num_classes)
    rows: list[dict] = []

    for model_name, base_est in models.items():
        accs, precs, recs, f1s = [], [], [], []
        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_va, _ = fit_scale_fold(X[train_idx], X[val_idx])
            y_tr, y_va = y[train_idx], y[val_idx]

            # Fresh clone per fold
            from sklearn.base import clone

            est = clone(base_est)
            est.fit(X_tr, y_tr)
            preds = est.predict(X_va)

            accs.append(accuracy_score(y_va, preds))
            precs.append(precision_score(y_va, preds, average="macro", zero_division=0))
            recs.append(recall_score(y_va, preds, average="macro", zero_division=0))
            f1s.append(f1_score(y_va, preds, average="macro", zero_division=0))

        rows.append(
            {
                "regime": regime_name,
                "feature_set": feature_set,
                "n_samples": len(df),
                "n_crops": num_classes,
                "model": model_name,
                "accuracy_mean": round(float(np.mean(accs)), 4),
                "accuracy_std": round(float(np.std(accs)), 4),
                "precision_mean": round(float(np.mean(precs)), 4),
                "precision_std": round(float(np.std(precs)), 4),
                "recall_mean": round(float(np.mean(recs)), 4),
                "recall_std": round(float(np.std(recs)), 4),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s)), 4),
            }
        )
    return rows


def tune_rf_and_xgb(df: pd.DataFrame) -> tuple[pd.DataFrame, object, str]:
    """Run RandomizedSearchCV (20 iterations) for RF and XGBoost on full+terrain."""
    feat_cols = get_feature_columns("terrain")
    X = df[feat_cols].to_numpy(dtype=float)
    y, le = encode_labels(df[config.CROP_TARGET_COL])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)

    skf_tune = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.SEED)

    rf_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(random_state=config.SEED, n_jobs=1)),
        ]
    )
    rf_dist = {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [None, 10, 15, 20],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe,
        rf_dist,
        n_iter=20,
        scoring="f1_macro",
        cv=skf_tune,
        random_state=config.SEED,
        n_jobs=1,
    )
    rf_search.fit(X, y)
    print(f"RF tuning done: best F1={rf_search.best_score_:.4f}", flush=True)

    xgb_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                XGBClassifier(
                    tree_method="hist", eval_metric="mlogloss", random_state=config.SEED, n_jobs=1
                ),
            ),
        ]
    )
    xgb_dist = {
        "clf__n_estimators": [40, 60, 80],
        "clf__max_depth": [3, 4, 5],
        "clf__learning_rate": [0.05, 0.1, 0.2],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.8, 1.0],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        xgb_dist,
        n_iter=20,
        scoring="f1_macro",
        cv=skf_tune,
        random_state=config.SEED,
        n_jobs=1,
    )
    xgb_search.fit(X, y)
    print(f"XGB tuning done: best F1={xgb_search.best_score_:.4f}", flush=True)

    tuning_rows = [
        {
            "model": "RandomForest",
            "best_macro_f1": round(float(rf_search.best_score_), 4),
            "best_params": str(rf_search.best_params_),
        },
        {
            "model": "XGBoost",
            "best_macro_f1": round(float(xgb_search.best_score_), 4),
            "best_params": str(xgb_search.best_params_),
        },
    ]
    tuning_df = pd.DataFrame(tuning_rows)
    if xgb_search.best_score_ >= rf_search.best_score_:
        return tuning_df, xgb_search.best_estimator_, "XGBoost"
    return tuning_df, rf_search.best_estimator_, "RandomForest"


def save_confusion_matrix(
    df: pd.DataFrame, estimator: object, model_name: str, out_path: Path
) -> Path:
    feat_cols = get_feature_columns("terrain")
    X = df[feat_cols].to_numpy(dtype=float)
    y, le = encode_labels(df[config.CROP_TARGET_COL])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    y_pred = cross_val_predict(estimator, X, y, cv=skf, n_jobs=1)
    cm = confusion_matrix(y, y_pred)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=le.classes_,
        yticklabels=le.classes_,
        cbar=True,
        ax=ax,
    )
    ax.set_title(f"5-Fold Out-of-Fold Confusion Matrix ({model_name}, Full+Terrain)")
    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("True Crop")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> int:
    df, affected = load_crop_hill_dataset()
    print(f"Loaded {len(df)} rows (dropped {affected} invalid rows).")

    kaggle_df = df[df[config.SOURCE_COL] == "kaggle"].reset_index(drop=True)
    all_rows: list[dict] = []
    all_rows.extend(evaluate_regime(kaggle_df, "kaggle_only", "base"))
    all_rows.extend(evaluate_regime(df, "full_32_crops", "base"))
    all_rows.extend(evaluate_regime(df, "full_32_crops", "terrain"))

    baselines_df = pd.DataFrame(all_rows)
    baselines_path = config.RESULTS_DIR / "crop_baselines.csv"
    baselines_df.to_csv(baselines_path, index=False)
    print(f"Saved {baselines_path}")
    print(
        baselines_df[
            ["regime", "feature_set", "model", "accuracy_mean", "macro_f1_mean"]
        ].to_string(index=False)
    )

    tuning_df, best_est, best_name = tune_rf_and_xgb(df)
    tuning_path = config.RESULTS_DIR / "crop_tuning.csv"
    tuning_df.to_csv(tuning_path, index=False)
    print(f"Saved {tuning_path}")
    print(tuning_df.to_string(index=False))

    cm_path = save_confusion_matrix(
        df, best_est, best_name, config.FIGURES_DIR / "crop_confusion.png"
    )
    print(f"Saved {cm_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
