"""Terrain-aware stacked Bi-LSTM + tree ensemble for crop recommendation (PyTorch CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

import config
from src.data.preprocess import encode_labels, get_feature_columns, load_crop_hill_dataset

SOIL_ONLY_COLS = ["N", "P", "K", "ph"]
TERRAIN_BRANCH_COLS = [
    "N",
    "P",
    "K",
    "ph",
    "elevation_m",
    "slope_deg",
    "slope_class_code",
    "elevation_band_code",
]


def set_torch_seed(seed: int = config.SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def build_synthetic_weather_windows(
    df: pd.DataFrame,
    window: int = 7,
    seed: int = config.SEED,
) -> np.ndarray:
    """Build synthetic 7-day (temperature, humidity, rainfall) windows per row.

    Synthetic method (documented in docs/LIMITATIONS.md):
    - temperature: row.temperature + N(0, 1.5)
    - humidity: clip(row.humidity + N(0, 4.0), 0, 100)
    - rainfall: Gamma(1.5, 1.0) weights summing to weekly-scaled rainfall (row.rainfall * 7 / 120)
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    temps = df["temperature"].to_numpy(dtype=float)[:, None] + rng.normal(
        0.0, 1.5, size=(n, window)
    )
    hums = np.clip(
        df["humidity"].to_numpy(dtype=float)[:, None] + rng.normal(0.0, 4.0, size=(n, window)),
        0.0,
        100.0,
    )
    gamma_w = rng.gamma(shape=1.5, scale=1.0, size=(n, window))
    gamma_w /= np.maximum(gamma_w.sum(axis=1, keepdims=True), 1e-8)
    weekly_rain = (df["rainfall"].to_numpy(dtype=float) * (window / 120.0))[:, None]
    rains = gamma_w * weekly_rain
    return np.stack([temps, hums, rains], axis=-1).astype(np.float32)


class TerrainBiLSTMNet(nn.Module):
    """Bi-LSTM weather encoder + dense soil/terrain branch joined before classifier."""

    def __init__(
        self,
        tab_dim: int,
        num_classes: int,
        num_layers: int = 2,
        units: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=3,
            hidden_size=units,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.tab_branch = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * units + 32, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, weather_seq: torch.Tensor, tab_feats: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(weather_seq)
        weather_repr = lstm_out.mean(dim=1)
        tab_repr = self.tab_branch(tab_feats)
        joined = torch.cat([weather_repr, tab_repr], dim=1)
        return self.classifier(joined)


def _scale_seq_and_tab(
    seq_tr: np.ndarray,
    seq_va: np.ndarray,
    tab_tr: np.ndarray,
    tab_va: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, StandardScaler]:
    seq_scaler = StandardScaler()
    n_tr, w, c = seq_tr.shape
    n_va = seq_va.shape[0]
    seq_tr_s = (
        seq_scaler.fit_transform(seq_tr.reshape(-1, c)).reshape(n_tr, w, c).astype(np.float32)
    )
    seq_va_s = seq_scaler.transform(seq_va.reshape(-1, c)).reshape(n_va, w, c).astype(np.float32)

    tab_scaler = StandardScaler()
    tab_tr_s = tab_scaler.fit_transform(tab_tr).astype(np.float32)
    tab_va_s = tab_scaler.transform(tab_va).astype(np.float32)
    return seq_tr_s, seq_va_s, tab_tr_s, tab_va_s, seq_scaler, tab_scaler


def train_bilstm_fold(
    seq_tr: np.ndarray,
    tab_tr: np.ndarray,
    y_tr: np.ndarray,
    seq_va: np.ndarray,
    tab_va: np.ndarray,
    y_va: np.ndarray,
    num_classes: int,
    num_layers: int = 2,
    units: int = 64,
    dropout: float = 0.3,
    max_epochs: int = 25,
    patience: int = 5,
    lr: float = 1.5e-3,
    verbose: bool = False,
) -> tuple[TerrainBiLSTMNet, np.ndarray, list[float], list[float], StandardScaler, StandardScaler]:
    """Train one fold of TerrainBiLSTMNet with early stopping and return val probabilities."""
    set_torch_seed(config.SEED)
    seq_tr_s, seq_va_s, tab_tr_s, tab_va_s, seq_scaler, tab_scaler = _scale_seq_and_tab(
        seq_tr, seq_va, tab_tr, tab_va
    )

    train_ds = TensorDataset(
        torch.from_numpy(seq_tr_s),
        torch.from_numpy(tab_tr_s),
        torch.from_numpy(y_tr.astype(np.int64)),
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    model = TerrainBiLSTMNet(
        tab_dim=tab_tr.shape[1],
        num_classes=num_classes,
        num_layers=num_layers,
        units=units,
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = None
    wait = 0
    train_losses, val_losses = [], []

    x_va_seq_t = torch.from_numpy(seq_va_s)
    x_va_tab_t = torch.from_numpy(tab_va_s)
    y_va_t = torch.from_numpy(y_va.astype(np.int64))

    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        for b_seq, b_tab, b_y in train_loader:
            optimizer.zero_grad()
            logits = model(b_seq, b_tab)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item()) * len(b_y)
        ep_loss /= len(y_tr)

        model.eval()
        with torch.no_grad():
            va_logits = model(x_va_seq_t, x_va_tab_t)
            va_loss = float(criterion(va_logits, y_va_t).item())

        train_losses.append(ep_loss)
        val_losses.append(va_loss)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"  Epoch {epoch:02d}/{max_epochs} | train_loss={ep_loss:.4f} | val_loss={va_loss:.4f}"
            )

        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_probs = torch.softmax(model(x_va_seq_t, x_va_tab_t), dim=1).numpy()

    return model, val_probs, train_losses, val_losses, seq_scaler, tab_scaler


def run_bilstm_grid(
    seq_all: np.ndarray,
    tab_all: np.ndarray,
    y: np.ndarray,
    num_classes: int,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate 2/3 layers x 32/64 units x 0.2/0.3 dropout via 3-fold CV."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.SEED)
    rows: list[dict] = []
    for layers in [2, 3]:
        for units in [32, 64]:
            for dropout in [0.2, 0.3]:
                accs, f1s = [], []
                for tr_idx, va_idx in skf.split(tab_all, y):
                    _, val_probs, _, _, _, _ = train_bilstm_fold(
                        seq_all[tr_idx],
                        tab_all[tr_idx],
                        y[tr_idx],
                        seq_all[va_idx],
                        tab_all[va_idx],
                        y[va_idx],
                        num_classes=num_classes,
                        num_layers=layers,
                        units=units,
                        dropout=dropout,
                        max_epochs=18,
                        patience=4,
                        lr=2e-3,
                    )
                    preds = val_probs.argmax(axis=1)
                    accs.append(accuracy_score(y[va_idx], preds))
                    f1s.append(f1_score(y[va_idx], preds, average="macro", zero_division=0))
                rows.append(
                    {
                        "num_layers": layers,
                        "units": units,
                        "dropout": dropout,
                        "accuracy_mean": round(float(np.mean(accs)), 4),
                        "macro_f1_mean": round(float(np.mean(f1s)), 4),
                    }
                )
                print(
                    f"Grid layers={layers}, units={units}, dropout={dropout} -> "
                    f"acc={rows[-1]['accuracy_mean']}, f1={rows[-1]['macro_f1_mean']}"
                )
    grid_df = (
        pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    )
    best_cfg = grid_df.iloc[0].to_dict()
    return grid_df, best_cfg


def run_5fold_stack(
    df: pd.DataFrame,
    use_terrain: bool = True,
    num_layers: int = 2,
    units: int = 64,
    dropout: float = 0.3,
    save_curve_path: Path | None = None,
) -> dict:
    """Run 5-fold CV for Bi-LSTM alone and stacked (Bi-LSTM OOF probs + tabular -> XGB / RF)."""
    seq_all = build_synthetic_weather_windows(df)
    tab_cols = get_feature_columns("terrain" if use_terrain else "base")
    branch_cols = TERRAIN_BRANCH_COLS if use_terrain else SOIL_ONLY_COLS

    tab_branch_all = df[branch_cols].to_numpy(dtype=float)
    meta_tab_all = df[tab_cols].to_numpy(dtype=float)
    y, le = encode_labels(df[config.CROP_TARGET_COL])
    num_classes = len(le.classes_)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    oof_probs = np.zeros((len(df), num_classes), dtype=np.float32)
    bilstm_accs, bilstm_f1s = [], []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(meta_tab_all, y), start=1):
        print(f"Bi-LSTM Fold {fold_idx}/5 (use_terrain={use_terrain})...")
        _, val_probs, tr_losses, va_losses, _, _ = train_bilstm_fold(
            seq_all[tr_idx],
            tab_branch_all[tr_idx],
            y[tr_idx],
            seq_all[va_idx],
            tab_branch_all[va_idx],
            y[va_idx],
            num_classes=num_classes,
            num_layers=num_layers,
            units=units,
            dropout=dropout,
            verbose=(fold_idx == 1),
        )
        oof_probs[va_idx] = val_probs
        preds = val_probs.argmax(axis=1)
        bilstm_accs.append(accuracy_score(y[va_idx], preds))
        bilstm_f1s.append(f1_score(y[va_idx], preds, average="macro", zero_division=0))

        if fold_idx == 1 and save_curve_path is not None:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(range(1, len(tr_losses) + 1), tr_losses, label="Train Loss")
            ax.plot(range(1, len(va_losses) + 1), va_losses, label="Val Loss")
            ax.set_title("Bi-LSTM Learning Curve (Fold 1)")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Cross-Entropy Loss")
            ax.legend()
            fig.tight_layout()
            save_curve_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_curve_path, dpi=150)
            plt.close(fig)

    # Meta-learners trained on [meta_tab, oof_probs] using the same 5 folds (no leakage)
    X_meta = np.hstack([meta_tab_all, oof_probs])
    xgb_accs, xgb_f1s, rf_accs, rf_f1s = [], [], [], []
    for tr_idx, va_idx in skf.split(X_meta, y):
        scaler = StandardScaler()
        X_tr_m = scaler.fit_transform(X_meta[tr_idx])
        X_va_m = scaler.transform(X_meta[va_idx])

        xgb_meta = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            eval_metric="mlogloss",
            random_state=config.SEED,
            n_jobs=1,
        )
        xgb_meta.fit(X_tr_m, y[tr_idx])
        p_xgb = xgb_meta.predict(X_va_m)
        xgb_accs.append(accuracy_score(y[va_idx], p_xgb))
        xgb_f1s.append(f1_score(y[va_idx], p_xgb, average="macro", zero_division=0))

        rf_meta = RandomForestClassifier(n_estimators=300, random_state=config.SEED, n_jobs=1)
        rf_meta.fit(X_tr_m, y[tr_idx])
        p_rf = rf_meta.predict(X_va_m)
        rf_accs.append(accuracy_score(y[va_idx], p_rf))
        rf_f1s.append(f1_score(y[va_idx], p_rf, average="macro", zero_division=0))

    return {
        "bilstm_accs": bilstm_accs,
        "bilstm_f1s": bilstm_f1s,
        "stack_xgb_accs": xgb_accs,
        "stack_xgb_f1s": xgb_f1s,
        "stack_rf_accs": rf_accs,
        "stack_rf_f1s": rf_f1s,
    }


def main() -> int:
    df, _ = load_crop_hill_dataset()
    seq_all = build_synthetic_weather_windows(df)
    tab_branch = df[TERRAIN_BRANCH_COLS].to_numpy(dtype=float)
    y, le = encode_labels(df[config.CROP_TARGET_COL])

    grid_df, best_cfg = run_bilstm_grid(seq_all, tab_branch, y, len(le.classes_))
    grid_path = config.RESULTS_DIR / "bilstm_tuning.csv"
    grid_df.to_csv(grid_path, index=False)
    print(f"Saved {grid_path}")

    res = run_5fold_stack(
        df,
        use_terrain=True,
        num_layers=int(best_cfg["num_layers"]),
        units=int(best_cfg["units"]),
        dropout=float(best_cfg["dropout"]),
        save_curve_path=config.FIGURES_DIR / "bilstm_curve.png",
    )
    print(
        f"5-fold Bi-LSTM alone: acc={np.mean(res['bilstm_accs']):.4f}, f1={np.mean(res['bilstm_f1s']):.4f}"
    )
    print(
        f"5-fold Stack (XGB): acc={np.mean(res['stack_xgb_accs']):.4f}, f1={np.mean(res['stack_xgb_f1s']):.4f}"
    )
    print(
        f"5-fold Stack (RF):  acc={np.mean(res['stack_rf_accs']):.4f}, f1={np.mean(res['stack_rf_f1s']):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
