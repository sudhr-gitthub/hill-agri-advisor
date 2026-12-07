"""Lowland-to-hill domain-gap and transfer-learning experiment (Reviewer R3)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import config
from src.data.preprocess import encode_labels, load_crop_hill_dataset
from src.models.bilstm_stack import (
    TERRAIN_BRANCH_COLS,
    TerrainBiLSTMNet,
    build_synthetic_weather_windows,
    set_torch_seed,
)


def _train_model(
    seq_tr: np.ndarray,
    tab_tr: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int,
    epochs: int = 25,
    lr: float = 1e-3,
    init_model: TerrainBiLSTMNet | None = None,
) -> TerrainBiLSTMNet:
    set_torch_seed(config.SEED)
    ds = TensorDataset(
        torch.from_numpy(seq_tr.astype(np.float32)),
        torch.from_numpy(tab_tr.astype(np.float32)),
        torch.from_numpy(y_tr.astype(np.int64)),
    )
    loader = DataLoader(ds, batch_size=128, shuffle=True)
    if init_model is None:
        model = TerrainBiLSTMNet(
            tab_dim=tab_tr.shape[1], num_classes=num_classes, num_layers=2, units=64, dropout=0.3
        )
    else:
        model = init_model
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for b_seq, b_tab, b_y in loader:
            opt.zero_grad()
            loss = loss_fn(model(b_seq, b_tab), b_y)
            loss.backward()
            opt.step()
    return model


def _eval_model(
    model: TerrainBiLSTMNet, seq_te: np.ndarray, tab_te: np.ndarray, y_te: np.ndarray
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(seq_te.astype(np.float32)),
            torch.from_numpy(tab_te.astype(np.float32)),
        )
        preds = logits.argmax(dim=1).numpy()
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, average="macro", zero_division=0)
    return round(float(acc), 4), round(float(f1), 4)


def run_domain_gap() -> pd.DataFrame:
    df, _ = load_crop_hill_dataset()
    seq_all = build_synthetic_weather_windows(df)
    tab_all = df[TERRAIN_BRANCH_COLS].to_numpy(dtype=float)
    y_all, le = encode_labels(df[config.CROP_TARGET_COL])
    num_classes = len(le.classes_)

    lowland_mask = (df[config.SOURCE_COL] == "kaggle") & (df["elevation_m"] < 700.0)
    hill_mask = df["elevation_m"] >= 1000.0

    low_idx = np.where(lowland_mask)[0]
    raw_hill_idx = np.where(hill_mask)[0]
    # Keep hill classes with at least 4 samples so stratified split and 5% fine-tuning are valid
    vals, counts = np.unique(y_all[raw_hill_idx], return_counts=True)
    valid_classes = set(vals[counts >= 4])
    hill_idx = np.array([i for i in raw_hill_idx if y_all[i] in valid_classes])

    hill_pool_idx, hill_test_idx = train_test_split(
        hill_idx,
        test_size=0.30,
        stratify=y_all[hill_idx],
        random_state=config.SEED,
    )

    # Fit scalers on lowland + hill_pool so feature space is consistent
    fit_idx = np.concatenate([low_idx, hill_pool_idx])
    seq_scaler = StandardScaler()
    n_fit, w, c = seq_all[fit_idx].shape
    seq_scaler.fit(seq_all[fit_idx].reshape(-1, c))
    seq_scaled = seq_scaler.transform(seq_all.reshape(-1, c)).reshape(len(df), w, c)

    tab_scaler = StandardScaler()
    tab_scaler.fit(tab_all[fit_idx])
    tab_scaled = tab_scaler.transform(tab_all)

    rows: list[dict] = []

    # (a) Lowland only
    low_model = _train_model(
        seq_scaled[low_idx], tab_scaled[low_idx], y_all[low_idx], num_classes, epochs=25, lr=1e-3
    )
    acc_a, f1_a = _eval_model(
        low_model, seq_scaled[hill_test_idx], tab_scaled[hill_test_idx], y_all[hill_test_idx]
    )
    rows.append(
        {"regime": "lowland_only", "hill_fraction_pct": 0, "accuracy": acc_a, "macro_f1": f1_a}
    )

    # (b) Lowland + 100% hill training pool
    comb_idx = np.concatenate([low_idx, hill_pool_idx])
    comb_model = _train_model(
        seq_scaled[comb_idx], tab_scaled[comb_idx], y_all[comb_idx], num_classes, epochs=25, lr=1e-3
    )
    acc_b, f1_b = _eval_model(
        comb_model, seq_scaled[hill_test_idx], tab_scaled[hill_test_idx], y_all[hill_test_idx]
    )
    rows.append(
        {
            "regime": "lowland_plus_all_hill",
            "hill_fraction_pct": 100,
            "accuracy": acc_b,
            "macro_f1": f1_b,
        }
    )

    # (c) Transfer learning: pretrain on lowland, fine-tune on fraction in {0, 5, 10, 20, 50}%
    for pct in [0, 5, 10, 20, 50]:
        pretrained = _train_model(
            seq_scaled[low_idx],
            tab_scaled[low_idx],
            y_all[low_idx],
            num_classes,
            epochs=25,
            lr=1e-3,
        )
        if pct == 0:
            ft_model = pretrained
        else:
            frac = pct / 100.0
            n_sub = max(1, int(len(hill_pool_idx) * frac))
            use_strat = (
                y_all[hill_pool_idx] if n_sub >= len(np.unique(y_all[hill_pool_idx])) else None
            )
            sub_idx, _ = train_test_split(
                hill_pool_idx,
                train_size=frac,
                stratify=use_strat,
                random_state=config.SEED,
            )
            ft_model = _train_model(
                seq_scaled[sub_idx],
                tab_scaled[sub_idx],
                y_all[sub_idx],
                num_classes,
                epochs=20,
                lr=5e-4,
                init_model=pretrained,
            )
        acc_c, f1_c = _eval_model(
            ft_model, seq_scaled[hill_test_idx], tab_scaled[hill_test_idx], y_all[hill_test_idx]
        )
        rows.append(
            {
                "regime": f"transfer_finetune_{pct}pct",
                "hill_fraction_pct": pct,
                "accuracy": acc_c,
                "macro_f1": f1_c,
            }
        )

    res_df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "domain_gap.csv"
    res_df.to_csv(out_csv, index=False)

    # Plot
    ft_df = res_df[res_df["regime"].str.startswith("transfer_finetune_")]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        ft_df["hill_fraction_pct"],
        ft_df["accuracy"],
        marker="o",
        label="Transfer Fine-Tune Accuracy",
    )
    ax.plot(
        ft_df["hill_fraction_pct"],
        ft_df["macro_f1"],
        marker="s",
        label="Transfer Fine-Tune Macro F1",
    )
    ax.axhline(acc_b, linestyle="--", color="green", label=f"Lowland + All Hill Acc ({acc_b:.2f})")
    ax.set_title("Lowland-to-Hill Domain Gap & Transfer Learning (Test: Elevation >= 1000 m)")
    ax.set_xlabel("Hill Fine-Tuning Data (%)")
    ax.set_ylabel("Score on Unseen Hill Plots")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig_path = config.FIGURES_DIR / "domain_gap.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(res_df.to_string(index=False))
    print(f"Saved {out_csv} and {fig_path}")
    return res_df


def run_domain_gap_shared() -> pd.DataFrame:
    """Evaluate domain gap using ONLY crops present in both lowland (<700 m) and hill (>=1000 m)."""
    df, _ = load_crop_hill_dataset()
    seq_all = build_synthetic_weather_windows(df)
    tab_all = df[TERRAIN_BRANCH_COLS].to_numpy(dtype=float)
    y_all, _ = encode_labels(df[config.CROP_TARGET_COL])
    num_classes = len(np.unique(y_all))

    lowland_mask = (df[config.SOURCE_COL] == "kaggle") & (df["elevation_m"] < 700.0)
    hill_mask = df["elevation_m"] >= 1000.0

    low_vals, low_counts = np.unique(y_all[lowland_mask], return_counts=True)
    hill_vals, hill_counts = np.unique(y_all[hill_mask], return_counts=True)
    low_set = set(low_vals[low_counts >= 4])
    hill_set = set(hill_vals[hill_counts >= 4])
    shared_classes = low_set & hill_set

    low_idx = np.array([i for i in np.where(lowland_mask)[0] if y_all[i] in shared_classes])
    hill_idx = np.array([i for i in np.where(hill_mask)[0] if y_all[i] in shared_classes])

    hill_pool_idx, hill_test_idx = train_test_split(
        hill_idx,
        test_size=0.30,
        stratify=y_all[hill_idx],
        random_state=config.SEED,
    )

    fit_idx = np.concatenate([low_idx, hill_pool_idx])
    seq_scaler = StandardScaler()
    _, w, c = seq_all[fit_idx].shape
    seq_scaler.fit(seq_all[fit_idx].reshape(-1, c))
    seq_scaled = seq_scaler.transform(seq_all.reshape(-1, c)).reshape(len(df), w, c)

    tab_scaler = StandardScaler()
    tab_scaler.fit(tab_all[fit_idx])
    tab_scaled = tab_scaler.transform(tab_all)

    rows: list[dict] = []
    low_model = _train_model(
        seq_scaled[low_idx], tab_scaled[low_idx], y_all[low_idx], num_classes, epochs=25, lr=1e-3
    )
    acc_a, f1_a = _eval_model(
        low_model, seq_scaled[hill_test_idx], tab_scaled[hill_test_idx], y_all[hill_test_idx]
    )
    rows.append(
        {
            "regime": "lowland_only",
            "hill_fraction_pct": 0,
            "n_shared_crops": len(shared_classes),
            "accuracy": acc_a,
            "macro_f1": f1_a,
        }
    )

    comb_idx = np.concatenate([low_idx, hill_pool_idx])
    comb_model = _train_model(
        seq_scaled[comb_idx], tab_scaled[comb_idx], y_all[comb_idx], num_classes, epochs=25, lr=1e-3
    )
    acc_b, f1_b = _eval_model(
        comb_model, seq_scaled[hill_test_idx], tab_scaled[hill_test_idx], y_all[hill_test_idx]
    )
    rows.append(
        {
            "regime": "lowland_plus_all_hill",
            "hill_fraction_pct": 100,
            "n_shared_crops": len(shared_classes),
            "accuracy": acc_b,
            "macro_f1": f1_b,
        }
    )

    for pct in [0, 5, 10, 20, 50]:
        pretrained = _train_model(
            seq_scaled[low_idx],
            tab_scaled[low_idx],
            y_all[low_idx],
            num_classes,
            epochs=25,
            lr=1e-3,
        )
        if pct == 0:
            ft_model = pretrained
        else:
            frac = pct / 100.0
            n_sub = max(1, int(len(hill_pool_idx) * frac))
            use_strat = (
                y_all[hill_pool_idx] if n_sub >= len(np.unique(y_all[hill_pool_idx])) else None
            )
            sub_idx, _ = train_test_split(
                hill_pool_idx, train_size=frac, stratify=use_strat, random_state=config.SEED
            )
            ft_model = _train_model(
                seq_scaled[sub_idx],
                tab_scaled[sub_idx],
                y_all[sub_idx],
                num_classes,
                epochs=20,
                lr=5e-4,
                init_model=pretrained,
            )
        acc_c, f1_c = _eval_model(
            ft_model, seq_scaled[hill_test_idx], tab_scaled[hill_test_idx], y_all[hill_test_idx]
        )
        rows.append(
            {
                "regime": f"transfer_finetune_{pct}pct",
                "hill_fraction_pct": pct,
                "n_shared_crops": len(shared_classes),
                "accuracy": acc_c,
                "macro_f1": f1_c,
            }
        )

    res_df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "domain_gap_shared.csv"
    res_df.to_csv(out_csv, index=False)

    ft_df = res_df[res_df["regime"].str.startswith("transfer_finetune_")]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        ft_df["hill_fraction_pct"],
        ft_df["accuracy"],
        marker="o",
        label="Transfer Fine-Tune Accuracy",
    )
    ax.plot(
        ft_df["hill_fraction_pct"],
        ft_df["macro_f1"],
        marker="s",
        label="Transfer Fine-Tune Macro F1",
    )
    ax.axhline(acc_b, linestyle="--", color="green", label=f"Lowland + All Hill Acc ({acc_b:.2f})")
    ax.set_title(f"Shared-Crop Domain Gap ({len(shared_classes)} Crops in Both Lowland & Hill)")
    ax.set_xlabel("Hill Fine-Tuning Data (%)")
    ax.set_ylabel("Score on Unseen Hill Plots")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig_path = config.FIGURES_DIR / "domain_gap_shared.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(res_df.to_string(index=False))
    print(f"Saved {out_csv} and {fig_path}")
    return res_df


def main() -> int:
    run_domain_gap()
    run_domain_gap_shared()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
