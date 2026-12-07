"""Exploratory Data Analysis (EDA) for crop-hill dataset and NASA POWER climate history."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.data.locations import load_locations


def plot_class_balance(df: pd.DataFrame, out_dir: Path) -> Path:
    counts = (
        df.groupby(["label", "source"])
        .size()
        .reset_index(name="count")
        .sort_values(["source", "label"])
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    palette = {"kaggle": "#3B7A57", "synthetic_hill": "#D97706"}
    sns.barplot(
        data=counts, y="label", x="count", hue="source", dodge=False, palette=palette, ax=ax
    )
    ax.set_title("Crop Class Balance (Kaggle vs. Synthetic Hill Extension)")
    ax.set_xlabel("Number of Samples")
    ax.set_ylabel("Crop")
    fig.tight_layout()
    out = out_dir / "class_balance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    num_cols = config.SOIL_AND_CLIMATE_COLS + config.TERRAIN_NUMERIC_COLS
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap (Soil, Climate & Terrain)")
    fig.tight_layout()
    out = out_dir / "correlation_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_feature_distributions(df: pd.DataFrame, out_dir: Path) -> Path:
    num_cols = config.SOIL_AND_CLIMATE_COLS + config.TERRAIN_NUMERIC_COLS
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    axes_flat = axes.ravel()
    palette = {"kaggle": "#3B7A57", "synthetic_hill": "#D97706"}
    for idx, col in enumerate(num_cols):
        ax = axes_flat[idx]
        for src, grp in df.groupby("source"):
            sns.kdeplot(grp[col], ax=ax, label=src, color=palette.get(src), fill=True, alpha=0.25)
        ax.set_title(col)
        ax.set_ylabel("")
        if idx == 0:
            ax.legend(fontsize=8)
    fig.suptitle("Feature Distributions: Kaggle vs. Synthetic Hill", fontsize=14)
    fig.tight_layout()
    out = out_dir / "feature_distributions_kaggle_vs_hill.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _load_nasa_all() -> pd.DataFrame:
    locs = {loc["id"]: loc for loc in load_locations()}
    frames: list[pd.DataFrame] = []
    for loc_id, loc in locs.items():
        csv_path = config.NASA_POWER_DIR / f"{loc_id}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path, parse_dates=["date"])
        df["location_id"] = loc_id
        df["location_name"] = loc["name"]
        df["elevation_m"] = loc["elevation_m"]
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No NASA POWER CSV files found in data/raw/nasa_power/")
    return pd.concat(frames, ignore_index=True)


def plot_nasa_monthly(nasa_df: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    # Monthly mean daily temperature
    monthly_temp = nasa_df.groupby(["location_name", "month"])["T2M"].mean().reset_index()
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=monthly_temp, x="month", y="T2M", hue="location_name", marker="o", ax=ax1)
    ax1.set_title("Monthly Mean Temperature (2015-2024, NASA POWER)")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Temperature (°C)")
    ax1.set_xticks(range(1, 13))
    fig1.tight_layout()
    out_temp = out_dir / "nasa_monthly_temperature.png"
    fig1.savefig(out_temp, dpi=150)
    plt.close(fig1)

    # Monthly total rainfall averaged across years
    yearly_monthly_rain = (
        nasa_df.groupby(["location_name", "year", "month"])["PRECTOTCORR"].sum().reset_index()
    )
    monthly_rain = (
        yearly_monthly_rain.groupby(["location_name", "month"])["PRECTOTCORR"].mean().reset_index()
    )
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    sns.lineplot(
        data=monthly_rain, x="month", y="PRECTOTCORR", hue="location_name", marker="o", ax=ax2
    )
    ax2.set_title("Mean Monthly Rainfall (2015-2024, NASA POWER)")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Rainfall (mm/month)")
    ax2.set_xticks(range(1, 13))
    fig2.tight_layout()
    out_rain = out_dir / "nasa_monthly_rainfall.png"
    fig2.savefig(out_rain, dpi=150)
    plt.close(fig2)

    return out_temp, out_rain


def plot_elevation_vs_temperature(nasa_df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict]:
    loc_summary = (
        nasa_df.groupby(["location_name", "elevation_m"])["T2M"]
        .mean()
        .reset_index()
        .sort_values("elevation_m")
    )
    x_km = loc_summary["elevation_m"].to_numpy() / 1000.0
    y_temp = loc_summary["T2M"].to_numpy()
    slope_c_per_km, intercept = np.polyfit(x_km, y_temp, 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(loc_summary["elevation_m"], y_temp, s=80, color="#1F4E79", zorder=3)
    for _, row in loc_summary.iterrows():
        ax.annotate(
            row["location_name"],
            (row["elevation_m"], row["T2M"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
        )
    x_line = np.linspace(loc_summary["elevation_m"].min(), loc_summary["elevation_m"].max(), 50)
    y_line = slope_c_per_km * (x_line / 1000.0) + intercept
    ax.plot(
        x_line,
        y_line,
        "--",
        color="#D97706",
        label=f"Fitted lapse rate: {slope_c_per_km:.2f} °C/km (ref: -6.50 °C/km)",
    )
    ax.set_title("Elevation vs. Mean Annual Temperature (NASA POWER 2015-2024)")
    ax.set_xlabel("Elevation (m)")
    ax.set_ylabel("Mean Temperature (°C)")
    ax.legend()
    fig.tight_layout()
    out = out_dir / "elevation_vs_temperature.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)

    stats = {
        "fitted_lapse_rate_c_per_km": round(float(slope_c_per_km), 3),
        "intercept_c": round(float(intercept), 3),
        "reference_lapse_rate_c_per_km": -6.5,
        "locations": loc_summary.to_dict(orient="records"),
    }
    return out, stats


def run_eda() -> dict:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.CROP_HILL_CSV)
    nasa_df = _load_nasa_all()

    p1 = plot_class_balance(df, config.FIGURES_DIR)
    p2 = plot_correlation_heatmap(df, config.FIGURES_DIR)
    p3 = plot_feature_distributions(df, config.FIGURES_DIR)
    p4, p5 = plot_nasa_monthly(nasa_df, config.FIGURES_DIR)
    p6, lapse_stats = plot_elevation_vs_temperature(nasa_df, config.FIGURES_DIR)

    summary = {
        "dataset_rows": int(len(df)),
        "dataset_crops": int(df["label"].nunique()),
        "source_counts": {str(k): int(v) for k, v in df["source"].value_counts().items()},
        "elevation_temperature_fit": lapse_stats,
        "figures": [
            str(p.relative_to(config.ROOT_DIR)).replace("\\", "/") for p in [p1, p2, p3, p4, p5, p6]
        ],
    }
    config.EDA_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved EDA summary -> {config.EDA_SUMMARY_JSON}")
    print(f"Fitted elevation-temperature slope: {lapse_stats['fitted_lapse_rate_c_per_km']} C/km")
    return summary


def main() -> int:
    run_eda()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
