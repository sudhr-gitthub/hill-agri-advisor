"""Quantify terrain slope effect (2 to 35 deg) on fertilizer, irrigation, and erosion (Reviewer R5)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.data.terrain import classify_slope
from src.models.fertilizer import fertilizer_advice
from src.services.alerts import compute_erosion_risk
from src.services.irrigation_service import irrigation_advice


def run_terrain_effect_study(n_plots: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    slopes = np.linspace(2.0, 35.0, n_plots)
    rows: list[dict] = []

    for i, s_deg in enumerate(slopes):
        s_class = classify_slope(float(s_deg))
        # Vary plot soil/moisture randomly across the 200 plots
        n_val = float(rng.uniform(30.0, 90.0))
        p_val = float(rng.uniform(30.0, 90.0))
        k_val = float(rng.uniform(30.0, 90.0))
        moist = float(rng.uniform(35.0, 55.0))

        fert = fertilizer_advice(
            "potato", N=n_val, P=p_val, K=k_val, slope_class=s_class, forecast=5.0
        )
        # Total irrigation minutes are chosen by the learned DQN; splitting >=20 min into 2 bursts on steep slopes is rule-based.
        irrig = irrigation_advice(
            moisture=moist,
            forecast={"rain_24h_mm": 0.0, "rain_72h_mm": 0.0, "et0_mm": 4.0},
            crop="potato",
            stage=0.5,
            slope_class=s_class,
            elevation_m=1800.0,
        )
        erosion = compute_erosion_risk(max_rain_mm_day=20.0, slope_deg=float(s_deg))

        rows.append(
            {
                "plot_id": i,
                "slope_deg": round(float(s_deg), 2),
                "slope_class": s_class,
                "total_fert_kg_ha": round(
                    fert["dose_N_kg_ha"] + fert["dose_P2O5_kg_ha"] + fert["dose_K2O_kg_ha"], 1
                ),
                "fert_splits": fert["split_applications"],
                "irrigation_min": irrig["minutes"],
                "irrigation_bursts": irrig["bursts"],
                "erosion_index": erosion["erosion_index"],
                "erosion_band": erosion["band"],
            }
        )

    df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "terrain_effect.csv"
    df.to_csv(out_csv, index=False)

    # Plot summary across slope_deg
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].scatter(df["slope_deg"], df["total_fert_kg_ha"], s=12, alpha=0.6, color="#1F4E79")
    axes[0].set_title("Total Fertilizer Dose vs. Slope")
    axes[0].set_xlabel("Slope (deg)")
    axes[0].set_ylabel("Total NPK Dose (kg/ha)")

    axes[1].scatter(df["slope_deg"], df["irrigation_min"], s=12, alpha=0.6, color="#3B7A57")
    axes[1].set_title("DQN Irrigation Minutes vs. Slope")
    axes[1].set_xlabel("Slope (deg)")
    axes[1].set_ylabel("Pump Minutes")

    axes[2].plot(df["slope_deg"], df["erosion_index"], color="#D97706", linewidth=2)
    axes[2].set_title("Erosion Index (at 20 mm/day) vs. Slope")
    axes[2].set_xlabel("Slope (deg)")
    axes[2].set_ylabel("Erosion Index")

    fig.suptitle("Quantitative Terrain Slope Effect (200 Plots, 2-35 deg)", fontsize=13)
    fig.tight_layout()
    fig_path = config.FIGURES_DIR / "terrain_effect.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"Saved {out_csv} and {fig_path}")
    print(
        df.groupby("slope_class")[["total_fert_kg_ha", "irrigation_min", "erosion_index"]]
        .mean()
        .round(2)
        .to_string()
    )
    return df


def main() -> int:
    run_terrain_effect_study()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
