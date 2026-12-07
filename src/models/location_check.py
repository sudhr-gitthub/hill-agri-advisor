"""Real-climate plausibility check across all 7 Tamil Nadu locations (Task 6)."""

from __future__ import annotations

import pandas as pd

import config
from src.data.locations import load_locations
from src.data.preprocess import load_crop_hill_dataset
from src.data.terrain import lapse_rate_correct
from src.services.crop_service import recommend_crop


def run_location_plausibility_check() -> pd.DataFrame:
    df, _ = load_crop_hill_dataset()
    med_n = float(df["N"].median())
    med_p = float(df["P"].median())
    med_k = float(df["K"].median())
    med_ph = float(df["ph"].median())

    locations = load_locations()
    rows: list[dict] = []

    for loc in locations:
        nasa_df = pd.read_csv(config.NASA_POWER_DIR / f"{loc['id']}.csv", parse_dates=["date"])
        nasa_df["month"] = nasa_df["date"].dt.month
        nasa_df["year"] = nasa_df["date"].dt.year

        monthly_temp = nasa_df.groupby("month")["T2M"].mean()
        monthly_hum = nasa_df.groupby("month")["RH2M"].mean()
        monthly_rain = (
            nasa_df.groupby(["year", "month"])["PRECTOTCORR"].sum().groupby("month").mean()
        )

        # Coarse NASA grid cell mean elevation (~500 m for hill grids; own elevation for plain)
        z_grid = loc["elevation_m"] if loc["type"] == "plain" else 500.0
        slope_deg = 2.0 if loc["type"] == "plain" else 14.0

        for m in range(1, 13):
            t_raw = float(monthly_temp.loc[m])
            t_corr = lapse_rate_correct(t_raw, z_grid_m=z_grid, z_plot_m=float(loc["elevation_m"]))
            hum = float(monthly_hum.loc[m])
            rain_m = float(monthly_rain.loc[m])
            # Scale monthly rainfall to growing-season equivalent (~4 months)
            seasonal_rain = rain_m * 4.0

            recs = recommend_crop(
                {
                    "N": med_n,
                    "P": med_p,
                    "K": med_k,
                    "temperature": t_corr,
                    "humidity": hum,
                    "ph": med_ph,
                    "rainfall": seasonal_rain,
                    "elevation_m": float(loc["elevation_m"]),
                    "slope_deg": slope_deg,
                },
                top_k=3,
            )
            rows.append(
                {
                    "location_id": loc["id"],
                    "location_name": loc["name"],
                    "elevation_m": loc["elevation_m"],
                    "month": m,
                    "temp_raw_c": round(t_raw, 2),
                    "temp_corrected_c": round(t_corr, 2),
                    "humidity_pct": round(hum, 1),
                    "monthly_rain_mm": round(rain_m, 1),
                    "top1_crop": recs[0]["crop"],
                    "top1_prob": recs[0]["probability"],
                    "top2_crop": recs[1]["crop"],
                    "top2_prob": recs[1]["probability"],
                    "top3_crop": recs[2]["crop"],
                    "top3_prob": recs[2]["probability"],
                }
            )

    out_df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "location_crops.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(out_df)} location-months)")
    # Print summary of most frequent top-1 crop per location
    summary = out_df.groupby(["location_name", "elevation_m"])["top1_crop"].agg(
        lambda s: s.value_counts().index[0]
    )
    print(summary.to_string())
    return out_df


def main() -> int:
    run_location_plausibility_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
