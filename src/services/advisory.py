"""End-to-end HillAgri Advisory Engine (Algorithm 1) and CLI helper."""

from __future__ import annotations

import argparse
import time
from typing import Any

import pandas as pd

import config
from src.data.locations import get_location_by_id, load_locations
from src.data.terrain import classify_elevation, classify_slope
from src.explain.shap_utils import explain_crop_local
from src.models.fertilizer import fertilizer_advice
from src.models.rain_model import predict_rain_tomorrow
from src.services.alerts import evaluate_hill_alerts
from src.services.crop_service import recommend_crop
from src.services.elevation_api import get_elevation_and_slope
from src.services.irrigation_service import irrigation_advice
from src.services.knowledge import get_crop_info
from src.services.weather_api import get_7day_forecast


def _offline_weather_fallback(location_id: str | None, elevation_m: float) -> dict[str, Any]:
    """Offline fallback using NASA POWER monthly climatology + rain_model when API & cache fail."""
    loc_id = location_id or "ooty"
    nasa_path = config.NASA_POWER_DIR / f"{loc_id}.csv"
    if not nasa_path.exists():
        nasa_path = config.NASA_POWER_DIR / "ooty.csv"
    df = pd.read_csv(nasa_path)
    last = df.iloc[-1]
    rain_pred = predict_rain_tomorrow(
        {
            "T2M": float(last["T2M"]),
            "RH2M": float(last["RH2M"]),
            "PRECTOTCORR": float(last["PRECTOTCORR"]),
            "ALLSKY_SFC_SW_DWN": float(last["ALLSKY_SFC_SW_DWN"]),
            "WS2M": float(last["WS2M"]),
            "month": 6,
            "elevation_m": elevation_m,
        }
    )
    est_rain = 12.0 if rain_pred["rain_tomorrow"] else 1.0
    days = [
        {
            "date": f"offline-day-{i+1}",
            "tmax_c": float(last["T2M_MAX"]),
            "tmin_c": float(last["T2M_MIN"]),
            "tmean_c": float(last["T2M"]),
            "precip_mm": est_rain if i == 0 else float(df["PRECTOTCORR"].mean()),
            "precip_prob_pct": round(rain_pred["rain_probability"] * 100.0, 1),
            "et0_mm": 3.2,
            "humidity_pct": float(last["RH2M"]),
        }
        for i in range(7)
    ]
    return {
        "location_id": loc_id,
        "elevation_used_m": elevation_m,
        "days": days,
        "stale": True,
        "cache_age_s": None,
        "source": "offline_rain_model",
    }


def run_advisory(
    N: float,
    P: float,
    K: float,
    ph: float,
    location_id: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    elevation_m: float | None = None,
    slope_deg: float | None = None,
    moisture_mm: float | None = None,
    chosen_crop: str | None = None,
    stage: float = 0.5,
) -> dict[str, Any]:
    """Execute Algorithm 1 end-to-end and return a JSON-serialisable advisory dictionary."""
    t0 = time.perf_counter()

    loc_info = get_location_by_id(location_id) if location_id else None
    lat_val = float(lat if lat is not None else (loc_info["lat"] if loc_info else 11.4064))
    lon_val = float(lon if lon is not None else (loc_info["lon"] if loc_info else 76.6932))
    fallback_elev = float(
        elevation_m
        if elevation_m is not None
        else (loc_info["elevation_m"] if loc_info else 1800.0)
    )
    fallback_slope = float(
        slope_deg
        if slope_deg is not None
        else (2.0 if (loc_info and loc_info["type"] == "plain") else 12.0)
    )

    # 1-2. Terrain (elevation & slope) with cache/manual fallback
    try:
        elev_res = get_elevation_and_slope(
            lat_val,
            lon_val,
            manual_elevation=fallback_elev,
            manual_slope=fallback_slope,
            location_id=location_id,
        )
    except Exception:
        elev_res = {
            "elevation_m": fallback_elev,
            "slope_deg": fallback_slope,
            "stale": True,
            "cache_age_s": None,
            "source": "manual_fallback",
        }

    plot_elev = float(elevation_m if elevation_m is not None else elev_res["elevation_m"])
    plot_slope = float(slope_deg if slope_deg is not None else elev_res["slope_deg"])
    s_class = classify_slope(plot_slope)
    e_band = classify_elevation(plot_elev)

    # 1-2. Weather forecast with cache & offline rain_model fallback
    try:
        weather_res = get_7day_forecast(
            lat_val, lon_val, elevation_m=plot_elev, location_id=location_id
        )
    except Exception:
        weather_res = _offline_weather_fallback(location_id, plot_elev)

    days = weather_res["days"]
    mean_temp = sum(d["tmean_c"] for d in days) / max(1, len(days))
    mean_hum = sum(d["humidity_pct"] for d in days) / max(1, len(days))
    # Approximate seasonal rainfall from 7-day forecast (scaled to 120-day season)
    season_rain = max(50.0, sum(d["precip_mm"] for d in days) * (120.0 / 7.0))

    crop_features = {
        "N": float(N),
        "P": float(P),
        "K": float(K),
        "temperature": round(mean_temp, 2),
        "humidity": round(mean_hum, 2),
        "ph": float(ph),
        "rainfall": round(season_rain, 2),
        "elevation_m": plot_elev,
        "slope_deg": plot_slope,
        "weather_window": [[d["tmean_c"], d["humidity_pct"], d["precip_mm"]] for d in days[:7]],
    }

    # 4. Crop recommendation
    top3 = recommend_crop(crop_features, top_k=3)
    active_crop = chosen_crop.strip().lower() if chosen_crop else top3[0]["crop"]
    crop_kb = get_crop_info(active_crop)

    # 5-6. Irrigation advice (DQN + rain rule + MoistureEstimator)
    irrig = irrigation_advice(
        moisture=moisture_mm,
        forecast=weather_res,
        crop=active_crop,
        stage=stage,
        slope_class=s_class,
        elevation_m=plot_elev,
    )

    # 7. Fertilizer dose
    fert = fertilizer_advice(
        crop=active_crop,
        N=N,
        P=P,
        K=K,
        slope_class=s_class,
        forecast=weather_res,
    )

    # 8. Plain-language SHAP explanation
    expl = explain_crop_local(crop_features, target_crop=active_crop, top_k=5)

    # 9. Hill-specific alerts & erosion practices
    alert_res = evaluate_hill_alerts(active_crop, plot_elev, plot_slope, days)
    practices = list(
        dict.fromkeys(alert_res["erosion"]["practices"] + crop_kb["erosion_practices"])
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "plot": {
            "location_id": location_id or "custom",
            "location_name": loc_info["name"] if loc_info else "Custom Plot",
            "lat": lat_val,
            "lon": lon_val,
            "elevation_m": plot_elev,
            "slope_deg": plot_slope,
            "slope_class": s_class,
            "elevation_band": e_band,
            "soil": {"N": N, "P": P, "K": K, "ph": ph, "moisture_mm": moisture_mm},
        },
        "weather": {
            "mean_temp_c": round(mean_temp, 2),
            "mean_humidity_pct": round(mean_hum, 1),
            "rain_7d_mm": round(sum(d["precip_mm"] for d in days), 1),
            "days": days,
        },
        "crop": {
            "selected_crop": active_crop,
            "top3": top3,
            "season": crop_kb["season"],
            "best_sowing_months": crop_kb["best_sowing_months"],
        },
        "irrigation": irrig,
        "fertilizer": fert,
        "explanation": expl,
        "alerts": alert_res["alerts"],
        "erosion": alert_res["erosion"],
        "practices": practices,
        "data_quality": {
            "weather_source": weather_res["source"],
            "weather_stale": bool(weather_res["stale"]),
            "weather_cache_age_s": weather_res.get("cache_age_s"),
            "terrain_source": elev_res["source"],
            "terrain_stale": bool(elev_res.get("stale", False)),
        },
        "elapsed_ms": elapsed_ms,
    }


def write_scenario_comparison() -> str:
    """Run advisory for Coimbatore, Ooty, and Kodaikanal and save results/scenario_comparison.md."""
    lines = ["# Scenario Comparison (Coimbatore vs. Ooty vs. Kodaikanal)", ""]
    lines.append("Fixed soil test: `N=90, P=42, K=43, ph=6.0`\n")
    lines.append(
        "| Location | Elev (m) | Slope Class | Top Crop | Irrigation | Fertilizer (Urea/SSP/MOP kg/ha) | Erosion Risk |"
    )
    lines.append("|---|---|---|---|---|---|---|")

    for loc_id in ["coimbatore", "ooty", "kodaikanal"]:
        adv = run_advisory(N=90, P=42, K=43, ph=6.0, location_id=loc_id)
        f = adv["fertilizer"]
        lines.append(
            f"| {adv['plot']['location_name']} | {adv['plot']['elevation_m']} | {adv['plot']['slope_class']} | "
            f"{adv['crop']['selected_crop']} ({adv['crop']['top3'][0]['probability']:.2f}) | "
            f"{adv['irrigation']['minutes']} min ({adv['irrigation']['decided_by']}) | "
            f"{f['urea_kg_ha']} / {f['ssp_kg_ha']} / {f['mop_kg_ha']} | "
            f"{adv['erosion']['band']} ({adv['erosion']['erosion_index']}) |"
        )
    text = "\n".join(lines) + "\n"
    out_path = config.RESULTS_DIR / "scenario_comparison.md"
    out_path.write_text(text, encoding="utf-8")
    print(f"Saved {out_path}")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="HillAgri Advisor CLI")
    parser.add_argument("--location", type=str, default="ooty")
    parser.add_argument("--N", type=float, default=90.0)
    parser.add_argument("--P", type=float, default=42.0)
    parser.add_argument("--K", type=float, default=43.0)
    parser.add_argument("--ph", type=float, default=6.0)
    parser.add_argument("--crop", type=str, default=None)
    parser.add_argument("--compare", action="store_true", help="Write scenario_comparison.md")
    args = parser.parse_args()

    if args.compare:
        print(write_scenario_comparison())
        return 0

    adv = run_advisory(
        N=args.N, P=args.P, K=args.K, ph=args.ph, location_id=args.location, chosen_crop=args.crop
    )
    print(
        f"=== HillAgri Advisory: {adv['plot']['location_name']} ({adv['plot']['elevation_m']} m, {adv['plot']['slope_class']}) ==="
    )
    print(
        f"Recommended Crop: {adv['crop']['selected_crop']} | Top 3: {[(c['crop'], c['probability']) for c in adv['crop']['top3']]}"
    )
    print(
        f"Irrigation: {adv['irrigation']['minutes']} min ({adv['irrigation']['water_mm']} mm) — {adv['irrigation']['reason']}"
    )
    print(
        f"Fertilizer: N={adv['fertilizer']['dose_N_kg_ha']}, P2O5={adv['fertilizer']['dose_P2O5_kg_ha']}, K2O={adv['fertilizer']['dose_K2O_kg_ha']} kg/ha ({adv['fertilizer']['split_applications']} splits)"
    )
    print("Why this crop (SHAP):")
    for s in adv["explanation"]["sentences"]:
        print(f"  - {s}")
    print(f"Alerts ({len(adv['alerts'])}): {[a['title'] for a in adv['alerts']]}")
    print(f"Data quality: {adv['data_quality']} | Elapsed: {adv['elapsed_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
