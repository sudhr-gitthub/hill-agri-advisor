"""Slope-aware soil-water balance simulator and MoistureEstimator for hill irrigation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.data.locations import load_locations
from src.data.terrain import ELEVATION_BANDS, classify_elevation

# FAO-56 Table 12 crop coefficients (Kc_init, Kc_mid, Kc_late)
# Source: https://www.fao.org/3/x0490e/x0490e0b.htm
FAO56_KC: dict[str, tuple[float, float, float]] = {
    "potato": (0.50, 1.15, 0.75),
    "cabbage": (0.70, 1.05, 0.95),
    "tea": (0.95, 1.00, 0.95),
    "maize": (0.30, 1.20, 0.35),
}

SLOPE_RUNOFF_BASE: dict[str, float] = {
    "gentle": 0.10,
    "moderate": 0.25,
    "steep": 0.40,
}

ACTION_MINUTES: list[int] = [0, 10, 20, 30, 45]
PUMP_RATE_MM_PER_MIN: float = 0.6  # 45 min -> 27 mm max burst

# Soil-water parameters (assumption for hill loams, 400 mm root zone)
WILTING_POINT_MM: float = 40.0
FIELD_CAPACITY_MM: float = 100.0
SATURATION_MM: float = 130.0
IRRIGATION_EFFICIENCY: float = 0.85

# Reward weights: R = -a*water - b*stress - c*runoff_loss - e*pump_minutes - d*overflow
REWARD_WEIGHTS: dict[str, float] = {
    "a_water": 0.10,
    "b_stress": 1.20,
    "c_runoff": 0.50,
    "d_overflow": 0.25,
    "e_pump": 0.02,
}


def hargreaves_et0(tmax: float, tmin: float, tmean: float, lat_deg: float, doy: int) -> float:
    """Compute reference evapotranspiration ET0 (mm/day) via FAO-56 Hargreaves equation."""
    lat_rad = math.radians(lat_deg)
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * doy / 365.0)
    delta = 0.409 * math.sin(2.0 * math.pi * doy / 365.0 - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(lat_rad) * math.tan(delta))))
    ra_mj = (
        (24.0 * 60.0 / math.pi)
        * 0.0820
        * dr
        * (
            ws * math.sin(lat_rad) * math.sin(delta)
            + math.cos(lat_rad) * math.cos(delta) * math.sin(ws)
        )
    )
    ra_mm = ra_mj * 0.408
    et0 = 0.0023 * (tmean + 17.8) * math.sqrt(max(0.1, tmax - tmin)) * ra_mm
    return max(0.5, float(et0))


def crop_kc(crop: str, day_idx: int, episode_len: int = 120) -> float:
    """Return FAO-56 stage-based crop coefficient Kc."""
    k_init, k_mid, k_late = FAO56_KC.get(crop.lower(), (0.65, 1.05, 0.80))
    frac = day_idx / max(1, episode_len)
    if frac < 0.25:
        return k_init
    if frac < 0.70:
        return k_mid
    return k_late


def effective_runoff_coeff(slope_class: str, rain_mm: float, rho_scale: float = 1.0) -> float:
    """Compute surface runoff coefficient rho_s from slope class and heavy-rain rule."""
    base = SLOPE_RUNOFF_BASE.get(slope_class, 0.25)
    heavy = 0.15 if rain_mm > 25.0 else 0.0
    return float(min(0.75, max(0.0, (base + heavy) * rho_scale)))


def load_hill_weather_splits() -> dict[str, list[dict[str, Any]]]:
    """Load NASA POWER daily series for all hill locations and split into train/val/test."""
    hill_locs = [loc for loc in load_locations() if loc["type"] == "hill"]
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for loc in hill_locs:
        df = pd.read_csv(config.NASA_POWER_DIR / f"{loc['id']}.csv", parse_dates=["date"])
        df["year"] = df["date"].dt.year
        df["doy"] = df["date"].dt.dayofyear
        df["et0"] = [
            hargreaves_et0(r.T2M_MAX, r.T2M_MIN, r.T2M, loc["lat"], int(r.doy))
            for r in df.itertuples()
        ]
        for split_name, mask in [
            ("train", df["year"] <= 2021),
            ("val", df["year"] == 2022),
            ("test", df["year"] >= 2023),
        ]:
            sub = df.loc[mask].reset_index(drop=True)
            splits[split_name].append({"loc": loc, "df": sub})
    return splits


def water_balance_step(
    moisture_mm: float,
    water_mm: float,
    rain_mm: float,
    et0_mm: float,
    kc: float,
    slope_class: str,
    eta: float = IRRIGATION_EFFICIENCY,
    rho_scale: float = 1.0,
) -> tuple[float, float, float, float, float]:
    """Advance soil-water balance by 1 day: returns (m_next, evap, drain, runoff_loss, stress)."""
    rho_s = effective_runoff_coeff(slope_class, rain_mm, rho_scale=rho_scale)
    stress_factor = min(
        1.0,
        max(
            0.2,
            (moisture_mm - WILTING_POINT_MM * 0.5) / (FIELD_CAPACITY_MM - WILTING_POINT_MM * 0.5),
        ),
    )
    evap = kc * et0_mm * stress_factor

    inflow = (1.0 - rho_s) * (eta * water_mm + rain_mm)
    m_pre = moisture_mm + inflow - evap
    drain = max(0.0, m_pre - FIELD_CAPACITY_MM) * 0.6
    m_next = float(min(SATURATION_MM, max(0.0, m_pre - drain)))

    runoff_loss = rho_s * eta * water_mm
    stress = max(0.0, WILTING_POINT_MM - m_next)
    return m_next, evap, drain, runoff_loss, stress


class SlopeIrrigationEnv:
    """120-day slope-aware hill irrigation environment (plain Python, no Gym dependency)."""

    def __init__(
        self,
        splits: dict[str, list[dict[str, Any]]] | None = None,
        split: str = "train",
        seed: int = config.SEED,
        rho_scale: float = 1.0,
        eta: float = IRRIGATION_EFFICIENCY,
        noisy_forecast: bool = True,
    ) -> None:
        self.splits = splits if splits is not None else load_hill_weather_splits()
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.rho_scale = rho_scale
        self.eta = eta
        self.noisy_forecast = noisy_forecast
        self.episode_len = 120

        self.loc: dict[str, Any] = {}
        self.weather_df: pd.DataFrame = pd.DataFrame()
        self.start_idx = 0
        self.day = 0
        self.moisture = 70.0
        self.crop = "potato"
        self.slope_class = "moderate"
        self.elev_band_idx = 2

    def reset(
        self,
        crop: str | None = None,
        slope_class: str | None = None,
        loc_idx: int | None = None,
        start_idx: int | None = None,
        init_moisture: float | None = None,
    ) -> np.ndarray:
        pool = self.splits[self.split]
        chosen = (
            pool[loc_idx] if loc_idx is not None else pool[int(self.rng.integers(0, len(pool)))]
        )
        self.loc = chosen["loc"]
        self.weather_df = chosen["df"]
        max_start = max(1, len(self.weather_df) - self.episode_len - 4)
        self.start_idx = (
            start_idx if start_idx is not None else int(self.rng.integers(0, max_start))
        )
        self.day = 0
        self.moisture = (
            init_moisture if init_moisture is not None else float(self.rng.uniform(55.0, 90.0))
        )
        self.crop = crop or str(self.rng.choice(list(FAO56_KC.keys())))
        self.slope_class = slope_class or str(self.rng.choice(list(SLOPE_RUNOFF_BASE.keys())))
        band = classify_elevation(float(self.loc["elevation_m"]))
        self.elev_band_idx = ELEVATION_BANDS.index(band)
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        idx = self.start_idx + self.day
        row = self.weather_df.iloc[idx]
        r24 = float(self.weather_df.iloc[idx + 1]["PRECTOTCORR"])
        r72 = float(self.weather_df.iloc[idx + 1 : idx + 4]["PRECTOTCORR"].sum())
        if self.noisy_forecast:
            r24 = max(0.0, r24 * (1.0 + float(self.rng.normal(0.0, 0.30))))
            r72 = max(0.0, r72 * (1.0 + float(self.rng.normal(0.0, 0.30))))
        rho_s = effective_runoff_coeff(
            self.slope_class, float(row["PRECTOTCORR"]), rho_scale=self.rho_scale
        )
        return np.array(
            [
                self.moisture / SATURATION_MM,
                min(1.0, r24 / 50.0),
                min(1.0, r72 / 120.0),
                self.day / float(self.episode_len),
                min(1.0, float(row["et0"]) / 8.0),
                rho_s,
                self.elev_band_idx / 4.0,
            ],
            dtype=np.float32,
        )

    def step(self, action_idx: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        minutes = ACTION_MINUTES[int(action_idx)]
        water_mm = minutes * PUMP_RATE_MM_PER_MIN
        idx = self.start_idx + self.day
        row = self.weather_df.iloc[idx]
        rain_mm = float(row["PRECTOTCORR"])
        et0_mm = float(row["et0"])
        kc = crop_kc(self.crop, self.day, self.episode_len)

        m_next, evap, drain, runoff_loss, stress = water_balance_step(
            self.moisture,
            water_mm,
            rain_mm,
            et0_mm,
            kc,
            self.slope_class,
            eta=self.eta,
            rho_scale=self.rho_scale,
        )
        overflow = max(0.0, drain)
        w = REWARD_WEIGHTS
        reward = -(
            w["a_water"] * water_mm
            + w["b_stress"] * stress
            + w["c_runoff"] * runoff_loss
            + w["d_overflow"] * overflow
            + w["e_pump"] * minutes
        )

        self.moisture = m_next
        self.day += 1
        done = self.day >= self.episode_len
        next_state = self._get_state() if not done else np.zeros(7, dtype=np.float32)
        info = {
            "water_mm": water_mm,
            "pump_minutes": minutes,
            "rain_mm": rain_mm,
            "et0_mm": et0_mm,
            "evap_mm": evap,
            "drain_mm": drain,
            "runoff_loss_mm": runoff_loss,
            "stress_mm": stress,
            "moisture_mm": m_next,
        }
        return next_state, float(reward), done, info


class MoistureEstimator:
    """State estimator that propagates soil moisture forward when sensor readings are missing."""

    def __init__(self, crop: str = "potato", slope_class: str = "moderate") -> None:
        self.crop = crop
        self.slope_class = slope_class
        self.moisture_mm = 70.0

    def update(
        self,
        observed_moisture_mm: float | None,
        water_mm: float,
        rain_mm: float,
        et0_mm: float,
        day_idx: int,
    ) -> float:
        if observed_moisture_mm is not None:
            self.moisture_mm = float(observed_moisture_mm)
        kc = crop_kc(self.crop, day_idx)
        m_next, _, _, _, _ = water_balance_step(
            self.moisture_mm, water_mm, rain_mm, et0_mm, kc, self.slope_class
        )
        self.moisture_mm = m_next
        return m_next


def evaluate_moisture_estimator(hide_frac: float = 0.30) -> dict[str, Any]:
    """Hide 30% of moisture readings across test episodes and report estimator MAE."""
    env = SlopeIrrigationEnv(split="test", seed=config.SEED, noisy_forecast=False)
    rng = np.random.default_rng(config.SEED)
    errors: list[float] = []

    for ep in range(10):
        env.reset(loc_idx=ep % len(env.splits["test"]), start_idx=10 * ep)
        est = MoistureEstimator(crop=env.crop, slope_class=env.slope_class)
        est.moisture_mm = env.moisture
        for d in range(env.episode_len):
            act = 1 if env.moisture < 60.0 else 0
            obs = None if rng.random() < hide_frac else env.moisture
            _, _, done, info = env.step(act)
            pred_m = est.update(obs, info["water_mm"], info["rain_mm"], info["et0_mm"], d)
            if obs is None:
                errors.append(abs(pred_m - info["moisture_mm"]))
            if done:
                break

    res = {
        "hidden_fraction": hide_frac,
        "hidden_steps_evaluated": len(errors),
        "mae_mm": round(float(np.mean(errors)), 4),
        "max_error_mm": round(float(np.max(errors)), 4),
    }
    out_path = config.RESULTS_DIR / "moisture_estimator.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}: {res}")
    return res


def evaluate_moisture_estimator_noisy(
    hide_frac: float = 0.30,
    noise_levels: tuple[float, ...] = (0.10, 0.30, 0.50),
) -> dict[str, Any]:
    """Repeat 30%-hidden moisture test with 10%, 30%, 50% Gaussian noise on rain and ET0."""
    env = SlopeIrrigationEnv(split="test", seed=config.SEED, noisy_forecast=False)
    results: dict[str, Any] = {"hidden_fraction": hide_frac, "noise_levels": {}}

    for sigma in noise_levels:
        rng = np.random.default_rng(config.SEED)
        errors: list[float] = []
        for ep in range(10):
            env.reset(loc_idx=ep % len(env.splits["test"]), start_idx=10 * ep)
            est = MoistureEstimator(crop=env.crop, slope_class=env.slope_class)
            est.moisture_mm = env.moisture
            for d in range(env.episode_len):
                act = 1 if env.moisture < 60.0 else 0
                obs = None if rng.random() < hide_frac else env.moisture
                _, _, done, info = env.step(act)
                noisy_rain = max(0.0, info["rain_mm"] * (1.0 + float(rng.normal(0.0, sigma))))
                noisy_et0 = max(0.5, info["et0_mm"] * (1.0 + float(rng.normal(0.0, sigma))))
                pred_m = est.update(obs, info["water_mm"], noisy_rain, noisy_et0, d)
                if obs is None:
                    errors.append(abs(pred_m - info["moisture_mm"]))
                if done:
                    break
        results["noise_levels"][f"{int(sigma * 100)}pct"] = {
            "sigma": sigma,
            "hidden_steps_evaluated": len(errors),
            "mae_mm": round(float(np.mean(errors)), 4),
            "max_error_mm": round(float(np.max(errors)), 4),
        }

    out_path = config.RESULTS_DIR / "moisture_estimator_noisy.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}: {results}")
    return results


def main() -> int:
    evaluate_moisture_estimator()
    evaluate_moisture_estimator_noisy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
