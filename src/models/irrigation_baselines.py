"""Evaluate irrigation baselines (timer, threshold, threshold+rain) vs 5-seed DQN."""

from __future__ import annotations

from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
from src.models.dqn_agent import QNetwork, train_dqn_single_seed
from src.models.irrigation_env import (
    ACTION_MINUTES,
    SATURATION_MM,
    SlopeIrrigationEnv,
    load_hill_weather_splits,
)


def evaluate_policy_episodes(
    policy_fn: Callable[[np.ndarray, SlopeIrrigationEnv], int],
    splits: dict,
    split: str = "test",
) -> dict[str, float]:
    """Run deterministic test episodes across all 6 hill locations and 3 slope classes."""
    env = SlopeIrrigationEnv(splits=splits, split=split, seed=config.SEED, noisy_forecast=False)
    crops = ["potato", "cabbage", "tea", "maize"]
    slopes = ["gentle", "moderate", "steep"]

    ep_water, ep_stress_days, ep_pump_min, ep_runoff, ep_rewards = [], [], [], [], []
    n_locs = len(splits[split])

    for loc_idx in range(n_locs):
        for s_idx, sc in enumerate(slopes):
            state = env.reset(
                crop=crops[(loc_idx + s_idx) % len(crops)],
                slope_class=sc,
                loc_idx=loc_idx,
                start_idx=15 * (loc_idx + 1),
                init_moisture=65.0,
            )
            w_sum = 0.0
            s_days = 0
            p_sum = 0
            r_sum = 0.0
            rew_sum = 0.0
            done = False
            while not done:
                act = policy_fn(state, env)
                state, r, done, info = env.step(act)
                w_sum += info["water_mm"]
                if info["stress_mm"] > 0.0:
                    s_days += 1
                p_sum += info["pump_minutes"]
                r_sum += info["runoff_loss_mm"]
                rew_sum += r
            ep_water.append(w_sum * 10000.0)  # mm -> L/ha
            ep_stress_days.append(s_days)
            ep_pump_min.append(p_sum)
            ep_runoff.append(r_sum)
            ep_rewards.append(rew_sum)

    return {
        "water_l_ha": float(np.mean(ep_water)),
        "stress_days": float(np.mean(ep_stress_days)),
        "pump_minutes": float(np.mean(ep_pump_min)),
        "runoff_loss_mm": float(np.mean(ep_runoff)),
        "reward": float(np.mean(ep_rewards)),
    }


def policy_timer(state: np.ndarray, env: SlopeIrrigationEnv) -> int:
    return 2 if (env.day % 3 == 0) else 0  # 20 min every 3 days


def policy_threshold(state: np.ndarray, env: SlopeIrrigationEnv) -> int:
    m = state[0] * SATURATION_MM
    if m < 45.0:
        return 3  # 30 min
    if m < 58.0:
        return 2  # 20 min
    return 0


def policy_threshold_rain(state: np.ndarray, env: SlopeIrrigationEnv) -> int:
    rain_24h = state[1] * 50.0
    if rain_24h >= 10.0:
        return 0
    return policy_threshold(state, env)


def count_rain_skip_overrides(splits: dict, split: str = "test") -> tuple[int, int]:
    """Count how many test days had rain_24h >= 10 mm AND moisture < 58 mm (where rain-skip changes threshold)."""
    env = SlopeIrrigationEnv(splits=splits, split=split, seed=config.SEED, noisy_forecast=False)
    crops = ["potato", "cabbage", "tea", "maize"]
    slopes = ["gentle", "moderate", "steep"]
    total_days = 0
    override_days = 0
    for loc_idx in range(len(splits[split])):
        for s_idx, sc in enumerate(slopes):
            s = env.reset(
                crop=crops[(loc_idx + s_idx) % len(crops)],
                slope_class=sc,
                loc_idx=loc_idx,
                start_idx=15 * (loc_idx + 1),
                init_moisture=65.0,
            )
            done = False
            while not done:
                total_days += 1
                a_thresh = policy_threshold(s, env)
                a_rain = policy_threshold_rain(s, env)
                if a_thresh != a_rain:
                    override_days += 1
                s, _, done, _ = env.step(a_rain)
    return override_days, total_days


def run_irrigation_evaluation() -> pd.DataFrame:
    splits = load_hill_weather_splits()
    rows: list[dict] = []

    timer_metrics = evaluate_policy_episodes(policy_timer, splits, split="test")
    timer_water = max(1e-6, timer_metrics["water_l_ha"])

    for name, fn in [
        ("Fixed_Timer_20min_3d", policy_timer),
        ("Moisture_Threshold", policy_threshold),
        ("Threshold_Plus_RainRule", policy_threshold_rain),
    ]:
        m = evaluate_policy_episodes(fn, splits, split="test")
        saving = (timer_water - m["water_l_ha"]) / timer_water * 100.0
        rows.append(
            {
                "policy": name,
                "water_l_ha_mean": round(m["water_l_ha"], 1),
                "water_l_ha_std": 0.0,
                "stress_days_mean": round(m["stress_days"], 2),
                "stress_days_std": 0.0,
                "pump_minutes_mean": round(m["pump_minutes"], 1),
                "pump_minutes_std": 0.0,
                "runoff_loss_mm_mean": round(m["runoff_loss_mm"], 2),
                "runoff_loss_mm_std": 0.0,
                "reward_mean": round(m["reward"], 2),
                "reward_std": 0.0,
                "water_saving_vs_timer_pct": round(saving, 2),
            }
        )

    # Evaluate 5-seed DQN
    dqn_runs: list[dict[str, float]] = []
    for seed in [config.SEED + i for i in range(5)]:
        net, _, _ = train_dqn_single_seed(seed, splits, episodes=100)
        net.eval()

        def dqn_fn(s: np.ndarray, _env: SlopeIrrigationEnv, model: QNetwork = net) -> int:
            with torch.no_grad():
                return int(model(torch.from_numpy(s).unsqueeze(0)).argmax(dim=1).item())

        dqn_runs.append(evaluate_policy_episodes(dqn_fn, splits, split="test"))

    dqn_df = pd.DataFrame(dqn_runs)
    dqn_water = float(dqn_df["water_l_ha"].mean())
    dqn_saving = (timer_water - dqn_water) / timer_water * 100.0
    rows.append(
        {
            "policy": "DQN_5Seeds",
            "water_l_ha_mean": round(dqn_water, 1),
            "water_l_ha_std": round(float(dqn_df["water_l_ha"].std()), 1),
            "stress_days_mean": round(float(dqn_df["stress_days"].mean()), 2),
            "stress_days_std": round(float(dqn_df["stress_days"].std()), 2),
            "pump_minutes_mean": round(float(dqn_df["pump_minutes"].mean()), 1),
            "pump_minutes_std": round(float(dqn_df["pump_minutes"].std()), 1),
            "runoff_loss_mm_mean": round(float(dqn_df["runoff_loss_mm"].mean()), 2),
            "runoff_loss_mm_std": round(float(dqn_df["runoff_loss_mm"].std()), 2),
            "reward_mean": round(float(dqn_df["reward"].mean()), 2),
            "reward_std": round(float(dqn_df["reward"].std()), 2),
            "water_saving_vs_timer_pct": round(dqn_saving, 2),
        }
    )

    res_df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "irrigation_results.csv"
    res_df.to_csv(out_csv, index=False)

    # Bar chart comparison
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    metrics_to_plot = [
        ("water_l_ha_mean", "Water Applied (L/ha)"),
        ("stress_days_mean", "Moisture Stress Days"),
        ("runoff_loss_mm_mean", "Runoff Loss (mm)"),
        ("reward_mean", "Episode Reward"),
    ]
    colors = ["#6B7280", "#3B82F6", "#10B981", "#D97706"]
    for ax, (col, title) in zip(axes.ravel(), metrics_to_plot):
        ax.bar(res_df["policy"], res_df[col], color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
    fig.suptitle("Irrigation Policy Comparison on Test Hill Plots (2023-2024)", fontsize=13)
    fig.tight_layout()
    fig_path = config.FIGURES_DIR / "irrigation_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(res_df.to_string(index=False))
    print(f"Saved {out_csv} and {fig_path}")
    return res_df


def main() -> int:
    run_irrigation_evaluation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
