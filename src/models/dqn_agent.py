"""PyTorch CPU Deep Q-Network (DQN) agent for slope-aware hill irrigation."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
from src.models.irrigation_env import ACTION_MINUTES, SlopeIrrigationEnv, load_hill_weather_splits

torch.set_num_threads(1)


class QNetwork(nn.Module):
    """2-hidden-layer MLP Q-network (128 units per layer, Table III)."""

    def __init__(self, state_dim: int = 7, action_dim: int = len(ACTION_MINUTES)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_policy_on_split(
    policy_net: QNetwork,
    splits: dict,
    split: str = "val",
    state_mask: np.ndarray | None = None,
) -> float:
    """Evaluate a QNetwork deterministically across hill locations & slope classes."""
    env = SlopeIrrigationEnv(splits=splits, split=split, seed=config.SEED, noisy_forecast=False)
    policy_net.eval()
    total_rewards: list[float] = []
    crops = ["potato", "cabbage", "tea", "maize"]
    slopes = ["gentle", "moderate", "steep"]

    for i in range(6):
        for s_idx, sc in enumerate(slopes):
            state = env.reset(
                crop=crops[(i + s_idx) % len(crops)],
                slope_class=sc,
                loc_idx=i % len(splits[split]),
                start_idx=10 * (i + 1),
                init_moisture=70.0,
            )
            ep_rew = 0.0
            done = False
            while not done:
                s_in = state * state_mask if state_mask is not None else state
                with torch.no_grad():
                    act = int(policy_net(torch.from_numpy(s_in).unsqueeze(0)).argmax(dim=1).item())
                state, r, done, _ = env.step(act)
                ep_rew += r
            total_rewards.append(ep_rew)
    return float(np.mean(total_rewards))


def train_dqn_single_seed(
    seed: int,
    splits: dict,
    episodes: int = 120,
    gamma: float = 0.95,
    lr: float = 1e-3,
    buffer_size: int = 50_000,
    batch_size: int = 64,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    target_update_steps: int = 200,
    state_mask: np.ndarray | None = None,
    use_runoff_reward: bool = True,
) -> tuple[QNetwork, list[dict], float]:
    """Train one DQN seed and return (best_val_model, log_rows, best_val_reward)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = SlopeIrrigationEnv(splits=splits, split="train", seed=seed, noisy_forecast=True)
    q_net = QNetwork(state_dim=7, action_dim=len(ACTION_MINUTES))
    target_net = QNetwork(state_dim=7, action_dim=len(ACTION_MINUTES))
    target_net.load_state_dict(q_net.state_dict())

    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    replay: deque = deque(maxlen=buffer_size)

    total_steps = 0
    eps_decay_steps = max(1, int(episodes * 120 * 0.75))
    best_val = -float("inf")
    best_state = {k: v.clone() for k, v in q_net.state_dict().items()}
    logs: list[dict] = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        if state_mask is not None:
            state = state * state_mask
        ep_reward = 0.0
        done = False

        while not done:
            eps = max(eps_end, eps_start - (eps_start - eps_end) * (total_steps / eps_decay_steps))
            if random.random() < eps:
                action = random.randrange(len(ACTION_MINUTES))
            else:
                q_net.eval()
                with torch.no_grad():
                    action = int(q_net(torch.from_numpy(state).unsqueeze(0)).argmax(dim=1).item())

            next_state, reward, done, info = env.step(action)
            if not use_runoff_reward:
                # Ablation: remove the -c*runoff_loss term from reward
                reward += 0.50 * info["runoff_loss_mm"]
            if state_mask is not None:
                next_state = next_state * state_mask

            replay.append((state, action, reward, next_state, float(done)))
            state = next_state
            ep_reward += reward
            total_steps += 1

            if len(replay) >= batch_size and total_steps % 2 == 0:
                batch = random.sample(replay, batch_size)
                s_b = torch.from_numpy(np.array([b[0] for b in batch], dtype=np.float32))
                a_b = torch.tensor([b[1] for b in batch], dtype=torch.int64).unsqueeze(1)
                r_b = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                ns_b = torch.from_numpy(np.array([b[3] for b in batch], dtype=np.float32))
                d_b = torch.tensor([b[4] for b in batch], dtype=torch.float32)

                q_net.train()
                q_vals = q_net(s_b).gather(1, a_b).squeeze(1)
                with torch.no_grad():
                    max_next = target_net(ns_b).max(dim=1)[0]
                    target = r_b + gamma * (1.0 - d_b) * max_next

                loss = loss_fn(q_vals, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if total_steps % target_update_steps == 0:
                target_net.load_state_dict(q_net.state_dict())

        val_rew = np.nan
        if ep % 20 == 0 or ep == episodes:
            val_rew = evaluate_policy_on_split(q_net, splits, split="val", state_mask=state_mask)
            if val_rew > best_val:
                best_val = val_rew
                best_state = {k: v.clone() for k, v in q_net.state_dict().items()}

        logs.append(
            {
                "seed": seed,
                "episode": ep,
                "train_reward": round(float(ep_reward), 2),
                "val_reward": round(float(val_rew), 2) if not np.isnan(val_rew) else None,
                "epsilon": round(float(eps), 4),
            }
        )

    best_net = QNetwork(state_dim=7, action_dim=len(ACTION_MINUTES))
    best_net.load_state_dict(best_state)
    return best_net, logs, float(best_val)


def train_5_seeds(episodes: int = 120) -> tuple[pd.DataFrame, Path]:
    """Train 5 DQN seeds, save training log, learning curve, and best model."""
    splits = load_hill_weather_splits()
    seeds = [config.SEED + i for i in range(5)]
    all_logs: list[dict] = []
    overall_best_val = -float("inf")
    overall_best_net: QNetwork | None = None
    best_seed = seeds[0]

    for s in seeds:
        net, logs, val_rew = train_dqn_single_seed(s, splits, episodes=episodes)
        all_logs.extend(logs)
        print(f"DQN seed={s} finished | best_val_reward={val_rew:.2f}", flush=True)
        if val_rew > overall_best_val:
            overall_best_val = val_rew
            overall_best_net = net
            best_seed = s

    log_df = pd.DataFrame(all_logs)
    log_csv = config.RESULTS_DIR / "dqn_training_log.csv"
    log_df.to_csv(log_csv, index=False)

    # Learning curve (mean +/- std across 5 seeds + 10-episode moving average)
    ep_stats = log_df.groupby("episode")["train_reward"].agg(["mean", "std"]).reset_index()
    ma = ep_stats["mean"].rolling(10, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(
        ep_stats["episode"],
        ep_stats["mean"] - ep_stats["std"],
        ep_stats["mean"] + ep_stats["std"],
        alpha=0.2,
        color="#1F4E79",
        label="±1 std (5 seeds)",
    )
    ax.plot(
        ep_stats["episode"],
        ep_stats["mean"],
        alpha=0.5,
        color="#1F4E79",
        label="Mean Episode Reward",
    )
    ax.plot(ep_stats["episode"], ma, color="#D97706", linewidth=2, label="10-Episode Moving Avg")
    ax.set_title("DQN Irrigation Learning Curve (5 Seeds)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward")
    ax.legend()
    fig.tight_layout()
    fig_path = config.FIGURES_DIR / "dqn_learning_curve.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / "dqn_best.pt"
    assert overall_best_net is not None
    torch.save(
        {
            "state_dict": overall_best_net.state_dict(),
            "best_seed": best_seed,
            "best_val_reward": round(overall_best_val, 3),
            "action_minutes": ACTION_MINUTES,
        },
        model_path,
    )
    print(
        f"Saved {log_csv}, {fig_path}, and {model_path} (seed={best_seed}, val={overall_best_val:.2f})"
    )
    return log_df, model_path


def main() -> int:
    train_5_seeds()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
