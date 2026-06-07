"""Utility functions for environment creation, evaluation, and plotting."""

from pathlib import Path
from typing import Optional

import gymnasium as gym
import highway_env  # noqa: F401  # required for environment registration
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.monitor import Monitor

from config import ASSETS_DIR, ENV_CONFIG, TrainingConfig


def make_env(render_mode: Optional[str] = None) -> gym.Env:
    """Create and configure the Highway-Env environment."""
    env = gym.make(TrainingConfig().env_id, render_mode=render_mode)
    env.unwrapped.configure(ENV_CONFIG)
    env.reset(seed=TrainingConfig().seed)
    return Monitor(env)


def evaluate_model(model: object, episodes: int = 8) -> tuple[float, float]:
    """Evaluate a trained SB3 model and return mean/std episode reward."""
    rewards: list[float] = []
    env = make_env(render_mode=None)
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0.0
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += float(reward)
        rewards.append(total_reward)
    env.close()
    return float(np.mean(rewards)), float(np.std(rewards))


def plot_rewards(rewards: list[float], output_path: Path = ASSETS_DIR / "reward_plot.png") -> None:
    """Create a labeled reward graph for the README report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label="Evaluation reward")
    if len(rewards) >= 5:
        window = min(5, len(rewards))
        moving_average = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(rewards)), moving_average, label="Moving average")
    plt.xlabel("Evaluation checkpoint")
    plt.ylabel("Mean episode reward")
    plt.title("PPO Training Performance on Highway-Env")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
