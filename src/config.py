"""Configuration values for the Highway-Env PPO project."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT_DIR / "assets"
MODELS_DIR = ROOT_DIR / "models"
VIDEOS_DIR = ROOT_DIR / "videos"
RUNS_DIR = ROOT_DIR / "runs"


@dataclass(frozen=True)
class TrainingConfig:
    """Central configuration for reproducible training."""

    env_id: str = "highway-fast-v0"
    total_timesteps: int = 20_000
    half_timesteps: int = 10_000
    seed: int = 42
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 10
    clip_range: float = 0.2
    ent_coef: float = 0.01
    eval_episodes: int = 8
    video_episodes: int = 2


ENV_CONFIG: dict[str, Any] = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 10,
        "features": ["presence", "x", "y", "vx", "vy"],
        "features_range": {
            "x": [-100, 100],
            "y": [-100, 100],
            "vx": [-30, 30],
            "vy": [-30, 30],
        },
        "absolute": False,
        "order": "sorted",
    },
    "action": {"type": "DiscreteMetaAction"},
    "lanes_count": 4,
    "vehicles_count": 50,
    "duration": 40,
    "initial_spacing": 2,
    "collision_reward": -1.0,
    "right_lane_reward": 0.1,
    "high_speed_reward": 0.4,
    "lane_change_reward": -0.05,
    "reward_speed_range": [20, 30],
    "normalize_reward": True,
}
