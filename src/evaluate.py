"""Evaluate a saved PPO checkpoint."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from config import MODELS_DIR, TrainingConfig
from utils import evaluate_model, make_env


def main() -> None:
    """Load a checkpoint and print mean/std reward."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=MODELS_DIR / "ppo_fully_trained.zip",
        help="Path to the saved PPO model zip file.",
    )
    args = parser.parse_args()

    env = make_env(render_mode=None)
    model = PPO.load(args.model, env=env)
    mean_reward, std_reward = evaluate_model(model, episodes=TrainingConfig().eval_episodes)
    print(f"Mean reward: {mean_reward:.3f} ± {std_reward:.3f}")
    env.close()


if __name__ == "__main__":
    main()
