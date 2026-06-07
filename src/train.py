"""Train PPO agent for Highway-Env and save staged checkpoints."""

from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from config import ASSETS_DIR, MODELS_DIR, RUNS_DIR, TrainingConfig
from model import build_model
from utils import evaluate_model, plot_rewards


class EvaluationLogger(BaseCallback):
    """Small callback that periodically evaluates and stores reward values."""

    def __init__(self, eval_freq: int = 10_000) -> None:
        super().__init__()
        self.eval_freq = eval_freq
        self.rewards: list[float] = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq == 0:
            mean_reward, std_reward = evaluate_model(self.model, episodes=4)
            self.rewards.append(mean_reward)
            print(
                f"Step={self.num_timesteps} | "
                f"mean_reward={mean_reward:.3f} ± {std_reward:.3f}"
            )
        return True


def train() -> None:
    """Run staged training: half-trained checkpoint, then final checkpoint."""
    config = TrainingConfig()
    for directory in (MODELS_DIR, ASSETS_DIR, RUNS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    model = build_model(config)
    logger = EvaluationLogger(eval_freq=10_000)

    print("Saving untrained model...")
    model.save(MODELS_DIR / "ppo_untrained")

    print("Training half model...")
    model.learn(total_timesteps=config.half_timesteps, callback=logger)
    model.save(MODELS_DIR / "ppo_half_trained")

    print("Training final model...")
    remaining_steps = config.total_timesteps - config.half_timesteps
    model.learn(total_timesteps=remaining_steps, callback=logger, reset_num_timesteps=False)
    model.save(MODELS_DIR / "ppo_fully_trained")

    rewards_path = Path(RUNS_DIR / "evaluation_rewards.txt")
    rewards_path.write_text("\n".join(str(value) for value in logger.rewards), encoding="utf-8")
    plot_rewards(logger.rewards, ASSETS_DIR / "reward_plot.png")
    print("Training complete. Models and reward plot saved.")


if __name__ == "__main__":
    train()
