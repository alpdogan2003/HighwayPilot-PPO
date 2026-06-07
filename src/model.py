"""Model factory for PPO."""

from stable_baselines3 import PPO

from config import TrainingConfig
from utils import make_env


def build_model(config: TrainingConfig) -> PPO:
    """Build a PPO agent with an MLP policy for kinematic observations."""
    env = make_env(render_mode=None)
    return PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        seed=config.seed,
        verbose=1,
        tensorboard_log="runs/tensorboard",
        policy_kwargs={"net_arch": [256, 256]},
    )
