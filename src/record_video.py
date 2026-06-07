"""Record untrained, half-trained, and fully-trained policy videos."""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO

from config import MODELS_DIR, VIDEOS_DIR, TrainingConfig
from utils import make_env


STAGES = [
    ("untrained", MODELS_DIR / "ppo_untrained.zip"),
    ("half_trained", MODELS_DIR / "ppo_half_trained.zip"),
    ("fully_trained", MODELS_DIR / "ppo_fully_trained.zip"),
]


def record_stage(stage_name: str, model_path: Path) -> Path:
    """Record one model stage as a GIF."""
    env = make_env(render_mode="rgb_array")
    model = PPO.load(model_path, env=env)
    frames: list[np.ndarray] = []

    for _ in range(TrainingConfig().video_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        while not (done or truncated):
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, truncated, _ = env.step(action)

    env.close()
    output_path = VIDEOS_DIR / f"{stage_name}.gif"
    imageio.mimsave(output_path, frames, fps=15)
    return output_path


def combine_gifs(stage_paths: list[Path]) -> None:
    """Create a sequential evolution GIF from individual stage GIFs."""
    combined_frames: list[np.ndarray] = []
    for path in stage_paths:
        combined_frames.extend(imageio.mimread(path))
    imageio.mimsave(VIDEOS_DIR / "evolution.gif", combined_frames, fps=15)


def main() -> None:
    """Generate GIF files for README visual proof."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    stage_paths = [record_stage(stage, path) for stage, path in STAGES]
    combine_gifs(stage_paths)
    print("Videos saved in videos/. Copy videos/evolution.gif to assets/evolution.gif if desired.")


if __name__ == "__main__":
    main()
