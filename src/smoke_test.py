"""Small environment smoke test before long training."""

from utils import make_env


def main() -> None:
    """Run a random policy for a few steps to verify installation."""
    env = make_env(render_mode=None)
    obs, _ = env.reset()
    total_reward = 0.0
    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, done, truncated, _ = env.step(action)
        total_reward += float(reward)
        if done or truncated:
            break
    env.close()
    print(f"Smoke test passed. Reward over 20 random steps: {total_reward:.3f}")


if __name__ == "__main__":
    main()
