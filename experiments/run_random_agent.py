"""Run several episodes with a random policy to validate FruitEnv."""

from __future__ import annotations

import argparse

from agents import RandomAgent
from config import FruitEnvConfig
from environment import FruitEnv
from rl import EpisodeRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observation-mode", choices=("position", "odor"), default="odor")
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render the episodes in a Pygame window (default: enabled).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes must be positive")
    config = FruitEnvConfig(
        observation_mode=args.observation_mode,
        render_mode="human" if args.render else None,
        seed=args.seed,
    )
    env = FruitEnv(config)
    agent = RandomAgent(env.action_space, seed=args.seed)
    runner = EpisodeRunner(env, agent)

    try:
        for episode in range(1, args.episodes + 1):
            result = runner.run_episode(seed=args.seed + episode - 1)
            print(f"Episode {episode}")
            print(f"Reward: {result.total_reward:.2f}")
            print(f"Steps: {result.steps}")
            print(f"Target reached: {result.target_reached}")
            print()
    finally:
        env.close()


if __name__ == "__main__":
    main()

