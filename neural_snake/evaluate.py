"""Evaluate a policy against a fixed random baseline, or a frozen checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import SnakeEnv
from .network import frozen_opponent, load_model
from .rewards import DEFAULT_REWARDS, RewardConfig


def play_episode(model, env, seed, on_frame=None):
    """Run one deterministic learner episode without updating any weights."""
    obs, _ = env.reset(seed=seed)
    if on_frame:
        on_frame(env.game)
    total = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if on_frame:
            on_frame(env.game)
        if terminated or truncated:
            return dict(won=info["won"], died=info["died"], draw=info["draw"],
                        turns=info["turns"], reward=total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--opponent", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--players",type=int,choices=(2,4),default=4)
    p.add_argument("--reward-config",type=Path)
    args = p.parse_args()
    if args.games < 1:
        p.error("games must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = load_model(args.model)
    frozen = load_model(args.opponent) if args.opponent else None
    rewards=RewardConfig.load(args.reward_config) if args.reward_config else DEFAULT_REWARDS
    env = SnakeEnv(opponent=frozen_opponent(frozen),players=args.players,reward_config=rewards)
    try:
        wins = deaths = draws = 0
        returns, turns = [], []
        for i in range(args.games):
            result = play_episode(model, env, args.seed+i)
            wins += int(result["won"])
            deaths += int(result["died"])
            draws += int(result["draw"])
            returns.append(result["reward"])
            turns.append(result["turns"])
        metrics = dict(games=args.games, seed=args.seed, players=args.players,reward_config=rewards.to_dict(), wins=wins, deaths=deaths,
                       draws=draws, win_rate=wins / args.games,
                       mean_reward=float(np.mean(returns)), mean_turns=float(np.mean(turns)),
                       opponent=str(args.opponent) if args.opponent else "random")
        result = json.dumps(metrics, indent=2)
        print(result)
        if args.output:
            args.output.write_text(result)
    finally:
        env.close()


if __name__ == "__main__":
    main()
