"""Greedy, seed-paired evaluation isolated from the training environment."""
from collections import Counter
import random
import numpy as np
import torch
from .env import SnakeEnv
from .rewards import DEATH_KEYS


def evaluate_policy(model, pool, rewards, seed, games, on_progress=None):
    py, np_state, th = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    mode = model.policy.training
    rows = []
    try:
        for i in range(games):
            # Reuse a fixed, disjoint seed panel across algorithms and checkpoints.
            scenario = (seed + 2**31 + i) % 2**32
            random.seed(scenario)
            np.random.seed(scenario)
            torch.manual_seed(scenario)
            env = SnakeEnv(players=2, opponent_pool=pool, fixed_lineup=(i % len(pool),), reward_config=rewards)
            try:
                obs, _ = env.reset(seed=scenario)
                total = 0.
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    if terminated or truncated:
                        rows.append(dict(scenario=i, seed=scenario, opponent=i % len(pool),
                                         won=int(info["won"]), died=int(info["died"]), draw=int(info["draw"]),
                                         survival=info["survived_turns"], fruits=info["fruits_eaten"],
                                         reward=total, death_causes=";".join(info["death_causes"])))
                        break
            finally:
                env.close()
            if on_progress is not None:
                on_progress(i+1, games)
    finally:
        model.policy.set_training_mode(mode)
        random.setstate(py)
        np.random.set_state(np_state)
        torch.random.set_rng_state(th)
    causes = Counter(c for row in rows for c in row["death_causes"].split(";") if c)
    metrics = dict(games=games, win_rate=sum(r["won"] for r in rows)/games,
                   survival=sum(r["survival"] for r in rows)/games,
                   fruits=sum(r["fruits"] for r in rows)/games,
                   reward=sum(r["reward"] for r in rows)/games,
                   **{f"deaths_{k}":causes[k] for k in DEATH_KEYS})
    return metrics, rows
