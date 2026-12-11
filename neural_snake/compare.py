"""Paired win-rate non-inferiority and single-thread CPU actor benchmark."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.stats import beta
import torch
from stable_baselines3 import PPO

from .env import SnakeEnv
from .resize import parameters


def wins(model, opponent, games, seed):
    env = SnakeEnv(opponent=(lambda obs: opponent.predict(obs, deterministic=False)[0])
                   if opponent is not None else None)
    results = []
    for i in range(games):
        torch.manual_seed(seed+i)
        obs, _ = env.reset(seed=seed+i)
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, truncated, info = env.step(action)
            if done or truncated:
                results.append(int(info["won"]))
                break
    env.close()
    return np.asarray(results)


def paired_bound(reference, candidate, alpha):
    """Exact conservative lower bound for P(gain) - P(loss)."""
    n = len(reference)
    gain = int(np.sum(candidate > reference))
    loss = int(np.sum(candidate < reference))
    lower_gain = float(beta.ppf(alpha/2, gain, n-gain+1)) if gain else 0.0
    upper_loss = float(beta.ppf(1-alpha/2, loss+1, n-loss)) if loss < n else 1.0
    return dict(games=n, reference_win_rate=float(reference.mean()),
                candidate_win_rate=float(candidate.mean()), gains=gain, losses=loss,
                delta=(gain-loss)/n, lower_bound=lower_gain-upper_loss)


@torch.no_grad()
def benchmark(model, iterations=500):
    policy = model.policy
    obs = torch.from_numpy(SnakeEnv().reset(seed=1)[0]).unsqueeze(0)
    def actor():
        return policy.action_net(policy.features_extractor(obs))
    for _ in range(50):
        actor()
    samples = []
    for _ in range(iterations):
        start = perf_counter_ns()
        actor()
        samples.append((perf_counter_ns()-start)/1e6)
    return dict(training_parameters=parameters(model),
                actor_parameters=sum(p.numel() for p in policy.features_extractor.parameters())
                                 + sum(p.numel() for p in policy.action_net.parameters()),
                p50_ms=float(np.percentile(samples, 50)),
                p95_ms=float(np.percentile(samples, 95)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--opponent", type=Path, action="append", default=[])
    p.add_argument("--games", type=int, default=1000, help="Per opponent")
    p.add_argument("--seed", type=int, default=200000)
    p.add_argument("--margin", type=float, default=0.005)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.games < 1 or not 0 <= args.margin < 1:
        p.error("Invalid games or margin")
    torch.set_num_threads(1)
    reference = PPO.load(args.reference, device="cpu")
    candidate = PPO.load(args.candidate, device="cpu")
    opponents = [None] + args.opponent
    reports = []
    for path in opponents:
        opponent = PPO.load(path, device="cpu") if path is not None else None
        r = wins(reference, opponent, args.games, args.seed)
        c = wins(candidate, opponent, args.games, args.seed)
        report = paired_bound(r, c, 0.05/len(opponents))
        report["opponent"] = str(path) if path is not None else "random"
        reports.append(report)
    before, after = benchmark(reference), benchmark(candidate)
    equivalent = all(r["lower_bound"] >= -args.margin for r in reports)
    report = dict(seed=args.seed, margin=args.margin, confidence=0.95,
                  reference=str(args.reference), candidate=str(args.candidate),
                  matchups=reports, non_inferior=equivalent,
                  smaller=after["actor_parameters"] < before["actor_parameters"],
                  faster=after["p50_ms"] < before["p50_ms"],
                  reference_benchmark=before, candidate_benchmark=after)
    report["pruning_accepted"] = equivalent and report["smaller"] and report["faster"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
