"""Local match-budget PPO. Reuses SB3 policy, GAE, buffer and optimizer.

A single environment makes the match cap exact. A short final batch is
trained rather than discarded. Ordinary headless training is unchanged.
"""
import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.env_util import make_vec_env

from .checkpoint import atomic_save, prepare_output
from .env import SnakeEnv
from .network import SnakeCNN
from .rotation import Rotation, MatchGoal, validate_pools, validation_lineups
from .telemetry import Telemetry, write_json


def frozen_pool(paths):
    models = [PPO.load(path, device="cpu") for path in paths]
    return [lambda obs, model=model: model.predict(obs, deterministic=False)[0]
            for model in models]


def collect(model, env, monitor, goal, capacity=256):
    """Collect up to capacity, stopping exactly at the final permitted match."""
    buffer = RolloutBuffer(capacity, model.observation_space, model.action_space,
                           device=model.device, gamma=model.gamma,
                           gae_lambda=model.gae_lambda, n_envs=1)
    model.policy.set_training_mode(False)
    for _ in range(capacity):
        obs = model._last_obs
        with torch.no_grad():
            actions, values, log_probs = model.policy(model.policy.obs_to_tensor(obs)[0])
        actions_np = actions.cpu().numpy()
        next_obs, rewards, dones, infos = env.step(actions_np)
        model.num_timesteps += 1
        model._update_info_buffer(infos, dones)
        # Bootstrap technical truncations only, as in standard SB3 PPO.
        if dones[0] and infos[0].get("TimeLimit.truncated", False):
            with torch.no_grad():
                terminal = model.policy.obs_to_tensor(infos[0]["terminal_observation"])[0]
                rewards = rewards.copy()
                rewards[0] += model.gamma * model.policy.predict_values(terminal).item()
        buffer.add(obs, actions_np.reshape(-1, 1), rewards,
                   model._last_episode_starts, values, log_probs)
        model._last_obs = next_obs
        model._last_episode_starts = dones
        if dones[0]:
            goal.record(infos[0]["lineup"], infos[0]["won"])
        monitor.update_locals({"infos": infos})
        monitor.on_step()
        if goal.reason:
            break
    used = capacity if buffer.full else buffer.pos
    for name in ("observations", "actions", "rewards", "returns",
                 "episode_starts", "values", "log_probs", "advantages"):
        setattr(buffer, name, getattr(buffer, name)[:used])
    buffer.buffer_size, buffer.pos, buffer.full = used, used, True
    with torch.no_grad():
        last_values = model.policy.predict_values(model.policy.obs_to_tensor(next_obs)[0])
    buffer.compute_returns_and_advantage(last_values=last_values, dones=dones)
    model.rollout_buffer = buffer


def train_matches(model, monitor, goal, output, capacity=256):
    env = model.get_env()
    _, callback = model._setup_learn(1, callback=monitor,
                                    reset_num_timesteps=False, tb_log_name="match")
    callback.on_training_start(locals(), globals())
    last_saved = model.num_timesteps
    reason = None
    while not goal.reason:
        if (output / "stop.request").exists():
            reason = "manual_stop"
            break
        collect(model, env, monitor, goal, capacity)
        # Neural Snake uses constant learning-rate and clip schedules.
        model._current_progress_remaining = 1.0
        model.train()
        monitor.completed_steps = model.num_timesteps
        monitor.publish(force=True)
        if model.num_timesteps-last_saved >= 8192:
            atomic_save(model, output/"checkpoints"/f"ppo_{model.num_timesteps}_steps.zip")
            last_saved = model.num_timesteps
    callback.on_training_end()
    return goal.reason or reason


def validation_report(results, total, paths):
    by_opponent = {}
    for path in paths:
        rows = [r for r in results if str(path) in r["opponents"]]
        by_opponent[str(path)] = dict(games=len(rows), wins=sum(r["won"] for r in rows))
    return dict(completed=len(results), total=total, complete=len(results)==total,
                wins=sum(r["won"] for r in results),
                win_rate=sum(r["won"] for r in results)/len(results) if results else None,
                by_opponent=by_opponent, matches=results)


def validate(model, pool, paths, players, rounds, seed, output):
    """Frozen policy, separate opponents and seeds; no optimizer updates."""
    lineups = list(validation_lineups(len(pool), players-1, rounds))
    results = []
    for i, lineup in enumerate(lineups):
        if (output/"stop.request").exists():
            break
        torch.manual_seed(seed+i)
        env = SnakeEnv(players=players, opponent_pool=pool, fixed_lineup=lineup)
        obs, _ = env.reset(seed=seed+i)
        total = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total += reward
            if done or truncated:
                break
        results.append(dict(opponents=[str(paths[j]) for j in lineup],
                            won=info["won"], died=info["died"], draw=info["draw"],
                            turns=info["turns"], reward=total))
        env.close()
        write_json(output/"validation.json", validation_report(results, len(lineups), paths))
    report = validation_report(results, len(lineups), paths)
    write_json(output/"validation.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--players", type=int, choices=[2,4], default=2)
    p.add_argument("--matches", type=int, default=1000, help="0 = unlimited until consecutive-win goal")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--channels", type=int, nargs="+", default=[16,16])
    p.add_argument("--features", type=int, default=32)
    p.add_argument("--resume", type=Path)
    p.add_argument("--opponent", type=Path, action="append", default=[])
    p.add_argument("--validation", type=Path, action="append", default=[])
    p.add_argument("--validation-rounds", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.matches < 0 or not 0 <= args.seed < 2**31 or args.validation_rounds < 1 or min(args.channels) < 1 or args.features < 1:
        p.error("Invalid match configuration")
    validate_pools(args.opponent, args.validation, args.players-1)
    prepare_output(args.output)
    torch.set_num_threads(2)
    pool = frozen_pool(args.opponent)
    rotation = Rotation(len(pool), args.players-1)
    goal = MatchGoal(len(pool), args.matches or None)
    env = make_vec_env(lambda: SnakeEnv(players=args.players, opponent_pool=pool,
                                       rotation=rotation, track_board=True),
                       n_envs=1, seed=args.seed)
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu", seed=args.seed)
    else:
        model = PPO("CnnPolicy", env, device="cpu", seed=args.seed, n_steps=256,
                    batch_size=64, gamma=0.995, gae_lambda=0.95,
                    learning_rate=3e-4, ent_coef=0.01,
                    policy_kwargs=dict(features_extractor_class=SnakeCNN,
                        features_extractor_kwargs=dict(channels=tuple(args.channels),
                                                       features_dim=args.features),
                        normalize_images=False, net_arch=dict(pi=[], vf=[])))
    monitor = Telemetry(args.output, None, goal=goal, opponent_names=[f"{p.parent.name}/{p.name}" for p in args.opponent])
    reason = train_matches(model, monitor, goal, args.output)
    atomic_save(model, args.output/"model.zip")
    manifest = dict(steps=model.num_timesteps, matches=goal.matches, match_limit=goal.limit,
                    stop_reason=reason, players=args.players, seed=args.seed,
                    streak=goal.streak, covered=sorted(goal.covered),
                    training=[str(p) for p in args.opponent],
                    validation=[str(p) for p in args.validation],
                    architecture=model.policy.features_extractor_kwargs)
    write_json(args.output/"manifest.json", manifest)
    if reason != "manual_stop":
        monitor.publish(status="validating", force=True)
        report = validate(model, frozen_pool(args.validation), args.validation,
                          args.players, args.validation_rounds, args.seed+2**31, args.output)
        monitor.publish(status="completed" if report["complete"] else "validation_interrupted", force=True)
    else:
        monitor.publish(status="stopped", force=True)
    env.close()


if __name__ == "__main__":
    main()
