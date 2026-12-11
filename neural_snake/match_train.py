"""Local match-budget PPO. Reuses SB3 policy, GAE, buffer and optimizer.

A single environment makes the match cap exact. A short final batch is
trained rather than discarded. Ordinary headless training is unchanged.
"""
import argparse
from pathlib import Path

import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.env_util import make_vec_env

from .checkpoint import UpdatedCheckpoint, atomic_save, prepare_output
from .env import SnakeEnv
from .rewards import DEFAULT_REWARDS
from .network import create_model
from .opponents import load_opponents, opponent_name
from .opponent_manager import OpponentManager, StartupCancelled
from .evaluate import play_episode
from .rotation import Rotation, MatchGoal, validate_pools, validation_lineups
from .telemetry import Telemetry, StopAtBoundary, write_json


def collect(model, env, callback, goal, capacity=256, finish_episode=False):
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
        callback.update_locals({"infos": infos})
        callback.on_step()
        if goal.reason or (finish_episode and dones[0]):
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


def match_batches(model, monitor, goal, output, capacity=256, checkpoint_interval=8192, interleave=False):
    """Yield only completed updates; interleave at an episode boundary.

    Finish the current game before handing shared external services to a
    different learner. Keep callbacks, environment and PPO state alive.
    """
    env = model.get_env()
    checkpoint = UpdatedCheckpoint(output / "checkpoints", interval=checkpoint_interval,
                                   retain=3 if hasattr(monitor,"after_update") else None)
    _, callback = model._setup_learn(1, callback=[checkpoint, monitor],
                                    reset_num_timesteps=False, tb_log_name="match")
    try:
        callback.on_training_start(locals(), globals())
        reason = None
        finishing = False
        while not goal.reason:
            try:
                callback.on_rollout_start()
            except StopAtBoundary:
                reason = "manual_stop"
                break
            target = capacity() if callable(capacity) else capacity
            collect(model, env, callback, goal, target, finish_episode=finishing)
            # Neural Snake uses constant learning-rate and clip schedules.
            model._current_progress_remaining = 1.0
            # A short rollout must not leave a one-sample remainder when
            # a larger minibatch is possible. SB3 skips advantage
            # normalization on truly singleton minibatches.
            used=model.rollout_buffer.buffer_size
            original_batch=model.batch_size
            minibatch=min(original_batch,used)
            while minibatch>2 and used%minibatch==1:
                minibatch-=1
            try:
                model.batch_size=minibatch
                model.train()
            finally:
                model.batch_size=original_batch
            monitor.last_rollout_target=target
            monitor.last_rollout_size=used
            monitor.last_minibatch_size=minibatch
            monitor.completed_steps = model.num_timesteps
            after_update=getattr(monitor,"after_update",None)
            if after_update is not None and not goal.reason:
                after_update(model)
            monitor.publish(force=True)
            if interleave and not goal.reason:
                if bool(model._last_episode_starts[0]):
                    finishing = False
                    # Calibration and optimizer have already consumed this batch.
                    model.rollout_buffer = None
                    yield None
                else:
                    finishing = True
        callback.on_training_end()
        return goal.reason or reason
    finally:
        # SB3 callbacks retain locals, including models, envs and one another.
        # Release the references, without calling checkpoint hooks on a failed update.
        for item in (callback, checkpoint, monitor):
            item.locals = {}
            item.globals = {}


def train_matches(model, monitor, goal, output, capacity=256, checkpoint_interval=8192):
    batches=match_batches(model,monitor,goal,output,capacity,checkpoint_interval)
    try:
        next(batches)
    except StopIteration as end:
        return end.value
    finally:
        batches.close()
    raise RuntimeError("Non-interleaved trainer unexpectedly yielded")


def validation_report(results, total, paths):
    by_opponent = {}
    for path in paths:
        rows = [r for r in results if str(path) in r["opponents"]]
        by_opponent[str(path)] = dict(games=len(rows), wins=sum(r["won"] for r in rows))
    return dict(completed=len(results), total=total, complete=len(results)==total,
                wins=sum(r["won"] for r in results),
                win_rate=sum(r["won"] for r in results)/len(results) if results else None,
                by_opponent=by_opponent, matches=results)


def validate(model, pool, paths, players, rounds, seed, output, stop_path=None, observer_factory=None, on_progress=None, reward_config=DEFAULT_REWARDS):
    """Frozen policy, separate opponents and seeds; no optimizer updates."""
    stop_path = stop_path or output/"stop.request"
    lineups = list(validation_lineups(len(pool), players-1, rounds))
    results = []
    for i, lineup in enumerate(lineups):
        if stop_path.exists():
            break
        torch.manual_seed(seed+i)
        env = SnakeEnv(players=players, opponent_pool=pool, fixed_lineup=lineup,reward_config=reward_config)
        try:
            if observer_factory is None:
                result = play_episode(model, env, seed+i)
            else:
                result = play_episode(model, env, seed+i, on_frame=observer_factory(lineup))
        finally:
            env.close()
        results.append(dict(opponents=[str(paths[j]) for j in lineup], **result))
        write_json(output/"validation.json", validation_report(results, len(lineups), paths))
        if on_progress is not None:
            on_progress(len(results),len(lineups))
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
    p.add_argument("--opponent", action="append", default=[])
    p.add_argument("--validation", action="append", default=[])
    p.add_argument("--validation-rounds", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.matches < 0 or not 0 <= args.seed < 2**31 or args.validation_rounds < 1 or min(args.channels) < 1 or args.features < 1:
        p.error("Invalid match configuration")
    validate_pools(args.opponent, args.validation, args.players-1)
    prepare_output(args.output)
    torch.set_num_threads(2)
    with OpponentManager(args.output,args.players) as services:
        try:
            run_matches(args,services)
        except StartupCancelled:
            print("Opponent startup cancelled",flush=True)


def run_matches(args,services):
    pool=load_opponents(services.resolve(args.opponent))
    rotation = Rotation(len(pool), args.players-1)
    goal = MatchGoal(len(pool), args.matches or None)
    env = make_vec_env(lambda: SnakeEnv(players=args.players, opponent_pool=pool,
                                       rotation=rotation, track_board=True),
                       n_envs=1, seed=args.seed)
    try:
        model = create_model(env, args.channels, args.features, args.seed, args.resume)
        monitor = Telemetry(args.output, None, goal=goal, opponent_names=[opponent_name(p) for p in args.opponent])
        reason = train_matches(model, monitor, goal, args.output)
    finally:
        env.close()
    services.close()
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
        heldout=load_opponents(services.resolve(args.validation))
        report = validate(model, heldout, args.validation,
                          args.players, args.validation_rounds, args.seed+2**31, args.output)
        monitor.publish(status="completed" if report["complete"] else "validation_interrupted", force=True)
    else:
        monitor.publish(status="stopped", force=True)


if __name__ == "__main__":
    main()
