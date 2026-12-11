"""Bounded CPU training. Run with python -m neural_snake.train --help."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import torch
from stable_baselines3.common.env_util import make_vec_env

from .checkpoint import UpdatedCheckpoint, atomic_save, prepare_output
from .env import SnakeEnv
from .network import create_model, frozen_pool, parameters, load_resume, model_channels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("runs/first"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--opponent", type=Path, action="append", default=[])
    p.add_argument("--channels", type=int, nargs="+", default=[16, 16])
    p.add_argument("--features", type=int, default=32)
    p.add_argument("--telemetry", action="store_true", help="Write local dashboard data and accept stop requests")
    args = p.parse_args()
    if args.steps < 1 or args.envs < 1 or args.features < 1 or min(args.channels) < 1:
        p.error("steps, envs and architecture sizes must be positive")
    torch.set_num_threads(2)
    prepare_output(args.output)
    pool = frozen_pool(args.opponent)
    resumed = load_resume(args.resume, args.seed)
    env = make_vec_env(lambda: SnakeEnv(opponent_pool=pool, track_board=args.telemetry,
                                         observation_channels=model_channels(resumed)),
                       n_envs=args.envs, seed=args.seed)
    model = create_model(env, args.channels, args.features, args.seed, resumed, verbose=1)
    callback = UpdatedCheckpoint(args.output / "checkpoints")
    starting_steps = model.num_timesteps
    stopped = False
    monitor = None
    if args.telemetry:
        from .telemetry import Telemetry, StopAtBoundary
        monitor = Telemetry(args.output, args.steps)
        try:
            model.learn(total_timesteps=args.steps, callback=[callback, monitor],
                        reset_num_timesteps=not bool(args.resume))
        except StopAtBoundary:
            stopped = True
    else:
        model.learn(total_timesteps=args.steps, callback=callback,
                    reset_num_timesteps=not bool(args.resume))
    atomic_save(model, args.output / "model.zip")
    manifest = {"steps": model.num_timesteps, "requested_additional_steps": args.steps,
                "actual_additional_steps": model.num_timesteps - starting_steps,
                "seed": args.seed, "envs": args.envs, "stopped": stopped,
                "resumed_from": str(args.resume) if args.resume else None,
                "opponents": [str(path) for path in args.opponent] or ["random"],
                "policy_parameters": parameters(model),
                "architecture": model.policy.features_extractor_kwargs,
                "observation_shape": list(model.observation_space.shape),
                "python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if monitor:
        monitor.publish(status="stopped" if stopped else "completed", force=True)
    env.close()


if __name__ == "__main__":
    main()
