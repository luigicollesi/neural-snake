# Neural Snake

A reproducible experiment: learn to win competitive Snake using reinforcement learning, then find the smallest and fastest policy that preserves competitive performance.

## Quick start (Python 3.12)

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -e ".[dev]"
    python -m pytest
    python -m neural_snake.train --steps 16384 --output runs/first
    python -m neural_snake.evaluate runs/first/model.zip --games 100

On Windows activate with `.venv\Scripts\activate`. The game engine itself uses only the standard library.

## Local desktop training

On Ubuntu/Debian, install Tk if it is missing: `sudo apt install python3-tk` (use the matching package for your Python version if necessary). On Windows, enable Tcl/Tk in the Python installer. Verify with `python -m tkinter`.

    python -m neural_snake.dashboard

The dashboard launches the existing trainer in a separate process. Choose steps, seed, number of environments, CNN widths and dense width; optionally select a trusted PPO checkpoint and frozen opponent checkpoints. New architecture fields are ignored on resume because the saved architecture is restored. Start training, watch sampled real states of environment 1 or play back a complete recorded episode at 1–30 FPS. Live sampling skips turns and never throttles training. The four plots show rolling win/death rates, mean reward, mean episode length and throughput; rolling values use the most recent 100 completed learner episodes across all environments. These are training metrics, not independent evaluation.

Stop & save requests a stop at the next completed PPO update; it does not interrupt a rollout. Wait for the saved status before closing. A completed run automatically populates the resume field, and every new run has a fresh output directory in runs/local/. Clear the field to train from scratch. To resume a checkpoint downloaded from Actions, unzip the outer artifact and select its model.zip. External open-source opponents are not integrated yet.

    python -m neural_snake.train --steps 100000 --telemetry --output runs/manual

Telemetry is optional and adds live.json, history.csv, replay.json and a stop.request convention. Dashboard runs also include train.log. Graph history is saved to CSV; the window displays the last 600 samples. Replay stores a sampled completed episode, not every game. No telemetry or Tk dependency is needed for normal headless Actions runs.

## How it works

* Four snakes on a 15×15 board, moving simultaneously. Last survivor wins. No movement masks.
* Death = -10, fruit = +0.1, win = +10. All other events = 0. Rewards add if events coincide.
* The observation contains raw ordered body segments, health and fruit positions, not computed strategies.
* A small configurable convolutional actor-critic is trained with PPO. Random opponents are a deliberately weak baseline; a frozen checkpoint can replace them.
* Net2Net-style widening, identity-layer insertion, structural pruning, paired evaluation and actor-only export are implemented.

See [rules and roadmap](docs/design.md).

## GitHub Actions

Open **Actions → Train model → Run workflow**. Choose a bounded number of steps and a seed. The run publishes an artifact named `training` containing the model, checkpoints, metrics and environment manifest. To continue a run, supply its numeric run ID as `resume_run_id`. Set `frozen_opponent` to true to play against the resumed checkpoint (requires a run ID). Download only artifacts you trust: PyTorch/SB3 checkpoints may contain executable serialized objects.

Resume restores policy and optimizer through SB3, but starts fresh games and RNG streams; it is not bitwise continuation. Checkpoints are written after completed PPO updates. When a downloaded run lacks a valid final archive, resume restores the highest complete periodic checkpoint. Recovery requires that the artifact actually survived the interruption. Always choose a fresh output directory for training or resize; existing models and checkpoints are protected. PPO rounds requested steps up to a complete rollout; the manifest records both requested and actual additional steps. An explicitly selected champion must have a final model; a missing champion never falls back silently. Keep important checkpoints outside expiring Actions artifacts. CI runs tests and a short smoke training, not a full experiment. No scheduled or indefinite jobs.

## Resize a trained model

    python -m neural_snake.resize grow runs/first/model.zip --channels 24 24 24 --features 48 --output runs/wider
    python -m neural_snake.resize prune runs/wider/model.zip --channels 16 16 16 --features 32 --output runs/smaller
    python -m neural_snake.train --resume runs/smaller/model.zip --opponent runs/first/model.zip --steps 16384 --output runs/tuned
    python -m neural_snake.compare runs/first/model.zip runs/tuned/model.zip --opponent runs/first/model.zip --games 10000 --output runs/comparison.json
    python -m neural_snake.export runs/tuned/model.zip runs/actor.pt

Growth checks logits and values; additional convolutions must have the same width as the preceding layer. Pruning physically removes filters/features by L2 magnitude and preserves depth. Both reset the optimizer and retain inherited steps. Fine-tuning uses only the original rewards.

Use **Actions → Resize model** with a source run ID and target widths. Specify the original champion run ID across repeated pruning to prevent accumulated tolerated losses. The artifact contains a candidate, never an automatic promotion. Read comparison.json: acceptance requires win-rate non-inferiority, fewer actor parameters and faster median CPU inference. Reserve independent seeds and opponents for final confirmation. Small samples may be inconclusive.

Repeat --opponent in the local training CLI to sample frozen historical checkpoints per episode. The Train model workflow supports up to eight historical run IDs (plus the optional resumed checkpoint) and configurable CNN widths for new models. The Resize model workflow supports a configurable evaluation seed.

## Layout

    neural_snake/
      game.py       # rules, state, rewards; no neural dependencies
      env.py        # Gymnasium adapter and observation encoding
      network.py    # configurable CNN
      train.py      # PPO training and checkpointing
      telemetry.py  # optional real-game samples and training metrics
      dashboard.py  # desktop UI, separate trainer process
      evaluate.py   # reproducible baseline evaluation
      resize.py     # growth and pruning
      compare.py    # paired evaluation and CPU benchmark
      export.py     # actor-only export
    tests/          # rule and environment tests
    docs/design.md  # explicit contracts and future experiments

## References

- [PPO](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
- [Net2Net](https://arxiv.org/abs/1511.05641)
- [PyTorch pruning](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)
