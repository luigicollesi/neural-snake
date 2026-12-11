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

The dashboard opens a mode selector (1x1 or four-player battle royale), match cap (0 means unlimited), seed, architecture and separate training/validation checkpoint selectors. A single environment guarantees an exact episode cap and unambiguous chronological wins. Select at least two training and one validation checkpoints for 1x1; six training and three validation for battle royale. Identical archive bytes cannot occur twice or in both pools. Rotation never reuses an opponent in adjacent training matches. Win streak coverage resets on every loss/draw. Training stops at the match cap OR after winning against all training opponents in one consecutive streak; 0 removes the cap. A battle royale win covers all three opponents. Learner death ends its episode, as in headless training. PPO updates the final short batch before saving. Manual stop completes the current update and skips validation (or interrupts validation between matches). Validation uses frozen policy weights, separate checkpoints and seeds, and writes validation.json. Battle royale validation reports group wins, not individual duel results.

The existing step-based CLI and GitHub Actions remain unchanged. External open-source bots are not integrated yet; the selector currently accepts trusted compatible PPO checkpoints. Local training writes live.json, history.csv, replay.json, train.log and model.zip to a fresh runs/local/ directory. New architecture fields are ignored on resume. Live sampling does not throttle training; replay is sampled. No telemetry or Tk dependency is needed for ordinary headless Actions runs.

## How it works

* Four snakes on a 15×15 board, moving simultaneously. Last survivor wins. No movement masks.
* Death = -10, fruit = +0.1, win = +10. All other events = 0. Rewards add if events coincide.
* New models receive 25 normalized observation planes: the original 13 head/body/health/fruit planes plus length and head X/Y for each of four slots. No computed strategies.
* Existing 13-plane checkpoints resume in their original schema and can participate as frozen opponents against new models. They do not learn from the added planes unless retrained in the new schema. Growth, pruning, evaluation and export preserve the checkpoint's schema.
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
      network.py    # configurable CNN, shared PPO factory and frozen opponents
      train.py      # standard step-based PPO training
      match_train.py # exact match-budget collector and held-out validation
      rotation.py   # opponent rotation and stopping rule
      checkpoint.py # atomic saving, periodic checkpoints and recovery
      telemetry.py  # optional real-game samples and training metrics
      dashboard.py  # desktop UI, separate trainer process
      evaluate.py   # shared episode runner and baseline evaluation
      resize.py     # growth and pruning
      compare.py    # paired evaluation and CPU benchmark
      export.py     # actor-only export
    tests/          # rule and environment tests
    docs/design.md  # explicit contracts and future experiments

## Observation schema

The tensor is float32, channel-first (25 × 15 × 15 by default), with values in [0,1]. Slot 0 is the observer; other slots follow cyclic player order. Planes 0–11 contain head, ordered body and health per slot; plane 12 contains fruit. Planes 13–24 contain three constant planes per slot: length / board area, head x / (size−1), head y / (size−1). Dead/unused slots are zero. The head/body masks distinguish a valid position on coordinate zero from an absent snake. Two-player and four-player modes use the same schema. Legacy checkpoints keep the identical 13-plane prefix. The CNN reads its channel count from the environment; no fixed input width in the network. No game rules or rewards changed.

## References

- [PPO](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
- [Net2Net](https://arxiv.org/abs/1511.05641)
- [PyTorch pruning](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)
