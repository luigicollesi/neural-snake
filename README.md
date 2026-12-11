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

## How it works

* Four snakes on a 15×15 board, moving simultaneously. Last survivor wins. No movement masks.
* Death = -10, fruit = +0.1, win = +10. All other events = 0. Rewards add if events coincide.
* The observation contains raw ordered body segments, health and fruit positions, not computed strategies.
* A small configurable convolutional actor-critic is trained with PPO. Random opponents are a deliberately weak baseline; a frozen checkpoint can replace them.
* Architecture growth and physical neuron/filter removal are planned, not implemented yet.

See [rules and roadmap](docs/design.md).

## GitHub Actions

Open **Actions → Train model → Run workflow**. Choose a bounded number of steps and a seed. The run publishes an artifact named `training` containing the model, checkpoints, metrics and environment manifest. To continue a run, supply its numeric run ID as `resume_run_id`. Set `frozen_opponent` to true to play against the resumed checkpoint (requires a run ID). Download only artifacts you trust: PyTorch/SB3 checkpoints may contain executable serialized objects.

Resume restores policy and optimizer through SB3, but starts fresh games and RNG streams; it is not bitwise continuation. Keep important checkpoints outside expiring Actions artifacts. CI runs tests and a short smoke training, not a full experiment. No scheduled or indefinite jobs.

## Layout

    neural_snake/
      game.py       # rules, state, rewards; no neural dependencies
      env.py        # Gymnasium adapter and observation encoding
      network.py    # configurable CNN
      train.py      # PPO training and checkpointing
      evaluate.py   # reproducible baseline evaluation
    tests/          # rule and environment tests
    docs/design.md  # explicit contracts and future experiments

## References

- [PPO](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
- [Net2Net](https://arxiv.org/abs/1511.05641)
- [PyTorch pruning](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)
