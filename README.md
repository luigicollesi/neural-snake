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

The desktop dashboard is population-first: choose 1x1 (four models) or Battle Royale (eight models), configure opponents and press **Iniciar treinamento**. It always passes --matches 0 and uses the default neural architecture and validation protocol; a new seed is generated and recorded per run. Qualification, self-play, frozen verification and held-out validation advance automatically. There is no user-defined match or training-step budget. The simulator's existing 1000-turn per-match draw rule remains unchanged; it cannot certify convergence. CLI match_train and population still accept bounded budgets for reproducible experiments. Select at least two training and one validation opponents for 1x1; six training and three validation for battle royale. Identical serialized policy payloads cannot occur twice or in both pools. Training rotation, reward and qualification rules remain unchanged.

The existing step-based CLI and GitHub Actions remain unchanged. **Adversários** lists the nine existing community opponents. Set **Auto / URL local** to `auto` (default for new configurations), or click **Inicialização automática** then **Salvar seleção** for existing configurations. An explicit local HTTP URL connects to an existing service without starting or stopping it; a blank entry is inactive. Imported trusted PPO ZIPs still work. Settings persist at ~/.neural-snake/opponents.json.

Automatic startup requires Git, Cargo (only if Snork must be compiled), and Docker running with permission to build and launch containers. On Windows use Docker Desktop in Linux-container mode; native Windows execution has not yet been integration-tested. On Linux the existing Snake Zoo cache at ~/.cache/snake-zoo/repos is reused (XDG_CACHE_HOME honored). Set NEURAL_SNAKE_OPPONENT_CACHE to override the repository cache path. Missing repositories are cloned from their known upstream URLs; existing checkouts are not reset or updated. Snork uses its existing release server binary or builds it using Cargo. Snek uses a generated copy of its upstream Dockerfile with DISABLE_BOOTSNAP_COMPILE_CACHE=1 before asset compilation, to work around the Ruby 3.0 / Bootsnap 1.7.5 incompatibility without changing its strategy or locked gems. Caterpillar's generated Dockerfile migrates both stages from Debian Bullseye to Bookworm, combines package-index updates and installation, installs runtime libraries, checks dynamic linking, and configures CMake with CMAKE_BUILD_TYPE=Release instead of the invalid configure-time --config argument while retaining the upstream C++ build and tests. The generated recipe also fixes the dangling reference to a temporary SnakeBody::Piece in move_comparator.cpp by copying the neck Point, without modifying the cached upstream checkout or disabling DontBreakYourNeck. Other services use Docker with upstream Dockerfiles or local build recipes for the Python, Java and Node bots without Dockerfiles. Image names incorporate checkout revision and Dockerfile contents; native binaries and images are reused. Checkout revisions and startup commands are logged; this is not a fully pinned supply chain. All managed services bind to loopback, with automatically chosen host ports. The trainer probes metadata (legacy ping for Robosnake) and a start/move/end exchange on the 15x15 board before use. Invalid moves or failed startup abort rather than substituting a random opponent. The training services are stopped before self-play; validation services start only for held-out evaluation. Normal completion, errors and safe stops clean up owned services, not manual endpoints. Failed start acknowledgements still trigger best-effort end requests; failures ending one opponent do not prevent cleanup of the others. Setup subprocesses use private POSIX process groups (best-effort taskkill on Windows) and owned Docker containers are removed with anonymous volumes. Qualification environments and completed self-play buffers are released; checkpoints preserve policy and optimizer, not expired trajectory buffers. A hard kill or Docker daemon failure may leave containers behind; inspect `docker ps --filter name=neural-snake-`. The initial build can download dependencies and take significant time. See train.log in the temporary run directory if setup fails. Verify upstream licenses before redistribution. The original bots are not bundled and their competitive strength and full-match compatibility remain unverified. Dashboard training writes live.json, history.csv, replay.json, train.log, model.zip and periodic checkpoints to a private session directory under the OS temporary directory (normally /tmp on Linux). Nothing is written to runs/local/ by the dashboard. After training finishes or stops, click **Exportar modelos** and choose individual or collective export to a permanent destination. Individual exported ZIPs preserve policy and optimizer and remain resumable via the CLI or eligible for growth/pruning. The population interface does not resume a whole population. Interrupted runs with a complete periodic checkpoint can also be exported. Export checks archive integrity and copies atomically; the original temporary files are kept until closing the dashboard. The dashboard warns before discarding unexported models, deletes the preceding temporary session after a new run starts successfully, and removes its workspace on normal exit. OS temporary-file cleanup after an abnormal exit or reboot depends on the system configuration: do not rely on temporary storage for persistence. Export before closing or restarting. For a deployment-only actor, run `python -m neural_snake.export /path/to/model.zip /path/to/actor.pt` after exporting the model. New architecture fields are ignored on resume. Live sampling does not throttle training; replay is sampled. No telemetry or Tk dependency is needed for ordinary headless Actions runs.

## Population training

Choose the game mode in the dashboard; population training is the sole desktop workflow. All members start independently and qualify sequentially to limit CPU/RAM. Every member must beat all selected training opponents in a consecutive streak before self-play begins. No training budget is imposed by the desktop. The headless CLI retains optional match limits for tests and research. The desktop shows local phase progress, model qualification, self-play win/full-board-draw rates, independent validation win rates, independent highlights for every model (4 in duel, 8 in battle royale), and a bounded recent occupancy chart. Highlights are based on actual game transitions: fruit +0.1, death -10, victory +10 and full-board draw 0. Each event type retains only its latest clip per member, with up to six preceding frames, the event frame, and up to three subsequent frames in the same match. The UI plays these at four frames per second, holds the event and final frames, and offers clickable M/V/I/F counters for replay. Counts include qualification, self-play, verification and validation; labels distinguish the phases. No new rewards or sleeps are introduced in training. Events are sampled for display, not exhaustively queued. The trainer writes dirty highlight files at most once per second per member (plus phase-boundary flushes); the UI polls changed telemetry every 250 ms and reads only a bounded tail of CSV history. Population qualification no longer writes whole-match replay files; the old headless telemetry mode is preserved.

Self-play uses 3 duel rounds (6 matches) or 35 shuffled complementary four-player rounds (70 matches). Every model participates once per round; all moves are simultaneous and every participant receives only the original game rewards. Each policy remains frozen while both matches are collected; then independent PPO updates are applied to complete trajectories, including shorter batches. The two arenas are simulated sequentially, not in separate processes. Full-board draws require all original participants alive and all 225 cells occupied; other draws do not qualify. A successful learning cycle triggers a separate frozen deterministic verification cycle on fresh seeds. A failed verification resumes training. Once verification passes, every model is evaluated against the held-out pool. There is no guarantee of convergence, and self-play can run indefinitely. Stop safely at a round boundary or during qualification, and export intermediate models. The population export is an outer ZIP containing individually resumable model_A.zip etc., population.json, self_play.csv and available validation/history reports. Extract before using individual checkpoints. The dashboard also supports individual checkpoint export; population-wide resume is not implemented.

The individual training option, headless training and 13-channel CNN remain available. In duels both seats encode their opponent in planes 3–5; unused slots are zero. Population export requires every expected member and selects the most recent complete checkpoint for each member, including qualification recovery. checkpoint_manifest.json records exact exported steps and source files; live metrics may be ahead of saved steps after a crash. Self-play saves at cycle boundaries or safe stop, not every round. Individual checkpoints remain reusable; this does not guarantee exact population-wide recovery.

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

## References

- [PPO](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
- [Net2Net](https://arxiv.org/abs/1511.05641)
- [PyTorch pruning](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)

### Desktop progress and logs

The integrated console follows `train.log` incrementally, with bounded reads and a bounded display buffer. Setup progress counts actual completed milestones (source, build/cache, service launch, metadata and match preflight for automatic bots; one check/load milestone for manual endpoints or imported policies). Each model is counted as initialized only after its checkpoint is saved. Qualification shows current consecutive-win opponent coverage, which can decrease after a loss; self-play shows full-board draws achieved within the current cycle, with completed rounds separately displayed. Frozen verification and held-out validation show their actual completed objectives. Percentages describe the current phase, not a time estimate or a guarantee of convergence. Validation opponents are still prepared only when needed.

### Adaptive population growth

Each learner records the original positive and negative reward components per completed game. Three consecutive rotation-aligned windows of at least 100 matches are compared; if both changes show net gain below 0.25, bonus gain below 0.10 and penalty reduction below 0.25 per match, and at least 4,096 trained transitions have elapsed since initialization/growth, the model can grow. Width increases by 25% (rounded up); every third expansion adds a same-width identity convolution. Growth uses function-preserving Net2Net with balanced symmetry-breaking perturbations, tests actor/critic outputs within 1e-4, resets only the optimizer, retains the active environment and step counter, and saves a bounded pre-growth backup plus a growth CSV. Qualification grows only after PPO updates and self-play only after complete cycles that have not attained the integral-draw objective. Frozen verification and validation never grow. A 4 million parameter safety guard prevents unbounded model memory growth; it does not stop learning. Window thresholds are heuristics, not proof of insufficient capacity or convergence. Self-play opponent policies change over time, so its trends are relative. The dashboard reports parameter counts, recent net reward, qualification win rate and reward components for the active model. Automatic population pruning follows frozen convergence verification.

### Sequential population pruning

After a successful full-board self-play cycle and fresh frozen verification, the population enters pruning. One learner at a time tries a 20% width reduction, then individual filter/neuron removals. Candidates that fail the lineup screen may receive a bounded 2,048-transition PPO fine-tune against frozen current peers, including already-reduced members. No demonstration, action mask or reward changes are introduced. Each candidate must pass all distinct lineups, then a fresh 800-game paired audit against its original pre-pruning policy with the same frozen peers and seeds; any observed integral-draw loss rejects it. The one-sided conservative paired bound must be at least -0.005 (95% per candidate, not simultaneous confidence over the search), and the candidate must be smaller and have lower median actor latency. The search ends when no tested single-coordinate width reduction passes; this is a local minimum, not proof of global optimality. The final cohort must again pass a full fresh frozen cycle. If that fails, restore all pre-pruning checkpoints and retest the same games; if the original also fails, resume self-play. Only after a successful gate does held-out validation start. The audit can be expensive for long matches; no global training cap was introduced. Per-member pruning CSVs are exported. The GUI shows completed searches plus the final collective check, not a guessed minimum size.

### Pruning audit refinements (0.7.1)

Paired integral-loss tests evaluate the candidate first and run its reference only on candidate failure. Unobserved gains are conservatively treated as ties, retaining the original lower-bound requirement with fewer games. The complete reduced population must pass both the full frozen lineup cycle and an independent 800-game loss audit against the pre-prune population. Original models are loaded only for failed games, and candidate checkpoints become authoritative only after collective acceptance; interrupted searches restore uncommitted members. Candidate latency is checked before the costly audit using three alternating-order comparisons, and fine-tuning rotates through all distinct peer lineups. Self-play saves at most once per cycle when 60 seconds or 8,192 new transitions are reached, with forced saves before verification and safe stop; population qualification retains the three most recent periodic checkpoints. These changes do not alter the reward function, observations, action space, or natural training goals.

Reward-trend audit: a gain in one reward component no longer hides a larger deterioration in the other; after qualification growth, a match that straddles the architecture change is excluded from the new trend window (not from training or match statistics).


### Second research-based audit (0.7.2)

The current independent PPO implementation keeps all policies fixed while accumulating complete per-agent trajectories across rounds. It updates at a target of 256 transitions per learner, a soft cap of 1,024 for any learner, or 32 collected rounds, whichever comes first. A completed match may exceed the soft cap; the next collection starts with an empty batch. Complete batches are flushed before frozen verification and safe stop. Each trajectory retains its own GAE/returns and is consumed by only one PPO update; compacted arrays release unused preallocated match capacity. Self-play uses at most five PPO epochs and new models use target KL 0.02 (SB3 early-stop heuristic, not a hard divergence guarantee); architecture transforms retain PPO configuration. Qualification and self-play expose the last approximate KL, clip fraction, entropy loss, explained variance, value loss and cumulative optimizer epochs; pending untrained samples are separately reported. Growth runs only after an update and never mixes trajectories from before and after a policy change in a batch.

Research rationale: Schulman et al., *Proximal Policy Optimization Algorithms* (2017), https://arxiv.org/abs/1707.06347; Engstrom et al., *Implementation Matters in Deep Policy Gradients* (ICLR 2020), https://arxiv.org/abs/2005.12729; Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (NeurIPS 2022), https://arxiv.org/abs/2103.01955; Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (NeurIPS 2021), https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html. See also SB3 PPO documentation https://stable-baselines3.readthedocs.io/en/v2.9.0/modules/ppo.html. These results motivate the changes but do not establish optimal hyperparameters for Snake. The chosen thresholds are experimental defaults. No convergence or speedup is claimed without paired, multi-seed experiments. The adaptive capacity and pruning decisions still use the original rewards/objectives; no expert features, action masks, or reward shaping are introduced.


### Third research-based audit (0.7.3)

Population pruning now ranks each layer's filters/units by mean absolute post-ReLU activation on up to 128 reservoir-sampled live states from up to four frozen peer matches, multiplied by outgoing L1 weight mass. Actor and critic outgoing masses are normalized separately for the dense features. Scores are recomputed after each accepted reduction. This contribution heuristic is inspired by the utility measure of Dohare et al. (Nature 2024) and activation diagnostics of Sokar et al. (ICML 2023), not an implementation of the Taylor-loss approximation of Molchanov et al. (CVPR 2019). Manual resize without calibration retains magnitude ranking. Independent screen, paired audits, latency gate and collective rollback are unchanged; calibration games are never used as certification games. Growth additionally checks equivalence on up to 32 recent actual rollout observations, with chunked forward passes; before expansion the sampled fraction of relatively dormant units (normalized mean activity <= 0.1) is recorded per layer. This is a diagnostic, not proof of capacity exhaustion and not automatic neuron recycling. Calibration data is bounded in memory and is not replayed or used as expert supervision.

References: Sokar et al., *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*, ICML 2023, https://proceedings.mlr.press/v202/sokar23a.html; Dohare et al., *Loss of plasticity in deep continual learning*, Nature 2024, https://doi.org/10.1038/s41586-024-07711-7; Molchanov et al., *Importance Estimation for Neural Network Pruning*, CVPR 2019, https://research.nvidia.com/publication/2019-06_importance-estimation-neural-network-pruning; Chen et al., *Net2Net*, ICLR 2016, https://arxiv.org/abs/1511.05641. Calibration size and the dormancy threshold are engineering defaults, not experimentally established optima for Snake. Actual improvement over magnitude pruning requires multi-seed comparison.
