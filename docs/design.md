# Rules and research contract

## Rules (v0.1)

Board 15×15; four length-three snakes start at shuffled corners with random inward orientation. All four submit an absolute direction at each tick. Reverse is allowed by the API and normally causes self-collision. No action mask or pathfinding. Food is maintained at four cells when space permits. Health starts at 100, decreases by one each turn and resets to 100 on eating. Food is consumed and growth occurs before collision resolution, including when a snake dies that turn. Rewards add: fruit +0.1, death -10, sole surviving winner +10. No other rewards. Moving into any proposed non-head segment kills; a vacated tail is safe unless another collision occurs. Head-to-head: unique longest proposed body survives the head contest; tied longest kills all contenders. Other collision rules still apply independently. Dead bodies disappear after simultaneous resolution. A 1000-turn cap with multiple survivors is a draw (Gymnasium truncation for living agents). Death or victory terminates that agent's episode. No extra survival or opponent-death rewards.

## Experiments

1. Validate deterministic game rules and observation consistency; measure simulator throughput.
2. Train a small PPO policy against random actions, a deliberately weak sanity baseline.
3. Add frozen checkpoint opponents and later a diverse historical pool; use held-out seeds/opponents. Report win rate, uncertainty and match counts, not classification accuracy.
4. Compare wider/deeper CNNs and function-preserving expansion (Net2Net); verify outputs before fine-tuning. Compare against independently trained small policies with matched budgets.
5. Remove entire neurons/channels and physically resize dependent tensors; fine-tune with only original rewards. Preserve immutable champion. Validate non-inferiority on held-out competition with confidence intervals and measure parameter count, batch-one CPU latency and memory.
6. Export actor-only policy and measure again. Do not claim global minimality or zero loss from finite tests.

Version 0.2 provides explicit growth/pruning commands, a frozen-opponent pool accessible from CLI and Actions, paired comparison and actor-only export. Automatic plateau detection, league management and iterative architecture search remain future work. Random opponents can die quickly: their win rate is not evidence of sophisticated strategy. A finite evaluation budget cannot guarantee equivalent performance. The observation deliberately contains only game-state information, without engineered strategy features.

Training on Actions is bounded and manual; use self-hosted runners for sustained compute. No automatic infinite resubmission.

## Resize contract

Growth duplicates filters/features and divides outgoing weights by multiplicity. Appended equal-width identity convolutions preserve nonnegative ReLU outputs. Verify logits and critic values. Pruning ranks incoming weights by L2 norm and physically slices all dependent tensors. No masks remain. The optimizer is reset. The gate compares the candidate with an immutable champion using paired seeds and conservative exact binomial bounds on discordant outcomes with Bonferroni correction across matchups. It checks win rate and CPU median actor latency, not Elo or universal equivalence. Shared-runner timing is noisy; confirm on target hardware. Use separate held-out seeds and opponents for final confirmation.

## Audit 0.2.2

CheckpointCallback saved during rollout collection before PPO updates; the new callback saves at the next rollout start and at training end. The regression test observes zero updates at the old step-8 save point and one update in the recovered step-8 checkpoint. Atomic replacement protects against partially written model archives. Recovery chooses the highest complete numbered checkpoint only when a valid final archive is unavailable. Existing experiment output directories are protected. Explicit champion selection must fail if the artifact has no final model, instead of changing the reference. PPO rounds step requests to full rollouts; record actual steps in the manifest. No game rules or rewards changed.

## Maintenance 0.4.1

The standard and match-budget trainers share a PPO factory, architecture configuration, frozen-opponent adapter and checkpoint callback. Evaluation, comparison and held-out validation share the deterministic learner episode runner; each caller retains its original seed schedule. The exact match-budget collector remains separate because standard SB3 learn uses a step budget and fixed rollouts. Rewards, game rules, checkpoint shape, CLI and workflow inputs are unchanged. No dependency upgrade.

## Observation schema 0.5

New models use 25 float32 planes. The first 13 retain the exact legacy semantics; append length / area, head x / (size-1), head y / (size-1) for each cyclic player slot. Dead or unused slots are zero. These are direct state values, not reward shaping or calculated strategy. Old checkpoints resume with 13 planes and preserve their original weights/optimizer; mixed-schema evaluation and frozen opponents adapt by slicing the unchanged prefix. Architecture transforms preserve the source schema. New checkpoints must use a matching actor input shape. No automatic legacy weight migration is performed.
