"""Independent PPO: one trajectory per participant, simultaneous game moves.

All policies remain fixed throughout both matches of a round. Only then
are the independent PPO optimizers updated. No additional rewards.
"""
import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer

from .env import observe
from .game import Game


def play_match(models, group, seed, *, learn, on_frame=None, max_turns=1000):
    if len(set(group)) != len(group) or any(i not in range(len(models)) for i in group):
        raise ValueError("Invalid self-play group")
    game = Game(players=len(group), seed=seed, max_turns=max_turns)
    buffers = {}
    rewards_total = {i: 0.0 for i in group}
    if learn:
        for i in group:
            model = models[i]
            model.policy.set_training_mode(False)
            buffers[i] = RolloutBuffer(max_turns, model.observation_space,
                                       model.action_space, device=model.device,
                                       gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=1)
    if on_frame:
        on_frame(game)
    while not game.finished:
        actions = [0]*4
        pending = {}
        for seat,i in enumerate(group):
            if not game.snakes[seat].alive:
                continue
            model = models[i]
            obs = observe(game, seat)
            if learn:
                with torch.no_grad():
                    action, value, log_prob = model.policy(model.policy.obs_to_tensor(obs)[0])
                actions[seat] = int(action.item())
                pending[seat] = (obs, action.cpu().numpy(), value, log_prob)
            else:
                actions[seat] = int(model.predict(obs, deterministic=True)[0])
        rewards = game.step(actions)
        for seat,i in enumerate(group):
            rewards_total[i] += rewards[seat]
            if learn and seat in pending:
                obs, action, value, log_prob = pending[seat]
                buffer = buffers[i]
                reward = rewards[seat]
                # The existing simulator treats a time cap as truncation.
                if game.finished and game.turn >= game.max_turns and game.winner is None and not game.full_board_draw and game.snakes[seat].alive:
                    with torch.no_grad():
                        reward += models[i].gamma * models[i].policy.predict_values(
                            models[i].policy.obs_to_tensor(observe(game, seat))[0]).item()
                buffer.add(obs[None], action.reshape(1,1), np.array([reward],dtype=np.float32),
                           np.array([buffer.pos == 0]), value, log_prob)
        if on_frame:
            on_frame(game)
    result = dict(group=list(group), winner=group[game.winner] if game.winner is not None else None,
                  full_board_draw=game.full_board_draw, turns=game.turn, occupancy=game.occupancy,
                  rewards={str(i):r for i,r in rewards_total.items()},
                  survivors=[i for seat,i in enumerate(group) if game.snakes[seat].alive])
    for i,buffer in buffers.items():
        used = max_turns if buffer.full else buffer.pos
        for name in ("observations","actions","rewards","returns","episode_starts","values","log_probs","advantages"):
            setattr(buffer,name,getattr(buffer,name)[:used])
        buffer.buffer_size, buffer.pos, buffer.full = used, used, True
        buffer.compute_returns_and_advantage(last_values=torch.zeros(1,device=models[i].device),
                                              dones=np.array([True]))
    return result, buffers


def update_round(models, buffers):
    """Update only after collecting every participant's on-policy experience."""
    if (set(buffers) != set(range(len(models)))
            or len({id(b) for b in buffers.values()}) != len(models)
            or any(not b.full or b.buffer_size < 1 for b in buffers.values())):
        raise ValueError("A round requires one complete trajectory for every model")
    for i,buffer in buffers.items():
        model = models[i]
        model.rollout_buffer = buffer
        model.num_timesteps += buffer.buffer_size
        model._current_progress_remaining = 1.0
        try:
            model.train()
        finally:
            # PPO is on-policy: this batch will never be used again.
            model.rollout_buffer = None
