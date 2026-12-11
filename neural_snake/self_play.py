"""Independent PPO: one trajectory per participant, simultaneous game moves.

All policies remain fixed throughout the collected rounds.
Each complete trajectory is used in exactly one PPO update batch.
"""
import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer

from .env import observe
from .game import Game
from .rewards import DEFAULT_REWARDS

BUFFER_FIELDS=("observations","actions","rewards","returns","episode_starts","values","log_probs","advantages")


class RoundBatch:
    """Bounded on-policy accumulation; never cross a policy update."""
    def __init__(self,count,target=256,maximum=1024,max_rounds=32):
        self.count=count
        self.target,self.maximum,self.max_rounds=target,maximum,max_rounds
        self.parts=[[] for _ in range(count)]
        self.sizes=[0]*count
        self.rounds=0

    def add(self,buffers):
        if set(buffers)!=set(range(self.count)) or any(b.buffer_size<1 for b in buffers.values()):
            raise ValueError("Incomplete population round")
        for i,b in buffers.items():
            self.parts[i].append(b)
            self.sizes[i]+=b.buffer_size
        self.rounds+=1

    @property
    def ready(self):
        return min(self.sizes)>=self.target or max(self.sizes)>=self.maximum or self.rounds>=self.max_rounds

    def drain(self):
        if not self.rounds:
            return {}
        merged={}
        for i,parts in enumerate(self.parts):
            b=parts[0]
            if len(parts)>1:
                # GAE is already computed per completed episode, so no
                # advantage can leak across two independent games.
                for key in BUFFER_FIELDS:
                    setattr(b,key,np.concatenate([getattr(p,key) for p in parts],axis=0))
                b.buffer_size=b.pos=self.sizes[i]
                b.full=True
            merged[i]=b
        self.parts=[[] for _ in range(self.count)]
        self.sizes=[0]*self.count
        self.rounds=0
        return merged


def play_match(models, group, seed, *, learn, on_frame=None, max_turns=1000, reward_config=DEFAULT_REWARDS):
    if len(set(group)) != len(group) or any(i not in range(len(models)) for i in group):
        raise ValueError("Invalid self-play group")
    game = Game(players=len(group), seed=seed, max_turns=max_turns, reward_config=reward_config)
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
                  turns_played={str(i):game.snakes[seat].turns_played for seat,i in enumerate(group)},
                  survived_turns={str(i):game.snakes[seat].survived_turns for seat,i in enumerate(group)},
                  fruits_eaten={str(i):game.snakes[seat].fruits_eaten for seat,i in enumerate(group)},
                  death_causes={str(i):game.snakes[seat].death_causes for seat,i in enumerate(group)},
                  reward_bonus={str(i):game.snakes[seat].reward_bonus for seat,i in enumerate(group)},
                  reward_loss={str(i):game.snakes[seat].reward_loss for seat,i in enumerate(group)},
                  victory_kind={str(i):game.snakes[seat].victory_kind for seat,i in enumerate(group)},
                  survivors=[i for seat,i in enumerate(group) if game.snakes[seat].alive])
    for i,buffer in buffers.items():
        used = max_turns if buffer.full else buffer.pos
        for name in BUFFER_FIELDS:
            array=getattr(buffer,name)
            # Do not retain a 1,000-turn allocation for a short trajectory.
            setattr(buffer,name,array[:used].copy() if used<max_turns else array)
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
        epochs,batch_size=model.n_epochs,model.batch_size
        try:
            model.n_epochs=min(epochs,5)
            # Avoid a final one-sample minibatch where advantage
            # normalization is undefined; SB3 handles a one-step batch.
            if buffer.buffer_size>1:
                model.batch_size=min(batch_size,buffer.buffer_size)
                while model.batch_size>2 and buffer.buffer_size%model.batch_size==1:
                    model.batch_size-=1
            model.train()
        finally:
            model.n_epochs,model.batch_size=epochs,batch_size
            # PPO is on-policy: this batch will never be used again.
            model.rollout_buffer = None
