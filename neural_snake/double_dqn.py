"""Double DQN using SB3's replay collection and target synchronization."""
import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import DQN
from .dqn_variants import PrioritizedReplay


@torch.no_grad()
def double_q_target(online, target, next_obs, rewards, dones, discounts):
    actions = online(next_obs).argmax(dim=1, keepdim=True)
    values = target(next_obs).gather(1, actions)
    return rewards + (1-dones)*discounts*values


class DoubleDQN(DQN):
    def _update_current_progress_remaining(self, num_timesteps, total_timesteps):
        # Repeated learn() slices must not restart epsilon decay.
        horizon = getattr(self, "experiment_horizon", total_timesteps)
        self._current_progress_remaining = max(0., 1-num_timesteps/max(1,horizon))

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        self.last_exploratory = self.num_timesteps < learning_starts
        return super()._sample_action(learning_starts, action_noise, n_envs)

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        # Same epsilon-greedy behavior as SB3; expose which branch actually ran.
        if not deterministic:
            self.last_exploratory = bool(np.random.rand() < self.exploration_rate)
            if self.last_exploratory:
                if self.policy.is_vectorized_observation(observation):
                    n = (next(iter(observation.values())) if isinstance(observation, dict) else observation).shape[0]
                    return np.array([self.action_space.sample() for _ in range(n)]), state
                return np.array(self.action_space.sample()), state
        return self.policy.predict(observation, state, episode_start, deterministic=True)

    def train(self, gradient_steps, batch_size=32):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            prioritized = isinstance(self.replay_buffer, PrioritizedReplay)
            if prioritized:
                beta = 1. - .6 * self._current_progress_remaining
                sample, weights, indices = self.replay_buffer.sample_prioritized(batch_size, beta, self._vec_normalize_env)
            else:
                sample = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = sample.discounts if sample.discounts is not None else self.gamma
            expected = double_q_target(self.q_net,self.q_net_target,sample.next_observations,
                                       sample.rewards,sample.dones,discounts)
            current = self.q_net(sample.observations).gather(1,sample.actions.long())
            if prioritized:
                loss = (weights * F.smooth_l1_loss(current, expected, reduction="none")).mean()
                self.replay_buffer.update_priorities(indices, (expected-current).detach().cpu().numpy().ravel())
            else:
                loss = F.smooth_l1_loss(current,expected)
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(),self.max_grad_norm)
            self.policy.optimizer.step()
            losses.append(loss.item())
        self._n_updates += gradient_steps
        if losses:
            self.logger.record("train/loss",float(np.mean(losses)))
        self.logger.record("train/n_updates",self._n_updates,exclude="tensorboard")
