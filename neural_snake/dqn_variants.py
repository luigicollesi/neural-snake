"""Independent DDQN ablations; SB3 owns collection and timeout handling."""
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


class PrioritizedReplay(ReplayBuffer):
    """Proportional PER, importance correction, and maximum-priority insertion."""
    def __init__(self, *args, alpha=.6, **kwargs):
        super().__init__(*args, **kwargs)
        if self.n_envs != 1 or self.optimize_memory_usage:
            raise ValueError("PER requires one environment and separate next observations")
        self.alpha = alpha
        self.priorities = np.zeros(self.buffer_size, dtype=np.float64)
        self.max_priority = 1.

    def add(self, *args, **kwargs):
        self.priorities[self.pos] = self.max_priority
        super().add(*args, **kwargs)

    def sample_prioritized(self, batch_size, beta, env=None):
        n = self.size()
        probabilities = self.priorities[:n] ** self.alpha
        probabilities /= probabilities.sum()
        indices = np.random.choice(n, size=batch_size, replace=True, p=probabilities)
        weights = (n * probabilities[indices]) ** (-beta)
        weights /= (n * probabilities.min()) ** (-beta)
        return self._get_samples(indices, env=env), self.to_torch(weights.astype(np.float32).reshape(-1,1)), indices

    def update_priorities(self, indices, errors):
        # Duplicate samples refer to the same stored transition.
        for index, error in zip(indices, errors):
            priority = float(abs(error)) + 1e-6
            if not np.isfinite(priority):
                raise ValueError("Nonfinite replay priority")
            self.priorities[index] = priority
            self.max_priority = max(self.max_priority, priority)


class DuelingQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keep the same CNN and feature dimension; replace only the output head.
        self.q_net = nn.Identity()
        self.value = nn.Linear(self.features_dim, 1)
        self.advantage = nn.Linear(self.features_dim, int(self.action_space.n))

    def forward(self, obs):
        features = self.extract_features(obs, self.features_extractor)
        advantage = self.advantage(features)
        return self.value(features) + advantage - advantage.mean(dim=1, keepdim=True)


class DuelingPolicy(DQNPolicy):
    def make_q_net(self):
        return DuelingQNetwork(**self._update_features_extractor(self.net_args, features_extractor=None)).to(self.device)
