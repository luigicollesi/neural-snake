"""Small configurable CNN; deliberately no handcrafted strategy features."""
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .env import LEGACY_CHANNELS, OBSERVATION_CHANNELS, SUPPORTED_CHANNELS


class SnakeCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, channels=(16, 16), features_dim=32):
        super().__init__(observation_space, features_dim)
        layers = []
        incoming = observation_space.shape[0]
        for outgoing in channels:
            layers.extend([nn.Conv2d(incoming, outgoing, 3, padding=1), nn.ReLU()])
            incoming = outgoing
        self.conv = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            flattened = self.conv(torch.zeros(1, *observation_space.shape)).shape[1]
        self.projection = nn.Sequential(nn.Linear(flattened, features_dim), nn.ReLU())

    def forward(self, observations):
        return self.projection(self.conv(observations))


def policy_kwargs(channels, features):
    """Single architecture contract for training and structural transformations."""
    return dict(features_extractor_class=SnakeCNN,
                features_extractor_kwargs=dict(channels=tuple(channels), features_dim=features),
                normalize_images=False, net_arch=dict(pi=[], vf=[]))


def create_model(env, channels, features, seed, resume=None, verbose=0):
    """Create the same PPO policy for step-based and match-based training."""
    if isinstance(resume, PPO):
        resume.set_env(env)
        resume.set_random_seed(seed)
        return resume
    if resume:
        return PPO.load(resume, env=env, device="cpu", seed=seed)
    return PPO("CnnPolicy", env, device="cpu", seed=seed, verbose=verbose,
               n_steps=256, batch_size=128 if env.num_envs > 1 else 64,
               gamma=0.995, gae_lambda=0.95, learning_rate=3e-4,
               ent_coef=0.01, policy_kwargs=policy_kwargs(channels, features))


def load_resume(path, seed):
    """Load once before constructing the matching environment."""
    return PPO.load(path, device="cpu", seed=seed) if path else None


def model_channels(model):
    if model is None:
        return OBSERVATION_CHANNELS
    shape = model.observation_space.shape
    if len(shape) != 3 or shape[0] not in SUPPORTED_CHANNELS:
        raise ValueError(f"Unsupported checkpoint observation shape: {shape}")
    return shape[0]


def model_observation(model, obs):
    """Legacy checkpoints consume exactly the original prefix, never new planes."""
    expected = model_channels(model)
    if obs.shape == model.observation_space.shape:
        return obs
    if (expected == LEGACY_CHANNELS and obs.shape[0] == OBSERVATION_CHANNELS
            and obs.shape[1:] == model.observation_space.shape[1:]):
        return obs[:LEGACY_CHANNELS]
    raise ValueError(f"Cannot adapt observation {obs.shape} to {model.observation_space.shape}")


def frozen_opponent(model):
    """Adapt an immutable checkpoint to the environment's opponent interface."""
    if model is None:
        return None
    return lambda obs: model.predict(model_observation(model, obs), deterministic=False)[0]


def frozen_pool(paths):
    return [frozen_opponent(PPO.load(path, device="cpu")) for path in paths]


def parameters(model):
    return sum(p.numel() for p in model.policy.parameters())
