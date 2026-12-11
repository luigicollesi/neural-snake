"""Small configurable CNN; deliberately no handcrafted strategy features."""
import math
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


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
    if resume:
        from .checkpoint import checkpoint_algorithm
        if checkpoint_algorithm(resume)!="ppo":
            raise ValueError("PPO training cannot resume a Double DQN checkpoint")
        return PPO.load(resume, env=env, device="cpu", seed=seed)
    return PPO("CnnPolicy", env, device="cpu", seed=seed, verbose=verbose,
               n_steps=256, batch_size=128 if getattr(env, 'num_envs', 1) > 1 else 64,
               gamma=0.995, gae_lambda=0.95, learning_rate=3e-4,
               ent_coef=0.01, target_kl=0.02, policy_kwargs=policy_kwargs(channels, features))


def load_model(path, **kwargs):
    """Load trusted Neural Snake ZIPs with their actual algorithm."""
    from .checkpoint import checkpoint_algorithm
    if checkpoint_algorithm(path)=="double_dqn":
        from .double_dqn import DoubleDQN
        return DoubleDQN.load(path,device="cpu",**kwargs)
    return PPO.load(path,device="cpu",**kwargs)


def frozen_opponent(model):
    """Adapt an immutable checkpoint to the environment's opponent interface."""
    if model is None:
        return None
    return lambda obs: model.predict(obs, deterministic=False)[0]


def frozen_pool(paths):
    pool = []
    for path in paths:
        model = load_model(path)
        if model.observation_space.shape != (13,15,15) or getattr(model.action_space,"n",None) != 4:
            raise ValueError(f"Incompatible opponent observation or action space: {path}")
        pool.append(frozen_opponent(model))
    return pool


def parameters(model):
    # DQN has an online and a target network; report inference parameters.
    module = getattr(model,"q_net",model.policy)
    return sum(p.numel() for p in module.parameters())


def ppo_metrics(model):
    """Last optimizer diagnostics; unavailable/nonfinite values are explicit nulls."""
    values=getattr(getattr(model,"_logger",None),"name_to_value",{})
    result={}
    for name in ("approx_kl","clip_fraction","entropy_loss","explained_variance","value_loss"):
        value=values.get("train/"+name)
        result[name]=float(value) if value is not None and math.isfinite(float(value)) else None
    result["optimizer_epochs"]=int(getattr(model,"_n_updates",0))
    return result


def detach_environment(model):
    """Release training-only state, even if closing an external game fails."""
    env = model.get_env()
    try:
        if env is not None:
            env.close()
    finally:
        model.env = None
        model.rollout_buffer = None
        model._last_obs = None
        model._last_episode_starts = None
