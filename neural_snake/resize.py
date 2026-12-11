"""Physical CNN growth (Net2Net) and structured pruning (L2 ranking)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO

from .checkpoint import atomic_save, prepare_output
from .env import SnakeEnv
from .network import SnakeCNN, policy_kwargs, parameters


def convs(extractor):
    return [layer for layer in extractor.conv if isinstance(layer, nn.Conv2d)]


def dimensions(model):
    extractor = model.policy.features_extractor
    return [layer.out_channels for layer in convs(extractor)], extractor.features_dim


def select(layer, count, mode, rng, importance=None):
    old = layer.weight.shape[0]
    if mode == "grow":
        if count < old:
            raise ValueError("Growth cannot shrink layers")
        return torch.cat((torch.arange(old), torch.randint(old, (count-old,), generator=rng)))
    if not 1 <= count <= old:
        raise ValueError("Pruning cannot increase widths")
    scores = layer.weight.detach().flatten(1).square().sum(1) if importance is None else importance
    if scores.shape!=(old,) or not torch.isfinite(scores).all():
        raise ValueError("Invalid pruning importance")
    return torch.argsort(scores,descending=True,stable=True)[:count].sort().values


def mapped_inputs(weight, indices, mode, noise_rng=None):
    result = weight.index_select(1, indices)
    if mode == "grow":
        counts = torch.bincount(indices, minlength=weight.shape[1])
        scale = counts[indices].reshape(1, -1, *([1]*(weight.ndim-2)))
        result = result / scale
        if noise_rng is not None:
            # Balanced perturbations across duplicates break gradient symmetry
            # while preserving the sum of outgoing weights for identical inputs.
            noise = torch.randn(result.shape, generator=noise_rng, dtype=result.dtype)
            sums = torch.zeros_like(weight).index_add_(1,indices,noise)
            result = result + 1e-4*(noise-sums.index_select(1,indices)/scale)
    return result


def copy_layer(old, new, incoming, outgoing, mode, noise_rng=None):
    new.weight.copy_(mapped_inputs(old.weight, incoming, mode, noise_rng).index_select(0, outgoing))
    new.bias.copy_(old.bias.index_select(0, outgoing))


def resize(source, channels, features, mode, seed=42, symmetry_break=False, importance=None):
    """Return a new model; the source checkpoint and optimizer are untouched."""
    if mode not in ("grow", "prune") or not channels or min(channels) < 1 or features < 1:
        raise ValueError("Invalid resize specification")
    old_channels, old_features = dimensions(source)
    depth = len(old_channels)
    if importance is not None and (mode!="prune" or len(importance)!=depth+1):
        raise ValueError("Importance requires one score vector per prunable layer")
    if mode == "prune" and len(channels) != depth:
        raise ValueError("Pruning keeps convolutional depth")
    if mode == "grow" and (len(channels) < depth or
                          any(c != channels[depth-1] for c in channels[depth:])):
        raise ValueError("Append identity layers of the preceding layer's new width")
    if list(channels) == old_channels and features == old_features:
        raise ValueError("Architecture is unchanged")
    if (not isinstance(source.policy.features_extractor, SnakeCNN)
            or not source.policy.share_features_extractor
            or source.policy.net_arch != dict(pi=[], vf=[])
            or tuple(source.observation_space.shape) != (13, 15, 15)):
        raise ValueError("Expected the project's shared CNN with direct actor/critic heads")
    # A changed shape requires a new optimizer; retain the training configuration.
    model = PPO("CnnPolicy", SnakeEnv(), device="cpu", seed=seed,
                n_steps=source.n_steps, batch_size=source.batch_size,
                n_epochs=source.n_epochs, gamma=source.gamma,
                gae_lambda=source.gae_lambda, learning_rate=source.learning_rate,
                ent_coef=source.ent_coef, clip_range=source.clip_range,
                vf_coef=source.vf_coef, max_grad_norm=source.max_grad_norm,
                target_kl=source.target_kl, normalize_advantage=source.normalize_advantage,
                clip_range_vf=source.clip_range_vf,
                policy_kwargs=policy_kwargs(channels, features))
    old, new = source.policy.features_extractor, model.policy.features_extractor
    rng = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator().manual_seed(seed+1) if symmetry_break else None
    incoming = torch.arange(source.observation_space.shape[0])
    with torch.no_grad():
        for i, (a, b) in enumerate(zip(convs(old), convs(new))):
            outgoing = select(a, channels[i], mode, rng, None if importance is None else importance[i])
            copy_layer(a, b, incoming, outgoing, mode, noise_rng)
            incoming = outgoing
        # ReLU outputs are nonnegative, so a Dirac convolution is an identity.
        for layer in convs(new)[depth:]:
            nn.init.dirac_(layer.weight)
            layer.bias.zero_()
        area = source.observation_space.shape[1] * source.observation_space.shape[2]
        flat = (incoming[:, None] * area + torch.arange(area)).flatten()
        outgoing = select(old.projection[0], features, mode, rng, None if importance is None else importance[-1])
        copy_layer(old.projection[0], new.projection[0], flat, outgoing, mode, noise_rng)
        for a, b in ((source.policy.action_net, model.policy.action_net),
                     (source.policy.value_net, model.policy.value_net)):
            b.weight.copy_(mapped_inputs(a.weight, outgoing, mode, noise_rng))
            b.bias.copy_(a.bias)
    model.num_timesteps = source.num_timesteps
    return model


@torch.no_grad()
def output_errors(source, candidate, seed=42, observations=None):
    env = SnakeEnv()
    try:
        real = np.stack([env.reset(seed=seed+i)[0] for i in range(32)])
    finally:
        env.close()
    x = torch.cat((torch.from_numpy(real),
                   torch.rand(32, *source.observation_space.shape,
                              generator=torch.Generator().manual_seed(seed))))
    if observations is not None:
        from .importance import sample_observations
        x=torch.cat((x,torch.from_numpy(sample_observations(observations))))
    a, b = source.policy, candidate.policy
    errors={"logits_max_abs":0.0,"values_max_abs":0.0}
    for part in x.split(16):
        fa, fb = a.features_extractor(part), b.features_extractor(part)
        for key,delta in (("logits_max_abs",a.action_net(fa)-b.action_net(fb)),
                          ("values_max_abs",a.value_net(fa)-b.value_net(fb))):
            value=delta.abs().max().item()
            if not np.isfinite(value):
                errors[key]=float("inf")
            else:
                errors[key]=max(errors[key],value)
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["grow", "prune"])
    p.add_argument("source", type=Path)
    p.add_argument("--channels", type=int, nargs="+", required=True)
    p.add_argument("--features", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(2)
    prepare_output(args.output)
    source = PPO.load(args.source, device="cpu")
    candidate = resize(source, args.channels, args.features, args.mode, args.seed)
    errors = output_errors(source, candidate, args.seed)
    if args.mode == "grow" and (not all(np.isfinite(v) for v in errors.values())
                                or max(errors.values()) > 1e-4):
        raise RuntimeError(f"Growth failed equivalence test: {errors}")
    if args.mode == "prune" and parameters(candidate) >= parameters(source):
        raise RuntimeError("Pruning did not reduce parameters")
    atomic_save(candidate, args.output / "model.zip")
    report = dict(mode=args.mode, source=str(args.source), source_arch=dimensions(source),
                  candidate_arch=dimensions(candidate), source_parameters=parameters(source),
                  candidate_parameters=parameters(candidate), errors=errors,
                  inherited_steps=source.num_timesteps, optimizer_reset=True)
    (args.output / "resize.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
