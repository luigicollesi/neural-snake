"""Activation/contribution diagnostics on real, self-generated observations."""
import numpy as np
import torch
from torch import nn


def sample_observations(observations, limit=32):
    """Bounded, deterministic sample; accept both flattened and vector rollouts."""
    x=np.asarray(observations,dtype=np.float32).reshape(-1,13,15,15)
    if not len(x):
        raise ValueError("Empty calibration batch")
    indices=np.linspace(0,len(x)-1,min(limit,len(x)),dtype=int)
    return x[indices].copy()


@torch.no_grad()
def activation_importance(model, observations):
    """Mean absolute post-ReLU activity times outgoing L1 weight mass.

    This is a contribution heuristic, not a Taylor-loss estimator. Scores
    are layer-local; normalize actor/critic weight masses independently.
    No gradients, expert actions, labels or reward changes.
    """
    policy=model.policy
    extractor=policy.features_extractor
    conv=[m for m in extractor.conv if isinstance(m,nn.Conv2d)]
    relus=[m for m in extractor.conv if isinstance(m,nn.ReLU)]
    relus.append(extractor.projection[1])
    sums=[None]*len(relus)
    counts=[0]*len(relus)
    def capture(i):
        def hook(module,inputs,output):
            dims=(0,*range(2,output.ndim))
            total=output.detach().abs().sum(dim=dims).cpu()
            sums[i]=total if sums[i] is None else sums[i]+total
            counts[i]+=output.numel()//output.shape[1]
        return hook
    hooks=[m.register_forward_hook(capture(i)) for i,m in enumerate(relus)]
    try:
        x=np.asarray(observations,dtype=np.float32).reshape(-1,13,15,15)
        if not len(x):
            raise ValueError("Empty calibration batch")
        for start in range(0,len(x),16):
            extractor(torch.as_tensor(x[start:start+16],device=policy.device))
    finally:
        for hook in hooks:
            hook.remove()
    means=[total/n for total,n in zip(sums,counts)]
    outgoing=[layer.weight.detach().abs().sum(dim=(0,2,3)).cpu() for layer in conv[1:]]
    outgoing.append(extractor.projection[0].weight.detach().abs().reshape(
        extractor.features_dim,conv[-1].out_channels,-1).sum(dim=(0,2)).cpu())
    actor=policy.action_net.weight.detach().abs().sum(dim=0).cpu()
    critic=policy.value_net.weight.detach().abs().sum(dim=0).cpu()
    def normalize(x):
        return x/x.mean().clamp_min(1e-12)
    outgoing.append(normalize(actor)+normalize(critic))
    scores=[a*w for a,w in zip(means,outgoing)]
    if not all(torch.isfinite(x).all() for x in scores+means):
        raise ValueError("Non-finite activation importance")
    dormant=[float((normalize(a)<=.1).float().mean()) for a in means]
    return scores,dict(samples=len(x),dormant_fraction=dormant,
                       mean_activation=[float(a.mean()) for a in means])
