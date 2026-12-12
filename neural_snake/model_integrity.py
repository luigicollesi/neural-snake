"""Round-trip verification for trusted checkpoints produced by the experiment."""
import random
import numpy as np
import torch

from .checkpoint import checkpoint_algorithm, checkpoint_steps
from .env import observe
from .game import Game
from .network import load_model


@torch.no_grad()
def verify_model(original,path):
    # Loading SB3 models may reseed process-wide random generators.
    py_state,np_state,torch_state=random.getstate(),np.random.get_state(),torch.random.get_rng_state()
    try:
        expected=getattr(original,"experiment_algorithm","ppo")
        if checkpoint_algorithm(path)!=expected or checkpoint_steps(path)!=original.num_timesteps:
            raise ValueError("Checkpoint metadata mismatch")
        loaded=load_model(path)
        if loaded.observation_space!=original.observation_space or loaded.action_space!=original.action_space:
            raise ValueError("Checkpoint spaces changed")
        if getattr(loaded,"experiment_variant",None)!=getattr(original,"experiment_variant",None):
            raise ValueError("Checkpoint variant changed")
        if loaded._n_updates!=original._n_updates:
            raise ValueError("Checkpoint update count changed")
        before,after=original.policy.state_dict(),loaded.policy.state_dict()
        if before.keys()!=after.keys():
            raise ValueError("Checkpoint parameter structure changed")
        for key,value in before.items():
            if not torch.isfinite(value).all() or not torch.isfinite(after[key]).all():
                raise ValueError(f"Nonfinite checkpoint tensor: {key}")
            torch.testing.assert_close(value,after[key],rtol=0,atol=0)
        # Verify the actual inference contract, including DQN online Q values.
        sample=np.stack([observe(Game(players=2,seed=i),0) for i in range(8)])
        a,_=original.predict(sample,deterministic=True)
        b,_=loaded.predict(sample,deterministic=True)
        np.testing.assert_array_equal(a,b)
        if not ((b>=0)&(b<4)).all():
            raise ValueError("Checkpoint returned invalid actions")
        def outputs(model):
            obs=model.policy.obs_to_tensor(sample)[0]
            if expected=="double_dqn":
                return (model.q_net(obs),model.q_net_target(obs))
            return (model.policy.get_distribution(obs).distribution.logits,model.policy.predict_values(obs))
        for a,b in zip(outputs(original),outputs(loaded)):
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError("Nonfinite inference output")
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        # The optimizer is also part of the persisted training model.
        old,new=original.policy.optimizer.state_dict(),loaded.policy.optimizer.state_dict()
        if old["param_groups"]!=new["param_groups"] or old["state"].keys()!=new["state"].keys():
            raise ValueError("Checkpoint optimizer structure changed")
        for index,values in old["state"].items():
            if values.keys()!=new["state"][index].keys():
                raise ValueError("Checkpoint optimizer fields changed")
            for key,value in values.items():
                other=new["state"][index][key]
                if torch.is_tensor(value):
                    if not torch.isfinite(value).all() or not torch.isfinite(other).all():
                        raise ValueError("Nonfinite optimizer tensor")
                    torch.testing.assert_close(value,other,rtol=0,atol=0)
                elif value!=other:
                    raise ValueError("Checkpoint optimizer value changed")
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
