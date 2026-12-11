from argparse import Namespace
import json
import numpy as np
import pytest
import torch
from neural_snake.double_dqn import double_q_target,DoubleDQN
from neural_snake.experiment import run,validate_experiment_refs
from stable_baselines3 import PPO


def test_double_q_separates_action_selection_and_evaluation():
    online=lambda x:torch.tensor([[1.,3.,2.,0.],[1.,3.,2.,0.]])
    target=lambda x:torch.tensor([[10.,2.,5.,0.],[10.,2.,5.,0.]])
    result=double_q_target(online,target,None,torch.tensor([[1.],[-10.]]),
                           torch.tensor([[0.],[1.]]),.5)
    torch.testing.assert_close(result,torch.tensor([[2.],[-10.]]))


def test_experiment_isolates_manual_endpoints():
    with pytest.raises(ValueError,match="automatic"):
        validate_experiment_refs(["battlesnake:snek@http://localhost:3000","battlesnake:snork@auto"])


def test_four_method_experiment_equal_steps_and_checkpoints(tmp_path,monkeypatch):
    import neural_snake.experiment as experiment
    monkeypatch.setattr(experiment,"SLICE",32)
    original=experiment.create_experiment_model
    def create(*args):
        model=original(*args)
        if isinstance(model,DoubleDQN):
            model.learning_starts=32
        return model
    monkeypatch.setattr(experiment,"create_experiment_model",create)
    args=Namespace(output=tmp_path,opponent=["battlesnake:snek@auto","battlesnake:snork@auto"],
                   seed=7,steps=64,channels=[4],features=8,reward_config=None)
    calls=[]
    def pool(index):
        calls.append(index)
        return [lambda obs:0,lambda obs:1]
    state=run(args,pool_factory=pool)
    assert calls==[0,1,2,3]
    assert state["reason"]=="budget_completed"
    assert all(a["steps"]==64 and a["saved_steps"]==64 for a in state["agents"])
    assert len((tmp_path/"comparison.csv").read_text().splitlines())==9
    for name in "ABC":
        model=PPO.load(tmp_path/f"model_{name}.zip",device="cpu")
        assert model.num_timesteps==64
        assert model.vf_coef==(.1 if name=="B" else .5)
    model=DoubleDQN.load(tmp_path/"model_D.zip",device="cpu")
    assert model.num_timesteps==64
    assert state["agents"][3]["replay_size"]==64
    assert model._n_updates>0
    assert state["agents"][3]["optimizer_updates"]==model._n_updates
    assert json.loads((tmp_path/"population.json").read_text())["experiment"]
