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
    assert all(a["verified_steps"]==64 for a in state["agents"])
    from neural_snake.network import load_model
    from neural_snake.checkpoint import checkpoint_algorithm
    assert checkpoint_algorithm(tmp_path/"model_D.zip")=="double_dqn"
    assert isinstance(load_model(tmp_path/"model_D.zip"),DoubleDQN)
    # Identical initialization, data source and hyperparameters: native PPO
    # and the custom fixed-length collector must agree on a deterministic test.
    a=load_model(tmp_path/"model_A.zip")
    c=load_model(tmp_path/"model_C.zip")
    assert a._n_updates==c._n_updates
    for key,value in a.policy.state_dict().items():
        torch.testing.assert_close(value,c.policy.state_dict()[key],rtol=1e-5,atol=1e-7)



def test_manual_stop_finishes_equal_rotation_and_closes_games(tmp_path,monkeypatch):
    import neural_snake.experiment as experiment
    monkeypatch.setattr(experiment,"SLICE",32)
    args=Namespace(output=tmp_path,opponent=["battlesnake:snek@auto","battlesnake:snork@auto"],
                   seed=7,steps=128,channels=[4],features=8,reward_config=None)
    bots=[]
    class StatefulBot:
        def __init__(self,index):
            self.index=index
            self.current=None
            self.starts=self.ends=0
        def start_game(self,game,seat,game_id):
            assert self.current is None
            self.current=game_id
            self.starts+=1
        def move_game(self,game,seat,game_id):
            assert self.current==game_id
            if self.index==0:
                (tmp_path/"stop.request").touch()
            return 0
        def end_game(self,game,seat,game_id):
            assert self.current==game_id
            self.current=None
            self.ends+=1
    def pool(i):
        members=[StatefulBot(i),StatefulBot(i)]
        bots.extend(members)
        return members
    state=run(args,pool_factory=pool)
    assert state["reason"]=="manual_stop"
    assert all(a["steps"]==32==a["verified_steps"] for a in state["agents"])
    assert all(b.current is None and b.starts==b.ends for b in bots)
    assert any(b.starts for b in bots)


def test_dqn_epsilon_and_replay_persist_across_slices(tmp_path,monkeypatch):
    from stable_baselines3.common.env_util import make_vec_env
    from neural_snake.env import SnakeEnv
    from neural_snake.experiment import create_experiment_model
    env=make_vec_env(lambda:SnakeEnv(players=2,max_turns=5),n_envs=1,seed=11)
    try:
        model=create_experiment_model(3,env,[4],8,11,1024)
        model.learning_starts=16
        replay=model.replay_buffer
        optimizer=model.policy.optimizer
        previous=0
        for step in (128,256,384,512,640):
            model.learn(128,reset_num_timesteps=False)
            assert model.num_timesteps==step
            assert model.replay_buffer is replay and replay.size()==step
            assert model.policy.optimizer is optimizer and model._n_updates>previous
            assert model.exploration_rate==pytest.approx(max(.05,1-.95*step/512))
            previous=model._n_updates
    finally:
        env.close()
