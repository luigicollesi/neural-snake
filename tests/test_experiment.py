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
    # Use the actual mixed-algorithm export, then load the exported artifacts.
    import hashlib
    import zipfile
    from neural_snake import checkpoint, export, evaluate
    from neural_snake.env import SnakeEnv
    from neural_snake.network import frozen_pool
    # tmp_path is a deliberate permanent-destination stand-in for this test.
    monkeypatch.setattr(checkpoint.tempfile,"gettempdir",lambda:str(tmp_path/"volatile"))
    destination=checkpoint.export_population(tmp_path,tmp_path/"experiment.zip")
    extracted=tmp_path/"extracted"
    extracted.mkdir()
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        manifest=json.loads(archive.read("checkpoint_manifest.json"))
        assert "comparison.csv" in archive.namelist()
        for name,meta in manifest.items():
            payload=archive.read(name)
            assert hashlib.sha256(payload).hexdigest()==meta["sha256"]
            assert meta["steps"]==64
            (extracted/name).write_bytes(payload)
            restored=load_model(extracted/name)
            assert restored.num_timesteps==64
            assert meta["algorithm"]==("double_dqn" if name=="model_D.zip" else "ppo")
    path=extracted/"model_D.zip"
    restored=load_model(path)
    env=SnakeEnv(players=2,max_turns=8)
    try:
        result=evaluate.play_episode(restored,env,seed=12)
        assert result["turns"]<=8 and np.isfinite(result["reward"])
        obs,_=env.reset(seed=13)
        opponents=frozen_pool([extracted/"model_A.zip",path])
        assert all(int(opponent(obs)) in range(4) for opponent in opponents)
        target=extracted/"q_network.pt"
        monkeypatch.setattr("sys.argv",["export",str(path),str(target)])
        export.main()
        traced=torch.jit.load(str(target))
        tensor=torch.from_numpy(obs[None])
        with torch.no_grad():
            torch.testing.assert_close(traced(tensor),restored.q_net(tensor))
    finally:
        env.close()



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



def test_ddqn_variants_real_training_evaluation_and_exports(tmp_path, monkeypatch):
    import neural_snake.experiment as experiment
    from neural_snake.dqn_variants import PrioritizedReplay, DuelingQNetwork
    from neural_snake.network import load_model
    from neural_snake import checkpoint
    import csv
    import zipfile
    monkeypatch.setattr(experiment,"SLICE",32)
    original=experiment.create_experiment_model
    def create(*args):
        model=original(*args)
        model.learning_starts=16
        return model
    monkeypatch.setattr(experiment,"create_experiment_model",create)
    args=Namespace(output=tmp_path,opponent=["battlesnake:snek@auto","battlesnake:snork@auto"],
                   seed=7,steps=64,channels=[4],features=8,reward_config=None,
                   suite="ddqn",eval_interval=32,eval_games=4)
    state=run(args,pool_factory=lambda i:[lambda obs:0,lambda obs:1])
    assert state["reason"]=="budget_completed"
    assert all(a["verified_steps"]==64 and a["optimizer_updates"]>0 for a in state["agents"])
    assert all(a["replay_size"]==64 for a in state["agents"])
    assert all([p["steps"] for p in a["evaluation_curve"]]==[0,32,64] for a in state["agents"])
    rows=list(csv.DictReader((tmp_path/"evaluation_matches.csv").open()))
    assert len(rows)==48
    assert len({(r["seed"],r["opponent"]) for r in rows})==4
    for i,name in enumerate("ABCD"):
        model=load_model(tmp_path/f"model_{name}.zip")
        assert isinstance(model,DoubleDQN)
        assert model.experiment_variant==experiment.VARIANTS[i]
        assert isinstance(model.replay_buffer,PrioritizedReplay)==(i==1)
        assert isinstance(model.q_net,DuelingQNetwork)==(i==2)
        assert model.n_steps==(3 if i==3 else 1)
    monkeypatch.setattr(checkpoint.tempfile,"gettempdir",lambda:str(tmp_path/"volatile"))
    path=checkpoint.export_population(tmp_path,tmp_path/"variants.zip")
    with zipfile.ZipFile(path) as archive:
        assert {"evaluation.csv","evaluation_matches.csv"}<=set(archive.namelist())
        manifest=json.loads(archive.read("checkpoint_manifest.json"))
        assert [manifest[f"model_{n}.zip"]["variant"] for n in "ABCD"]==list(experiment.VARIANTS)


def test_per_priorities_and_importance_weights():
    from neural_snake.dqn_variants import PrioritizedReplay
    from neural_snake.env import SnakeEnv
    env=SnakeEnv(players=2,max_turns=4)
    replay=PrioritizedReplay(8,env.observation_space,env.action_space,device="cpu",n_envs=1)
    obs,_=env.reset(seed=7)
    for i in range(4):
        replay.add(obs[None],obs[None],np.array([i]),np.array([0.]),np.array([False]),[{}])
    replay.update_priorities([0,1,2,3],[1,1,1,100])
    state=np.random.get_state()
    try:
        np.random.seed(7)
        sample,weights,indices=replay.sample_prioritized(2048,.6)
    finally:
        np.random.set_state(state)
        env.close()
    assert (indices==3).mean()>.7
    assert weights.shape==(2048,1)
    assert torch.all(weights[torch.from_numpy(indices==3)]<1)
    assert torch.allclose(weights[torch.from_numpy(indices!=3)],torch.ones_like(weights[torch.from_numpy(indices!=3)]))


def test_evaluation_does_not_touch_training_replay_or_weights():
    from stable_baselines3.common.env_util import make_vec_env
    from neural_snake.env import SnakeEnv
    from neural_snake.experiment import create_experiment_model
    from neural_snake.experiment_evaluation import evaluate_policy
    from neural_snake.rewards import DEFAULT_REWARDS
    import random
    env=make_vec_env(lambda:SnakeEnv(players=2,max_turns=5),n_envs=1,seed=12)
    try:
        model=create_experiment_model(0,env,[4],8,12,1024,"ddqn")
        model.learning_starts=16
        model.learn(32)
        weights={k:v.clone() for k,v in model.policy.state_dict().items()}
        obs=model._last_obs.copy()
        replay=model.replay_buffer
        py,np_state,th=random.getstate(),np.random.get_state(),torch.random.get_rng_state()
        first,rows=evaluate_policy(model,[lambda obs:0,lambda obs:1],DEFAULT_REWARDS,12,4)
        second,again=evaluate_policy(model,[lambda obs:0,lambda obs:1],DEFAULT_REWARDS,12,4)
        assert first==second and rows==again
        assert model.num_timesteps==32 and replay.size()==32 and model.replay_buffer is replay
        np.testing.assert_array_equal(model._last_obs,obs)
        for key,value in weights.items():
            torch.testing.assert_close(value,model.policy.state_dict()[key],rtol=0,atol=0)
        assert random.getstate()==py
        np.testing.assert_array_equal(np.random.get_state()[1],np_state[1])
        torch.testing.assert_close(torch.random.get_rng_state(),th)
    finally:
        env.close()
