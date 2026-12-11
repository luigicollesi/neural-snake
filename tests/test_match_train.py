import json
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from neural_snake.env import SnakeEnv
from neural_snake.match_train import train_matches, validate
from neural_snake.rotation import Rotation, MatchGoal
from neural_snake.telemetry import Telemetry


def test_exact_cap_and_partial_update(tmp_path):
    torch.set_num_threads(1)
    pool = [lambda obs: 0, lambda obs: 1]
    goal = MatchGoal(2, 1)
    env = make_vec_env(lambda: SnakeEnv(players=2, max_turns=1, track_board=True,
                                       opponent_pool=pool, rotation=Rotation(2,1)), n_envs=1)
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, n_epochs=1, device="cpu", seed=7)
    monitor = Telemetry(tmp_path, None, goal=goal)
    assert train_matches(model, monitor, goal, tmp_path, capacity=8, checkpoint_interval=1) == "match_limit"
    assert model.num_timesteps == goal.matches == monitor.episodes == 1
    assert model._n_updates == 1
    checkpoint = PPO.load(tmp_path / 'checkpoints/ppo_1_steps.zip', device='cpu')
    assert checkpoint.num_timesteps == checkpoint._n_updates == 1
    assert monitor.completed_steps == 1
    assert model.rollout_buffer.buffer_size == 1
    assert monitor.locals == {} and monitor.globals == {}
    assert json.loads((tmp_path/"live.json").read_text())["episodes"] == 1


def test_validation_does_not_train(tmp_path):
    torch.set_num_threads(1)
    model = PPO("MlpPolicy", SnakeEnv(players=2), n_steps=8, batch_size=8, device="cpu")
    before = {k:v.clone() for k,v in model.policy.state_dict().items()}
    report = validate(model, [lambda obs: 0], ["heldout"], 2, 2, 100, tmp_path)
    assert report["complete"] and report["completed"] == 2
    assert model.num_timesteps == 0
    assert all(torch.equal(v, model.policy.state_dict()[k]) for k,v in before.items())


def test_royale_cap_and_rotation(tmp_path):
    torch.set_num_threads(1)
    pool = [lambda obs: 0 for _ in range(6)]
    goal = MatchGoal(6, 2)
    env = make_vec_env(lambda: SnakeEnv(players=4, max_turns=1, track_board=True,
                                       opponent_pool=pool, rotation=Rotation(6,3)), n_envs=1)
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, n_epochs=1, device="cpu", seed=2)
    monitor = Telemetry(tmp_path, None, goal=goal)
    reason = train_matches(model, monitor, goal, tmp_path, capacity=8)
    assert reason in ("match_limit", "all_opponents_beaten")
    assert goal.matches == model.num_timesteps == monitor.episodes == 2
    assert model._n_updates == 1
    env.close()


def test_validation_closes_environment_on_error(tmp_path,monkeypatch):
    import pytest
    from neural_snake import match_train
    closed=[]
    class FailingEnv:
        def __init__(self,**kwargs):
            pass
        def close(self):
            closed.append(True)
    def fail(*args):
        raise RuntimeError("validation failure")
    monkeypatch.setattr(match_train,"SnakeEnv",FailingEnv)
    monkeypatch.setattr(match_train,"play_episode",fail)
    with pytest.raises(RuntimeError,match="validation failure"):
        validate(None,[object()],["heldout"],2,1,100,tmp_path)
    assert closed==[True]


def test_interleaved_sessions_keep_independent_progress(tmp_path):
    from neural_snake.match_train import match_batches
    torch.set_num_threads(1)
    models=[]; sessions=[]; goals=[]; monitors=[]
    try:
        for i in range(2):
            directory=tmp_path/str(i)
            directory.mkdir()
            env=make_vec_env(lambda:SnakeEnv(players=2,max_turns=3,track_board=True,
                             opponent_pool=[lambda obs:0,lambda obs:1],rotation=Rotation(2,1)),n_envs=1)
            model=PPO("MlpPolicy",env,n_steps=8,batch_size=8,n_epochs=1,device="cpu",seed=7+i)
            goal=MatchGoal(2,100)
            monitor=Telemetry(directory,None,goal=goal,record_replay=False)
            models.append(model); goals.append(goal); monitors.append(monitor)
            sessions.append(match_batches(model,monitor,goal,directory,capacity=4,interleave=True))
        for _ in range(2):
            for i,session in enumerate(sessions):
                old=models[i].num_timesteps
                other=models[1-i].num_timesteps
                try:
                    next(session)
                except StopIteration:
                    # A qualified member is allowed to leave the rotation.
                    assert goals[i].reason
                    continue
                assert models[i].num_timesteps>=old+4
                assert bool(models[i]._last_episode_starts[0])
                assert models[i].get_env().get_attr("started_opponents")[0]=={}
                assert models[1-i].num_timesteps==other
                assert monitors[i].episodes==goals[i].matches
        assert all(m.num_timesteps>0 for m in models)
    finally:
        for session in sessions:
            session.close()
        for model in models:
            model.get_env().close()


def test_dynamic_rollout_preserves_optimizer_and_trains_short_minibatches(tmp_path):
    from neural_snake.match_train import match_batches
    torch.set_num_threads(1)
    def safe_opponent(obs):
        import numpy as np
        y,x=np.argwhere(obs[0]==1)[0]
        for action,(dx,dy) in enumerate(((0,-1),(0,1),(-1,0),(1,0))):
            nx,ny=x+dx,y+dy
            if 0<=nx<15 and 0<=ny<15 and obs[1,ny,nx]==0 and obs[3,ny,nx]==0 and obs[4,ny,nx]==0:
                return action
        raise AssertionError("No safe move on initial board")
    pool=[safe_opponent,safe_opponent]
    env=make_vec_env(lambda:SnakeEnv(players=2,max_turns=1,track_board=True,
                         opponent_pool=pool,rotation=Rotation(2,1)),n_envs=1,seed=12)
    model=PPO("MlpPolicy",env,n_steps=8,batch_size=8,n_epochs=1,device="cpu",seed=12)
    goal=MatchGoal(2,100)
    monitor=Telemetry(tmp_path,None,goal=goal,record_replay=False)
    target=[4]
    session=match_batches(model,monitor,goal,tmp_path,capacity=lambda:target[0],interleave=True)
    optimizer=model.policy.optimizer
    try:
        next(session)
        assert model.num_timesteps==4 and monitor.last_minibatch_size==4
        target[0]=8
        next(session)
        assert model.num_timesteps==12 and monitor.last_minibatch_size==8
        assert model.policy.optimizer is optimizer
        assert model.batch_size==8 and model._n_updates==2
        assert monitor.episodes==12
    finally:
        session.close()
        env.close()
