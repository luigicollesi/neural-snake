import random
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from neural_snake.adaptive import RewardTrend, expand_in_place, parameter_count, maybe_expand
from neural_snake.env import SnakeEnv
from neural_snake.network import create_model, parameters
from neural_snake.resize import dimensions, output_errors
from neural_snake.match_train import train_matches
from neural_snake.rotation import Rotation, MatchGoal
from neural_snake.telemetry import Telemetry


def test_stall_and_real_reward_components():
    tracker=RewardTrend(period=6,window=10,min_steps=100)
    assert tracker.window==12
    for _ in range(36):
        tracker.record(-9.9,True)
    assert tracker.summary()==pytest.approx(dict(bonus=.1,loss=10,net=-9.9))
    assert not tracker.stalled(99)
    assert tracker.decision=="waiting_steps"
    assert tracker.stalled(100)
    assert tracker.decision=="stalled"
    assert not tracker.stalled(101)
    tracker.reset(100)
    for value in (-10,-9,-8):
        for _ in range(12):
            tracker.record(value,True)
    assert not tracker.stalled(1000)
    assert len(tracker.samples)==36


def test_decreasing_losses_prevent_growth():
    tracker=RewardTrend(window=10,min_steps=1)
    for deaths in (10,8,6):
        for i in range(10):
            tracker.record(-10 if i<deaths else 0,i<deaths)
    assert not tracker.stalled(100)


def test_real_growth_at_rollout_boundary_and_resume(tmp_path):
    torch.set_num_threads(1)
    # Fixed one-turn test episodes: the opponent survives so qualification
    # cannot finish before we exercise the growth hook.
    def safe_test_opponent(obs):
        y,x=np.argwhere(obs[0]==1)[0]
        for action,(dx,dy) in enumerate(((0,-1),(0,1),(-1,0),(1,0))):
            nx,ny=x+dx,y+dy
            if 0<=nx<15 and 0<=ny<15 and obs[1,ny,nx]==0:
                return action
        raise AssertionError("Unexpected initial board")
    env=make_vec_env(lambda:SnakeEnv(players=2,max_turns=1,track_board=True,
                        opponent_pool=[safe_test_opponent,safe_test_opponent],rotation=Rotation(2,1)),n_envs=1,seed=2)
    model=create_model(env,[4,4],8,7)
    model.n_epochs=1
    goal=MatchGoal(2,12)
    directory=tmp_path/"A"
    directory.mkdir()
    agent=dict(name="A",expansions=0)
    tracker=RewardTrend(window=1,min_steps=1)
    class Monitor(Telemetry):
        def after_update(self,current):
            if not agent["expansions"]:
                for _ in range(3):
                    tracker.record(-10,True)
                old_obs=current._last_obs.copy()
                game_id=env.get_attr("game_id")[0]
                rng=torch.random.get_rng_state().clone()
                py_state=random.getstate()
                np_state=np.random.get_state()
                assert maybe_expand(current,tracker,agent,directory,"qualification",42)
                assert current.get_env() is env
                assert np.array_equal(old_obs,current._last_obs)
                assert game_id==env.get_attr("game_id")[0]
                assert torch.equal(rng,torch.random.get_rng_state())
                assert py_state==random.getstate()
                assert np.array_equal(np_state[1],np.random.get_state()[1])
    monitor=Monitor(directory,None,goal=goal,record_replay=False)
    try:
        train_matches(model,monitor,goal,directory,capacity=4,checkpoint_interval=4)
        assert agent["expansions"]==1
        assert dimensions(model)==([5,5],10)
        assert parameters(model)==parameter_count([5,5],10)
        assert model._n_updates>1
        assert goal.matches>=1
        assert (directory/"pre_growth.zip").exists()
        assert (directory/"growth.csv").exists()
        restored=PPO.load(tmp_path/"model_A.zip",device="cpu")
        assert dimensions(restored)==dimensions(model)
        assert restored.num_timesteps<=model.num_timesteps
    finally:
        env.close()


def test_balanced_growth_preserves_outputs_and_adds_independent_weights():
    torch.set_num_threads(1)
    env=SnakeEnv()
    model=create_model(env,[4,4],8,2)
    try:
        original=parameters(model)
        errors=expand_in_place(model,[6,6],12,9)
        assert max(errors.values())<=1e-4
        assert parameters(model)>original
        assert parameters(model)==parameter_count([6,6],12)
        # Duplicate dense features receive different outgoing weights.
        weights=model.policy.action_net.weight.detach()
        dense=model.policy.features_extractor.projection[0]
        for j in range(8,12):
            duplicates=[i for i in range(8) if torch.equal(dense.weight[i],dense.weight[j]) and
                        torch.equal(dense.bias[i],dense.bias[j])]
            assert duplicates
            assert any(not torch.equal(weights[:,i],weights[:,j]) for i in duplicates)
    finally:
        env.close()


def test_more_bonus_does_not_hide_larger_penalties():
    tracker=RewardTrend(window=100,min_steps=1)
    for deaths,fruits in ((10,1),(20,3),(30,5)):
        for i in range(100):
            tracker.record(fruits*.1-(10 if i<deaths else 0),i<deaths)
    assert tracker.stalled(1000)


def test_actual_reward_components_are_used_for_growth():
    tracker=RewardTrend()
    tracker.record(-8.1,True,bonus=.4,loss=8.5)
    assert tracker.summary()==pytest.approx(dict(bonus=.4,loss=8.5,net=-8.1))
