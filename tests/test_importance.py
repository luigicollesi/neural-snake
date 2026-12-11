import random

import numpy as np
import pytest
import torch

from neural_snake.env import SnakeEnv
from neural_snake.importance import activation_importance, sample_observations
from neural_snake.network import create_model
from neural_snake.pruning import calibration, groups_for
from neural_snake.resize import resize, output_errors
from neural_snake.adaptive import RewardTrend


def test_calibration_is_bounded_and_independent_of_rollout():
    batch=np.zeros((100,1,13,15,15),dtype=np.float32)
    batch[-1]=1
    sample=sample_observations(batch)
    assert sample.shape==(32,13,15,15)
    assert sample[-1].mean()==1
    sample[:]=2
    assert batch.max()==1
    trend=RewardTrend()
    trend.remember(batch)
    assert trend.calibration.shape==sample.shape
    trend.reset(4096)
    assert trend.calibration is None


def test_importance_prefers_active_unit_and_preserves_weights():
    torch.set_num_threads(1)
    model=create_model(SnakeEnv(),[3],4,7)
    try:
        dense=model.policy.features_extractor.projection[0]
        with torch.no_grad():
            # High incoming norm, but permanently inactive on nonnegative inputs.
            dense.weight[0].fill_(-100)
            dense.bias[0]=-100
            dense.weight[1:].zero_()
            dense.bias[1:].fill_(1)
            model.policy.action_net.weight.fill_(1)
            model.policy.value_net.weight.fill_(1)
        observations=np.stack([SnakeEnv().reset(seed=i)[0] for i in range(8)])
        before={k:v.clone() for k,v in model.policy.state_dict().items()}
        scores,stats=activation_importance(model,observations)
        assert [len(x) for x in scores]==[3,4]
        assert scores[-1][0]==0
        assert torch.all(scores[-1][1:]>0)
        assert stats["dormant_fraction"][-1]==pytest.approx(.25)
        assert stats["samples"]==8
        assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in before.items())
        assert not any(m._forward_hooks for m in model.policy.features_extractor.modules())
        candidate=resize(model,[3],3,"prune",importance=scores)
        try:
            assert torch.equal(candidate.policy.features_extractor.projection[0].weight,dense.weight[1:])
            assert max(output_errors(model,candidate,observations=observations).values())<1e-4
        finally:
            candidate.get_env().close()
    finally:
        model.get_env().close()


def test_growth_check_includes_real_calibration_states():
    torch.set_num_threads(1)
    model=create_model(SnakeEnv(),[4,4],8,9)
    candidate=resize(model,[5,5],10,"grow",symmetry_break=True)
    try:
        states=np.stack([SnakeEnv().reset(seed=i)[0] for i in range(12)])
        assert max(output_errors(model,candidate,observations=states).values())<=1e-4
        states[0,0,0,0]=float("nan")
        assert not all(np.isfinite(v) for v in output_errors(model,candidate,observations=states).values())
    finally:
        model.get_env().close()
        candidate.get_env().close()


def test_real_match_calibration_does_not_train(tmp_path):
    torch.set_num_threads(1)
    models=[create_model(SnakeEnv(players=2),[3],4,i) for i in range(4)]
    before=[{k:v.clone() for k,v in m.policy.state_dict().items()} for m in models]
    try:
        states=calibration(models,0,groups_for(4,0,2),random.Random(7),tmp_path/"stop")
        assert 1<=len(states)<=128
        assert states.shape[1:]==(13,15,15)
        assert np.all(states[:,0].sum(axis=(1,2))==1)
        for m,b in zip(models,before):
            assert m.num_timesteps==0
            assert all(torch.equal(v,m.policy.state_dict()[k]) for k,v in b.items())
        (tmp_path/"stop").touch()
        assert calibration(models,0,groups_for(4,0,2),random.Random(7),tmp_path/"stop") is None
    finally:
        for m in models:
            m.get_env().close()
