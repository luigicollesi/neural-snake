import pytest
from neural_snake.rewards import RewardConfig, DEFAULT_REWARDS
from neural_snake.env import SnakeEnv


def test_profile_roundtrip_and_validation(tmp_path):
    config=RewardConfig(survival=.02,wall=-15,win_direct_bonus=3)
    path=tmp_path/'rewards.json'
    config.save(path)
    assert RewardConfig.load(path)==config
    for kwargs in (dict(wall=1),dict(fruit=-1),dict(survival=float('nan')),dict(win_base=0)):
        with pytest.raises(ValueError):
            RewardConfig(**kwargs)
    with pytest.raises(ValueError):
        RewardConfig.from_dict({})
    env=SnakeEnv(reward_config=config)
    env.reset(seed=1)
    assert env.game.reward_config==config
    assert env.observation_space.shape==(13,15,15)
    assert env.action_space.n==4
    env.close()
