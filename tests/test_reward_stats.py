import pytest
from neural_snake.adaptive import RewardTrend
from neural_snake.batch_schedule import BatchSchedule
from neural_snake.reward_stats import mean_rewards, improving


@pytest.mark.parametrize("values,expected",[
    ([(0,10),(0,10),(0,10)],"stalled"),
    ([(0,10),(.4,10),(.8,10)],"promotion"),
    ([(0,10),(.4,10),(.1,10)],"neither"),
])
def test_shared_reward_criteria(values,expected):
    trend=RewardTrend(window=2,min_steps=1)
    batch=BatchSchedule(window=2,min_steps=1)
    for bonus,loss in values:
        for _ in range(2):
            trend.record(bonus-loss,True,bonus=bonus,loss=loss)
            batch.record(bonus,loss)
    assert trend.stalled(10)==(expected=="stalled")
    assert (batch.advance(10,True) is not None)==(expected=="promotion")


def test_reward_stats_components():
    assert mean_rewards([(.5,8.5),(.1,9.5)])==pytest.approx(dict(bonus=.3,loss=9,net=-8.7))
    assert not improving(dict(bonus=0,loss=8,net=-8),dict(bonus=.5,loss=9,net=-8.5))
