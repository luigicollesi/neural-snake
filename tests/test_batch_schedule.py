import pytest
from neural_snake.batch_schedule import BatchSchedule


def feed(schedule, rewards):
    for bonus,loss in rewards:
        for _ in range(schedule.window):
            schedule.record(bonus,loss)


def test_increases_only_on_consistent_gain_and_fresh_evidence():
    schedule=BatchSchedule(period=6,window=10,min_steps=12)
    assert schedule.target==32 and schedule.window==12
    for target in (64,128,256):
        feed(schedule,[(0,10),(.4,10),(.8,10)])
        assert schedule.advance(schedule.since_steps+11,True) is None
        assert schedule.advance(schedule.since_steps+12,False) is None
        event=schedule.advance(schedule.since_steps+12,True)
        assert event['new']==target and schedule.target==target
        assert not schedule.samples
        assert schedule.advance(schedule.since_steps+20,True) is None
    feed(schedule,[(0,10),(.4,10),(.8,10)])
    assert schedule.advance(1000,True) is None
    assert schedule.status=='maximum'


@pytest.mark.parametrize("rewards",[
    [(0,10),(0,10),(0,10)],
    [(0,10),(.4,10),(.4,10)],
    [(0,9),(.2,9.5),(.4,10)],
    [(0,10),(.4,10),(.1,10)],
])
def test_no_promotion_on_stagnation_or_regression(rewards):
    schedule=BatchSchedule(window=10,min_steps=1)
    feed(schedule,rewards)
    assert schedule.advance(100,True) is None
    assert schedule.target==32
    assert schedule.status=='no_consistent_gain'


def test_fixed_and_architecture_reset():
    fixed=BatchSchedule(fixed=64)
    feed(fixed,[(0,10),(1,10),(2,10)])
    assert fixed.advance(10000,True) is None
    assert fixed.target==64 and fixed.status=='fixed'
    schedule=BatchSchedule(window=1,min_steps=1)
    feed(schedule,[(0,10),(1,10),(2,10)])
    schedule.reset(10)
    assert schedule.advance(100,True) is None
    assert schedule.target==32
