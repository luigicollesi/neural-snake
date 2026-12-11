from itertools import pairwise
import zipfile
import pytest
from neural_snake.rotation import Rotation, MatchGoal, validate_pools, validation_lineups
from neural_snake.env import SnakeEnv


@pytest.mark.parametrize("count,slots", [(2,1),(7,3),(6,3),(11,3)])
def test_fair_disjoint_rotation(count, slots):
    rotation = Rotation(count, slots)
    groups = [rotation.next() for _ in range(count*2)]
    assert all(len(set(g)) == slots for g in groups)
    assert all(not set(a)&set(b) for a,b in pairwise(groups))
    assert set().union(*map(set, groups)) == set(range(count))


def test_goal_resets_and_stops():
    goal = MatchGoal(4)
    goal.record((0,), True)
    goal.record((1,), False)
    for i in (2,3,0):
        assert goal.record((i,), True) is None
    assert goal.record((1,), True) == "all_opponents_beaten"


def test_match_cap():
    goal = MatchGoal(2, 1)
    assert goal.record((0,), False) == "match_limit"
    with pytest.raises(RuntimeError):
        goal.record((1,), True)


def test_duel_keeps_checkpoint_shape():
    env = SnakeEnv(players=2)
    obs,_ = env.reset(seed=1)
    assert obs.shape == (13,15,15)
    assert sum(s.alive for s in env.game.snakes) == 2
    assert not obs[6:12].any()


def test_validation_coverage():
    groups = list(validation_lineups(5,3,2))
    assert len(groups)==4
    assert all(len(set(g))==3 for g in groups)
    assert set().union(*map(set,groups))==set(range(5))


def test_duplicate_pool(tmp_path):
    paths = [tmp_path/str(i) for i in range(3)]
    for p in paths:
        with zipfile.ZipFile(p,"w") as archive:
            archive.writestr("policy.pth",b"same")
            archive.writestr("data",p.name)
    with pytest.raises(ValueError):
        validate_pools(paths[:2], paths[2:], 1)


@pytest.mark.parametrize("lineup",[(),(0,0),(4,),(-1,)])
def test_invalid_lineup_cannot_qualify(lineup):
    goal=MatchGoal(2)
    with pytest.raises(ValueError,match="lineup"):
        goal.record(lineup,True)
    assert goal.matches==0 and not goal.covered


def test_distinct_policy_payloads_are_allowed(tmp_path):
    paths=[]
    for i in range(3):
        p=tmp_path/f"{i}.zip"
        with zipfile.ZipFile(p,"w") as archive:
            archive.writestr("policy.pth",str(i))
        paths.append(p)
    validate_pools(paths[:2],paths[2:],1)
