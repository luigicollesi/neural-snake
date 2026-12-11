from neural_snake.game import Game, Snake, DEATH, FRUIT, WIN
from neural_snake.rewards import LEGACY_REWARDS, DEFAULT_REWARDS, RewardConfig


def scenario(*bodies):
    g = Game(fruit_count=0,reward_config=LEGACY_REWARDS)
    g.snakes = [Snake(list(body)) for body in bodies]
    g.snakes += [Snake([], alive=False) for _ in range(4-len(bodies))]
    return g


def test_seed_and_spawn():
    a, b = Game(seed=12), Game(seed=12)
    assert a.snakes == b.snakes and a.food == b.food
    occupied = [p for s in a.snakes for p in s.body]
    assert len(set(occupied)) == 12
    assert not set(occupied) & a.food


def test_wall_death_and_win():
    g = scenario([(0, 1), (1, 1)], [(8, 8), (8, 9)])
    assert g.step([2, 0, 0, 0]) == [DEATH, WIN, 0, 0]
    assert g.finished and g.winner == 1


def test_equal_head_collision():
    g = scenario([(2, 2), (1, 2)], [(4, 2), (5, 2)])
    assert g.step([3, 2, 0, 0]) == [DEATH, DEATH, 0, 0]
    assert g.finished and g.winner is None


def test_longer_head_wins():
    g = scenario([(2, 2), (1, 2), (0, 2)], [(4, 2), (5, 2)])
    assert g.step([3, 2, 0, 0]) == [WIN, DEATH, 0, 0]


def test_fruit_and_growth():
    g = scenario([(2, 2), (1, 2)], [(8, 8), (8, 9)])
    g.food = {(3, 2)}
    g.snakes[0].health = 1
    assert g.step([3, 0, 0, 0]) == [FRUIT, 0, 0, 0]
    assert len(g.snakes[0].body) == 3 and g.snakes[0].health == 100


def test_vacated_tail_is_safe():
    g = scenario([(2, 2), (2, 3), (3, 3), (3, 2)], [(8, 8), (8, 9)])
    assert g.step([3, 0, 0, 0]) == [0, 0, 0, 0]


def test_reverse_is_not_masked():
    g = scenario([(2, 2), (1, 2), (0, 2)], [(8, 8), (8, 9)])
    assert g.step([2, 0, 0, 0]) == [DEATH, WIN, 0, 0]


def test_hunger_and_timeout():
    g = scenario([(2, 2), (1, 2)], [(8, 8), (8, 9)])
    g.snakes[0].health = 1
    assert g.step([3, 0, 0, 0]) == [DEATH, WIN, 0, 0]
    g = scenario([(2, 2), (1, 2)], [(8, 8), (8, 9)])
    g.max_turns = 1
    assert g.step([3, 0, 0, 0]) == [0, 0, 0, 0]
    assert g.finished and g.winner is None


def test_fruit_and_death_are_additive():
    g = scenario([(2, 2), (1, 2)], [(4, 2), (5, 2)])
    g.food = {(3, 2)}
    assert g.step([3, 2, 0, 0]) == [DEATH + FRUIT, DEATH + FRUIT, 0, 0]


def test_metrics_count_fatal_fruit_and_exclude_fatal_turn_from_survival():
    g=scenario([(2,2),(1,2)],[(4,2),(5,2)])
    g.food={(3,2)}
    assert g.step([3,2,0,0])==[DEATH+FRUIT,DEATH+FRUIT,0,0]
    for snake in g.snakes[:2]:
        assert snake.turns_played==1 and snake.survived_turns==0 and snake.fruits_eaten==1


def test_metrics_freeze_when_a_snake_dies_before_match_ends():
    g=scenario([(0,1),(1,1)],[(8,8),(8,9)],[(12,12),(12,13)])
    g.step([2,0,0,0])
    assert not g.finished
    g.step([0,0,0,0])
    assert g.snakes[0].turns_played==1 and g.snakes[0].survived_turns==0
    assert g.snakes[1].turns_played==2 and g.snakes[1].survived_turns==2


def test_death_diagnostics_do_not_change_rules():
    g=scenario([(2,2),(1,2),(0,2)],[(8,8),(8,9)])
    assert g.step([2,0,0,0])==[DEATH,WIN,0,0]
    assert g.snakes[0].death_causes==("reverse",)
    assert not g.snakes[1].death_causes
    g=scenario([(0,1),(1,1)],[(8,8),(8,9)])
    g.snakes[0].health=1
    assert g.step([2,0,0,0])==[DEATH,WIN,0,0]
    assert set(g.snakes[0].death_causes)=={"wall","starvation"}
    g=scenario([(2,2),(2,3),(3,3),(3,2),(4,2)],[(8,8),(8,9)])
    assert g.step([3,0,0,0])==[DEATH,WIN,0,0]
    assert g.snakes[0].death_causes==("self_body",)
    g=scenario([(2,2),(1,2)],[(4,2),(5,2)])
    assert g.step([3,2,0,0])==[DEATH,DEATH,0,0]
    assert g.snakes[0].death_causes==g.snakes[1].death_causes==("head_to_head",)
    g=scenario([(2,2),(1,2)],[(3,3),(3,2),(4,2)])
    assert g.step([3,1,0,0])==[DEATH,WIN,0,0]
    assert g.snakes[0].death_causes==("other_body",)


def test_configured_rewards_and_attribution():
    import pytest
    g=scenario([(2,2),(1,2),(0,2)],[(4,2),(5,2)])
    g.reward_config=DEFAULT_REWARDS
    assert g.step([3,2,0,0])==pytest.approx([12.01,-8.5,0,0])
    assert g.snakes[0].victory_kind=="direct"
    assert g.snakes[0].reward_bonus==pytest.approx(12.01)
    assert g.snakes[1].reward_loss==8.5
    g=scenario([(0,1),(1,1)],[(8,8),(8,9)])
    g.reward_config=DEFAULT_REWARDS
    g.snakes[0].health=1
    assert g.step([2,0,0,0])==pytest.approx([-10,10.01,0,0])
    assert g.snakes[1].victory_kind=="passive"
    g=scenario([(2,2),(1,2)],[(8,8),(8,9)])
    g.reward_config=RewardConfig(survival=.02,fruit=.5,wall=-20)
    g.food={(3,2)}
    assert g.step([3,0,0,0])==pytest.approx([.52,.02,0,0])
    assert g.snakes[0].reward_bonus==pytest.approx(.52)
