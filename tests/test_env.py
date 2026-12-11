import numpy as np
from stable_baselines3.common.env_checker import check_env
from neural_snake.env import SnakeEnv, observe


def test_gym_contract():
    check_env(SnakeEnv(), warn=True)


def test_seed_and_perspective():
    env = SnakeEnv()
    a, _ = env.reset(seed=42)
    b, _ = env.reset(seed=42)
    assert np.array_equal(a, b)
    assert env.observation_space.contains(a)
    assert np.array_equal(a[3:6], observe(env.game, 1)[:3])


def test_timeout_is_truncation():
    env = SnakeEnv(max_turns=1, opponent=lambda obs: 0)
    env.reset(seed=1)
    # All agents move inward or along safe initial paths for this controlled state.
    from neural_snake.game import Snake
    env.game.snakes = [Snake([(3, 3), (3, 4), (3, 5)]),
                       Snake([(6, 3), (6, 4), (6, 5)]),
                       Snake([(9, 3), (9, 4), (9, 5)]),
                       Snake([(12, 3), (12, 4), (12, 5)])]
    env.game.food = set()
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == 0.01 and not terminated and truncated and info["draw"]
    assert info["reward_bonus"] == 0.01 and info["reward_loss"] == 0


def test_frozen_pool_is_fixed_per_episode():
    left = lambda obs: 2
    right = lambda obs: 3
    env = SnakeEnv(opponent_pool=[left, right])
    env.reset(seed=17)
    selected = list(env.episode_opponents)
    assert len(selected) == 3
    assert all(p in (left, right) for p in selected)
    env.step(0)
    assert env.episode_opponents == selected
    env.reset(seed=17)
    assert env.episode_opponents == selected


def test_duel_same_opponent_slot_for_both_seats():
    env = SnakeEnv(players=2)
    first,_ = env.reset(seed=42)
    second = observe(env.game,1)
    assert np.array_equal(first[:3],second[3:6])
    assert np.array_equal(first[3:6],second[:3])
    assert not first[6:12].any() and not second[6:12].any()
