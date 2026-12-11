"""Explicit raw state channels and backward compatibility."""
import numpy as np
import pytest
import torch
from stable_baselines3.common.env_util import make_vec_env

from neural_snake.env import SnakeEnv, observe, LEGACY_CHANNELS, OBSERVATION_CHANNELS
from neural_snake.game import Game, Snake
from neural_snake.network import create_model, load_resume, model_channels, frozen_opponent, model_observation
from neural_snake.evaluate import play_episode


def test_exact_raw_state_and_perspective():
    game = Game(seed=2)
    game.snakes = [
        Snake([(0, 5), (1, 5), (2, 5)], health=60),
        Snake([(9, 8), (9, 9), (9, 10), (9, 11)], health=20),
        Snake([], alive=False),
        Snake([(14, 0), (14, 1)], health=90),
    ]
    game.food = {(7, 7)}
    for player in (0, 1, 3):
        obs = observe(game, player)
        legacy = observe(game, player, LEGACY_CHANNELS)
        assert obs.shape == (25, 15, 15) and obs.dtype == np.float32
        np.testing.assert_array_equal(obs[:13], legacy)
        assert obs.min() >= 0 and obs.max() <= 1
        assert obs[12, 7, 7] == 1
        for slot in range(4):
            snake = game.snakes[(player+slot)%4]
            extra = 13+slot*3
            if not snake.alive:
                assert not obs[slot*3:slot*3+3].any()
                assert not obs[extra:extra+3].any()
                continue
            x, y = snake.body[0]
            assert obs[slot*3,y,x] == 1
            np.testing.assert_allclose(obs[slot*3+2], snake.health/100)
            np.testing.assert_allclose(obs[extra], len(snake.body)/225)
            np.testing.assert_allclose(obs[extra+1], x/14)
            np.testing.assert_allclose(obs[extra+2], y/14)
            for k,(bx,by) in enumerate(snake.body):
                assert obs[slot*3+1,by,bx] == pytest.approx(1-k/len(snake.body))


@pytest.mark.parametrize("players", [2, 4])
def test_observations_after_moves(players):
    env = SnakeEnv(players=players)
    obs,_ = env.reset(seed=7)
    for i in range(20):
        obs, _, done, truncated, _ = env.step(i%4)
        assert env.observation_space.contains(obs)
        np.testing.assert_array_equal(obs, observe(env.game,0))
        if done or truncated:
            obs,_ = env.reset()
    env.close()


def test_new_cnn_and_legacy_checkpoint(tmp_path):
    torch.set_num_threads(1)
    old_env = make_vec_env(lambda: SnakeEnv(observation_channels=LEGACY_CHANNELS), n_envs=1)
    old = create_model(old_env, [4], 8, 42)
    old.save(tmp_path/"legacy")
    resumed = load_resume(tmp_path/"legacy.zip",42)
    assert model_channels(resumed) == LEGACY_CHANNELS
    assert create_model(old_env,[9],16,42,resumed) is resumed
    new_env = make_vec_env(SnakeEnv,n_envs=1)
    new = create_model(new_env,[4],8,42)
    assert model_channels(new) == OBSERVATION_CHANNELS
    assert new.policy.features_extractor.conv[0].in_channels == 25
    obs = SnakeEnv().reset(seed=1)[0]
    x = torch.from_numpy(obs).unsqueeze(0).requires_grad_(True)
    features = new.policy.features_extractor(x)
    # Both heads must have a valid path back to the whole input tensor.
    for head in (new.policy.action_net, new.policy.value_net):
        out = head(features)
        grad, = torch.autograd.grad(out.square().sum(), x, retain_graph=True)
        assert grad.shape == x.shape and torch.isfinite(grad).all()
        assert grad[:,13:].abs().sum() > 0
    np.testing.assert_array_equal(model_observation(old,obs),obs[:13])
    assert int(frozen_opponent(old)(obs)) in range(4)
    assert int(frozen_opponent(new)(obs)) in range(4)
    legacy_game = SnakeEnv(observation_channels=LEGACY_CHANNELS, opponent=frozen_opponent(new))
    assert isinstance(play_episode(old, SnakeEnv(), 7)["won"], bool)
    legacy_game.reset(seed=2)
    legacy_game.step(0)
    old_env.close()
    new_env.close()
    legacy_game.close()
