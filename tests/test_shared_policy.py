"""Regression checks for the shared policy and episode helpers."""
import torch
from stable_baselines3.common.env_util import make_vec_env
from neural_snake.env import SnakeEnv
from neural_snake.network import create_model, frozen_pool, policy_kwargs
from neural_snake.evaluate import play_episode


def test_shared_factory_keeps_defaults_and_resume(tmp_path):
    torch.set_num_threads(1)
    env = make_vec_env(SnakeEnv, n_envs=1)
    model = create_model(env, [4, 4], 8, 42)
    assert model.policy_kwargs == policy_kwargs([4, 4], 8)
    assert model.n_steps == 256 and model.batch_size == 64
    assert model.gamma == 0.995 and model.gae_lambda == 0.95
    model.save(tmp_path / "model")
    restored = create_model(env, [16], 32, 42, tmp_path / "model.zip")
    assert restored.policy_kwargs == model.policy_kwargs
    pool = frozen_pool([tmp_path / "model.zip"])
    assert int(pool[0](SnakeEnv().reset(seed=1)[0])) in range(4)
    env.close()


def test_shared_episode_is_reproducible_and_does_not_train():
    torch.set_num_threads(1)
    env = make_vec_env(SnakeEnv, n_envs=1)
    model = create_model(env, [4], 8, 42)
    game = SnakeEnv()
    assert play_episode(model, game, 55) == play_episode(model, game, 55)
    assert model.num_timesteps == 0
    env.close()
    game.close()


def test_frozen_pool_rejects_wrong_board_size(tmp_path):
    import pytest
    from neural_snake.network import frozen_pool
    env=make_vec_env(lambda: SnakeEnv(size=7),n_envs=1)
    model=create_model(env,[4],8,42)
    model.save(tmp_path/"wrong")
    with pytest.raises(ValueError,match="Incompatible"):
        frozen_pool([tmp_path/"wrong.zip"])
    env.close()
