import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from neural_snake.env import SnakeEnv
from neural_snake.network import SnakeCNN
from neural_snake.resize import dimensions, output_errors, parameters, resize
from neural_snake.compare import paired_bound
from neural_snake.export import Actor


@pytest.fixture
def source():
    torch.set_num_threads(1)
    model = PPO("CnnPolicy", SnakeEnv(), device="cpu", seed=7,
                n_steps=8, batch_size=8, n_epochs=1,
                policy_kwargs=dict(features_extractor_class=SnakeCNN,
                    features_extractor_kwargs=dict(channels=(4, 6), features_dim=8),
                    normalize_images=False, net_arch=dict(pi=[], vf=[])))
    model.learn(8)
    return model


@pytest.mark.parametrize("channels", [[7, 9], [7, 9, 9]])
def test_growth(source, channels):
    candidate = resize(source, channels, 12, "grow")
    assert dimensions(candidate) == (channels, 12)
    assert parameters(candidate) > parameters(source)
    assert max(output_errors(source, candidate).values()) < 1e-4
    assert candidate.num_timesteps == source.num_timesteps
    assert candidate.target_kl == source.target_kl
    assert candidate.normalize_advantage == source.normalize_advantage


def test_prune_and_resume(source, tmp_path):
    candidate = resize(source, [2, 3], 4, "prune")
    assert dimensions(candidate) == ([2, 3], 4)
    assert parameters(candidate) < parameters(source)
    candidate.learn(8, reset_num_timesteps=False)
    candidate.save(tmp_path / "model")
    restored = PPO.load(tmp_path / "model", device="cpu")
    assert dimensions(restored) == ([2, 3], 4)
    assert max(output_errors(candidate, restored).values()) == 0
    assert restored.num_timesteps == 16
    assert dimensions(source) == ([4, 6], 8)


def test_invalid_resize(source):
    with pytest.raises(ValueError):
        resize(source, [2, 6], 8, "grow")
    with pytest.raises(ValueError):
        resize(source, [4], 4, "prune")


def test_paired_bound():
    identical = paired_bound(np.ones(10000), np.ones(10000), 0.05)
    assert -0.005 < identical["lower_bound"] < 0
    loss = paired_bound(np.ones(100), np.zeros(100), 0.05)
    assert loss["delta"] == -1 and loss["lower_bound"] <= -0.99


def test_export(source, tmp_path):
    actor = Actor(source.policy).eval()
    x = torch.rand(2, 13, 15, 15)
    with torch.no_grad():
        traced = torch.jit.trace(actor, x)
        traced.save(str(tmp_path / "actor.pt"))
        restored = torch.jit.load(str(tmp_path / "actor.pt"))
        torch.testing.assert_close(restored(x), source.policy.action_net(
            source.policy.features_extractor(x)))
