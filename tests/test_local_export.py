"""Export should survive deletion of the entire temporary training workspace."""
import tempfile
from pathlib import Path
import zipfile

import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from neural_snake.checkpoint import atomic_save, export_checkpoint, recover
from neural_snake.env import SnakeEnv
from neural_snake.network import create_model


def test_export_survives_workspace_cleanup(tmp_path, monkeypatch):
    volatile = tmp_path / "volatile"
    volatile.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(volatile))
    torch.set_num_threads(1)
    env = make_vec_env(SnakeEnv, n_envs=1)
    model = create_model(env, [4], 8, 42)
    destination = tmp_path / "model.zip"
    with tempfile.TemporaryDirectory(prefix="neural-snake-") as workspace:
        run = Path(workspace) / "run"
        source = run / "model.zip"
        atomic_save(model, source)
        assert export_checkpoint(source, destination) == destination
        assert source.read_bytes() == destination.read_bytes()
        with pytest.raises(ValueError, match="outside"):
            export_checkpoint(source, run / "copy.zip")
    assert not Path(workspace).exists()
    restored = PPO.load(destination, device="cpu")
    assert restored.observation_space.shape == (13, 15, 15)
    for key, value in model.policy.state_dict().items():
        torch.testing.assert_close(value, restored.policy.state_dict()[key])
    env.close()


def test_failed_export_keeps_existing_destination(tmp_path, monkeypatch):
    volatile = tmp_path / "volatile"
    volatile.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(volatile))
    source = volatile / "broken.zip"
    source.write_bytes(b"incomplete")
    destination = tmp_path / "model.zip"
    destination.write_bytes(b"existing")
    with pytest.raises(ValueError, match="complete"):
        export_checkpoint(source, destination)
    assert destination.read_bytes() == b"existing"


def test_export_recovered_periodic_checkpoint(tmp_path, monkeypatch):
    volatile = tmp_path / "volatile"
    volatile.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(volatile))
    path = volatile / "checkpoints" / "ppo_8_steps.zip"
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("data", "policy.pth", "policy.optimizer.pth"):
            archive.writestr(name, "test")
    destination = tmp_path / "recovered.zip"
    export_checkpoint(recover(volatile), destination)
    assert destination.read_bytes() == path.read_bytes()
