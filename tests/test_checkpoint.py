"""Regression tests for interrupted training and accidental overwrite."""
from pathlib import Path
import zipfile

import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from neural_snake.checkpoint import UpdatedCheckpoint, prepare_output, recover
from neural_snake.env import SnakeEnv


def fake_archive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("data", "policy.pth", "policy.optimizer.pth"):
            archive.writestr(name, "test")


def test_recover_highest_complete_checkpoint(tmp_path):
    fake_archive(tmp_path / "checkpoints/ppo_9_steps.zip")
    fake_archive(tmp_path / "checkpoints/ppo_100_steps.zip")
    (tmp_path / "checkpoints/ppo_200_steps.zip").write_bytes(b"incomplete")
    final = recover(tmp_path)
    assert final == tmp_path / "model.zip"
    assert final.read_bytes() == (tmp_path / "checkpoints/ppo_100_steps.zip").read_bytes()


def test_recovery_preserves_final(tmp_path):
    fake_archive(tmp_path / "model.zip")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/ppo_999_steps.zip").write_bytes(b"incomplete")
    before = (tmp_path / "model.zip").read_bytes()
    assert recover(tmp_path).read_bytes() == before


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        recover(tmp_path)


def test_protect_existing_experiment(tmp_path):
    prepare_output(tmp_path)
    fake_archive(tmp_path / "model.zip")
    with pytest.raises(FileExistsError):
        prepare_output(tmp_path)


def test_protect_partial_experiment(tmp_path):
    fake_archive(tmp_path / "checkpoints/ppo_8_steps.zip")
    with pytest.raises(FileExistsError):
        prepare_output(tmp_path)


class BeforeUpdate(BaseCallback):
    def __init__(self):
        super().__init__()
        self.observed = []

    def _on_step(self):
        if self.num_timesteps == 8:
            self.observed.append(self.model._n_updates)
        return True


def test_checkpoint_contains_completed_update(tmp_path):
    torch.set_num_threads(1)
    model = PPO("MlpPolicy", SnakeEnv(), device="cpu", seed=7,
                n_steps=8, batch_size=8, n_epochs=1)
    before = BeforeUpdate()
    model.learn(16, callback=[before, UpdatedCheckpoint(tmp_path, interval=8)])
    # Proves the old on-step save point has not performed its first update yet.
    assert before.observed == [0]
    checkpoint = PPO.load(tmp_path / "ppo_8_steps.zip", device="cpu")
    assert checkpoint.num_timesteps == 8
    assert checkpoint._n_updates == 1
    assert PPO.load(tmp_path / "ppo_16_steps.zip", device="cpu")._n_updates == 2


def test_periodic_retention_keeps_three_recent_checkpoints(tmp_path):
    torch.set_num_threads(1)
    env=SnakeEnv()
    model=PPO("MlpPolicy",env,device="cpu",seed=7,n_steps=8,batch_size=8,n_epochs=1)
    try:
        model.learn(40,callback=UpdatedCheckpoint(tmp_path,interval=8,retain=3))
        assert {p.name for p in tmp_path.glob("*.zip")}=={"ppo_24_steps.zip","ppo_32_steps.zip","ppo_40_steps.zip"}
    finally:
        model.get_env().close()


def test_verified_atomic_save_preserves_previous_on_failure(tmp_path):
    from neural_snake.checkpoint import atomic_save
    path=tmp_path/"model.zip"
    path.write_bytes(b"previous")
    class Model:
        def save(self,target):
            target.write_bytes(b"candidate")
    def reject(model,path):
        raise ValueError("invalid candidate")
    with pytest.raises(ValueError,match="invalid candidate"):
        atomic_save(Model(),path,verify=reject)
    assert path.read_bytes()==b"previous"
    assert not list(tmp_path.glob("*.partial.zip"))
