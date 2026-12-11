"""Recover and save PPO checkpoints without counting unfinished rollouts."""
import argparse
from pathlib import Path
import re
import shutil
import zipfile

from stable_baselines3.common.callbacks import BaseCallback


def prepare_output(path):
    """Refuse to overwrite a previously saved experiment."""
    path = Path(path)
    if (path / "model.zip").exists() or any((path / "checkpoints").glob("ppo_*_steps.zip")):
        raise FileExistsError(f"Choose a new output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def atomic_save(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.zip")
    model.save(temporary)
    temporary.replace(path)


def valid_zip(path):
    # Reject incomplete or non-SB3 archives before attempting deserialization.
    try:
        with zipfile.ZipFile(path) as archive:
            return {"data", "policy.pth", "policy.optimizer.pth"} <= set(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def recover(directory):
    """Prefer the final model, else restore the highest valid step checkpoint."""
    directory = Path(directory)
    final = directory / "model.zip"
    if valid_zip(final):
        return final
    candidates = []
    for path in (directory / "checkpoints").glob("ppo_*_steps.zip"):
        match = re.fullmatch(r"ppo_(\d+)_steps\.zip", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    for _, path in sorted(candidates, reverse=True):
        if valid_zip(path):
            temporary = directory / "model.recovered.partial.zip"
            shutil.copyfile(path, temporary)
            temporary.replace(final)
            print(f"Recovered {path}")
            return final
    raise FileNotFoundError(f"No complete PPO archive in {directory}")


class UpdatedCheckpoint(BaseCallback):
    """At rollout start the preceding PPO update has already completed."""

    def __init__(self, directory, interval=8192):
        super().__init__()
        if interval < 1:
            raise ValueError("interval must be positive")
        self.directory = Path(directory)
        self.interval = interval
        self.last_saved = 0

    def _on_training_start(self):
        self.last_saved = self.num_timesteps

    def _on_step(self):
        return True

    def _save_if_due(self):
        if self.num_timesteps - self.last_saved >= self.interval:
            atomic_save(self.model, self.directory / f"ppo_{self.num_timesteps}_steps.zip")
            self.last_saved = self.num_timesteps

    def _on_rollout_start(self):
        self._save_if_due()

    def _on_training_end(self):
        self._save_if_due()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    print(recover(args.directory))


if __name__ == "__main__":
    main()
