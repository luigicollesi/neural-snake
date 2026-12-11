"""Recover and save PPO checkpoints without counting unfinished rollouts."""
import argparse
from pathlib import Path
import re
import shutil
import tempfile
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


def export_checkpoint(source, destination):
    """Copy a complete PPO archive outside OS temporary storage atomically."""
    source, destination = Path(source), Path(destination).expanduser().resolve()
    temporary_root = Path(tempfile.gettempdir()).resolve()
    if destination.is_relative_to(temporary_root):
        raise ValueError("Choose a destination outside the system temporary directory")
    if destination.suffix.lower() != ".zip":
        raise ValueError("The resumable model must have a .zip extension")
    if not valid_zip(source):
        raise ValueError("The source is not a complete PPO checkpoint")
    # Stage in the destination directory so replacement works across filesystems.
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".neural-snake-",
                                     suffix=".partial", delete=False) as stream:
        staged = Path(stream.name)
    try:
        shutil.copyfile(source, staged)
        if not valid_zip(staged):
            raise ValueError("Exported checkpoint failed integrity verification")
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return destination


def export_population(source, destination):
    """Export all saved population members and reports in one portable archive."""
    source, destination = Path(source), Path(destination).expanduser().resolve()
    if destination.is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise ValueError("Choose a destination outside temporary storage")
    if destination.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip archive")
    models = sorted(source.glob("model_*.zip"))
    if not models or not all(valid_zip(p) for p in models):
        raise ValueError("Population contains missing or invalid checkpoints")
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".neural-snake-",
                                     suffix=".partial", delete=False) as stream:
        staged = Path(stream.name)
    try:
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for p in models:
                archive.write(p,p.name)
            for p in (source/"population.json", source/"validation.json", source/"self_play.csv"):
                if p.is_file():
                    archive.write(p,p.name)
            for p in sorted(source.glob("*/history.csv")):
                archive.write(p,p.relative_to(source))
        with zipfile.ZipFile(staged) as archive:
            if archive.testzip() is not None:
                raise ValueError("Population export integrity check failed")
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return destination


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
