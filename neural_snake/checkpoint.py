"""Recover and save PPO checkpoints without counting unfinished rollouts."""
import argparse
import hashlib
import json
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


def atomic_save(model, path, verify=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.zip")
    try:
        model.save(temporary)
        if verify is not None:
            verify(model,temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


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
    """Copy a complete model archive outside OS temporary storage atomically."""
    source, destination = Path(source), Path(destination).expanduser().resolve()
    temporary_root = Path(tempfile.gettempdir()).resolve()
    if destination.is_relative_to(temporary_root):
        raise ValueError("Choose a destination outside the system temporary directory")
    if destination.suffix.lower() != ".zip":
        raise ValueError("The resumable model must have a .zip extension")
    if not valid_zip(source):
        raise ValueError("The source is not a complete model checkpoint")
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


def checkpoint_steps(path):
    """Read the recorded step counter without deserializing policy objects."""
    if not valid_zip(path):
        raise ValueError(f"Invalid checkpoint: {path}")
    with zipfile.ZipFile(path) as archive:
        steps = json.loads(archive.read("data"))["num_timesteps"]
    if not isinstance(steps,int) or steps<0:
        raise ValueError(f"Invalid checkpoint step count: {path}")
    return steps


def checkpoint_algorithm(path):
    """Inspect the explicit algorithm marker without deserializing model objects."""
    if not valid_zip(path):
        raise ValueError(f"Invalid checkpoint: {path}")
    with zipfile.ZipFile(path) as archive:
        data=json.loads(archive.read("data"))
    algorithm=data.get("experiment_algorithm","ppo")
    if algorithm not in ("ppo","double_dqn"):
        raise ValueError(f"Unsupported checkpoint algorithm: {algorithm}")
    return algorithm


def population_checkpoint(directory, name):
    """Prefer the most recent complete archive, including qualification recovery."""
    directory=Path(directory)
    if not re.fullmatch(r"model_[A-H]\.zip",name):
        raise ValueError("Invalid population member name")
    member=name[6]
    candidates=[directory/name, *(directory/member/"checkpoints").glob("ppo_*_steps.zip")]
    valid=[]
    for path in candidates:
        try:
            valid.append((checkpoint_steps(path),path))
        except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile):
            continue
    if not valid:
        raise ValueError(f"No valid checkpoint for {name}")
    return max(valid,key=lambda item:item[0])[1]


def export_population(source, destination):
    """Export all saved population members and reports in one portable archive."""
    source, destination = Path(source), Path(destination).expanduser().resolve()
    if destination.is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise ValueError("Choose a destination outside temporary storage")
    if destination.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip archive")
    state_path=source/"population.json"
    if not state_path.is_file():
        raise ValueError("Missing population manifest")
    state=json.loads(state_path.read_text(encoding="utf-8"))
    players=state["players"]
    if players not in (2,4):
        raise ValueError("Invalid population size")
    names=[f"model_{chr(65+i)}.zip" for i in range(2*players)]
    models=[(name,population_checkpoint(source,name)) for name in names]
    provenance={}
    for name,p in models:
        algorithm=checkpoint_algorithm(p)
        if state.get("experiment") and algorithm!=("double_dqn" if state.get("suite")=="ddqn" or name=="model_D.zip" else "ppo"):
            raise ValueError(f"Algorithm mismatch for {name}")
        with p.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        provenance[name]={"steps":checkpoint_steps(p),"source":str(p.relative_to(source)),
                          "algorithm":algorithm,"sha256":digest}
        if state.get("suite")=="ddqn":
            with zipfile.ZipFile(p) as archive:
                variant=json.loads(archive.read("data")).get("experiment_variant","baseline")
            expected=("baseline","per","dueling","n_step")[ord(name[6])-65]
            if variant!=expected:
                raise ValueError(f"Variant mismatch for {name}")
            provenance[name]["variant"]=variant
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".neural-snake-",
                                     suffix=".partial", delete=False) as stream:
        staged = Path(stream.name)
    try:
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name,p in models:
                archive.write(p,name)
            archive.writestr('checkpoint_manifest.json',json.dumps(provenance,indent=2))
            for p in (source/"population.json", source/"rewards.json", source/"validation.json", source/"self_play.csv", source/"self_play_matches.csv", source/"comparison.csv",source/"evaluation.csv",source/"evaluation_matches.csv"):
                if p.is_file():
                    archive.write(p,p.name)
            for p in sorted([*source.glob("*/history.csv"),*source.glob("*/matches.csv"),*source.glob("*/growth.csv"),*source.glob("*/batch_schedule.csv"),*source.glob("*/pruning.csv")]):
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

    def __init__(self, directory, interval=8192, retain=None):
        super().__init__()
        if interval < 1:
            raise ValueError("interval must be positive")
        self.directory = Path(directory)
        self.interval = interval
        if retain is not None and retain<2:
            raise ValueError("retain must preserve at least two checkpoints")
        self.retain=retain
        self.last_saved = 0

    def _on_training_start(self):
        self.last_saved = self.num_timesteps

    def _on_step(self):
        return True

    def _save_if_due(self):
        if self.num_timesteps - self.last_saved >= self.interval:
            atomic_save(self.model, self.directory / f"ppo_{self.num_timesteps}_steps.zip")
            self.last_saved = self.num_timesteps
            if self.retain is not None:
                paths=[]
                for p in self.directory.glob("ppo_*_steps.zip"):
                    match=re.fullmatch(r"ppo_(\d+)_steps\.zip",p.name)
                    if match:
                        paths.append((int(match.group(1)),p))
                for _,p in sorted(paths,reverse=True)[self.retain:]:
                    p.unlink(missing_ok=True)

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
