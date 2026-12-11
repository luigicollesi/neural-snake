import csv
import json
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from neural_snake.env import SnakeEnv
from neural_snake.telemetry import Telemetry, StopAtBoundary


def model():
    torch.set_num_threads(1)
    return PPO("MlpPolicy", SnakeEnv(track_board=True), device="cpu",
               seed=42, n_steps=8, batch_size=8, n_epochs=1)


def test_records_real_terminal_and_live_board(tmp_path):
    agent = model()
    monitor = Telemetry(tmp_path, 32, interval=0)
    agent.learn(32, callback=monitor)
    monitor.publish(status="completed", force=True)
    data = json.loads((tmp_path/"live.json").read_text())
    assert data["steps"] == data["completed_steps"] == 32
    assert data["episodes"] == data["wins"]+data["deaths"]+data["draws"] > 0
    replay = json.loads((tmp_path/"replay.json").read_text())["frames"]
    assert replay[0]["turn"] == 0
    assert replay[-1]["turn"] > 0
    assert not replay[-1]["snakes"][0]["alive"] or replay[-1]["finished"]
    assert [f["turn"] for f in replay] == list(range(len(replay)))
    with (tmp_path/"history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1]["status"] == "completed"
    assert data["approx_kl"] is not None
    assert data["optimizer_epochs"]>0
    assert "clip_fraction" in rows[-1]
    matches=list(csv.DictReader((tmp_path/"matches.csv").read_text().splitlines()))
    assert len(matches)==data["episodes"]
    assert all(int(m["survived_turns"])==int(m["turns_played"])-(m["outcome"]=="DEATH") for m in matches)
    assert data["mean_fruits"] is not None
    assert all(bool(m["death_causes"])==(m["outcome"]=="DEATH") for m in matches)
    assert data["recent_wall_deaths"]>=0
    assert data["mean_survived_turns"] is not None


class RequestStop(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory
    def _on_step(self):
        if self.num_timesteps == 3:
            (self.directory/"stop.request").touch()
        return True


def test_stop_after_complete_update(tmp_path):
    agent = model()
    monitor = Telemetry(tmp_path, 32, interval=0)
    with pytest.raises(StopAtBoundary):
        agent.learn(32, callback=[RequestStop(tmp_path), monitor])
    assert agent.num_timesteps == monitor.completed_steps == 8
    assert agent._n_updates == 1


def test_disabled_telemetry_has_no_board():
    env = SnakeEnv(max_turns=1)
    env.reset(seed=5)
    _, _, _, _, info = env.step(0)
    assert "terminal_board" not in info


def test_resume_keeps_existing_csv_header(tmp_path):
    from neural_snake.telemetry import append_rows
    path=tmp_path/"history.csv"
    path.write_text("steps,mean_reward\n1,-10\n",encoding="utf-8")
    append_rows(path,[dict(steps=2,rollout_size=32,mean_reward=-9)])
    rows=list(csv.DictReader(path.read_text().splitlines()))
    assert rows==[dict(steps="1",mean_reward="-10"),dict(steps="2",mean_reward="-9")]
