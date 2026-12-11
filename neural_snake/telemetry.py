"""Optional local training telemetry; no UI or strategy code here."""
from collections import deque
import csv
import json
from pathlib import Path
from time import monotonic

from stable_baselines3.common.callbacks import BaseCallback

from .network import parameters, ppo_metrics


class StopAtBoundary(Exception):
    """A stop request observed before collecting a new PPO rollout."""


def snapshot(game):
    return {"size": game.size, "turn": game.turn, "winner": game.winner,
            "finished": game.finished, "full_board_draw": game.full_board_draw, "food": sorted(game.food),
            "snakes": [{"body": s.body[:], "alive": s.alive, "health": s.health}
                       for s in game.snakes]}


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


class Telemetry(BaseCallback):
    """Record real training games, rolling metrics and a safe stop request."""
    def __init__(self, directory, target_steps, interval=0.25, goal=None, opponent_names=(), record_replay=True):
        super().__init__()
        self.directory = Path(directory)
        self.target_steps = target_steps
        self.goal = goal
        self.opponent_names = list(opponent_names)
        self.interval = interval
        self.record_replay = record_replay
        self.recent = deque(maxlen=100)
        self.episodes = self.wins = self.deaths = self.draws = 0
        self.last_publish = self.last_replay = self.last_history = float("-inf")
        self.frames = []
        self.board = None
        self.completed_steps = 0

    def _on_training_start(self):
        self.started = monotonic()
        self.initial_steps = self.num_timesteps
        self.completed_steps = self.initial_steps
        self.board = snapshot(self.training_env.get_attr("game", indices=0)[0])
        self.frames = [self.board] if self.record_replay else []
        self.publish(force=True)

    def _on_rollout_start(self):
        # At this point previous rollout optimization is complete.
        self.completed_steps = self.num_timesteps
        if (self.directory / "stop.request").exists():
            raise StopAtBoundary()

    def _on_step(self):
        infos = self.locals["infos"]
        for info in infos:
            if "episode" in info:
                won, died, draw = (int(info[key]) for key in ("won", "died", "draw"))
                self.episodes += 1
                self.wins += won
                self.deaths += died
                self.draws += draw
                self.recent.append((won, died, draw, info["episode"]["r"], info["episode"]["l"]))
        current = snapshot(self.training_env.get_attr("game", indices=0)[0])
        terminal = infos[0].get("terminal_board")
        if self.record_replay:
            if terminal is not None:
                self.frames.append(terminal)
                now = monotonic()
                if now - self.last_replay >= 1:
                    write_json(self.directory / "replay.json",
                               {"step": self.num_timesteps, "frames": self.frames})
                    self.last_replay = now
                self.frames = [current]
            else:
                self.frames.append(current)
        self.board = current
        self.publish()
        return True

    def _on_training_end(self):
        self.completed_steps = self.num_timesteps
        self.publish(force=True)

    def publish(self, status="training", force=False):
        now = monotonic()
        if not force and now-self.last_publish < self.interval:
            return
        elapsed = max(now-self.started, 1e-6)
        n = len(self.recent)
        data = dict(status=status, steps=self.num_timesteps,
                    completed_steps=self.completed_steps,
                    initial_steps=self.initial_steps, target_steps=self.target_steps,
                    elapsed_seconds=elapsed, steps_per_second=(self.num_timesteps-self.initial_steps)/elapsed,
                    episodes=self.episodes, wins=self.wins, deaths=self.deaths, draws=self.draws,
                    window=n, win_rate=sum(x[0] for x in self.recent)/n if n else None,
                    death_rate=sum(x[1] for x in self.recent)/n if n else None,
                    draw_rate=sum(x[2] for x in self.recent)/n if n else None,
                    mean_reward=sum(x[3] for x in self.recent)/n if n else None,
                    mean_turns=sum(x[4] for x in self.recent)/n if n else None,
                    parameters=parameters(self.model), **ppo_metrics(self.model))
        if self.goal is not None:
            lineup = self.training_env.get_attr('lineup', indices=0)[0]
            data.update(match_limit=self.goal.limit, streak=self.goal.streak,
                        covered=len(self.goal.covered), opponent_count=self.goal.count,
                        stop_reason=self.goal.reason,
                        lineup=' / '.join(self.opponent_names[i] for i in lineup) if self.opponent_names else str(lineup))
        if force or now-self.last_history >= 1:
            path = self.directory / "history.csv"
            with path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data))
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerow(data)
            self.last_history = now
        write_json(self.directory / "live.json", {**data, "board": self.board})
        self.last_publish = now
