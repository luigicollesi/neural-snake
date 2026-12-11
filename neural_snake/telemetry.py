"""Optional local training telemetry; no UI or strategy code here."""
from collections import deque
import csv
import json
from pathlib import Path
from time import monotonic

from stable_baselines3.common.callbacks import BaseCallback

from .network import parameters, ppo_metrics
from .rewards import DEATH_KEYS


class StopAtBoundary(Exception):
    """A stop request observed before collecting a new PPO rollout."""


def snapshot(game):
    return {"size": game.size, "turn": game.turn, "winner": game.winner,
            "finished": game.finished, "full_board_draw": game.full_board_draw, "food": sorted(game.food),
            "reward_components": [dict(c) for c in game.last_components],
            "snakes": [{"body": s.body[:], "alive": s.alive, "health": s.health}
                       for s in game.snakes]}


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def append_rows(path, rows):
    """Preserve existing CSV schemas on individual checkpoint resume."""
    if not rows:
        return
    with path.open("a+",newline="",encoding="utf-8") as stream:
        stream.seek(0)
        header=next(csv.reader(stream),None)
        stream.seek(0,2)
        writer=csv.DictWriter(stream,fieldnames=header or list(rows[0]),extrasaction="ignore")
        if not header:
            writer.writeheader()
        writer.writerows(rows)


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
        self.match_log_label = "Train"
        self.match_log_model = "learner"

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
        rows = []
        for info in infos:
            if "episode" in info:
                won, died, draw = (int(info[key]) for key in ("won", "died", "draw"))
                self.episodes += 1
                self.wins += won
                self.deaths += died
                self.draws += draw
                turns = int(info["turns"])
                survived = int(info["survived_turns"])
                fruits = int(info["fruits_eaten"])
                reward = float(info["episode"]["r"])
                causes=tuple(info["death_causes"])
                self.recent.append((won,died,draw,reward,turns,survived,fruits,causes))
                lineup = " / ".join(self.opponent_names[i] for i in info["lineup"]) if self.opponent_names else str(info["lineup"])
                outcome = "WIN" if won else "DEATH" if died else "DRAW"
                row = dict(match=self.episodes,model=self.match_log_model,opponents=lineup,
                           outcome=outcome,turns_played=turns,survived_turns=survived,
                           fruits_eaten=fruits,death_causes=";".join(causes),victory_kind=info["victory_kind"],
                           bonus=info["reward_bonus"],loss=info["reward_loss"],reward=reward,trained_steps=self.completed_steps,
                           collected_steps=self.num_timesteps,parameters=parameters(self.model))
                rows.append(row)
                print(f"[{self.match_log_label}] {self.match_log_model} #{self.episodes} | {outcome} | "
                      f"survived {survived}/{turns} turns | fruits {fruits} | reward {reward:+.2f} | "
                      f"cause {'+'.join(causes) or '-'} | trained {self.completed_steps} | vs {lineup}",flush=True)
        if rows:
            append_rows(self.directory/"matches.csv",rows)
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
                    mean_survived_turns=sum(x[5] for x in self.recent)/n if n else None,
                    mean_fruits=sum(x[6] for x in self.recent)/n if n else None,
                    **{f"recent_{cause}_deaths":sum(cause in x[7] for x in self.recent)
                       for cause in DEATH_KEYS},
                    rollout_target=getattr(self,"last_rollout_target",None),
                    rollout_size=getattr(self,"last_rollout_size",None),
                    minibatch_size=getattr(self,"last_minibatch_size",None),
                    parameters=parameters(self.model), **ppo_metrics(self.model))
        if hasattr(self.model,"q_net"):
            import math
            loss=getattr(self.model.logger,"name_to_value",{}).get("train/loss")
            data.update(td_loss=float(loss) if loss is not None and math.isfinite(float(loss)) else None,
                        exploration_rate=float(self.model.exploration_rate), replay_size=self.model.replay_buffer.size(),
                        gradient_updates=int(self.model._n_updates))
        if self.goal is not None:
            lineup = self.training_env.get_attr('lineup', indices=0)[0]
            data.update(match_limit=self.goal.limit, streak=self.goal.streak,
                        covered=len(self.goal.covered), opponent_count=self.goal.count,
                        stop_reason=self.goal.reason,
                        lineup=' / '.join(self.opponent_names[i] for i in lineup) if self.opponent_names else str(lineup))
        if force or now-self.last_history >= 1:
            path = self.directory / "history.csv"
            append_rows(path,[data])
            self.last_history = now
        write_json(self.directory / "live.json", {**data, "board": self.board})
        self.last_publish = now
        return data
