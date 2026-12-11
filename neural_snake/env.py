"""Gymnasium interface: player zero learns; other players use a supplied policy."""
from uuid import uuid4

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .game import Game


def observe(game, player):
    # Four slots: own snake first, then actual participants in cyclic order.
    # Per slot: head, ordered body (1 at head, decreasing toward tail), health.
    # Last plane: fruit. Zero planes represent dead snakes.
    board = np.zeros((13, game.size, game.size), dtype=np.float32)
    for slot in range(game.players):
        snake = game.snakes[(player + slot) % game.players]
        if not snake.alive:
            continue
        offset = slot * 3
        x, y = snake.body[0]
        board[offset, y, x] = 1
        for k, (x, y) in enumerate(snake.body):
            board[offset + 1, y, x] = 1 - k / len(snake.body)
        board[offset + 2].fill(snake.health / 100)
    for x, y in game.food:
        board[12, y, x] = 1
    return board


class SnakeEnv(gym.Env):
    def __init__(self, opponent=None, size=15, max_turns=1000, opponent_pool=None, track_board=False, players=4, rotation=None, fixed_lineup=None):
        super().__init__()
        self.size = size
        self.players = players
        self.rotation = rotation
        self.fixed_lineup = fixed_lineup
        self.lineup = ()
        self.track_board = track_board
        self.max_turns = max_turns
        self.opponent = opponent
        self.opponent_pool = list(opponent_pool or [])
        self.episode_opponents = [opponent] * 3
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0, 1, (13, size, size), dtype=np.float32)
        self.game = None
        self.game_id = None
        self.started_opponents = {}

    def reset(self, *, seed=None, options=None):
        self.close()
        super().reset(seed=seed)
        self.game_id = str(uuid4())
        self.game = Game(size=self.size, max_turns=self.max_turns,
                         seed=int(self.np_random.integers(2**32)), players=self.players)
        if self.rotation is not None or self.fixed_lineup is not None:
            self.lineup = self.rotation.next() if self.rotation is not None else tuple(self.fixed_lineup)
        elif self.opponent_pool:
            self.lineup = tuple(int(self.np_random.integers(len(self.opponent_pool))) for _ in range(self.players-1))
        if self.lineup:
            self.episode_opponents = [self.opponent_pool[i] for i in self.lineup] + [None]*(3-len(self.lineup))
        return observe(self.game, 0), {}

    def step(self, action):
        actions = [int(action)]
        for i in range(1, 4):
            opponent = self.episode_opponents[i-1]
            if opponent is not None and self.game.snakes[i].alive:
                if hasattr(opponent, 'move_game'):
                    if i not in self.started_opponents:
                        opponent.start_game(self.game, i, self.game_id)
                        self.started_opponents[i] = opponent
                    actions.append(int(opponent.move_game(self.game, i, self.game_id)))
                else:
                    actions.append(int(opponent(observe(self.game, i))))
            else:
                actions.append(int(self.np_random.integers(4)))
        reward = self.game.step(actions)[0]
        died = not self.game.snakes[0].alive
        won = self.game.winner == 0
        terminated = died or won or self.game.full_board_draw
        truncated = self.game.finished and not terminated
        info = {"won": won, "died": died, "turns": self.game.turn,
                "draw": truncated or self.game.full_board_draw, "lineup": self.lineup, "full_board_draw": self.game.full_board_draw}
        if self.track_board and (terminated or truncated):
            from .telemetry import snapshot
            info["terminal_board"] = snapshot(self.game)
        for i in list(self.started_opponents):
            if terminated or truncated or not self.game.snakes[i].alive:
                self.started_opponents.pop(i).end_game(self.game, i, self.game_id)
        return observe(self.game, 0), reward, terminated, truncated, info

    def close(self):
        for i in list(self.started_opponents):
            self.started_opponents.pop(i).end_game(self.game, i, self.game_id)
