"""Gymnasium interface: player zero learns; other players use a supplied policy."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .game import Game


def observe(game, player):
    # Four slots: own snake first, then opponents in cyclic order.
    # Per slot: head, ordered body (1 at head, decreasing toward tail), health.
    # Last plane: fruit. Zero planes represent dead snakes.
    board = np.zeros((13, game.size, game.size), dtype=np.float32)
    for slot in range(4):
        snake = game.snakes[(player + slot) % 4]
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
    def __init__(self, opponent=None, size=15, max_turns=1000, opponent_pool=None, track_board=False):
        super().__init__()
        self.size = size
        self.track_board = track_board
        self.max_turns = max_turns
        self.opponent = opponent
        self.opponent_pool = list(opponent_pool or [])
        self.episode_opponents = [opponent] * 3
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0, 1, (13, size, size), dtype=np.float32)
        self.game = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game = Game(size=self.size, max_turns=self.max_turns,
                         seed=int(self.np_random.integers(2**32)))
        if self.opponent_pool:
            self.episode_opponents = [self.opponent_pool[int(self.np_random.integers(len(self.opponent_pool)))]
                                      for _ in range(3)]
        return observe(self.game, 0), {}

    def step(self, action):
        actions = [int(action)]
        for i in range(1, 4):
            opponent = self.episode_opponents[i-1]
            if opponent is not None and self.game.snakes[i].alive:
                actions.append(int(opponent(observe(self.game, i))))
            else:
                actions.append(int(self.np_random.integers(4)))
        reward = self.game.step(actions)[0]
        died = not self.game.snakes[0].alive
        won = self.game.winner == 0
        terminated = died or won
        truncated = self.game.finished and not terminated
        info = {"won": won, "died": died, "turns": self.game.turn,
                "draw": truncated}
        if self.track_board and (terminated or truncated):
            from .telemetry import snapshot
            info["terminal_board"] = snapshot(self.game)
        return observe(self.game, 0), reward, terminated, truncated, info
