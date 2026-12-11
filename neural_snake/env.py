"""Gymnasium interface: player zero learns; other players use a supplied policy."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .game import Game


LEGACY_CHANNELS = 13
OBSERVATION_CHANNELS = 25
SUPPORTED_CHANNELS = (LEGACY_CHANNELS, OBSERVATION_CHANNELS)


def observe(game, player, channels=OBSERVATION_CHANNELS):
    """Raw state: original 13 planes, then length/head x/head y per slot."""
    if channels not in SUPPORTED_CHANNELS:
        raise ValueError(f"Unsupported observation channel count: {channels}")
    # Four slots: own snake first, then opponents in cyclic order.
    # Per slot: head, ordered body (1 at head, decreasing toward tail), health.
    # Plane 12: fruit. Zero planes represent dead snakes.
    # Planes 13..24: explicit normalized length and head coordinates.
    board = np.zeros((channels, game.size, game.size), dtype=np.float32)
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
        if channels == OBSERVATION_CHANNELS:
            x, y = snake.body[0]
            extra = LEGACY_CHANNELS + slot * 3
            board[extra].fill(len(snake.body) / (game.size ** 2))
            board[extra + 1].fill(x / (game.size - 1))
            board[extra + 2].fill(y / (game.size - 1))
    for x, y in game.food:
        board[12, y, x] = 1
    return board


class SnakeEnv(gym.Env):
    def __init__(self, opponent=None, size=15, max_turns=1000, opponent_pool=None, track_board=False, players=4, rotation=None, fixed_lineup=None, observation_channels=OBSERVATION_CHANNELS):
        super().__init__()
        if observation_channels not in SUPPORTED_CHANNELS:
            raise ValueError('Unsupported observation schema')
        self.observation_channels = observation_channels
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
        self.observation_space = spaces.Box(0, 1, (observation_channels, size, size), dtype=np.float32)
        self.game = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game = Game(size=self.size, max_turns=self.max_turns,
                         seed=int(self.np_random.integers(2**32)), players=self.players)
        if self.rotation is not None or self.fixed_lineup is not None:
            self.lineup = self.rotation.next() if self.rotation is not None else tuple(self.fixed_lineup)
        elif self.opponent_pool:
            self.lineup = tuple(int(self.np_random.integers(len(self.opponent_pool))) for _ in range(self.players-1))
        if self.lineup:
            self.episode_opponents = [self.opponent_pool[i] for i in self.lineup] + [None]*(3-len(self.lineup))
        return observe(self.game, 0, self.observation_channels), {}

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
                "draw": truncated, "lineup": self.lineup}
        if self.track_board and (terminated or truncated):
            from .telemetry import snapshot
            info["terminal_board"] = snapshot(self.game)
        return observe(self.game, 0), reward, terminated, truncated, info
