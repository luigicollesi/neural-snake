"""Pure Python simultaneous-turn Snake. Coordinates are (x, y)."""
from dataclasses import dataclass
import random

from .rewards import DEFAULT_REWARDS, LEGACY_REWARDS

DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
# Compatibility aliases for legacy callers; the engine uses RewardConfig.
DEATH = LEGACY_REWARDS.wall
FRUIT = LEGACY_REWARDS.fruit
WIN = LEGACY_REWARDS.win_base


@dataclass
class Snake:
    body: list[tuple[int, int]]  # head first
    health: int = 100
    alive: bool = True
    turns_played: int = 0
    fruits_eaten: int = 0
    death_causes: tuple[str, ...] = ()
    reward_bonus: float = 0.
    reward_loss: float = 0.
    victory_kind: str = ""

    @property
    def survived_turns(self):
        return max(0, self.turns_played-int(not self.alive))


class Game:
    def __init__(self, size=15, fruit_count=4, max_turns=1000, seed=None, players=4, reward_config=DEFAULT_REWARDS):
        if players not in (2, 4) or size < 7 or fruit_count < 0 or max_turns < 1:
            raise ValueError("Invalid game configuration")
        self.reward_config = reward_config
        self.last_components = [dict(fruit=0.,survival=0.,death=0.,win=0.) for _ in range(4)]
        self.size = size
        self.players = players
        self.full_board_draw = False
        self.fruit_count = fruit_count
        self.max_turns = max_turns
        self.rng = random.Random(seed)
        self.turn = 0
        self.finished = False
        self.winner = None
        self.food = set()
        self.snakes = []
        corners = [(2, 2), (size - 3, 2), (2, size - 3), (size - 3, size - 3)]
        self.rng.shuffle(corners)
        for x, y in corners[:players]:
            dx = 1 if x == 2 else -1
            dy = 1 if y == 2 else -1
            if self.rng.randrange(2):
                dx = 0
            else:
                dy = 0
            self.snakes.append(Snake([(x - i*dx, y - i*dy) for i in range(3)]))
        self.snakes.extend(Snake([], alive=False) for _ in range(4-players))
        self._refill_food()

    @property
    def occupancy(self):
        return len({p for s in self.snakes if s.alive for p in s.body}) / self.size**2

    def _refill_food(self):
        occupied = {p for s in self.snakes if s.alive for p in s.body}
        available = [(x, y) for y in range(self.size) for x in range(self.size)
                     if (x, y) not in occupied and (x, y) not in self.food]
        count = min(len(available), max(0, self.fruit_count - len(self.food)))
        self.food.update(self.rng.sample(available, count))

    def step(self, actions):
        """Return four rewards; determine all collisions before removing dead bodies."""
        if self.finished:
            raise RuntimeError("Reset after a finished match")
        if len(actions) != 4 or any(a not in range(4) for a in actions):
            raise ValueError("Expected four actions in range(4)")
        self.turn += 1
        config = self.reward_config
        components = [dict(fruit=0.,survival=0.,death=0.,win=0.) for _ in range(4)]
        active = [i for i, s in enumerate(self.snakes) if s.alive]
        proposed = {}
        eaten = set()
        for i in active:
            s = self.snakes[i]
            s.turns_played += 1
            dx, dy = DIRECTIONS[actions[i]]
            x, y = s.body[0]
            head = (x + dx, y + dy)
            grows = head in self.food
            proposed[i] = [head] + (s.body if grows else s.body[:-1])
            s.health = 100 if grows else s.health - 1
            if grows:
                s.fruits_eaten += 1
                eaten.add(head)
                components[i]['fruit'] = config.fruit
        bodies = {p for body in proposed.values() for p in body[1:]}
        heads = {}
        for i, body in proposed.items():
            heads.setdefault(body[0], []).append(i)
        dead = set()
        causes = {i: [] for i in active}
        body_owners = {i: set() for i in active}
        head_winners = {i: set() for i in active}
        for i, body in proposed.items():
            x, y = body[0]
            if not (0 <= x < self.size and 0 <= y < self.size):
                dead.add(i)
                causes[i].append("wall")
            if body[0] in bodies:
                dead.add(i)
                if body[0] in body[1:]:
                    previous = self.snakes[i].body
                    causes[i].append("reverse" if len(previous)>1 and body[0]==previous[1] else "self_body")
                body_owners[i] = {j for j,other in proposed.items() if j!=i and body[0] in other[1:]}
                if body_owners[i]:
                    causes[i].append("other_body")
            if self.snakes[i].health <= 0:
                dead.add(i)
                causes[i].append("starvation")
        for contenders in heads.values():
            if len(contenders) > 1:
                longest = max(len(proposed[i]) for i in contenders)
                leaders = [i for i in contenders if len(proposed[i]) == longest]
                for i in contenders:
                    if len(leaders) != 1 or i != leaders[0]:
                        dead.add(i)
                        causes[i].append("head_to_head")
                        if len(leaders)==1:
                            head_winners[i].add(leaders[0])
        for i in active:
            self.snakes[i].body = proposed[i]
            if i in dead:
                self.snakes[i].alive = False
                self.snakes[i].death_causes = tuple(causes[i])
                components[i]['death'] = config.death(causes[i])
            else:
                components[i]['survival'] = config.survival
        self.food.difference_update(eaten)
        survivors = [i for i in active if i not in dead]
        if len(survivors) == 1:
            self.winner = survivors[0]
            # Credit only a surviving winner that directly caused at least
            # one terminal-turn elimination. No nonterminal elimination bonus.
            w=self.winner
            direct=any(w in body_owners[i] or w in head_winners[i] for i in dead)
            self.snakes[w].victory_kind="direct" if direct else "passive"
            components[w]['win']=config.win_base+(config.win_direct_bonus if direct else 0.)
        self.full_board_draw = len(survivors) == self.players and self.occupancy == 1.0
        self.finished = self.full_board_draw or len(survivors) <= 1 or self.turn >= self.max_turns
        if not self.finished:
            self._refill_food()
        self.last_components=components
        for i in active:
            self.snakes[i].reward_bonus+=sum(components[i][k] for k in ('fruit','survival','win'))
            self.snakes[i].reward_loss-=components[i]['death']
        return [sum(c.values()) for c in components]
