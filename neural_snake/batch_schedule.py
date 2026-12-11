"""Reward-driven qualification rollout sizing; independent of policy architecture."""
from collections import deque
import math

from .adaptive import RewardTrend, MIN_NET_GAIN, MIN_BONUS_GAIN, MIN_LOSS_REDUCTION

SIZES = (32, 64, 128, 256)
MIN_STEPS = 512
WINDOW = 100


def improving(old, new):
    net = new["net"] - old["net"]
    bonus = new["bonus"] - old["bonus"]
    reduction = old["loss"] - new["loss"]
    return (net >= MIN_NET_GAIN or
            (bonus >= MIN_BONUS_GAIN and reduction > -MIN_LOSS_REDUCTION and net >= 0) or
            (reduction >= MIN_LOSS_REDUCTION and bonus > -MIN_BONUS_GAIN and net >= 0))


class BatchSchedule:
    """Promote only after two consecutive improved comparisons.

    All evidence is from the current rollout size and architecture, with
    complete opponent rotations. No promotion based on elapsed games alone.
    """
    def __init__(self, period=1, window=WINDOW, min_steps=MIN_STEPS, fixed=None):
        if period < 1 or window < 1 or min_steps < 1 or (fixed is not None and fixed not in SIZES):
            raise ValueError("Invalid qualification batch schedule")
        self.window = math.ceil(window / period) * period
        self.min_steps = min_steps
        self.fixed = fixed
        self.target = fixed if fixed is not None else SIZES[0]
        self.samples = deque(maxlen=3*self.window)
        self.reset(0)

    def reset(self, steps):
        self.samples.clear()
        self.matches = self.checked = 0
        self.since_steps = steps
        self.status = "fixed" if self.fixed is not None else "maximum" if self.target == SIZES[-1] else "waiting_matches"
        self.comparisons = []

    def record(self, bonus, loss):
        if not all(math.isfinite(v) and v >= 0 for v in (bonus, loss)):
            raise ValueError("Invalid batch reward components")
        if self.fixed is None and self.target < SIZES[-1]:
            self.samples.append((bonus, loss))
            self.matches += 1

    def advance(self, steps, episode_boundary):
        """Return promotion evidence, or None. Invoke only after PPO training."""
        if self.fixed is not None or self.target == SIZES[-1]:
            return None
        if len(self.samples) < 3*self.window:
            self.status = "waiting_matches"
            return None
        if steps-self.since_steps < self.min_steps:
            self.status = "waiting_steps"
            return None
        if not episode_boundary:
            return None
        if self.matches-self.checked < self.window:
            return None
        self.checked = self.matches
        rows = list(self.samples)
        means = [RewardTrend.mean(rows[i:i+self.window]) for i in range(0,len(rows),self.window)]
        self.comparisons = [improving(a,b) for a,b in zip(means,means[1:])]
        if not all(self.comparisons):
            self.status = "no_consistent_gain"
            return None
        old = self.target
        self.target = SIZES[SIZES.index(old)+1]
        event = dict(old=old,new=self.target,steps=steps,matches=self.matches,
                     net_first=means[0]["net"],net_last=means[-1]["net"],
                     bonus_first=means[0]["bonus"],bonus_last=means[-1]["bonus"],
                     loss_first=means[0]["loss"],loss_last=means[-1]["loss"])
        self.reset(steps)
        return event

    def diagnostic(self, steps):
        return dict(target=self.target,status=self.status,matches=len(self.samples),
                    required_matches=3*self.window,steps=max(0,steps-self.since_steps),
                    required_steps=self.min_steps,comparisons=list(self.comparisons))
