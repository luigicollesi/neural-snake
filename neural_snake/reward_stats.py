"""Shared reward statistics and improvement criteria (no policy or simulator dependencies)."""
import math

WINDOW = 100
MIN_NET_GAIN = .25
MIN_BONUS_GAIN = .10
MIN_LOSS_REDUCTION = .25


def aligned_window(window, period):
    if window < 1 or period < 1:
        raise ValueError("Reward window and rotation period must be positive")
    return math.ceil(window / period) * period


def reward_sample(bonus, loss):
    if not all(math.isfinite(v) and v >= 0 for v in (bonus, loss)):
        raise ValueError("Invalid reward components")
    return float(bonus), float(loss)


def mean_rewards(rows):
    if not rows:
        return dict(bonus=0., loss=0., net=0.)
    bonus = sum(x[0] for x in rows) / len(rows)
    loss = sum(x[1] for x in rows) / len(rows)
    return dict(bonus=bonus, loss=loss, net=bonus-loss)


def window_means(samples, window):
    rows = list(samples)
    if len(rows) != 3 * window:
        raise ValueError("Three complete reward windows required")
    return [mean_rewards(rows[i:i+window]) for i in range(0, len(rows), window)]


def improving(old, new):
    """A component gain must not conceal a larger loss in total reward."""
    net = new["net"] - old["net"]
    bonus = new["bonus"] - old["bonus"]
    reduction = old["loss"] - new["loss"]
    return (net >= MIN_NET_GAIN or
            (bonus >= MIN_BONUS_GAIN and reduction > -MIN_LOSS_REDUCTION and net >= 0) or
            (reduction >= MIN_LOSS_REDUCTION and bonus > -MIN_BONUS_GAIN and net >= 0))
