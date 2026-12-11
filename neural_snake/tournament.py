"""Balanced two-arena cycles; no duplicate partitions."""
from itertools import combinations
from random import Random


def schedule(players, seed=None):
    if players not in (2, 4):
        raise ValueError("Expected 2 or 4 players")
    population = tuple(range(2*players))
    rounds = []
    for group in combinations(population[1:], players-1):
        left = (0, *group)
        right = tuple(i for i in population if i not in left)
        rounds.append((left, right))
    if seed is not None:
        rng = Random(seed)
        rng.shuffle(rounds)
        rounds = [tuple(tuple(rng.sample(g, len(g))) for g in pair) for pair in rounds]
    return rounds
