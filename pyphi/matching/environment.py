# pyright: strict
"""Worlds for matching, as the probability of each stimulus.

A world is a dictionary that maps each stimulus to its probability. A stimulus
is a tuple with one state (0 or 1) for each unit of the sensory interface, in
the order of ``sensory_indices``. The functions here make such dictionaries
from a few parameters, and they can be combined with :func:`superpose` and
:func:`mixture`. Pass the result to :func:`~pyphi.matching.exact_matching` or
:func:`~pyphi.matching.matching`.

For sensory units with more than two states, write the dictionary directly.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from pyphi._units import as_integer

Distribution = dict[tuple[int, ...], float]


def _normalize(dist: Distribution) -> Distribution:
    """Validate non-negativity, drop zero-mass states, renormalize to sum 1."""
    if not dist:
        raise ValueError("distribution must not be empty")
    if any(not math.isfinite(p) or p < 0 for p in dist.values()):
        raise ValueError("probabilities must be finite and non-negative")
    total = float(math.fsum(dist.values()))
    if total <= 0:
        raise ValueError("distribution has zero total mass")
    return {state: p / total for state, p in dist.items() if p > 0}


def _check_p(p: float) -> None:
    if not (math.isfinite(p) and 0 <= p <= 1):
        raise ValueError(f"p must be in [0, 1]; got {p}")


def segment(n: int, length: int, p: float) -> Distribution:
    """A world in which a run of adjacent sensory units is ON, at a random location.

    Parameters
    ----------
    n : int
        The number of sensory units.
    length : int
        The number of adjacent units that are ON together, in the order of the
        sensory units.
    p : float
        The probability that there is a segment. Its location is then uniformly
        random. Otherwise all units are OFF.

    Returns
    -------
    dict[tuple[int, ...], float]
        The probability of each stimulus that can occur.

    Examples
    --------
    >>> from pyphi.matching import segment
    >>> segment(3, length=2, p=0.5)
    {(0, 0, 0): 0.5, (1, 1, 0): 0.25, (0, 1, 1): 0.25}
    """
    n = as_integer("n", n, minimum=1)
    length = as_integer("length", length, minimum=1)
    _check_p(p)
    if length > n:
        raise ValueError(f"length must be in [1, n]={n}; got {length}")
    positions = n - length + 1
    dist: Distribution = defaultdict(float)
    dist[tuple([0] * n)] += 1 - p
    for start in range(positions):
        state = [0] * n
        for i in range(start, start + length):
            state[i] = 1
        dist[tuple(state)] += p / positions
    return _normalize(dict(dist))


def point(n: int, p: float) -> Distribution:
    """A world in which a single sensory unit is ON, at a random location.

    Parameters
    ----------
    n : int
        The number of sensory units.
    p : float
        The probability that a unit is ON. Which one is then uniformly random.
        Otherwise all units are OFF.

    Returns
    -------
    dict[tuple[int, ...], float]
        The probability of each stimulus that can occur.
    """
    return segment(n, 1, p)


def noise(n: int, p: float) -> Distribution:
    """A world in which each sensory unit is ON independently of the others.

    Parameters
    ----------
    n : int
        The number of sensory units.
    p : float
        The probability that each unit is ON. With 0.5 all stimuli are equally
        likely, as in the noise that matching compares a world with.

    Returns
    -------
    dict[tuple[int, ...], float]
        The probability of each stimulus that can occur.
    """
    n = as_integer("n", n, minimum=1)
    _check_p(p)
    dist: Distribution = {}
    for state in itertools.product((0, 1), repeat=n):
        prob = 1.0
        for s in state:
            prob *= p if s else (1 - p)
        dist[state] = prob
    return _normalize(dist)


def _shared_n(distributions: Iterable[Distribution]) -> int:
    sizes: set[int] = set()
    for d in distributions:
        if not d:
            raise ValueError("distribution must not be empty")
        sizes.add(len(next(iter(d))))
    if len(sizes) != 1:
        raise ValueError(f"all distributions must share the same n; got {sizes}")
    return sizes.pop()


def superpose(*distributions: Distribution) -> Distribution:
    """A world in which the patterns of several independent worlds occur together.

    A stimulus is drawn from each of the given worlds, and a unit is ON if it is
    ON in any of them.

    Parameters
    ----------
    *distributions : dict[tuple[int, ...], float]
        The worlds to combine, all with the same number of sensory units.

    Returns
    -------
    dict[tuple[int, ...], float]
        The probability of each stimulus that can occur.

    Notes
    -----
    The paper's environments are superpositions (Mayner, Juel & Tononi 2024,
    Section 3.5). E₁ is ``superpose(segment(8, 3, 0.6), segment(8, 2, 0.9),
    noise(8, 0.05))``, and E₂ is ``superpose(segment(8, 3, 0.6), point(8, 0.9),
    noise(8, 0.05))``.
    """
    if not distributions:
        raise ValueError("superpose requires at least one distribution")
    n = _shared_n(distributions)
    result: Distribution = defaultdict(float)
    for combo in itertools.product(*(d.items() for d in distributions)):
        prob = 1.0
        merged = [0] * n
        for state, state_prob in combo:
            prob *= state_prob
            for i, s in enumerate(state):
                if s:
                    merged[i] = 1
        result[tuple(merged)] += prob
    return _normalize(dict(result))


def mixture(
    distributions: list[Distribution], weights: list[float] | None = None
) -> Distribution:
    """A world in which each stimulus comes from one of several worlds.

    Parameters
    ----------
    distributions : list[dict[tuple[int, ...], float]]
        The worlds to choose from, all with the same number of sensory units.
    weights : list[float], optional
        The relative probability of each world. By default they are equally
        likely.

    Returns
    -------
    dict[tuple[int, ...], float]
        The probability of each stimulus that can occur.
    """
    if not distributions:
        raise ValueError("mixture requires at least one distribution")
    _shared_n(distributions)
    if weights is None:
        weights = [1.0] * len(distributions)
    if len(weights) != len(distributions):
        raise ValueError("weights must match the number of distributions")
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("weights must be finite and non-negative")
    total = float(math.fsum(weights))
    if total <= 0:
        raise ValueError("weights must have positive sum")
    result: Distribution = defaultdict(float)
    for dist, weight in zip(distributions, weights, strict=True):
        for state, prob in dist.items():
            result[state] += (weight / total) * prob
    return _normalize(dict(result))


def sample(distribution: Distribution, size: int, *, seed: int) -> list[tuple[int, ...]]:
    """Stimuli drawn independently at random from a world.

    Use this to look at examples of what a world contains.
    :func:`~pyphi.matching.matching` draws its own sequences.

    Parameters
    ----------
    distribution : dict[tuple[int, ...], float]
        The probability of each stimulus.
    size : int
        The number of stimuli to draw.
    seed : int
        The seed of the random number generator.

    Returns
    -------
    list[tuple[int, ...]]
        The stimuli, in the order they were drawn.
    """
    size = as_integer("size", size, minimum=0)
    seed = as_integer("seed", seed, minimum=0)
    normalized = _normalize(distribution)
    rng = np.random.default_rng(seed)
    states = list(normalized.keys())
    probs = np.array(list(normalized.values()), dtype=float)
    probs /= probs.sum()
    indices = rng.choice(len(states), size=size, p=probs)
    return [states[int(i)] for i in indices]
