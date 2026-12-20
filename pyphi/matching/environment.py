# pyright: strict
"""Environment generators for matching.

A generator is a *world distribution*: a mapping from sensory-interface states
(length-``n`` 0/1 tuples) to probabilities summing to 1, suitable as the
``world_distribution`` of :class:`pyphi.matching.MatchingAnalysis`. Distributions
are computed exactly over the sensory interface. Keys align positionally with the
caller's ``sensory_indices``; "contiguous" refers to that ordering.

The generators describe two-state sensory units. For a sensory interface with
units of more states, pass :class:`pyphi.matching.MatchingAnalysis` a mapping
from its states to probabilities directly.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from pyphi._workflow import as_integer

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
    """A run of ``length`` contiguous units at a uniformly random location.

    With probability ``p`` a segment is present (its location uniform over the
    ``n - length + 1`` start positions); with probability ``1 - p`` no unit is
    active (all-off).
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
    """A single unit active at a uniformly random location with probability ``p``."""
    return segment(n, 1, p)


def noise(n: int, p: float) -> Distribution:
    """Each unit independently active with probability ``p`` (product Bernoulli).

    ``p = 0.5`` yields the uniform "structureless world".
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
    """Independent activation of each generator, combined by elementwise OR.

    Each input distribution is drawn independently; a unit is active in the
    result iff any generator activates it. Computed exactly over the product of
    the inputs' supports.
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
    """A weighted convex combination of distributions (pick one per draw)."""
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
    """Draw ``size`` i.i.d. states from a distribution (seeded, isolated RNG).

    Uses ``np.random.default_rng(seed)`` — never the global RNG — so a draw is
    reproducible from ``seed`` alone. A convenience for inspecting an
    environment; ``MatchingAnalysis.matching`` does its own seeded sampling.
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
