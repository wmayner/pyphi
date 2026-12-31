# pyright: strict
"""Division of items into chunks for parallel workers."""

from __future__ import annotations

import heapq
import math

_EPS = 1e-12


def cost_balanced_partition(weights: list[float], k: int) -> list[list[int]]:
    """Divide items into ``k`` groups with about the same total cost.

    Parameters
    ----------
    weights : list of float
        The estimated cost of each item, in any unit. A cost that is not
        positive or not finite is treated as effectively zero.
    k : int
        The number of groups. If there are fewer items, there are as many groups
        as items.

    Returns
    -------
    list of list of int
        The indices of the items in each group.

    Notes
    -----
    The items are taken in order of decreasing cost, and each goes to the group
    with the lowest total so far.
    """
    n = len(weights)
    k = max(1, min(k, n))
    bins: list[list[int]] = [[] for _ in range(k)]
    heap = [(0.0, i) for i in range(k)]  # (accumulated weight, bin index)
    order = sorted(range(n), key=lambda i: weights[i], reverse=True)
    for idx in order:
        w = weights[idx]
        if not math.isfinite(w) or w <= 0.0:
            w = _EPS
        acc, b = heapq.heappop(heap)
        bins[b].append(idx)
        heapq.heappush(heap, (acc + w, b))
    return bins
