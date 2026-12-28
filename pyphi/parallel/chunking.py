# pyright: strict
"""Division of items into chunks for parallel workers."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Any

_EPS = 1e-12


def even_partition(n: int, k: int) -> list[list[int]]:
    """Divide ``range(n)`` into ``k`` runs of about the same length.

    Parameters
    ----------
    n : int
        The number of items.
    k : int
        The number of runs. If it is larger than ``n``, there are ``n``.

    Returns
    -------
    list of list of int
        The indices in each run.
    """
    k = max(1, min(k, n))
    base, extra = divmod(n, k)
    bins: list[list[int]] = []
    start = 0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        bins.append(list(range(start, start + size)))
        start += size
    return bins


def cost_balanced_partition(weights: list[float], k: int) -> list[list[int]]:
    """Divide items into ``k`` groups with about the same total cost.

    Parameters
    ----------
    weights : list of float
        The estimated cost of each item, in any unit. A cost that is not
        positive or not finite counts as almost zero.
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


def iter_chunks(
    materialized: Sequence[Sequence[Any]],
    chunksize: int,
    num_workers: int,
    size_func: Callable[[Any], float] | None = None,
) -> Iterator[tuple[list[Any], ...]]:
    """Yield the items in chunks for parallel workers.

    There are ``ceil(n / chunksize)`` chunks for ``n`` items, or ``num_workers``
    if that is more.

    Parameters
    ----------
    materialized : sequence of sequence
        The items, with one sequence for each argument of the function. Items
        beyond the length of the shortest sequence are left out.
    chunksize : int
        The largest number of items in a chunk, if chunks are of equal size.
    num_workers : int
        The number of workers. There are at least as many chunks, if there are
        enough items.
    size_func : callable, optional
        The estimated cost of an item from the first sequence. The chunks then
        have about the same cost, and not the same number of items.

    Yields
    ------
    tuple of list
        One chunk, with a list from each sequence.
    """
    if not materialized or not materialized[0]:
        return
    n = min(len(it) for it in materialized)
    k = max(math.ceil(n / chunksize), num_workers)
    if size_func is not None:
        weights = [size_func(materialized[0][i]) for i in range(n)]
        index_bins = cost_balanced_partition(weights, k)
    else:
        index_bins = even_partition(n, k)
    for indices in index_bins:
        if not indices:
            continue
        yield tuple([it[i] for i in indices] for it in materialized)
