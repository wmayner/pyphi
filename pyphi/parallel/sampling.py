"""Choice of the chunk size by timing a few items.

Up to four items from different parts of the input are evaluated. The chunk size
is set so that a chunk takes about ``target_seconds``. The results of these
items are returned, so that they do not have to be computed again.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Any

DEFAULT_SAMPLE_SIZE = 4
DEFAULT_TARGET_SECONDS = 1.0


def compute_chunksize(
    items: Iterable[Any],
    *,
    target_seconds: float = DEFAULT_TARGET_SECONDS,
    fn: Callable[[Any], Any] | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    sequential_threshold: int = 1,
    explicit_chunksize: int | None = None,
) -> tuple[int, Iterator[Any], list[tuple[int, Any]]]:
    """Choose how many items a worker should receive at a time.

    Parameters
    ----------
    items : iterable
        The items.
    target_seconds : float, optional
        How long a chunk should take.
    fn : callable, optional
        The function that will be applied to the items. Without it, no items are
        timed.
    sample_size : int, optional
        How many items to time.
    sequential_threshold : int, optional
        The number of items below which none are timed, because no workers will
        be used.
    explicit_chunksize : int, optional
        A chunk size to return as it is, without timing.

    Returns
    -------
    chunksize : int
        The chunk size. It is 1 if no items were timed.
    items : iterator
        All the items, including those that were timed.
    sampled : list of tuple
        The position and the result of each item that was timed.
    """
    if explicit_chunksize is not None:
        return explicit_chunksize, iter(items), []

    if hasattr(items, "__len__"):
        # Guarded by the ``hasattr(items, '__len__')`` check above.
        total: int = len(items)  # pyright: ignore[reportArgumentType]
        if total < sequential_threshold or fn is None:
            return 1, iter(items), []
        if total < sample_size:
            return 1, iter(items), []
        return _sample_known_length(items, total, fn, sample_size, target_seconds)

    return _sample_unknown_length(items, fn, sample_size, target_seconds)


def _sample_known_length(
    items: Iterable[Any],
    total: int,
    fn: Callable[[Any], Any],
    sample_size: int,
    target_seconds: float,
) -> tuple[int, Iterator[Any], list[tuple[int, Any]]]:
    items_list = list(items)
    positions = [int(i * total / sample_size) for i in range(sample_size)]
    elapsed, results = _time_samples(fn, [items_list[p] for p in positions])
    chunksize = _chunksize_from_timing(elapsed, sample_size, target_seconds)
    return chunksize, iter(items_list), list(zip(positions, results, strict=True))


def _sample_unknown_length(
    items: Iterable[Any],
    fn: Callable[[Any], Any] | None,
    sample_size: int,
    target_seconds: float,
) -> tuple[int, Iterator[Any], list[tuple[int, Any]]]:
    iterator = iter(items)
    sampled_items: list[Any] = []
    for _ in range(sample_size):
        try:
            sampled_items.append(next(iterator))
        except StopIteration:
            break
    if fn is None or not sampled_items:
        return 1, chain(sampled_items, iterator), []
    elapsed, results = _time_samples(fn, sampled_items)
    chunksize = _chunksize_from_timing(elapsed, len(sampled_items), target_seconds)
    return chunksize, chain(sampled_items, iterator), list(enumerate(results))


def _time_samples(
    fn: Callable[[Any], Any], samples: list[Any]
) -> tuple[float, list[Any]]:
    start = time.perf_counter()
    results = [fn(item) for item in samples]
    return time.perf_counter() - start, results


def _chunksize_from_timing(elapsed: float, n: int, target_seconds: float) -> int:
    if elapsed <= 0:
        return 1
    mean_per_item = elapsed / n
    return max(1, int(target_seconds / mean_per_item))


@dataclass
class WorkloadPlan:
    """How to run a computation, after a few of its items have been timed.

    Attributes
    ----------
    chunksize : int
        How many items a worker receives at a time.
    sequential_threshold : int
        The number of items below which no workers are used.
    items : list
        The items that are left to evaluate.
    more_items : tuple of list
        Those of the other iterables.
    reducer : callable
        A function that combines the results of these items with those already
        computed.
    """

    chunksize: int
    sequential_threshold: int
    items: list[Any]
    more_items: tuple[list[Any], ...]
    reducer: Callable[[Iterable[Any]], Any]


def plan_workload(
    fn: Callable[..., Any],
    items: list[Any],
    more_items: tuple[Iterable[Any], ...],
    *,
    map_kwargs: dict[str, Any],
    chunking: Any,
    ordered: bool,
    shortcircuit_active: bool,
    reducer: Callable[[Iterable[Any]], Any],
) -> WorkloadPlan:
    """Time a few items and decide how to divide the rest among workers.

    Parameters
    ----------
    fn : callable
        The function.
    items : list
        The items.
    more_items : tuple of iterable
        The items for its other arguments.
    map_kwargs : dict
        Keyword arguments for ``fn``.
    chunking : ChunkingPolicy
        The chunk size, if it is fixed, and the smallest number of items for
        which workers are used.
    ordered : bool
        Whether the results must have the order of the items.
    shortcircuit_active : bool
        Whether the computation can stop early.
    reducer : callable
        A function that combines the results.

    Returns
    -------
    WorkloadPlan
        The plan. The items that were timed are left out of it, and its
        ``reducer`` adds their results at the end. If the order matters
        (``ordered`` or ``shortcircuit_active``), they are evaluated again.

    Notes
    -----
    If the chunk size was chosen here, the threshold is raised so that no
    workers are used when all the items fit into one chunk.
    """
    threshold = chunking.sequential_threshold
    if more_items:
        rows: list[Any] = list(zip(items, *more_items, strict=False))

        def sample_fn(row: Any) -> Any:
            return fn(*row, **map_kwargs)
    else:
        rows = items
        sample_fn = functools.partial(fn, **map_kwargs) if map_kwargs else fn

    chunksize, row_iter, sampled = compute_chunksize(
        rows,
        target_seconds=chunking.target_seconds,
        fn=sample_fn,
        sequential_threshold=threshold,
        explicit_chunksize=chunking.chunksize,
    )
    rows = list(row_iter)
    if chunking.chunksize is None:
        threshold = max(threshold, chunksize + 1)

    if sampled and not ordered and not shortcircuit_active:
        sampled_positions = {position for position, _ in sampled}
        rows = [row for i, row in enumerate(rows) if i not in sampled_positions]
        presampled = [result for _, result in sampled]
        base_reducer = reducer

        def _reuse_reducer(results: Iterable[Any]) -> Any:
            return base_reducer([*results, *presampled])

        reducer = _reuse_reducer

    if more_items:
        columns = (
            [list(column) for column in zip(*rows, strict=True)]
            if rows
            else [[] for _ in range(1 + len(more_items))]
        )
        planned_items, planned_more = columns[0], tuple(columns[1:])
    else:
        planned_items, planned_more = rows, ()
    return WorkloadPlan(chunksize, threshold, planned_items, planned_more, reducer)
