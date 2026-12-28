"""Divide the search for a minimum partition among several tasks.

A campaign does this if evaluating every partition takes too long for one task. Each
task makes the same query, for example :func:`pyphi.formalism._queries.find_mip`, but
evaluates only a range of the partitions (:func:`evaluate_range`). It returns the few
partitions that can still affect the result. :func:`combine_ranges` makes the query
once more and evaluates only those of all the ranges. This gives the result of the
undivided search, including its ties, margin and runner-up.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from typing import Any
from typing import Literal

from pyphi._selection import kept_partitions
from pyphi.parallel import map_fold
from pyphi.parallel.fold import Fold

type Level = Literal["mechanism", "system"]
type Bounds = tuple[int, int | None]
type RangeOutcome = tuple[list[tuple[int, Any]], int, bool]

_replacement: ContextVar[tuple[Level, Callable[..., Any]] | None] = ContextVar(
    "_replacement", default=None
)


def is_divided(level: Level) -> bool:
    """Whether the searches of one level are divided in the running query.

    They then have to start in this process, one after the other.
    """
    replacement = _replacement.get()
    return replacement is not None and replacement[0] == level


@contextmanager
def _replace(level: Level, search: Callable[..., Any]) -> Iterator[None]:
    """Use ``search`` for the partition searches of one level."""
    token = _replacement.set((level, search))
    try:
        yield
    finally:
        _replacement.reset(token)


def search_partitions(
    level: Level,
    fn: Callable[..., Any],
    partitions: Iterable[Any],
    *,
    folder: Fold[Any, Any, Any],
    keep: Callable[[Any], Any] | None = None,
    **options: Any,
) -> Any:
    """Evaluate partitions and combine the results, unless the query is divided.

    Parameters
    ----------
    level : {"mechanism", "system"}
        What the partitions divide: a mechanism and its purview, or the system.
    fn, folder, **options
        As for :func:`~pyphi.parallel.map_fold`.
    partitions : iterable
        The partitions.
    keep : callable, optional
        A function that returns whether a partition belongs to the search. By
        default, all of them do.

    Returns
    -------
    object
        What ``folder`` made of the results.
    """
    replacement = _replacement.get()
    if replacement is not None and replacement[0] == level:
        return replacement[1](fn, partitions, folder, keep, options)
    if keep is not None:
        partitions = filter(keep, partitions)
    return map_fold(fn, partitions, folder=folder, **options)


class _KeptAccumulator:
    """Combines results as another accumulator does, and returns what it kept."""

    def __init__(self, accumulator: Any) -> None:
        self.add = accumulator.add
        self.merge = accumulator.merge
        self.summary = accumulator.summary

    def finish(self, *, complete: bool, evaluated: int) -> RangeOutcome:
        kept = kept_partitions(self.summary())
        return sorted(kept.items()), evaluated, complete


class _KeptFold(Fold[Any, Any, Any]):
    """A fold that returns the partitions that another fold kept, not its result."""

    def __init__(self, fold: Fold[Any, Any, Any]) -> None:
        self._fold = fold

    def create(self) -> _KeptAccumulator:
        return _KeptAccumulator(self._fold.create())

    def worker_fold(self) -> Fold[Any, Any, Any] | None:
        return self._fold.worker_fold()


def evaluate_range(
    query: Callable[[], Any], level: Level, bounds: Bounds
) -> list[RangeOutcome]:
    """Evaluate a range of the partitions in each search of a query.

    Parameters
    ----------
    query : callable
        A function without arguments that makes the query.
    level : {"mechanism", "system"}
        Which of its searches are divided, as in :func:`search_partitions`.
    bounds : tuple of (int, int or None)
        The number of the first partition, counted from 0, and that of the first one
        after the range. None if the range goes to the end.

    Returns
    -------
    list of tuple
        For each search, for example over each of several tied specified states:

        - the partitions that can affect the result, each with its position among
          those that were evaluated;
        - how many were evaluated;
        - whether these are all the partitions in the range. The search ends early at
          one with φ = 0 if ``shortcircuit_sia`` is on.
    """
    outcomes: list[RangeOutcome] = []

    def search(
        fn: Callable[..., Any],
        partitions: Iterable[Any],
        folder: Fold[Any, Any, Any],
        keep: Callable[[Any], Any] | None,
        options: dict[str, Any],
    ) -> Any:
        # The filter comes after the numbering, so it only checks this range.
        in_range: Iterable[Any] = islice(partitions, *bounds)
        if keep is not None:
            in_range = filter(keep, in_range)
        outcomes.append(
            map_fold(
                fn, in_range, folder=_KeptFold(folder), **{**options, "total": None}
            )
        )
        # The query goes on as if there were no partitions.
        return folder.create().finish(complete=False, evaluated=0)

    with _replace(level, search):
        query()
    return outcomes


def combine_ranges(
    query: Callable[[], Any], level: Level, outcomes: Iterable[list[RangeOutcome]]
) -> Any:
    """Make a query whose searches have been divided into ranges.

    Parameters
    ----------
    query, level
        As for :func:`evaluate_range`.
    outcomes : iterable
        What that function returned for each range. The ranges must cover all the
        partitions and be in order.

    Returns
    -------
    object
        What ``query()`` would return.
    """
    searches = iter(list(zip(*outcomes, strict=True)))

    def search(
        fn: Callable[..., Any],
        partitions: Iterable[Any],  # noqa: ARG001
        folder: Fold[Any, Any, Any],
        keep: Callable[[Any], Any] | None,  # noqa: ARG001
        options: dict[str, Any],
    ) -> Any:
        accumulator = folder.create()
        stop = options["shortcircuit_func"]
        ranges = iter(next(searches))
        evaluated, complete = 0, True
        for kept, count, whole in ranges:
            stopped = not whole
            for position, partition in kept:
                analysis = fn(partition, **options["map_kwargs"])
                accumulator.add(analysis, evaluated + position)
                # This can happen at the last partition of the range.
                stopped = stopped or (stop is not None and stop(analysis))
            evaluated += count
            if stopped:
                # The undivided search doesn't get to the later ranges.
                complete = whole and not any(count for _, count, _ in ranges)
                break
        return accumulator.finish(complete=complete, evaluated=evaluated)

    with _replace(level, search):
        return query()
