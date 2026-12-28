"""Find the minimum partition by evaluating partitions one at a time.

:func:`search_partitions` does this in one go. If it takes too long for one task, a
campaign divides the search. Each task then makes the same query, for example
:func:`pyphi.formalism._queries.find_mip`, but evaluates only a range of the partitions
(:func:`evaluate_range`). It returns the few partitions that can still affect the
result. :func:`combine_ranges` makes the query once more and evaluates only those of all
the ranges. This gives the result of the undivided search, including its ties, margin
and runner-up.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from typing import Any
from typing import Literal

from pyphi.parallel import map_fold
from pyphi.parallel.fold import Fold

from ._ranking import Criterion
from ._ranking import Evaluated

type Level = Literal["mechanism", "system"]
type Bounds = tuple[int, int | None]
type RangeOutcome = list[Any]

MAX_WAITING = 64
"""The number of analyses to collect before the ones that aren't needed are dropped."""

_replacement: ContextVar[tuple[Level, Callable[..., Evaluated]] | None] = ContextVar(
    "_replacement", default=None
)


# ---- one search ----


class _NeededAnalyses:
    """The analyses that can still affect the result, in the order of the partitions."""

    def __init__(self, criterion: Criterion) -> None:
        self._criterion = criterion
        self._analyses: list[Any] = []
        self._limit = MAX_WAITING

    def _drop(self) -> None:
        needed = Evaluated(self._analyses, self._criterion).needed()
        self._analyses = [self._analyses[row] for row in needed]
        self._limit = max(MAX_WAITING, 2 * len(self._analyses))

    def add(self, item: Any, index: int = 0) -> None:  # noqa: ARG002
        self._analyses.append(item)
        if len(self._analyses) >= self._limit:
            self._drop()

    def summary(self) -> list[Any]:
        self._drop()
        return self._analyses

    def merge(self, summary: list[Any]) -> None:
        for analysis in summary:
            self.add(analysis)

    def finish(self, *, complete: bool, evaluated: int) -> Evaluated:  # noqa: ARG002
        return Evaluated(self._analyses, self._criterion, complete=complete)


class _PartitionFold(Fold[Any, list[Any], Evaluated]):
    """Ranks partitions as their analyses arrive, and forgets those it doesn't need."""

    combine_in_worker = True

    def __init__(self, criterion: Criterion) -> None:
        self._criterion = criterion

    def create(self) -> _NeededAnalyses:
        return _NeededAnalyses(self._criterion)


def search_partitions(
    level: Level,
    fn: Callable[..., Any],
    partitions: Iterable[Any],
    *,
    criterion: Criterion,
    keep: Callable[[Any], Any] | None = None,
    **options: Any,
) -> Evaluated:
    """Evaluate partitions and rank them, unless the query is divided.

    Parameters
    ----------
    level : {"mechanism", "system"}
        What the partitions divide: a mechanism and its purview, or the system.
    fn, **options
        As for :func:`~pyphi.parallel.map_fold`. ``fn`` returns the analysis for a
        partition.
    partitions : iterable
        The partitions.
    criterion : Criterion
        How they are compared.
    keep : callable, optional
        A function that returns whether a partition belongs to the search. By
        default, all of them do.

    Returns
    -------
    Evaluated
        The partitions that the result depends on. There are none if ``partitions`` is
        empty.
    """
    replacement = _replacement.get()
    if replacement is not None and replacement[0] == level:
        return replacement[1](fn, partitions, criterion, keep, options)
    if keep is not None:
        partitions = filter(keep, partitions)
    found = map_fold(fn, partitions, folder=_PartitionFold(criterion), **options)
    # If the search could end at the last partition, it counts as one that ended before.
    found.complete = found.complete and not _can_end(found.analyses, options)
    return found


def _can_end(analyses: Sequence[Any], options: Mapping[str, Any]) -> bool:
    """Whether a search can end at the last of these analyses."""
    stop = options.get("shortcircuit_func")
    return bool(stop and analyses and stop(analyses[-1]))


# ---- divided searches ----


def is_divided(level: Level) -> bool:
    """Whether the searches of one level are divided in the running query.

    They then have to start in this process, one after the other.
    """
    replacement = _replacement.get()
    return replacement is not None and replacement[0] == level


@contextmanager
def _replace(level: Level, search: Callable[..., Evaluated]) -> Iterator[None]:
    """Use ``search`` for the partition searches of one level."""
    token = _replacement.set((level, search))
    try:
        yield
    finally:
        _replacement.reset(token)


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
        For each search, for example over each of several tied specified states: the
        partitions that can affect the result. The last of them has φ = 0 if the search
        ended there.
    """
    outcomes: list[RangeOutcome] = []

    def search(
        fn: Callable[..., Any],
        partitions: Iterable[Any],
        criterion: Criterion,
        keep: Callable[[Any], Any] | None,
        options: dict[str, Any],
    ) -> Evaluated:
        # The filter comes after the numbering, so it only checks this range.
        in_range: Iterable[Any] = islice(partitions, *bounds)
        if keep is not None:
            in_range = filter(keep, in_range)
        fold = _PartitionFold(criterion)
        found = map_fold(fn, in_range, folder=fold, **{**options, "total": None})
        outcomes.append([found.analyses[row].partition for row in found.needed()])
        # The query goes on as if there were no partitions.
        return Evaluated([], criterion, complete=False)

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
        criterion: Criterion,
        keep: Callable[[Any], Any] | None,  # noqa: ARG001
        options: dict[str, Any],
    ) -> Evaluated:
        more = options.get("map_kwargs") or {}
        analyses: list[Any] = []
        for partitions_kept in next(searches):
            analyses.extend(fn(partition, **more) for partition in partitions_kept)
            if _can_end(analyses, options):
                return Evaluated(analyses, criterion, complete=False)
        return Evaluated(analyses, criterion)

    with _replace(level, search):
        return query()
