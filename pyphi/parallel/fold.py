# pyright: strict
"""Streaming fold protocol for bounded-memory parallel map-reduce.

A :class:`Fold` consumes mapped outputs incrementally without materializing
either the full input stream or the full output list. When
:attr:`Fold.combine_in_worker` is true, workers reduce each chunk locally
through :meth:`Fold.worker_fold` before returning a compact summary to the
parent process, bounding memory and IPC traffic independently of the total
number of items evaluated.
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Iterable
from typing import Any
from typing import Protocol


class Accumulator[T, S, R](Protocol):
    """Stateful incremental reducer for one worker chunk or parent stream."""

    def add(self, item: T, index: int) -> None:
        """Incorporate one mapped ``item`` at its 0-based stream ``index``."""
        ...

    def summary(self) -> S:
        """Return a compact, picklable summary of all items added so far."""
        ...

    def merge(self, summary: S) -> None:
        """Incorporate a worker chunk ``summary`` produced by :meth:`summary`."""
        ...

    def finish(self, *, complete: bool, evaluated: int) -> R:
        """Produce the final reduced result.

        Parameters
        ----------
        complete : bool
            Whether every input item was evaluated (``False`` if a
            short-circuit predicate stopped the stream before its last item).
        evaluated : int
            Total number of items incorporated.
        """
        ...


class Fold[T, S, R](ABC):
    """Streaming reduction protocol accepted by :func:`pyphi.parallel.map_fold`
    and :func:`pyphi.parallel.map_reduce`.

    Subclasses implement :meth:`create` to construct a fresh
    :class:`Accumulator`. Setting :attr:`combine_in_worker` to ``True`` opts
    into associative worker-side combining: each worker folds its own chunk
    and returns only :meth:`Accumulator.summary`, which the parent folds with
    :meth:`Accumulator.merge` in collection order.
    """

    combine_in_worker: bool = False

    @abstractmethod
    def create(self) -> Accumulator[T, S, R]:
        """Return a fresh empty accumulator."""

    def worker_fold(self) -> Fold[T, S, R] | None:
        """Return the picklable fold dispatched to workers, or ``None``.

        Returns ``None`` when :attr:`combine_in_worker` is false (the parent
        folds bounded chunks directly). Subclasses holding non-picklable or
        warm parent-only caches may override this method to return a
        lightweight picklable counterpart for workers.
        """
        return self if self.combine_in_worker else None

    def __call__(self, items: Iterable[T]) -> R:
        """Fallback single-pass adapter for plain reducer-only schedulers."""
        acc = self.create()
        evaluated = 0
        for index, item in enumerate(items):
            acc.add(item, index)
            evaluated += 1
        return acc.finish(complete=True, evaluated=evaluated)


class _FilterAccumulator[T]:
    """Accumulator retaining only items that satisfy ``predicate``."""

    __slots__ = ("_items", "_predicate")

    def __init__(self, predicate: Callable[[T], Any]) -> None:
        self._predicate = predicate
        self._items: list[T] = []

    def add(self, item: T, index: int) -> None:  # noqa: ARG002
        if self._predicate(item):
            self._items.append(item)

    def summary(self) -> list[T]:
        return self._items

    def merge(self, summary: list[T]) -> None:
        self._items.extend(summary)

    def finish(self, *, complete: bool, evaluated: int) -> list[T]:  # noqa: ARG002
        return self._items


class FilterFold[T](Fold[T, list[T], list[T]]):
    """Stream items through ``predicate``, discarding rejected items in workers.

    Parameters
    ----------
    predicate : Callable[[T], Any], optional
        Picklable truthiness predicate (defaults to :func:`bool`).
    """

    combine_in_worker: bool = True

    def __init__(self, predicate: Callable[[T], Any] = bool) -> None:
        self._predicate = predicate

    def create(self) -> _FilterAccumulator[T]:
        return _FilterAccumulator(self._predicate)


__all__ = [
    "Accumulator",
    "FilterFold",
    "Fold",
]
