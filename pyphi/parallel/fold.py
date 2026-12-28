# pyright: strict
"""Ways to combine the results of a parallel computation as they arrive.

:func:`pyphi.parallel.map_fold` takes a :class:`Fold`, which says how to combine
the results, so that they do not all have to be kept in memory.
:class:`FilterFold` keeps those that meet a condition.
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Iterable
from operator import itemgetter
from typing import Any
from typing import Protocol


class Accumulator[T, S, R](Protocol):
    """What a fold has combined so far.

    :meth:`Fold.create` returns one. The main process has one, and so has each
    chunk that is combined in a worker.
    """

    def add(self, item: T, index: int) -> None:
        """Add one result. ``index`` is the position of its item in the input, from 0."""
        ...

    def summary(self) -> S:
        """Return what has been combined so far, in a form that can be pickled.

        A worker sends it to the main process, which passes it to :meth:`merge`.
        """
        ...

    def merge(self, summary: S) -> None:
        """Add what a worker combined, as returned by :meth:`summary`."""
        ...

    def finish(self, *, complete: bool, evaluated: int) -> R:
        """Return the final result.

        Parameters
        ----------
        complete : bool
            Whether every item was evaluated. It is ``False`` if the computation
            stopped early.
        evaluated : int
            The number of items that were evaluated.
        """
        ...


class Fold[T, S, R](ABC):
    """A way to combine results one at a time, for :func:`pyphi.parallel.map_fold`.

    To define one, write a subclass with a :meth:`create` method that returns an
    :class:`Accumulator`.

    Attributes
    ----------
    combine_in_worker : bool
        Whether each worker combines the results of its chunk and sends back
        only their :meth:`~Accumulator.summary`. The default is ``False``:
        workers send back every result. With ``True``, the outcome must not
        depend on how the items are divided into chunks. The chunks are merged in
        the order of the items, unless ``map_fold`` is given a ``size_func``.
    """

    combine_in_worker: bool = False

    @abstractmethod
    def create(self) -> Accumulator[T, S, R]:
        """Return a new accumulator without any results."""

    def worker_fold(self) -> Fold[T, S, R] | None:
        """Return the fold for the workers, or ``None`` if they do not combine results.

        The default is this object if ``combine_in_worker`` is true. A subclass
        can return another one, for example if this one cannot be pickled.
        """
        return self if self.combine_in_worker else None

    def __call__(self, items: Iterable[T]) -> R:
        """Combine results that are all available, as an ordinary reducer does."""
        acc = self.create()
        evaluated = 0
        for index, item in enumerate(items):
            acc.add(item, index)
            evaluated += 1
        return acc.finish(complete=True, evaluated=evaluated)


class _KeptResults[T]:
    """The results that meet the condition of a :class:`FilterFold`."""

    def __init__(self, predicate: Callable[[T], Any]) -> None:
        self._predicate = predicate
        self._kept: list[tuple[int, T]] = []

    def add(self, item: T, index: int) -> None:
        if self._predicate(item):
            self._kept.append((index, item))

    def summary(self) -> list[tuple[int, T]]:
        return self._kept

    def merge(self, summary: list[tuple[int, T]]) -> None:
        self._kept.extend(summary)

    def finish(self, *, complete: bool, evaluated: int) -> list[T]:  # noqa: ARG002
        self._kept.sort(key=itemgetter(0))
        return [item for _, item in self._kept]


class FilterFold[T](Fold[T, list[tuple[int, T]], list[T]]):
    """Keep the results for which a function returns true, as a list.

    The list has the order of the items. Workers drop the other results, so those
    are not sent back.

    Parameters
    ----------
    predicate : callable, optional
        The function, which must be picklable if the workers are processes. By
        default, :class:`bool`, which keeps every result that counts as true.
    """

    combine_in_worker: bool = True

    def __init__(self, predicate: Callable[[T], Any] = bool) -> None:
        self._predicate = predicate

    def create(self) -> _KeptResults[T]:
        return _KeptResults(self._predicate)


__all__ = [
    "Accumulator",
    "FilterFold",
    "Fold",
]
