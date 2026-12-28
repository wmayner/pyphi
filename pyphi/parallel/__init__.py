# parallel/__init__.py
"""Parallel computation on one computer or on a cluster.

PyPhi's own functions run in parallel if ``pyphi.config.parallel`` is ``True``.
Many of them also have a ``parallel`` argument. :func:`map_reduce` and
:func:`map_fold` do the same for any function that is applied to many items.

``pyphi.config.parallel_workers`` sets the number of workers, and
``pyphi.config.parallel_backend`` where they run:

- ``"local"`` (the default) or ``"process"``: processes on this computer.
- ``"thread"``: threads, which share the memory of this process. They run Python
  code at the same time only if Python is free-threaded.
- ``"auto"``: threads if Python is free-threaded, and processes otherwise.
- ``"dask"``: the Dask cluster to which this process is connected. Install the
  ``cluster`` extra and create a ``distributed.Client`` first.

See :doc:`/howto/parallel` for a guide.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from collections.abc import Iterable
from contextvars import ContextVar
from typing import Any

from pyphi._progress import tqdm
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.conf._helpers import check_progress_flag
from pyphi.utils import try_len

from ._resources import _positive_int
from ._resources import cpu_budget
from .fold import Accumulator
from .fold import FilterFold
from .fold import Fold

_in_worker = ContextVar("pyphi_parallel_worker", default=False)


def get_num_processes() -> int:
    """Return how many worker processes or threads PyPhi uses.

    This is ``pyphi.config.parallel_workers``, but at most the number of
    available cores, and at most the environment variable
    ``PYPHI_PARALLEL_WORKERS`` if that is set. A negative value counts down from
    the available cores: ``-1`` is all of them, ``-2`` is all but one, and so
    on. A cluster job, a container or CPU affinity can make fewer cores
    available than the computer has.

    Returns
    -------
    int
        The number of workers, at least 1.

    Raises
    ------
    ValueError
        If ``parallel_workers`` is negative and leaves no cores.
    """
    available = cpu_budget()
    requested = config.infrastructure.parallel_workers
    count = available + requested + 1 if requested < 0 else requested
    if count <= 0:
        raise ValueError(
            "Invalid parallel_workers; negative value is too negative: "
            f"requesting {count} workers, {available} CPUs available."
        )
    cap = _positive_int(os.environ.get("PYPHI_PARALLEL_WORKERS"))
    return min(count, available, cap if cap is not None else available)


def false(*args, **kwargs) -> bool:
    """Return ``False``, whatever the arguments.

    This is the default ``shortcircuit_func`` of the functions here. With it, a
    computation never stops early.
    """
    return False


def shortcircuit(
    items: Iterable,
    shortcircuit_func: Callable = false,
    shortcircuit_callback: Callable | None = None,
    shortcircuit_callback_args: Any = None,
):
    """Yield items up to and including the first for which a function returns true.

    Parameters
    ----------
    items : iterable
        The items, which can be the results of a computation.
    shortcircuit_func : callable, optional
        Called with each item after the item is yielded. If it returns true, no
        more items are taken. By default, all of them are.
    shortcircuit_callback : callable, optional
        Called once if ``shortcircuit_func`` returns true.
    shortcircuit_callback_args : object, optional
        The argument for ``shortcircuit_callback``. By default, a list of the
        items that were yielded.

    Yields
    ------
    object
        Each item.
    """
    collect = shortcircuit_callback is not None and shortcircuit_callback_args is None
    collected: list[Any] | None = [] if collect else None
    for result in items:
        yield result
        if collected is not None:
            collected.append(result)
        if shortcircuit_func(result):
            if shortcircuit_callback is not None:
                shortcircuit_callback(fallback(shortcircuit_callback_args, collected))
            return


def _flatten(items: Iterable) -> list:
    """Return the results as a list."""
    return list(items)


def _map_sequential(func: Callable, *arglists, **kwargs):
    """Yield the result of the function for each set of arguments."""
    for args in zip(*arglists, strict=False):
        yield func(*args, **kwargs)


def _reduce(results: Iterable, reduce_func: Callable, reduce_kwargs: dict) -> Any:
    """Return what ``reduce_func`` makes of the results."""
    if reduce_func is _flatten:
        return reduce_func(results)
    return reduce_func(results, **reduce_kwargs)


def get(
    items: Iterable,
    shortcircuit_func: Callable = false,
    shortcircuit_callback: Callable | None = None,
    shortcircuit_callback_args: Any = None,
):
    """Yield results up to and including the first for which a function returns true.

    It is the same as :func:`shortcircuit` and has the same parameters.
    """
    return shortcircuit(
        items,
        shortcircuit_func=shortcircuit_func,
        shortcircuit_callback=shortcircuit_callback,
        shortcircuit_callback_args=shortcircuit_callback_args,
    )


def _bind_reducer(
    reduce_func: Callable[..., Any], reduce_kwargs: dict[str, Any] | None
) -> Callable[..., Any]:
    """Return ``reduce_func`` as a function of the results alone."""
    if isinstance(reduce_func, Fold):
        return reduce_func
    reduce_kwargs = reduce_kwargs or {}
    if reduce_func is _flatten:
        return _flatten
    if reduce_kwargs:
        return lambda results: reduce_func(results, **reduce_kwargs)
    return reduce_func


def _map_reduce_impl(
    fn: Callable[..., Any],
    items: Iterable[Any],
    *more_items: Iterable[Any],
    reduce_func: Callable[..., Any] = _flatten,
    reduce_kwargs: dict[str, Any] | None = None,
    parallel: bool = True,
    ordered: bool = False,
    total: int | None = None,
    chunksize: int | None = None,
    sequential_threshold: int = 1,
    shortcircuit_func: Callable[..., Any] = false,
    shortcircuit_callback: Callable[..., Any] | None = None,
    shortcircuit_callback_args: Any = None,
    progress: bool | None = None,
    desc: str | None = None,
    map_kwargs: dict[str, Any] | None = None,
    size_func: Callable[..., float] | None = None,
    backend: str | None = None,
) -> Any:
    """The code that :func:`map_reduce` and :func:`map_fold` share."""
    if size_func is not None and ordered:
        raise ValueError(
            "size_func cost-balancing reorders items across chunks and is "
            "incompatible with ordered=True"
        )
    if size_func is not None and shortcircuit_func is not false:
        raise ValueError(
            "size_func cost-balancing reorders items across chunks and is "
            "incompatible with a short-circuit predicate, whose truncation "
            "must match the sequential-evaluation prefix"
        )
    iterables = (items, *more_items)
    show_progress = fallback(
        check_progress_flag(progress), config.infrastructure.progress_bars
    )
    resolved_total = fallback(try_len(*iterables), total)

    if not parallel or _in_worker.get():
        if isinstance(reduce_func, Fold):
            from .backends._common import run_sequential_fold
            from .scheduler import ShortcircuitPolicy

            policy = ShortcircuitPolicy(
                func=shortcircuit_func,
                callback=shortcircuit_callback,
                args=shortcircuit_callback_args,
            )
            bar = tqdm(total=resolved_total, desc=desc) if show_progress else None
            try:
                return run_sequential_fold(
                    fn,
                    iterables,
                    fold=reduce_func,
                    shortcircuit=policy,
                    map_kwargs=map_kwargs or {},
                    total=resolved_total,
                    progress_bar=bar,
                )
            finally:
                if bar is not None:
                    bar.close()
        results = _map_sequential(fn, *iterables, **(map_kwargs or {}))
        if show_progress:
            results = tqdm(results, total=resolved_total, desc=desc)
        results = get(
            results,
            shortcircuit_func=shortcircuit_func,
            shortcircuit_callback=shortcircuit_callback,
            shortcircuit_callback_args=shortcircuit_callback_args,
        )
        return _reduce(results, reduce_func, reduce_kwargs or {})

    from .scheduler import ChunkingPolicy
    from .scheduler import ProgressPolicy
    from .scheduler import ShortcircuitPolicy
    from .scheduler import default_scheduler

    scheduler = default_scheduler(backend)
    return scheduler.map_reduce(
        fn,
        *iterables,
        reducer=_bind_reducer(reduce_func, reduce_kwargs),
        chunking=ChunkingPolicy(
            chunksize=chunksize,
            sequential_threshold=sequential_threshold,
            size_func=size_func,
        ),
        progress=ProgressPolicy(
            enabled=show_progress, desc=desc or "", total=resolved_total
        ),
        shortcircuit=ShortcircuitPolicy(
            func=shortcircuit_func,
            callback=shortcircuit_callback,
            args=shortcircuit_callback_args,
        ),
        ordered=ordered,
        map_kwargs=map_kwargs,
    )


def map_reduce(
    fn: Callable[..., Any],
    items: Iterable[Any],
    *more_items: Iterable[Any],
    reduce_func: Callable[..., Any] = _flatten,
    reduce_kwargs: dict[str, Any] | None = None,
    parallel: bool = True,
    ordered: bool = False,
    total: int | None = None,
    chunksize: int | None = None,
    sequential_threshold: int = 1,
    shortcircuit_func: Callable[..., Any] = false,
    shortcircuit_callback: Callable[..., Any] | None = None,
    shortcircuit_callback_args: Any = None,
    progress: bool | None = None,
    desc: str | None = None,
    map_kwargs: dict[str, Any] | None = None,
    size_func: Callable[..., float] | None = None,
    backend: str | None = None,
) -> Any:
    """Apply a function to many items in parallel and combine the results.

    Parameters
    ----------
    fn : callable
        The function. It is called with one item from each iterable.
    items : iterable
        The items.
    *more_items : iterable
        Items for the second argument of ``fn``, the third, and so on. The
        computation ends with the shortest iterable, as in :func:`zip`.
    reduce_func : callable or Fold, optional
        A function that receives all the results. By default, they are returned
        as a list.
    reduce_kwargs : dict, optional
        Keyword arguments for ``reduce_func``.
    parallel : bool, optional
        Whether to run in parallel (default ``True``). Otherwise, and also
        inside a parallel worker, the items are evaluated one after another.
    ordered : bool, optional
        Whether the results have the order of the items. By default, they can
        come in any order.
    total : int, optional
        The number of items, for the progress bar, if ``items`` has no length.
    chunksize : int, optional
        How many items a worker receives at a time. By default, threads divide
        the items evenly. The other backends time a few items and choose a size
        that takes about one second. If all the items together take less than
        that, no workers are used.
    sequential_threshold : int, optional
        The number of items below which no workers are used.
    shortcircuit_func : callable, optional
        Called with each result. If it returns true, the computation stops, and
        ``reduce_func`` receives only the results up to that one, in the order
        of the items.
    shortcircuit_callback : callable, optional
        Called once if the computation stops in this way.
    shortcircuit_callback_args : object, optional
        The argument for ``shortcircuit_callback``. By default, a list of the
        results up to the one that stopped the computation.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``pyphi.config.progress_bars``.
    desc : str, optional
        A label for the progress bar.
    map_kwargs : dict, optional
        Keyword arguments for ``fn``.
    size_func : callable, optional
        A quick estimate of how long an item from ``items`` takes, in any unit.
        The items are then divided so that each chunk takes about the same time.
    backend : str, optional
        Where to run, as for ``pyphi.config.parallel_backend``, which is the
        default.

    Returns
    -------
    object
        What ``reduce_func`` returns.

    Raises
    ------
    ValueError
        If ``size_func`` is given with ``ordered=True`` or with
        ``shortcircuit_func``, because it changes the order in which the items
        are evaluated. Also if ``backend`` does not exist.

    Notes
    -----
    Processes and clusters need ``fn``, its arguments and its results to be
    picklable. Functions that are defined in a notebook can be used as well.

    Examples
    --------
    >>> from pyphi.parallel import map_reduce
    >>> map_reduce(pow, [1, 2, 3], [2, 2, 2], reduce_func=sum, parallel=False)
    14
    """
    return _map_reduce_impl(
        fn,
        items,
        *more_items,
        reduce_func=reduce_func,
        reduce_kwargs=reduce_kwargs,
        parallel=parallel,
        ordered=ordered,
        total=total,
        chunksize=chunksize,
        sequential_threshold=sequential_threshold,
        shortcircuit_func=shortcircuit_func,
        shortcircuit_callback=shortcircuit_callback,
        shortcircuit_callback_args=shortcircuit_callback_args,
        progress=progress,
        desc=desc,
        map_kwargs=map_kwargs,
        size_func=size_func,
        backend=backend,
    )


def map_fold[T, R](
    fn: Callable[..., T],
    items: Iterable[Any],
    *more_items: Iterable[Any],
    folder: Fold[T, Any, R],
    parallel: bool = True,
    ordered: bool = False,
    total: int | None = None,
    chunksize: int | None = None,
    sequential_threshold: int = 1,
    shortcircuit_func: Callable[..., Any] = false,
    progress: bool | None = None,
    desc: str | None = None,
    map_kwargs: dict[str, Any] | None = None,
    size_func: Callable[..., float] | None = None,
    backend: str | None = None,
) -> R:
    """Apply a function to many items in parallel and combine the results as they arrive.

    :func:`map_reduce` keeps every item and every result in memory until the
    end. This function reads the items a few at a time and keeps only what
    ``folder`` needs, so it can be used when there are very many.

    Parameters
    ----------
    fn : callable
        The function. It is called with one item from each iterable.
    items, *more_items : iterable
        The items. They are all read at the start if ``size_func`` is given.
    folder : Fold
        How to combine the results. :class:`~pyphi.parallel.FilterFold` keeps
        those that meet a condition. For anything else, define a subclass of
        :class:`~pyphi.parallel.Fold`.
    parallel, ordered, total, chunksize, sequential_threshold : optional
        As for :func:`map_reduce`.
    shortcircuit_func, progress, desc, map_kwargs, size_func, backend : optional
        As for :func:`map_reduce`.

    Returns
    -------
    object
        What ``folder`` made of the results.

    Raises
    ------
    ValueError
        As for :func:`map_reduce`.

    Examples
    --------
    >>> from pyphi.parallel import FilterFold, map_fold
    >>> map_fold(abs, range(-2, 3), folder=FilterFold(), parallel=False)
    [2, 1, 1, 2]
    """
    return _map_reduce_impl(
        fn,
        items,
        *more_items,
        reduce_func=folder,
        parallel=parallel,
        ordered=ordered,
        total=total,
        chunksize=chunksize,
        sequential_threshold=sequential_threshold,
        shortcircuit_func=shortcircuit_func,
        progress=progress,
        desc=desc,
        map_kwargs=map_kwargs,
        size_func=size_func,
        backend=backend,
    )


__all__ = [
    "Accumulator",
    "FilterFold",
    "Fold",
    "false",
    "get",
    "get_num_processes",
    "map_fold",
    "map_reduce",
    "shortcircuit",
]
