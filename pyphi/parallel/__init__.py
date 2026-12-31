"""Parallel computation on one computer or on a cluster.

PyPhi's own functions run in parallel if ``pyphi.config.parallel`` is ``True``.
Many of them also have a ``parallel`` argument. :func:`map_reduce` and
:func:`map_fold` do the same for any function that is applied to many items.

``pyphi.config.parallel_workers`` sets the number of workers, and
``pyphi.config.parallel_backend`` where they run:

- ``"local"`` (the default): processes on this computer.
- ``"thread"``: threads, which share the memory of this process. They run Python
  code at the same time only if Python is free-threaded.
- ``"auto"``: threads if Python is free-threaded, and processes otherwise.
- ``"dask"``: the Dask cluster to which this process is connected. Install the
  ``cluster`` extra and create a ``distributed.Client`` first.

See :doc:`/howto/parallel` for a guide.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import replace
from itertools import chain
from itertools import islice
from numbers import Integral
from typing import Any

from pyphi._progress import tqdm
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.utils import try_len

from . import _workers
from ._resources import get_num_processes
from ._workers import Item
from .chunking import cost_balanced_partition
from .fold import Accumulator
from .fold import FilterFold
from .fold import Fold

# With many small chunks, one that takes long does not leave the other workers without
# work at the end. Each chunk takes about 1 ms longer than its items.
_CHUNKS_PER_WORKER = 16
# The largest chunk by default. It limits how many items are in memory at a time.
_LARGEST_CHUNK = 4096
# How many later chunks, for each worker, can wait for one that takes long. This applies
# if the number of items is unknown, because there may be infinitely many.
_WAITING_PER_WORKER = 64


def _keep(_result: Any) -> bool:
    """Return ``True``, to keep every result."""
    return True


_EVERY_RESULT: FilterFold[Any] = FilterFold(_keep)


def _divide(
    items: Iterator[Item],
    chunks: int,
    chunksize: int,
    total: int | None,
    evaluated: int,
    size_func: Callable[[Any], float] | None,
) -> Iterator[Sequence[Item]]:
    """Yield the chunks of items that are sent to the workers.

    There are about ``chunks`` of them, or more if they would have more than
    ``chunksize`` items. If ``total`` is not known, they grow with the number of items so
    far, which is ``evaluated`` at the start.
    """
    if size_func is not None:
        known = list(items)
        weights = [size_func(args[0]) for _, args in known]
        chunks = max(chunks, math.ceil(len(known) / chunksize))
        for group in cost_balanced_partition(weights, chunks):
            yield [known[i] for i in group]
        return
    count = fallback(total, evaluated)
    while chunk := tuple(islice(items, min(math.ceil(count / chunks), chunksize))):
        yield chunk
        if total is None:
            count += len(chunk)


def _fold_chunks(
    workers: _workers.Workers,
    chunks: Iterator[Sequence[Item]],
    window: int,
    ahead: float,
    acc: Accumulator[Any, Any, Any],
    update: Callable[[int], Any] | None,
) -> tuple[int, bool]:
    """Let the workers evaluate the chunks, and combine the results in the same order.

    The workers have at most ``window`` chunks at a time, which limits how much is
    evaluated unnecessarily when the computation stops early. While one chunk takes
    long, they continue with later ones until ``ahead`` chunks have been read but not
    yet combined. Returns the number of items evaluated and whether all items were
    evaluated.
    """
    pending: deque[tuple[Any, int]] = deque()
    free = threading.Semaphore(window)
    more = True
    evaluated = 0
    interrupted = False
    try:
        while True:
            while (
                more and len(pending) < ahead and not (pending and pending[0][0].done())
            ):
                free.acquire()
                chunk = next(chunks, None)
                more = chunk is not None
                if chunk is not None:
                    future = workers.submit(chunk)
                    future.add_done_callback(lambda _: free.release())
                    pending.append((future, len(chunk)))
            if not pending:
                return evaluated, True
            future, size = pending.popleft()
            part, count, stopped = workers.result(future)
            acc.merge(part)
            evaluated += count
            if update is not None:
                update(count)
            if stopped:
                left = count < size or pending or next(chunks, None) is not None
                return evaluated, not left
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        workers.stop([future for future, _ in pending], interrupted=interrupted)


def map_fold[T, R](
    fn: Callable[..., T],
    items: Iterable[Any],
    *more_items: Iterable[Any],
    folder: Fold[T, Any, R],
    parallel: bool = True,
    total: int | None = None,
    chunksize: int | None = None,
    sequential_threshold: int = 1,
    shortcircuit_func: Callable[[T], Any] | None = None,
    progress: bool | None = None,
    desc: str | None = None,
    map_kwargs: dict[str, Any] | None = None,
    size_func: Callable[[Any], float] | None = None,
    backend: str | None = None,
) -> R:
    """Apply a function to many items in parallel and combine the results as they arrive.

    :func:`map_reduce` keeps every result in memory until the end. This function keeps
    only what ``folder`` needs, so it can be used for a very large number of items. They
    are read a few at a time.

    Parameters
    ----------
    fn : callable
        The function. It is called with one item from each iterable.
    items : iterable
        The items.
    *more_items : iterable
        Items for the second argument of ``fn``, the third, and so on. The
        computation ends with the shortest iterable, as in :func:`zip`.
    folder : Fold
        How to combine the results. :class:`~pyphi.parallel.FilterFold` keeps
        those that meet a condition. For anything else, define a subclass of
        :class:`~pyphi.parallel.Fold`.
    parallel : bool, optional
        Whether to run in parallel (default ``True``). Otherwise, as well as
        inside a parallel worker, the items are evaluated sequentially.
    total : int, optional
        The number of items, if none of the iterables has a length. The progress
        bar shows it, and it determines how the items are divided.
    chunksize : int, optional
        The largest number of items that a worker receives at a time (default 4096).
        It is usually less, because the items are divided into about 16 chunks for
        each worker. If their number is unknown, the chunks start small and grow.
    sequential_threshold : int, optional
        The number of items below which no workers are used.
    shortcircuit_func : callable, optional
        Called with each result. If it returns true, the computation stops, and only
        the results up to that one are used, in the order of the items.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``pyphi.config.progress_bars``.
    desc : str, optional
        A label for the progress bar.
    map_kwargs : dict, optional
        Keyword arguments for ``fn``.
    size_func : callable, optional
        A quick estimate of how long an item from ``items`` takes, in any unit.
        The items are then all read at the start and divided so that each chunk
        takes about the same time. ``chunksize`` limits only the mean number of
        items in a chunk in this case.
    backend : str, optional
        Where to run, as for ``pyphi.config.parallel_backend``, which is the
        default.

    Returns
    -------
    object
        The folded result produced by ``folder``.

    Raises
    ------
    ValueError
        If ``size_func`` is given with ``shortcircuit_func``, because it changes the
        order in which the items are evaluated; also raised if ``chunksize`` is not a
        positive integer or ``backend`` does not exist.
    TypeError
        If ``parallel`` or ``progress`` is not a bool or ``None``.

    Notes
    -----
    Processes and clusters require ``fn``, its arguments, and its results to be
    picklable. Functions defined in a notebook can be used as well.

    Examples
    --------
    >>> from pyphi.parallel import FilterFold, map_fold
    >>> map_fold(abs, range(-2, 3), folder=FilterFold(), parallel=False)
    [2, 1, 1, 2]
    """
    if size_func is not None and shortcircuit_func is not None:
        raise ValueError(
            "size_func changes the order in which the items are evaluated, so it "
            "cannot be combined with shortcircuit_func"
        )
    if chunksize is None:
        chunksize = _LARGEST_CHUNK
    elif not isinstance(chunksize, Integral) or chunksize < 1:
        raise ValueError(f"chunksize must be a positive integer, not {chunksize!r}")
    parallel = fallback(check_parallel_flag(parallel), True)
    show = fallback(check_progress_flag(progress), config.progress_bars)
    total = fallback(try_len(items, *more_items), total)
    stream = enumerate(zip(items, *more_items, strict=False))
    task = _workers.Task(fn, map_kwargs or {}, shortcircuit_func)
    acc = folder.create()

    workers = None
    here = None  # how many items to evaluate in this process, where None is all
    if (
        parallel
        and not _workers.in_worker.get()
        and (total is None or total >= max(sequential_threshold, 2))
    ):
        workers = _workers.connect(backend)
        if workers is not None:
            # If the number is unknown, the first items show whether there are enough.
            here = 0 if total is not None else max(sequential_threshold, 1)

    bar = tqdm(total=total, desc=desc) if show else None
    update = bar.update if bar is not None else None
    try:
        evaluated, stopped = task.evaluate(islice(stream, here), acc.add, update)
        following = next(stream, None)
        complete = following is None
        if workers is not None and following is not None and not stopped:
            # Only the first items have been evaluated here, if any.
            settings = replace(config.snapshot(), parallel=False)
            workers.start(_workers.Job(task, folder, settings))
            count, complete = _fold_chunks(
                workers,
                _divide(
                    chain([following], stream),
                    _CHUNKS_PER_WORKER * workers.count,
                    chunksize,
                    total,
                    evaluated,
                    size_func,
                ),
                workers.count + 1 if shortcircuit_func else 2 * workers.count,
                math.inf if total is not None else _WAITING_PER_WORKER * workers.count,
                acc,
                update,
            )
            evaluated += count
    finally:
        if bar is not None:
            bar.close()
    return acc.finish(complete=complete, evaluated=evaluated)


def map_reduce(
    fn: Callable[..., Any],
    items: Iterable[Any],
    *more_items: Iterable[Any],
    reduce_func: Callable[..., Any] = list,
    reduce_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> Any:
    """Apply a function to many items in parallel and combine the results.

    Parameters
    ----------
    fn : callable
        The function. It is called with one item from each iterable.
    items, *more_items : iterable
        The items.
    reduce_func : callable, optional
        A function that receives the list of the results, which have the order of the
        items. By default, the list is returned.
    reduce_kwargs : dict, optional
        Keyword arguments for ``reduce_func``.
    **options
        The options of :func:`map_fold`, except ``folder``. For example,
        ``map_kwargs`` contains keyword arguments for ``fn``, ``parallel=False``
        evaluates the items sequentially, and ``progress`` shows or hides the
        progress bar.

    Returns
    -------
    object
        What ``reduce_func`` returns.

    Examples
    --------
    >>> from pyphi.parallel import map_reduce
    >>> map_reduce(pow, [1, 2, 3], [2, 2, 2], reduce_func=sum, parallel=False)
    14
    """
    results = map_fold(fn, items, *more_items, folder=_EVERY_RESULT, **options)
    return reduce_func(results, **(reduce_kwargs or {}))


__all__ = [
    "Accumulator",
    "FilterFold",
    "Fold",
    "get_num_processes",
    "map_fold",
    "map_reduce",
]
