# parallel/__init__.py
"""Provides an interface for parallel computation.

This module provides :func:`map_reduce`, a single parallel map-reduce entry
point over the Scheduler Protocol with pluggable backends:

- **local** / **process**: single-machine process pool (default,
  ~1-5ms overhead per task)
- **thread**: thread pool (shared state; the ``auto`` choice on
  free-threaded runtimes)
- **dask**: distributed cluster scheduler (optional dependency)
- **auto**: resolves per runtime

The backend is chosen by ``pyphi.config.parallel_backend`` (default
``"local"``), or overridden per call by passing ``backend=`` to
:func:`map_reduce`.

Examples
--------
>>> import pyphi
>>> with pyphi.config.override(parallel=True):
...     pyphi.config.infrastructure.parallel
True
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
    """Return the number of worker processes to use, from config.

    Reads ``config.infrastructure.parallel_workers``. A positive value is
    used directly, capped at the CPU count. A negative value counts down
    from the CPU count, so ``-1`` means all CPUs, ``-2`` all but one, and
    so on. Scheduler allocations, cgroup quotas and CPU affinity bound the
    CPU count. A positive ``PYPHI_PARALLEL_WORKERS`` additionally caps the
    result.

    Returns
    -------
    int
        The number of processes, always at least 1.

    Raises
    ------
    ValueError
        If ``parallel_workers`` is negative enough that the implied count
        would be non-positive. (The configuration rejects 0 when it is set.)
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
    """Default short-circuit function that never short-circuits."""
    return False


def shortcircuit(
    items: Iterable,
    shortcircuit_func: Callable = false,
    shortcircuit_callback: Callable | None = None,
    shortcircuit_callback_args: Any = None,
):
    """Yield items, stopping after the first for which a predicate holds.

    Each item is yielded first, then ``shortcircuit_func`` is tested on it.
    When the predicate is true, ``shortcircuit_callback`` (if given) is called
    with ``shortcircuit_callback_args`` — defaulting to the list of items
    yielded so far, ending with the triggering item — and iteration stops.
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
    """Materialize results as a list."""
    return list(items)


def _map_sequential(func: Callable, *arglists, **kwargs):
    """Map function over arguments sequentially."""
    for args in zip(*arglists, strict=False):
        yield func(*args, **kwargs)


def _reduce(results: Iterable, reduce_func: Callable, reduce_kwargs: dict) -> Any:
    """Apply reduction function to results."""
    if reduce_func is _flatten:
        return reduce_func(results)
    return reduce_func(results, **reduce_kwargs)


def get(
    items: Iterable,
    shortcircuit_func: Callable = false,
    shortcircuit_callback: Callable | None = None,
    shortcircuit_callback_args: Any = None,
):
    """Iterate over results, optionally returning early if a value is found."""
    return shortcircuit(
        items,
        shortcircuit_func=shortcircuit_func,
        shortcircuit_callback=shortcircuit_callback,
        shortcircuit_callback_args=shortcircuit_callback_args,
    )


def _bind_reducer(
    reduce_func: Callable[..., Any], reduce_kwargs: dict[str, Any] | None
) -> Callable[..., Any]:
    """Adapt a ``(reduce_func, reduce_kwargs)`` pair to a 1-arg reducer."""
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
    """Shared implementation backing :func:`map_reduce` and :func:`map_fold`."""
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
    """Map ``fn`` over ``items`` (zipped with ``more_items``) and reduce.

    Runs in parallel through the scheduler selected by ``backend`` (or
    ``config.infrastructure.parallel_backend``). With ``parallel=False`` it
    runs serially in-process. ``reduce_func`` defaults to flattening the
    per-item results into a list. ``size_func`` returns a relative per-item
    cost estimate used to pack cost-balanced chunks (parent-side, so it must
    be cheap); ``None`` packs equal-count chunks.

    When ``shortcircuit_func`` fires, ``shortcircuit_callback`` (if given)
    is invoked with ``shortcircuit_callback_args``, or — when those are not
    given — with the list of results collected so far, ending with the
    triggering result. The payload is the same on every backend and
    dispatch path.

    Raises
    ------
    ValueError
        If ``size_func`` is given together with ``ordered=True``: cost
        balancing reorders items across chunks, so it cannot preserve input
        order.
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
    """Map ``fn`` over ``items`` and fold results with bounded memory.

    Streams input chunks through a bounded sliding window of in-flight tasks
    and folds outputs incrementally through ``folder`` without materializing
    the full input stream or full output list. Supports the same backends,
    ordering, cost-balancing, and short-circuit guarantees as
    :func:`map_reduce`.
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
