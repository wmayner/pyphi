"""Shared execution helpers across parallel backends.

Keeps sequential fallback, unknown-length lazy-prefix gating, and chunk-future
collection (ordering, progress, short-circuit, and exception cancellation)
identical across the local-process, local-thread, and Dask schedulers.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import replace
from functools import partial
from typing import Any

from pyphi.conf import config
from pyphi.parallel import _in_worker


def _process_chunk(
    chunk_iterables: tuple,
    map_func: Callable[..., Any],
    map_kwargs: dict[str, Any],
    shortcircuit_func: Callable[[Any], bool] | None,
) -> tuple[list[Any], bool]:
    """Process one chunk in a worker, returning ``(results, triggered)``.

    Evaluates ``shortcircuit_func`` at most once per item; when it returns
    true, stops immediately at the triggering item and reports
    ``triggered=True`` so the collector does not re-evaluate the predicate.
    """
    results: list[Any] = []
    for args in zip(*chunk_iterables, strict=False):
        result = map_func(*args, **map_kwargs)
        results.append(result)
        if shortcircuit_func is not None and shortcircuit_func(result):
            return results, True
    return results, False


def _run_worker(fn: Callable[..., Any], snapshot: Any, *args: Any, **kwargs: Any) -> Any:
    token = _in_worker.set(True)
    try:
        with config._use_snapshot(snapshot):
            return fn(*args, **kwargs)
    finally:
        _in_worker.reset(token)


def _make_worker_fn(fn: Callable[..., Any], snapshot: Any) -> Callable[..., Any]:
    """Scope a chunk to the caller's configuration with parallelism disabled."""
    return partial(_run_worker, fn, snapshot.without_parallelism())


def cancel_futures(futures: list[Any]) -> None:
    """Best-effort cancellation of all unfinished futures."""
    for future in futures:
        if not future.done():
            future.cancel()


def run_sequential(
    fn: Callable[..., Any],
    iterables: Iterable[Iterable[Any]],
    *,
    reducer: Callable[[Iterable[Any]], Any],
    shortcircuit: Any,
    map_kwargs: dict[str, Any],
    progress_bar: Any = None,
) -> Any:
    """Map ``fn`` sequentially over zipped ``iterables`` with short-circuit."""
    results: list[Any] = []
    for args in zip(*iterables, strict=False):
        value = fn(*args, **map_kwargs)
        results.append(value)
        if progress_bar is not None:
            progress_bar.update(1)
        if shortcircuit.func(value):
            shortcircuit.fire(results)
            break
    return reducer(results)


def gate_unknown_length(
    fn: Callable[..., Any],
    items: Iterable[Any],
    more_items: tuple[Iterable[Any], ...],
    *,
    reducer: Callable[[Iterable[Any]], Any],
    chunking: Any,
    shortcircuit: Any,
    map_kwargs: dict[str, Any],
) -> tuple[bool, Any]:
    """Consume an unknown-length iterator lazily up to ``sequential_threshold``.

    Decides sequential vs parallel without draining a huge or infinite
    generator. Items are mapped one at a time up to ``sequential_threshold``;
    if the iterator ends or short-circuits first, returns ``(True, reduced)``.
    Otherwise materializes the remainder and returns
    ``(False, (items, more_items, prefixed_reducer, updated_chunking))`` so
    the caller can dispatch the remainder in parallel and prepend the already
    computed prefix before reduction.
    """
    threshold = max(chunking.sequential_threshold, 1)
    prefix: list[Any] = []
    zipped = zip(items, *more_items, strict=False)
    for args in zipped:
        value = fn(*args, **map_kwargs)
        prefix.append(value)
        if shortcircuit.func(value):
            shortcircuit.fire(prefix)
            return True, reducer(prefix)
        if len(prefix) >= threshold:
            break
    else:
        return True, reducer(prefix)
    rest = list(zipped)
    if not rest:
        return True, reducer(prefix)
    columns = tuple(list(col) for col in zip(*rest, strict=True))
    base_reducer = reducer

    def _prefixed_reducer(results: Iterable[Any]) -> Any:
        return base_reducer([*prefix, *results])

    return False, (
        columns[0],
        columns[1:],
        _prefixed_reducer,
        replace(chunking, sequential_threshold=1),
    )


def collect_chunk_futures(
    futures: list[Any],
    *,
    ordered: bool,
    shortcircuit_active: bool,
    fire_shortcircuit: Callable[[list[Any]], None],
    as_completed_fn: Callable[[list[Any]], Iterable[Any]],
    cancel_fn: Callable[[list[Any]], None],
    progress_bar: Any = None,
) -> list[Any]:
    """Collect chunk futures with uniform ordering, short-circuit, and cancel semantics.

    Collects in submission order whenever ``ordered`` or ``shortcircuit_active``
    is True (so short-circuit truncation always matches the sequential prefix),
    and in completion order otherwise. Cancels pending futures on short-circuit
    or any exception before propagating.
    """
    results: list[Any] = []
    iterator: Iterable[Any] = (
        futures if ordered or shortcircuit_active else as_completed_fn(futures)
    )
    try:
        for fut in iterator:
            chunk_results, triggered = fut.result()
            results.extend(chunk_results)
            if progress_bar is not None:
                progress_bar.update(len(chunk_results))
            if shortcircuit_active and triggered:
                cancel_fn(futures)
                fire_shortcircuit(results)
                return results
    except BaseException:
        cancel_fn(futures)
        raise
    return results
