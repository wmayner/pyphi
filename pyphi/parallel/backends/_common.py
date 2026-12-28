"""Code that the process, thread and Dask backends share.

It makes them treat order, progress, early stopping and errors in the same way.
"""

from __future__ import annotations

import inspect
import math
import pickle
import time
import warnings
from collections import deque
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from functools import partial
from itertools import chain
from itertools import islice
from typing import Any

from joblib.externals import cloudpickle

from pyphi.conf import config
from pyphi.conf.registered import entries_to_send
from pyphi.conf.registered import install_entries
from pyphi.parallel import _in_worker
from pyphi.parallel.fold import Fold
from pyphi.parallel.sampling import DEFAULT_SAMPLE_SIZE
from pyphi.parallel.sampling import _chunksize_from_timing

_SENTINEL = object()
# The warnings from other processes that were shown already. Python shows a
# warning only once for each place in the code, unless a filter says otherwise.
_shown_warnings: dict[Any, Any] = {}
_MAX_COMBINED_CHUNK = 512
_MAX_UNCOMBINED_CHUNK = 256


def _process_chunk(
    chunk_iterables: tuple,
    map_func: Callable[..., Any],
    map_kwargs: dict[str, Any],
    shortcircuit_func: Callable[[Any], bool] | None,
) -> tuple[list[Any], bool]:
    """Evaluate one chunk in a worker.

    Returns the results and whether ``shortcircuit_func`` stopped the
    evaluation. That function is called once for each result, so its caller does
    not have to call it again.
    """
    results: list[Any] = []
    for args in zip(*chunk_iterables, strict=False):
        result = map_func(*args, **map_kwargs)
        results.append(result)
        if shortcircuit_func is not None and shortcircuit_func(result):
            return results, True
    return results, False


def _run_worker(fn: Callable[..., Any], snapshot: Any, *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` in a worker, with the settings in ``snapshot``."""
    token = _in_worker.set(True)
    try:
        with config._use_snapshot(snapshot):
            return fn(*args, **kwargs)
    finally:
        _in_worker.reset(token)


def _make_worker_fn(fn: Callable[..., Any], snapshot: Any) -> Callable[..., Any]:
    """Return a version of ``fn`` for workers, with these settings but no parallelism."""
    return partial(_run_worker, fn, snapshot.without_parallelism())


@lru_cache(maxsize=1)
def _loads(data: bytes) -> Any:
    """Unpickle what every chunk of a computation needs, once in each worker."""
    return pickle.loads(data)


def _run_in_process(
    data: bytes, fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """Call ``fn`` in another process, as described for :func:`_make_process_fn`."""
    snapshot, entries = _loads(data)
    install_entries(entries)
    return _run_worker(fn, snapshot, *args, **kwargs)


def _make_process_fn(fn: Callable[..., Any], snapshot: Any) -> Callable[..., Any]:
    """Return a version of ``fn`` for workers in other processes.

    It uses the settings in ``snapshot`` without parallelism, and the functions
    that are registered in this process for them.
    """
    snapshot = snapshot.without_parallelism()
    entries = entries_to_send(snapshot.formalism)
    return partial(_run_in_process, cloudpickle.dumps((snapshot, entries)), fn)


def _with_warnings(fn: Callable[..., Any], *args: Any) -> tuple[Any, list[Any]]:
    """Call ``fn`` in another process, and return its result and its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        result = fn(*args)
    return result, [(w.message, w.category, w.filename, w.lineno) for w in caught]


def _result_with_warnings(future: Any) -> Any:
    """Return the result of :func:`_with_warnings` after giving the warnings here.

    The filters of this process decide what happens to them.
    """
    result, caught = future.result()
    for message, category, filename, lineno in caught:
        module = inspect.getmodule(None, filename)
        warnings.warn_explicit(
            message,
            category,
            filename,
            lineno,
            module=module.__name__ if module else None,
            registry=_shown_warnings,
        )
    return result


def _plain_result(future: Any) -> Any:
    """Return the result of a future."""
    return future.result()


def cancel_futures(futures: list[Any]) -> None:
    """Cancel the futures that have not finished, where possible."""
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
    """Apply ``fn`` to the items one after another and combine the results."""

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


def run_sequential_fold(
    fn: Callable[..., Any],
    iterables: tuple[Iterable[Any], ...],
    *,
    fold: Fold[Any, Any, Any],
    shortcircuit: Any,
    map_kwargs: dict[str, Any],
    total: int | None = None,
    progress_bar: Any = None,
    acc: Any = None,
    start_index: int = 0,
) -> Any:
    """Apply ``fn`` to the items one after another and combine the results with a fold.

    ``acc`` and ``start_index`` continue a fold that already has some results.
    The fold is told whether every item was evaluated.
    """
    if acc is None:
        acc = fold.create()
    idx = start_index
    complete = True
    sc_active = shortcircuit.active
    sc_func = shortcircuit.func

    if len(iterables) == 1:
        stream = iter(iterables[0])
        if map_kwargs:
            for item in stream:
                value = fn(item, **map_kwargs)
                acc.add(value, idx)
                idx += 1
                if progress_bar is not None:
                    progress_bar.update(1)
                if sc_active and sc_func(value):
                    shortcircuit.fire(None)
                    complete = (
                        idx == total
                        if total is not None
                        else next(stream, _SENTINEL) is _SENTINEL
                    )
                    break
        else:
            for item in stream:
                value = fn(item)
                acc.add(value, idx)
                idx += 1
                if progress_bar is not None:
                    progress_bar.update(1)
                if sc_active and sc_func(value):
                    shortcircuit.fire(None)
                    complete = (
                        idx == total
                        if total is not None
                        else next(stream, _SENTINEL) is _SENTINEL
                    )
                    break
    else:
        zipped = zip(*iterables, strict=False)
        for args in zipped:
            value = fn(*args, **map_kwargs) if map_kwargs else fn(*args)
            acc.add(value, idx)
            idx += 1
            if progress_bar is not None:
                progress_bar.update(1)
            if sc_active and sc_func(value):
                shortcircuit.fire(None)
                complete = (
                    idx == total
                    if total is not None
                    else next(zipped, _SENTINEL) is _SENTINEL
                )
                break

    return acc.finish(complete=complete, evaluated=idx)


def _fold_chunk_in_worker(
    chunk_items: list[Any],
    indices: int | list[int],
    single_arg: bool,
    map_func: Callable[..., Any],
    map_kwargs: dict[str, Any],
    shortcircuit_func: Callable[[Any], bool] | None,
    worker_fold: Fold[Any, Any, Any],
    is_cancelled: Callable[[], bool] | None,
) -> tuple[Any, int, bool]:
    """Evaluate one chunk in a worker and combine its results there.

    Returns the summary of the results, the number of items evaluated, and
    whether ``shortcircuit_func`` stopped the evaluation.
    """
    acc = worker_fold.create()
    count = 0
    triggered = False
    index_iter: Iterable[int] = (
        range(indices, indices + len(chunk_items))
        if isinstance(indices, int)
        else indices
    )
    for idx, raw in zip(index_iter, chunk_items, strict=True):
        if is_cancelled is not None and is_cancelled():
            break
        if single_arg:
            value = map_func(raw, **map_kwargs) if map_kwargs else map_func(raw)
        else:
            value = map_func(*raw, **map_kwargs) if map_kwargs else map_func(*raw)
        acc.add(value, idx)
        count += 1
        if shortcircuit_func is not None and shortcircuit_func(value):
            triggered = True
            break
    return acc.summary(), count, triggered


def _process_chunk_fold(
    chunk_items: list[Any],
    indices: int | list[int],
    single_arg: bool,
    map_func: Callable[..., Any],
    map_kwargs: dict[str, Any],
    shortcircuit_func: Callable[[Any], bool] | None,
    worker_fold: Fold[Any, Any, Any] | None,
    cancel_event: Any = None,
) -> tuple[Any, int, bool]:
    """Evaluate one chunk of a fold in a worker.

    Returns the summary of the results, or the list of them if ``worker_fold``
    is ``None``, then the number of items evaluated and whether
    ``shortcircuit_func`` stopped the evaluation.
    """
    is_cancelled = cancel_event.is_set if cancel_event is not None else None
    if worker_fold is not None:
        return _fold_chunk_in_worker(
            chunk_items,
            indices,
            single_arg,
            map_func,
            map_kwargs,
            shortcircuit_func,
            worker_fold,
            is_cancelled,
        )

    results: list[Any] = []
    triggered = False
    for raw in chunk_items:
        if is_cancelled is not None and is_cancelled():
            break
        if single_arg:
            value = map_func(raw, **map_kwargs) if map_kwargs else map_func(raw)
        else:
            value = map_func(*raw, **map_kwargs) if map_kwargs else map_func(*raw)
        results.append(value)
        if shortcircuit_func is not None and shortcircuit_func(value):
            triggered = True
            break
    return results, len(results), triggered


@dataclass
class PreparedFoldStream:
    """The part of a fold that is left for the workers.

    Attributes
    ----------
    acc : Accumulator
        What has been combined so far.
    chunk_iter : iterator of tuple
        The remaining chunks. Each has its items and their indices, or only the
        index of the first item if they are consecutive.
    evaluated : int
        The number of items already evaluated.
    single_arg : bool
        Whether the function takes one item, and not a tuple with one from each
        iterable.
    combine_in_worker : bool
        Whether the workers combine the results of their chunks.
    worker_fold : Fold or None
        The fold that they use for it.
    """

    acc: Any
    chunk_iter: Iterator[tuple[list[Any], int | list[int]]]
    evaluated: int
    single_arg: bool
    combine_in_worker: bool
    worker_fold: Fold[Any, Any, Any] | None


def _lazy_chunks(
    stream: Iterator[Any], chunksize: int, start: int
) -> Iterator[tuple[list[Any], int]]:
    """Yield chunks of ``chunksize`` items, each with the index of its first item."""
    pos = start
    while True:
        batch = list(islice(stream, chunksize))
        if not batch:
            return
        yield batch, pos
        pos += len(batch)


def _indexed_cost_chunks(
    materialized: Sequence[Sequence[Any]],
    bins: Sequence[list[int]],
    single_arg: bool,
) -> Iterator[tuple[list[Any], list[int]]]:
    """Yield the items in each group of indices, together with the indices."""
    if single_arg:
        col0 = materialized[0]
        for indices in bins:
            if indices:
                yield [col0[i] for i in indices], indices
    else:
        for indices in bins:
            if indices:
                yield [tuple(col[i] for col in materialized) for i in indices], indices


def _prepare_sized_fold_stream(
    fn: Callable[..., Any],
    iterables: tuple[Iterable[Any], ...],
    *,
    fold: Fold[Any, Any, Any],
    acc: Any,
    worker_fold: Fold[Any, Any, Any] | None,
    combine_in_worker: bool,
    cap: int,
    chunking: Any,
    shortcircuit: Any,
    map_kwargs: dict[str, Any],
    num_workers: int,
    progress_bar: Any,
    sample_when_known: bool,
) -> tuple[bool, Any]:
    """Do the work of :func:`prepare_fold_stream` when ``size_func`` is given."""
    single_arg = len(iterables) == 1
    materialized: list[Sequence[Any]] = [
        it if isinstance(it, Sequence) else list(it) for it in iterables
    ]
    n = min(len(it) for it in materialized) if materialized else 0
    if n == 0:
        return True, acc.finish(complete=True, evaluated=0)
    if _in_worker.get() or num_workers <= 1 or n < chunking.sequential_threshold:
        return True, run_sequential_fold(
            fn,
            tuple(materialized),
            fold=fold,
            shortcircuit=shortcircuit,
            map_kwargs=map_kwargs,
            total=n,
            progress_bar=progress_bar,
            acc=acc,
        )

    def _eval_slice(lo: int, hi: int) -> tuple[bool, int]:
        sc_active = shortcircuit.active
        sc_func = shortcircuit.func
        for i in range(lo, hi):
            val = (
                fn(materialized[0][i], **map_kwargs)
                if single_arg
                else fn(*(col[i] for col in materialized), **map_kwargs)
            )
            acc.add(val, i)
            if progress_bar is not None:
                progress_bar.update(1)
            if sc_active and sc_func(val):
                shortcircuit.fire(None)
                return True, i + 1
        return False, hi

    start_idx = 0
    if chunking.chunksize is None and sample_when_known:
        n_sample = min(DEFAULT_SAMPLE_SIZE, n)
        t0 = time.perf_counter()
        stopped, evaluated = _eval_slice(0, n_sample)
        elapsed = time.perf_counter() - t0
        if stopped or evaluated == n:
            return True, acc.finish(complete=evaluated == n, evaluated=evaluated)
        start_idx = n_sample
        rem = n - start_idx
        sampled = _chunksize_from_timing(elapsed, n_sample, chunking.target_seconds)
        if rem <= sampled:
            _, evaluated = _eval_slice(start_idx, n)
            return True, acc.finish(complete=evaluated == n, evaluated=evaluated)
        eff_chunksize = min(sampled, cap)
    elif chunking.chunksize is None:
        eff_chunksize = min(max(1, math.ceil(n / num_workers)), cap)
    else:
        eff_chunksize = chunking.chunksize

    rem = n - start_idx
    k = max(math.ceil(rem / eff_chunksize), num_workers)
    if min(k, rem) <= 1:
        _, evaluated = _eval_slice(start_idx, n)
        return True, acc.finish(complete=evaluated == n, evaluated=evaluated)
    from pyphi.parallel.chunking import cost_balanced_partition

    weights = [chunking.size_func(materialized[0][i]) for i in range(start_idx, n)]
    raw_bins = cost_balanced_partition(weights, k)
    bins = [[start_idx + offset for offset in b] for b in raw_bins if b]
    return False, PreparedFoldStream(
        acc=acc,
        chunk_iter=_indexed_cost_chunks(materialized, bins, single_arg),
        evaluated=start_idx,
        single_arg=single_arg,
        combine_in_worker=combine_in_worker,
        worker_fold=worker_fold,
    )


def prepare_fold_stream(  # noqa: PLR0911
    fn: Callable[..., Any],
    iterables: tuple[Iterable[Any], ...],
    *,
    fold: Fold[Any, Any, Any],
    chunking: Any,
    shortcircuit: Any,
    map_kwargs: dict[str, Any],
    total: int | None,
    num_workers: int,
    progress_bar: Any = None,
    sample_when_known: bool = True,
) -> tuple[bool, Any]:
    """Start a fold, and decide whether workers do the rest of it.

    If the chunk size is not fixed, a few items are evaluated here to choose it.
    The items are not all read at this point, unless ``chunking`` has a
    ``size_func``.

    Returns
    -------
    done : bool
        Whether the fold is finished, because there were few items or it stopped
        early.
    state : object
        The result of the fold if it is finished, and a
        :class:`PreparedFoldStream` for :func:`run_windowed_fold` if it is not.
    """
    single_arg = len(iterables) == 1
    acc = fold.create()
    worker_fold = fold.worker_fold()
    combine_in_worker = worker_fold is not None
    cap = _MAX_COMBINED_CHUNK if combine_in_worker else _MAX_UNCOMBINED_CHUNK

    if chunking.size_func is not None:
        return _prepare_sized_fold_stream(
            fn,
            iterables,
            fold=fold,
            acc=acc,
            worker_fold=worker_fold,
            combine_in_worker=combine_in_worker,
            cap=cap,
            chunking=chunking,
            shortcircuit=shortcircuit,
            map_kwargs=map_kwargs,
            num_workers=num_workers,
            progress_bar=progress_bar,
            sample_when_known=sample_when_known,
        )

    # Lazy stream path (size_func is None).
    if _in_worker.get() or num_workers <= 1:
        return True, run_sequential_fold(
            fn,
            iterables,
            fold=fold,
            shortcircuit=shortcircuit,
            map_kwargs=map_kwargs,
            total=total,
            progress_bar=progress_bar,
            acc=acc,
        )

    if total is not None and total == 0:
        return True, acc.finish(complete=True, evaluated=0)

    if total is not None and total < chunking.sequential_threshold:
        return True, run_sequential_fold(
            fn,
            iterables,
            fold=fold,
            shortcircuit=shortcircuit,
            map_kwargs=map_kwargs,
            total=total,
            progress_bar=progress_bar,
            acc=acc,
        )

    stream: Iterator[Any] = (
        iter(iterables[0]) if single_arg else zip(*iterables, strict=False)
    )

    if total is not None and (chunking.chunksize is not None or not sample_when_known):
        raw_cs = (
            chunking.chunksize
            if chunking.chunksize is not None
            else min(max(1, math.ceil(total / num_workers)), cap)
        )
        k = max(math.ceil(total / raw_cs), num_workers)
        if min(k, total) <= 1:
            return True, run_sequential_fold(
                fn,
                (stream,) if single_arg else iterables,
                fold=fold,
                shortcircuit=shortcircuit,
                map_kwargs=map_kwargs,
                total=total,
                progress_bar=progress_bar,
                acc=acc,
            )
        eff_chunksize = min(raw_cs, max(1, math.ceil(total / num_workers)))
        return False, PreparedFoldStream(
            acc=acc,
            chunk_iter=_lazy_chunks(stream, eff_chunksize, 0),
            evaluated=0,
            single_arg=single_arg,
            combine_in_worker=combine_in_worker,
            worker_fold=worker_fold,
        )

    # Unknown total and/or cost sampling needed: consume a bounded prefix in
    # exact enumeration order without materializing the rest of the stream.
    need_sample = chunking.chunksize is None
    if total is None:
        gate = max(
            chunking.sequential_threshold,
            DEFAULT_SAMPLE_SIZE if need_sample else 1,
        )
    else:
        gate = min(DEFAULT_SAMPLE_SIZE, total)

    evaluated = 0
    sc_active = shortcircuit.active
    sc_func = shortcircuit.func
    t0 = time.perf_counter()
    for _ in range(gate):
        raw: Any = next(stream, _SENTINEL)
        if raw is _SENTINEL:
            return True, acc.finish(complete=True, evaluated=evaluated)
        if single_arg:
            value = fn(raw, **map_kwargs) if map_kwargs else fn(raw)
        else:
            value = fn(*raw, **map_kwargs) if map_kwargs else fn(*raw)
        acc.add(value, evaluated)
        evaluated += 1
        if progress_bar is not None:
            progress_bar.update(1)
        if sc_active and sc_func(value):
            shortcircuit.fire(None)
            complete = (
                evaluated == total
                if total is not None
                else next(stream, _SENTINEL) is _SENTINEL
            )
            return True, acc.finish(complete=complete, evaluated=evaluated)
    elapsed = time.perf_counter() - t0

    # Check if any items remain after the gated prefix.
    first_rest = next(stream, _SENTINEL)
    if first_rest is _SENTINEL:
        return True, acc.finish(complete=True, evaluated=evaluated)
    remaining = chain((first_rest,), stream)

    if need_sample:
        sampled = _chunksize_from_timing(elapsed, evaluated, chunking.target_seconds)
        if total is not None and total - evaluated <= sampled:
            return True, _finish_sequential_stream(
                fn,
                remaining,
                single_arg=single_arg,
                acc=acc,
                evaluated=evaluated,
                shortcircuit=shortcircuit,
                map_kwargs=map_kwargs,
                total=total,
                progress_bar=progress_bar,
            )
        eff_chunksize = min(sampled, cap)
    else:
        eff_chunksize = chunking.chunksize
        if total is None:
            # A chunk as large as `chunksize` could hold every item, which
            # would leave the other workers idle.
            eff_chunksize = min(eff_chunksize, gate)

    if total is not None:
        rem = total - evaluated
        if rem <= 1:
            return True, _finish_sequential_stream(
                fn,
                remaining,
                single_arg=single_arg,
                acc=acc,
                evaluated=evaluated,
                shortcircuit=shortcircuit,
                map_kwargs=map_kwargs,
                total=total,
                progress_bar=progress_bar,
            )
        eff_chunksize = min(eff_chunksize, max(1, math.ceil(rem / num_workers)))

    return False, PreparedFoldStream(
        acc=acc,
        chunk_iter=_lazy_chunks(remaining, eff_chunksize, evaluated),
        evaluated=evaluated,
        single_arg=single_arg,
        combine_in_worker=combine_in_worker,
        worker_fold=worker_fold,
    )


def _finish_sequential_stream(
    fn: Callable[..., Any],
    stream: Iterator[Any],
    *,
    single_arg: bool,
    acc: Any,
    evaluated: int,
    shortcircuit: Any,
    map_kwargs: dict[str, Any],
    total: int | None,
    progress_bar: Any,
) -> Any:
    """Evaluate the rest of the items here and return the result of the fold."""
    idx = evaluated
    complete = True
    sc_active = shortcircuit.active
    sc_func = shortcircuit.func
    for raw in stream:
        if single_arg:
            value = fn(raw, **map_kwargs) if map_kwargs else fn(raw)
        else:
            value = fn(*raw, **map_kwargs) if map_kwargs else fn(*raw)
        acc.add(value, idx)
        idx += 1
        if progress_bar is not None:
            progress_bar.update(1)
        if sc_active and sc_func(value):
            shortcircuit.fire(None)
            complete = (
                idx == total
                if total is not None
                else next(stream, _SENTINEL) is _SENTINEL
            )
            break
    return acc.finish(complete=complete, evaluated=idx)


def run_windowed_fold(
    stream: PreparedFoldStream,
    *,
    submit_fn: Callable[[list[Any], int | list[int]], Any],
    wait_any_fn: Callable[[list[Any]], tuple[Iterable[Any], Any]],
    cancel_fn: Callable[[list[Any]], None],
    max_in_flight: int,
    ordered: bool,
    shortcircuit: Any,
    total: int | None,
    progress_bar: Any = None,
    result_fn: Callable[[Any], Any] = _plain_result,
) -> Any:
    """Have workers do the rest of a fold, and return its result.

    At most ``max_in_flight`` chunks are submitted at a time, which limits the
    memory needed.
    """
    in_flight: deque[tuple[Any, int | list[int], int]] = deque()
    exhausted = False
    chunk_iter = stream.chunk_iter
    acc = stream.acc
    evaluated = stream.evaluated
    combine_in_worker = stream.combine_in_worker
    sc_active = shortcircuit.active

    def refill() -> None:
        nonlocal exhausted
        while not exhausted and len(in_flight) < max_in_flight:
            nxt = next(chunk_iter, None)
            if nxt is None:
                exhausted = True
                break
            chunk_items, indices = nxt
            fut = submit_fn(chunk_items, indices)
            in_flight.append((fut, indices, len(chunk_items)))

    complete = True
    try:
        refill()
        while in_flight:
            if ordered or sc_active:
                fut, indices, chunk_len = in_flight.popleft()
                payload, count, triggered = result_fn(fut)
            else:
                pending_futs = [entry[0] for entry in in_flight]
                done_futs, _ = wait_any_fn(pending_futs)
                done_set = set(done_futs)
                entry = None
                for i, candidate in enumerate(in_flight):
                    if candidate[0] in done_set:
                        entry = candidate
                        del in_flight[i]
                        break
                assert entry is not None
                fut, indices, chunk_len = entry
                payload, count, triggered = result_fn(fut)

            if combine_in_worker:
                acc.merge(payload)
            elif isinstance(indices, int):
                for offset, value in enumerate(payload):
                    acc.add(value, indices + offset)
            else:
                for idx, value in zip(indices, payload, strict=True):
                    acc.add(value, idx)

            evaluated += count
            if progress_bar is not None and count:
                progress_bar.update(count)

            if sc_active and triggered:
                cancel_fn([entry[0] for entry in in_flight])
                shortcircuit.fire(None)
                if count < chunk_len:
                    complete = False
                elif total is not None:
                    complete = evaluated == total
                elif in_flight:
                    complete = False
                elif exhausted:
                    complete = True
                else:
                    complete = next(chunk_iter, None) is None
                break

            refill()
    except BaseException:
        cancel_fn([entry[0] for entry in in_flight])
        raise

    return acc.finish(complete=complete, evaluated=evaluated)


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
    """Evaluate the first items of an iterator, and decide whether workers do the rest.

    This makes it possible to run a short iterator without workers, although its
    length is not known in advance.

    Returns
    -------
    done : bool
        Whether the computation is finished, because there were no more than
        ``sequential_threshold`` items or it stopped early.
    state : object
        The result if it is finished. If it is not, a tuple with the remaining
        items, those of the other iterables, a reducer that puts the results so
        far in front, and the chunking policy for the rest.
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
    result_fn: Callable[[Any], Any] = _plain_result,
) -> list[Any]:
    """Return the results of the submitted chunks.

    If ``ordered`` is true, or if the computation can stop early, they are in
    the order of submission, so that stopping early gives the same results as
    without workers. Otherwise they are in the order in which the chunks finish.
    If the computation stops early or raises an error, the remaining chunks are
    cancelled.
    """
    results: list[Any] = []
    iterator: Iterable[Any] = (
        futures if ordered or shortcircuit_active else as_completed_fn(futures)
    )
    try:
        for fut in iterator:
            chunk_results, triggered = result_fn(fut)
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
