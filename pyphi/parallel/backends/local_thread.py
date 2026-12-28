"""The parallel backend that uses threads."""

from __future__ import annotations

import atexit
import math
import os
import threading
from collections.abc import Callable
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from concurrent.futures import wait as wait_futures
from contextvars import copy_context
from typing import Any

from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.parallel import _in_worker
from pyphi.parallel.backends.progress import LocalProgressBar
from pyphi.parallel.fold import Fold
from pyphi.parallel.scheduler import ChunkingPolicy
from pyphi.parallel.scheduler import ProgressPolicy
from pyphi.parallel.scheduler import ShortcircuitPolicy
from pyphi.utils import try_len

from ._common import _make_worker_fn
from ._common import _process_chunk
from ._common import _process_chunk_fold
from ._common import cancel_futures
from ._common import collect_chunk_futures
from ._common import gate_unknown_length
from ._common import prepare_fold_stream
from ._common import run_sequential
from ._common import run_windowed_fold

_pool_lock = threading.Lock()
_thread_pools: dict[tuple[int, int], ThreadPoolExecutor] = {}


def _shutdown_thread_pools() -> None:
    """Close the thread pools when Python exits."""
    with _pool_lock:
        pools = list(_thread_pools.values())
        _thread_pools.clear()
    for pool in pools:
        pool.shutdown(wait=False)


atexit.register(_shutdown_thread_pools)


def _reusable_thread_pool(max_workers: int) -> ThreadPoolExecutor:
    """Return the thread pool of this process for a number of workers."""
    key = (os.getpid(), max_workers)
    with _pool_lock:
        pool = _thread_pools.get(key)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=max_workers)
            _thread_pools[key] = pool
        return pool


class LocalThreadScheduler:
    """The parallel backend that uses threads.

    ``pyphi.config.parallel_backend = "thread"`` selects it. The threads share
    the memory and the caches of this process, so nothing has to be pickled.
    They are most useful with free-threaded Python. Otherwise only one thread at
    a time runs Python code, which limits how much time they save.
    """

    @property
    def supports_shared_state(self) -> bool:
        """``True``, because the threads share the memory of this process."""
        return True

    def map_reduce(
        self,
        fn: Callable[..., Any],
        items: Iterable[Any],
        *more_items: Iterable[Any],
        reducer: Callable[[Iterable[Any]], Any] = list,
        config_snapshot: Any | None = None,
        chunking: Any = None,
        progress: Any = None,
        shortcircuit: Any = None,
        ordered: bool = False,
        map_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Apply a function to each item in threads and combine the results.

        The parameters are those of :meth:`.Scheduler.map_reduce`.
        """
        chunking = chunking or ChunkingPolicy()
        progress = progress or ProgressPolicy()
        shortcircuit = shortcircuit or ShortcircuitPolicy()
        map_kwargs = map_kwargs or {}
        snapshot = config_snapshot if config_snapshot is not None else config.snapshot()

        from pyphi.parallel import get_num_processes

        if isinstance(reducer, Fold):
            resolved_total = fallback(try_len(items, *more_items), progress.total)
            progress_bar = (
                LocalProgressBar(total=resolved_total, desc=progress.desc)
                if progress.enabled
                else None
            )
            try:
                num_workers = get_num_processes()
                done, state = prepare_fold_stream(
                    fn,
                    (items, *more_items),
                    fold=reducer,
                    chunking=chunking,
                    shortcircuit=shortcircuit,
                    map_kwargs=map_kwargs,
                    total=resolved_total,
                    num_workers=num_workers,
                    progress_bar=progress_bar,
                    sample_when_known=False,
                )
                if done:
                    return state
                stream = state
                process_chunk = _make_worker_fn(_process_chunk_fold, snapshot)
                worker_sc = shortcircuit.func if shortcircuit.active else None
                executor = _reusable_thread_pool(num_workers)
                cancel_event = threading.Event()

                def cancel_with_event(futs: list[Any]) -> None:
                    cancel_event.set()
                    cancel_futures(futs)

                def submit(chunk_items: list[Any], indices: int | list[int]) -> Any:
                    return executor.submit(
                        copy_context().run,
                        process_chunk,
                        chunk_items,
                        indices,
                        stream.single_arg,
                        fn,
                        map_kwargs,
                        worker_sc,
                        stream.worker_fold,
                        cancel_event,
                    )

                return run_windowed_fold(
                    stream,
                    submit_fn=submit,
                    wait_any_fn=lambda futs: wait_futures(
                        futs, return_when=FIRST_COMPLETED
                    ),
                    cancel_fn=cancel_with_event,
                    max_in_flight=(
                        max(num_workers + 1, 2)
                        if shortcircuit.active
                        else max(2 * num_workers, 2)
                    ),
                    ordered=ordered,
                    shortcircuit=shortcircuit,
                    total=resolved_total,
                    progress_bar=progress_bar,
                )
            finally:
                if progress_bar is not None:
                    progress_bar.close()

        if not _in_worker.get() and not hasattr(items, "__len__"):
            done, state = gate_unknown_length(
                fn,
                items,
                more_items,
                reducer=reducer,
                chunking=chunking,
                shortcircuit=shortcircuit,
                map_kwargs=map_kwargs,
            )
            if done:
                return state
            items, more_items, reducer, chunking = state

        materialized = [list(it) for it in (items, *more_items)]
        n = min(len(it) for it in materialized) if materialized else 0
        if n == 0:
            return reducer([])

        # Updates happen only in this (collecting) thread, never in workers,
        # so the bar needs no locking.
        progress_bar = (
            LocalProgressBar(
                total=progress.total if progress.total is not None else n,
                desc=progress.desc,
            )
            if progress.enabled
            else None
        )
        try:
            num_workers = get_num_processes()
            chunksize = chunking.chunksize or math.ceil(n / num_workers)
            n_chunks = min(max(math.ceil(n / chunksize), num_workers), n)
            if (
                _in_worker.get()
                or n < chunking.sequential_threshold
                or num_workers <= 1
                or n_chunks <= 1
            ):
                return run_sequential(
                    fn,
                    materialized,
                    reducer=reducer,
                    shortcircuit=shortcircuit,
                    map_kwargs=map_kwargs,
                    progress_bar=progress_bar,
                )

            from pyphi.parallel.chunking import iter_chunks

            chunks = list(
                iter_chunks(
                    materialized,
                    chunksize=chunksize,
                    num_workers=num_workers,
                    size_func=chunking.size_func,
                )
            )

            process_chunk = _make_worker_fn(_process_chunk, snapshot)
            shortcircuit_active = shortcircuit.active
            worker_sc = shortcircuit.func if shortcircuit_active else None
            executor = _reusable_thread_pool(num_workers)
            futures = [
                executor.submit(
                    copy_context().run,
                    process_chunk,
                    chunk,
                    fn,
                    map_kwargs,
                    worker_sc,
                )
                for chunk in chunks
            ]
            results = collect_chunk_futures(
                futures,
                ordered=ordered,
                shortcircuit_active=shortcircuit_active,
                fire_shortcircuit=shortcircuit.fire,
                as_completed_fn=as_completed,
                cancel_fn=cancel_futures,
                progress_bar=progress_bar,
            )

            return reducer(results)
        finally:
            if progress_bar is not None:
                progress_bar.close()
