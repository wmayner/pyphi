"""Thread-pool scheduler.

Workers share memory and caches with the caller. Each chunk runs with a
copy of the caller's execution context and a scoped worker configuration.

Best suited for free-threaded Python (3.13t+) where multiple OS threads can
execute Python concurrently. Under standard CPython the GIL limits the
throughput benefit but the scheduler still avoids pickle overhead and is
useful for IO-bound work.
"""

from __future__ import annotations

import atexit
import math
import os
import threading
from collections.abc import Callable
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from contextvars import copy_context
from typing import Any

from pyphi.conf import config
from pyphi.parallel import _in_worker
from pyphi.parallel.backends.progress import LocalProgressBar
from pyphi.parallel.scheduler import ChunkingPolicy
from pyphi.parallel.scheduler import ProgressPolicy
from pyphi.parallel.scheduler import ShortcircuitPolicy

from ._common import _make_worker_fn
from ._common import _process_chunk
from ._common import cancel_futures
from ._common import collect_chunk_futures
from ._common import gate_unknown_length
from ._common import run_sequential

_pool_lock = threading.Lock()
_thread_pools: dict[tuple[int, int], ThreadPoolExecutor] = {}


def _shutdown_thread_pools() -> None:
    with _pool_lock:
        pools = list(_thread_pools.values())
        _thread_pools.clear()
    for pool in pools:
        pool.shutdown(wait=False)


atexit.register(_shutdown_thread_pools)


def _reusable_thread_pool(max_workers: int) -> ThreadPoolExecutor:
    """Return a PID-scoped reusable ``ThreadPoolExecutor`` of size ``max_workers``."""
    key = (os.getpid(), max_workers)
    with _pool_lock:
        pool = _thread_pools.get(key)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=max_workers)
            _thread_pools[key] = pool
        return pool


class LocalThreadScheduler:
    """Scheduler backed by a reusable ``concurrent.futures.ThreadPoolExecutor``."""

    @property
    def supports_shared_state(self) -> bool:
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
        chunking = chunking or ChunkingPolicy()
        progress = progress or ProgressPolicy()
        shortcircuit = shortcircuit or ShortcircuitPolicy()
        map_kwargs = map_kwargs or {}
        snapshot = config_snapshot if config_snapshot is not None else config.snapshot()

        from pyphi.parallel import get_num_processes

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
