"""Thread-pool scheduler.

Workers share memory and caches with the caller. Each chunk runs with a
copy of the caller's execution context and a scoped worker configuration.

Best suited for free-threaded Python (3.13t+) where multiple OS threads can
execute Python concurrently. Under standard CPython the GIL limits the
throughput benefit but the scheduler still avoids pickle overhead and is
useful for IO-bound work.
"""

from __future__ import annotations

import math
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


class LocalThreadScheduler:
    """Scheduler backed by ``concurrent.futures.ThreadPoolExecutor``."""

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
        from pyphi.parallel.backends._common import collect_chunk_futures
        from pyphi.parallel.backends._common import gate_unknown_length
        from pyphi.parallel.backends._common import run_sequential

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
        if not materialized or not materialized[0]:
            return reducer([])

        # Updates happen only in this (collecting) thread, never in workers,
        # so the bar needs no locking.
        progress_bar = (
            LocalProgressBar(
                total=progress.total
                if progress.total is not None
                else len(materialized[0]),
                desc=progress.desc,
            )
            if progress.enabled
            else None
        )
        try:
            if _in_worker.get() or len(materialized[0]) < chunking.sequential_threshold:
                return run_sequential(
                    fn,
                    materialized,
                    reducer=reducer,
                    shortcircuit=shortcircuit,
                    map_kwargs=map_kwargs,
                    progress_bar=progress_bar,
                )

            # Group items into chunks so each future carries many items:
            # per-item futures pay dispatch overhead per item and ignore the
            # caller's chunking policy. Without an explicit chunksize, items
            # are split evenly across the workers.
            from pyphi.parallel.backends.local_process import _make_worker_fn
            from pyphi.parallel.backends.local_process import _process_chunk
            from pyphi.parallel.chunking import iter_chunks

            num_workers = get_num_processes()
            n = min(len(it) for it in materialized)
            chunksize = chunking.chunksize or math.ceil(n / num_workers)
            chunks = list(
                iter_chunks(
                    materialized,
                    chunksize=chunksize,
                    num_workers=num_workers,
                    size_func=chunking.size_func,
                )
            )

            process_chunk = _make_worker_fn(_process_chunk, snapshot)

            def _cancel(futs: list[Any]) -> None:
                for remaining in futs:
                    if not remaining.done():
                        remaining.cancel()

            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        copy_context().run,
                        process_chunk,
                        chunk,
                        fn,
                        map_kwargs,
                        shortcircuit.func,
                    )
                    for chunk in chunks
                ]
                results = collect_chunk_futures(
                    futures,
                    ordered=ordered,
                    shortcircuit_active=shortcircuit.active,
                    shortcircuit_func=shortcircuit.func,
                    fire_shortcircuit=shortcircuit.fire,
                    as_completed_fn=as_completed,
                    cancel_fn=_cancel,
                    progress_bar=progress_bar,
                )

            return reducer(results)
        finally:
            if progress_bar is not None:
                progress_bar.close()
