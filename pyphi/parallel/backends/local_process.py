# parallel/backends/local_process.py
"""The parallel backend that uses processes on this computer.

The processes are managed by loky, which comes with joblib. Unlike
``concurrent.futures.ProcessPoolExecutor``, it can send them functions that are
defined in a notebook or in ``__main__``.
"""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import as_completed
from concurrent.futures import wait as wait_futures
from functools import partial
from typing import Any

from pyphi.cache import cache_utils
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.parallel import _in_worker
from pyphi.parallel import _reduce
from pyphi.parallel import false
from pyphi.parallel import get_num_processes
from pyphi.parallel._pool import process_pool
from pyphi.parallel.fold import Fold
from pyphi.parallel.scheduler import ChunkingPolicy
from pyphi.parallel.scheduler import ShortcircuitPolicy
from pyphi.utils import try_len

from ._common import PreparedFoldStream
from ._common import _make_process_fn
from ._common import _process_chunk
from ._common import _process_chunk_fold
from ._common import _result_with_warnings
from ._common import _run_worker  # noqa: F401
from ._common import _with_warnings
from ._common import cancel_futures
from ._common import collect_chunk_futures
from ._common import prepare_fold_stream
from ._common import run_sequential
from ._common import run_windowed_fold
from .progress import LocalProgressBar

log = logging.getLogger(__name__)


def _process_with_budget(share: int | None, *args: Any) -> Any:
    """Evaluate a chunk, with ``share`` as the memory limit of the worker's caches."""
    token = cache_utils._worker_share.set(share)
    try:
        return _with_warnings(_process_chunk, *args)
    finally:
        cache_utils._worker_share.reset(token)


def _process_fold_with_budget(share: int | None, *args: Any) -> Any:
    """Evaluate a chunk of a fold, with ``share`` as the memory limit of the caches."""
    token = cache_utils._worker_share.set(share)
    try:
        return _with_warnings(_process_chunk_fold, *args)
    finally:
        cache_utils._worker_share.reset(token)


class LocalMapReduce:
    """One parallel computation in processes on this computer.

    :func:`pyphi.parallel.map_reduce` creates and runs it. Each chunk of items
    is sent to a worker process. When all have finished, their results are
    combined.

    Parameters
    ----------
    map_func : callable
        The function to apply.
    iterables : tuple of iterable
        The items, with one iterable for each argument of ``map_func``.
    reduce_func : callable or Fold
        What combines the results.
    reduce_kwargs : dict
        Keyword arguments for ``reduce_func``.
    chunksize : int or None
        How many items a worker receives at a time. It can only be ``None`` if
        ``reduce_func`` is a :class:`~pyphi.parallel.fold.Fold`.
    snapshot : ConfigSnapshot, optional
        The settings that the workers use. By default, the current ones.
    target_seconds : float, optional
        How long a chunk should take if ``chunksize`` is ``None``.
    sequential_threshold, size_func, ordered, map_kwargs : optional
        As for :func:`pyphi.parallel.map_reduce`.
    shortcircuit_func, shortcircuit_callback, shortcircuit_callback_args : optional
        As for :func:`pyphi.parallel.map_reduce`.
    progress, desc, total : optional
        As for :func:`pyphi.parallel.map_reduce`.
    """

    def __init__(
        self,
        map_func: Callable,
        iterables: tuple[Iterable, ...],
        reduce_func: Callable,
        reduce_kwargs: dict,
        chunksize: int | None,
        sequential_threshold: int = 1,
        size_func: Callable[..., float] | None = None,
        shortcircuit_func: Callable = false,
        shortcircuit_callback: Callable | None = None,
        shortcircuit_callback_args: Any = None,
        ordered: bool = False,
        map_kwargs: dict | None = None,
        progress: bool = True,
        desc: str = "",
        total: int | None = None,
        snapshot: Any | None = None,
        target_seconds: float = 1.0,
    ):
        self.map_func = map_func
        self.iterables = iterables
        self.reduce_func = reduce_func
        self.reduce_kwargs = reduce_kwargs
        self.chunksize = chunksize
        self.sequential_threshold = sequential_threshold
        self.size_func = size_func
        self.shortcircuit_func = shortcircuit_func
        self.shortcircuit_callback = shortcircuit_callback
        self.shortcircuit_callback_args = shortcircuit_callback_args
        self.ordered = ordered
        self.map_kwargs = fallback(map_kwargs, {})
        self.progress = progress
        self.desc = desc
        self.total = total
        self.snapshot = snapshot
        self.target_seconds = target_seconds

        # State
        self.progress_bar: LocalProgressBar | None = None
        self.result = None
        self.done = False
        self.error = None
        self._futures: list[Any] = []
        self._fold_stream: PreparedFoldStream | None = None
        self._shortcircuit = ShortcircuitPolicy(
            func=shortcircuit_func,
            callback=shortcircuit_callback,
            args=shortcircuit_callback_args,
        )

    def _get_chunks(self, num_workers: int) -> Iterator[tuple]:
        """Yield the items in chunks."""
        # Materialize iterables if needed for chunking
        materialized: list[Sequence[Any]] = [
            iterable if isinstance(iterable, Sequence) else list(iterable)
            for iterable in self.iterables
        ]

        from pyphi.parallel.chunking import iter_chunks

        assert self.chunksize is not None
        yield from iter_chunks(
            materialized,
            chunksize=self.chunksize,
            num_workers=num_workers,
            size_func=self.size_func,
        )

    def _should_run_parallel(self, num_workers: int) -> bool:
        """Whether there are enough items to use workers.

        There are if their number is at least ``sequential_threshold`` and they
        make more than one chunk. ``chunksize`` alone does not decide this,
        because there are at least as many chunks as workers.
        """
        if self.total is None:
            return True  # unknown length; let the executor chunk and dispatch
        if self.total < self.sequential_threshold:
            return False
        if not self.chunksize:
            return self.total > 1
        k = max(math.ceil(self.total / self.chunksize), num_workers)
        # a single chunk → no parallel benefit
        return min(k, self.total) > 1

    def run(self) -> Any:
        """Run the computation and return its result.

        Calling it again returns the same result.
        """
        if self.done:
            return self.result

        try:
            # Set up progress bar if enabled
            if self.progress:
                self.progress_bar = LocalProgressBar(
                    total=self.total,
                    desc=self.desc or "",
                )

            if isinstance(self.reduce_func, Fold):
                done, state = prepare_fold_stream(
                    self.map_func,
                    self.iterables,
                    fold=self.reduce_func,
                    chunking=ChunkingPolicy(
                        chunksize=self.chunksize,
                        sequential_threshold=self.sequential_threshold,
                        size_func=self.size_func,
                        target_seconds=self.target_seconds,
                    ),
                    shortcircuit=self._shortcircuit,
                    map_kwargs=self.map_kwargs,
                    total=self.total,
                    num_workers=get_num_processes(),
                    progress_bar=self.progress_bar,
                    sample_when_known=True,
                )
                if done:
                    self.result = state
                    self.done = True
                    return self.result
                self._fold_stream = state
                return self._run_parallel()

            if _in_worker.get() or not self._should_run_parallel(get_num_processes()):
                return self._run_sequential()

            return self._run_parallel()

        except Exception as e:
            self.error = e
            raise e
        finally:
            if self.progress_bar is not None:
                self.progress_bar.close()

    def _run_sequential(self) -> Any:
        """Run the computation in this process."""
        self.result = run_sequential(
            self.map_func,
            self.iterables,
            reducer=lambda items: _reduce(items, self.reduce_func, self.reduce_kwargs),
            shortcircuit=self._shortcircuit,
            map_kwargs=self.map_kwargs,
            progress_bar=self.progress_bar,
        )
        self.done = True
        return self.result

    def _run_parallel(self) -> Any:
        """Run the computation in worker processes."""
        num_workers = get_num_processes()
        executor = process_pool(num_workers)
        try:
            return self._run_in_pool(executor, num_workers)
        except KeyboardInterrupt:
            # Otherwise the workers finish the chunks that they have, however
            # long that takes, and the next computation has to wait for them.
            executor.shutdown(wait=False, kill_workers=True)
            raise

    @staticmethod
    def _cancel(futures: list[Any]) -> None:
        """Cancel the chunks that have not started, except after an interruption.

        loky does not manage to stop its processes if futures were cancelled.
        """
        if not isinstance(sys.exception(), KeyboardInterrupt):
            cancel_futures(futures)

    def _run_in_pool(self, executor: Any, num_workers: int) -> Any:
        """Divide the computation among the processes of a pool."""
        if self._fold_stream is not None:
            stream = self._fold_stream
            self._fold_stream = None
            snapshot = self.snapshot if self.snapshot is not None else config.snapshot()
            share = cache_utils._local_worker_share(num_workers, snapshot.infrastructure)
            process_chunk = _make_process_fn(
                partial(_process_fold_with_budget, share), snapshot
            )
            worker_sc = self._shortcircuit.func if self._shortcircuit.active else None

            def submit(chunk_items: list[Any], indices: int | list[int]) -> Any:
                return executor.submit(
                    process_chunk,
                    chunk_items,
                    indices,
                    stream.single_arg,
                    self.map_func,
                    self.map_kwargs,
                    worker_sc,
                    stream.worker_fold,
                )

            self.result = run_windowed_fold(
                stream,
                submit_fn=submit,
                wait_any_fn=lambda futs: wait_futures(futs, return_when=FIRST_COMPLETED),
                cancel_fn=self._cancel,
                max_in_flight=(
                    max(num_workers + 1, 2)
                    if self._shortcircuit.active
                    else max(2 * num_workers, 2)
                ),
                ordered=self.ordered,
                shortcircuit=self._shortcircuit,
                total=self.total,
                progress_bar=self.progress_bar,
                result_fn=_result_with_warnings,
            )
            self.done = True
            return self.result

        # Collect all chunks
        chunks = list(self._get_chunks(num_workers))

        if not chunks:
            self.result = _reduce([], self.reduce_func, self.reduce_kwargs)
            self.done = True
            return self.result

        snapshot = self.snapshot if self.snapshot is not None else config.snapshot()
        share = cache_utils._local_worker_share(num_workers, snapshot.infrastructure)
        process_chunk = _make_process_fn(partial(_process_with_budget, share), snapshot)

        shortcircuit_active = self._shortcircuit.active
        worker_sc = self._shortcircuit.func if shortcircuit_active else None

        # Submit all chunks as futures
        futures = [
            executor.submit(
                process_chunk,
                chunk_tuple,
                self.map_func,
                self.map_kwargs,
                worker_sc,
            )
            for chunk_tuple in chunks
        ]
        self._futures = futures

        results = collect_chunk_futures(
            futures,
            ordered=self.ordered,
            shortcircuit_active=shortcircuit_active,
            fire_shortcircuit=self._shortcircuit.fire,
            as_completed_fn=as_completed,
            cancel_fn=self._cancel,
            progress_bar=self.progress_bar,
            result_fn=_result_with_warnings,
        )

        # Final reduction - apply user's reduce function
        self.result = _reduce(results, self.reduce_func, self.reduce_kwargs)
        self.done = True
        return self.result


class LocalProcessScheduler:
    """The parallel backend that uses processes on this computer.

    ``pyphi.config.parallel_backend = "local"`` selects it. The processes are
    used again for later computations, and end after a minute without work. They
    receive the current settings with each chunk of items. Each has its own
    caches. Their warnings are given in the calling process.
    """

    @property
    def supports_shared_state(self) -> bool:
        """``False``, because each process has its own memory."""
        return False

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
        """Apply a function to each item in worker processes and combine the results.

        The parameters are those of :meth:`.Scheduler.map_reduce`.
        """
        from pyphi.parallel.scheduler import ChunkingPolicy
        from pyphi.parallel.scheduler import ProgressPolicy
        from pyphi.parallel.scheduler import ShortcircuitPolicy

        chunking = chunking or ChunkingPolicy()
        progress = progress or ProgressPolicy()
        shortcircuit = shortcircuit or ShortcircuitPolicy()
        snapshot = config_snapshot if config_snapshot is not None else config.snapshot()

        from pyphi.parallel.backends._common import gate_unknown_length
        from pyphi.parallel.sampling import plan_workload

        if isinstance(reducer, Fold):
            resolved_total = fallback(try_len(items, *more_items), progress.total)
            local_mr = LocalMapReduce(
                map_func=fn,
                iterables=(items, *more_items),
                reduce_func=reducer,
                reduce_kwargs={},
                chunksize=chunking.chunksize,
                sequential_threshold=chunking.sequential_threshold,
                size_func=chunking.size_func,
                shortcircuit_func=shortcircuit.func,
                shortcircuit_callback=shortcircuit.callback,
                shortcircuit_callback_args=shortcircuit.args,
                ordered=ordered,
                map_kwargs=map_kwargs,
                progress=progress.enabled,
                desc=progress.desc,
                total=resolved_total,
                snapshot=snapshot,
                target_seconds=chunking.target_seconds,
            )
            return local_mr.run()

        if not hasattr(items, "__len__"):
            done, state = gate_unknown_length(
                fn,
                items,
                more_items,
                reducer=reducer,
                chunking=chunking,
                shortcircuit=shortcircuit,
                map_kwargs=map_kwargs or {},
            )
            if done:
                return state
            items, more_items, reducer, chunking = state

        plan = plan_workload(
            fn,
            list(items),
            more_items,
            map_kwargs=map_kwargs or {},
            chunking=chunking,
            ordered=ordered,
            shortcircuit_active=shortcircuit.active,
            reducer=reducer,
        )

        def _reduce_wrapper(results: Iterable[Any], **_: Any) -> Any:
            return plan.reducer(results)

        local_mr = LocalMapReduce(
            map_func=fn,
            iterables=(plan.items, *plan.more_items),
            reduce_func=_reduce_wrapper,
            reduce_kwargs={},
            chunksize=plan.chunksize,
            sequential_threshold=plan.sequential_threshold,
            size_func=chunking.size_func,
            shortcircuit_func=shortcircuit.func,
            shortcircuit_callback=shortcircuit.callback,
            shortcircuit_callback_args=shortcircuit.args,
            ordered=ordered,
            map_kwargs=map_kwargs,
            progress=progress.enabled,
            desc=progress.desc,
            total=len(plan.items),
            snapshot=snapshot,
        )
        return local_mr.run()
