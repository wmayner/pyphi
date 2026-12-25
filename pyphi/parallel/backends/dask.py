# parallel/backends/dask.py
"""Distributed-cluster scheduler backed by ``dask.distributed``.

Distributes map-reduce workloads across a Dask cluster. The cluster is
user-provided: create and connect a :class:`distributed.Client` — to a
``distributed.LocalCluster``, a ``dask_jobqueue`` cluster (HTCondor, Slurm,
PBS, ...), or a scheduler address — before computing, and select the backend
with ``config.parallel_backend = "dask"``. The backend resolves the active
client with :func:`distributed.get_client`.

Workers receive the caller's configuration snapshot with each chunk and
apply it in the task context, so distributed results reflect the caller's
configuration regardless of worker process state. Items are grouped into
cost-balanced chunks (one future per chunk) to amortize network overhead;
collection preserves the same determinism guarantees as the local process
backend (submission-order prefixes under ``ordered`` or an active
short-circuit predicate).

A ``map_reduce`` call that executes *inside* a Dask worker task runs its
items sequentially in that task rather than submitting to the cluster:
blocking on subtasks from within a task can deadlock a fully occupied
worker pool, and worker slots are typically single-core. Consequently only
the outermost parallel level of a nested computation is distributed.

``dask.distributed`` is imported inside :meth:`DaskScheduler.map_reduce`;
importing this module is free and requires no optional dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Iterable
from typing import Any

from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.parallel import _in_worker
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
from ._common import run_sequential_fold
from ._common import run_windowed_fold
from .progress import LocalProgressBar


class DaskScheduler:
    """Scheduler backed by a user-provided ``dask.distributed`` cluster.

    Requires an active :class:`distributed.Client`; raises
    :exc:`RuntimeError` when none is connected and :exc:`ImportError` when
    ``distributed`` is not installed (install the ``cluster`` extra).
    """

    @property
    def supports_shared_state(self) -> bool:
        return False

    def map_reduce(  # noqa: PLR0911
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
        try:
            import distributed
        except ImportError as exc:
            raise ImportError(
                'The "dask" parallel backend requires the distributed '
                'package; install it with `pip install "pyphi[cluster]"`.'
            ) from exc

        chunking = chunking or ChunkingPolicy()
        progress = progress or ProgressPolicy()
        shortcircuit = shortcircuit or ShortcircuitPolicy()
        map_kwargs = map_kwargs or {}

        # Inside a worker task, run in-task instead of submitting to the
        # cluster: blocking on subtasks can deadlock an occupied pool.
        try:
            distributed.get_worker()
        except ValueError:
            in_worker = False
        else:
            in_worker = True
        if in_worker or _in_worker.get():
            if isinstance(reducer, Fold):
                return run_sequential_fold(
                    fn,
                    (items, *more_items),
                    fold=reducer,
                    shortcircuit=shortcircuit,
                    map_kwargs=map_kwargs,
                    total=fallback(try_len(items, *more_items), progress.total),
                )
            return run_sequential(
                fn,
                (items, *more_items),
                reducer=reducer,
                shortcircuit=shortcircuit,
                map_kwargs=map_kwargs,
            )

        try:
            client = distributed.get_client()
        except ValueError as exc:
            raise RuntimeError(
                'The "dask" parallel backend needs an active '
                "distributed.Client; create one before computing — e.g. "
                "`from distributed import Client; client = Client()` for a "
                "local cluster, or `Client(address)` for a running "
                "scheduler."
            ) from exc

        snapshot = config_snapshot if config_snapshot is not None else config.snapshot()

        from pyphi.parallel.chunking import iter_chunks
        from pyphi.parallel.sampling import plan_workload

        if isinstance(reducer, Fold):
            resolved_total = fallback(try_len(items, *more_items), progress.total)
            worker_count = len(client.scheduler_info()["workers"])
            num_workers = (
                worker_count
                if worker_count > 0
                else (min(resolved_total, 2) if resolved_total is not None else 2)
            )
            progress_bar = (
                LocalProgressBar(total=resolved_total, desc=progress.desc)
                if progress.enabled
                else None
            )
            try:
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
                    sample_when_known=True,
                )
                if done:
                    return state
                stream = state
                process_chunk = _make_worker_fn(_process_chunk_fold, snapshot)
                worker_sc = shortcircuit.func if shortcircuit.active else None
                shared_kwargs: Any = map_kwargs
                shared_fold: Any = stream.worker_fold
                if worker_count > 0 and (map_kwargs or shared_fold is not None):
                    # A cancelled window may still be releasing its scatter keys
                    # when the next identical fold begins. Give each call fresh keys.
                    box: Any = client.scatter(
                        [map_kwargs, shared_fold], broadcast=True, hash=False
                    )
                    shared_kwargs = box[0]
                    shared_fold = box[1]

                def submit(chunk_items: list[Any], indices: int | list[int]) -> Any:
                    return client.submit(
                        process_chunk,
                        chunk_items,
                        indices,
                        stream.single_arg,
                        fn,
                        shared_kwargs,
                        worker_sc,
                        shared_fold,
                        pure=False,
                    )

                def wait_any(futs: list[Any]) -> tuple[Iterable[Any], Any]:
                    waited: Any = distributed.wait(futs, return_when="FIRST_COMPLETED")
                    done, not_done = waited
                    return done, not_done

                return run_windowed_fold(
                    stream,
                    submit_fn=submit,
                    wait_any_fn=wait_any,
                    cancel_fn=cancel_futures,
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

        if not hasattr(items, "__len__"):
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

        items_list = list(items)
        if not items_list:
            return reducer([])

        plan = plan_workload(
            fn,
            items_list,
            more_items,
            map_kwargs=map_kwargs,
            chunking=chunking,
            ordered=ordered,
            shortcircuit_active=shortcircuit.active,
            reducer=reducer,
        )
        chunksize = plan.chunksize
        sequential_threshold = plan.sequential_threshold
        reducer = plan.reducer
        materialized = [plan.items, *plan.more_items]
        total = len(plan.items)

        worker_count = len(client.scheduler_info()["workers"])
        # Adaptive clusters (e.g. dask-jobqueue) may start with 0 workers until
        # tasks are submitted; fall back to at least 2 chunks when total allows
        # so the scheduler actually scales out instead of collapsing to local
        # sequential execution.
        num_workers = worker_count if worker_count > 0 else min(total, 2)

        progress_bar = (
            LocalProgressBar(
                total=progress.total if progress.total is not None else total,
                desc=progress.desc,
            )
            if progress.enabled
            else None
        )
        try:
            if total < sequential_threshold or (
                worker_count > 0
                and min(max(math.ceil(total / chunksize), num_workers), total) <= 1
            ):
                return run_sequential(
                    fn,
                    materialized,
                    reducer=reducer,
                    shortcircuit=shortcircuit,
                    map_kwargs=map_kwargs,
                    progress_bar=progress_bar,
                )

            process_chunk = _make_worker_fn(_process_chunk, snapshot)
            chunks = list(
                iter_chunks(
                    materialized,
                    chunksize=chunksize,
                    num_workers=num_workers,
                    size_func=chunking.size_func,
                )
            )

            # Broadcast shared arguments (often containing large Substrates or
            # Systems) once across workers as a single opaque Future instead of
            # re-serializing them in every chunk task graph. Wrapping in a
            # 1-element list prevents Dask's dict-scattering specialization.
            scattered_box: Any = (
                client.scatter([map_kwargs], broadcast=True)
                if map_kwargs and worker_count > 0 and len(chunks) > 1
                else None
            )
            shared_kwargs: Any = (
                scattered_box[0] if scattered_box is not None else map_kwargs
            )

            shortcircuit_active = shortcircuit.active
            worker_sc = shortcircuit.func if shortcircuit_active else None

            # pure=False: every submission is a distinct task, so repeated
            # computations are re-executed rather than deduplicated by
            # dask's content-addressed task keys.
            futures = [
                client.submit(
                    process_chunk,
                    chunk,
                    fn,
                    shared_kwargs,
                    worker_sc,
                    pure=False,
                )
                for chunk in chunks
            ]

            results = collect_chunk_futures(
                futures,
                ordered=ordered,
                shortcircuit_active=shortcircuit_active,
                fire_shortcircuit=shortcircuit.fire,
                as_completed_fn=distributed.as_completed,
                cancel_fn=cancel_futures,
                progress_bar=progress_bar,
            )

            return reducer(results)
        finally:
            if progress_bar is not None:
                progress_bar.close()
