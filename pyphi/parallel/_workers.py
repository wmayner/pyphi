"""The workers of a parallel computation: processes, threads or a Dask cluster.

There is one class for each kind. It knows how many workers there are, how to send them
a chunk of items and how to stop them. :func:`pyphi.parallel.map_fold` divides the items
into chunks and combines the results.
"""

from __future__ import annotations

import inspect
import os
import pickle
import sys
import threading
import warnings
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from contextvars import ContextVar
from contextvars import copy_context
from functools import lru_cache
from pathlib import Path
from traceback import format_exception_only
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import cloudpickle

from pyphi.conf import config
from pyphi.conf.registered import entries_to_send
from pyphi.conf.registered import install_entries
from pyphi.exceptions import MissingOptionalDependenciesError

from . import _resources
from ._pool import process_pool
from ._pool import thread_pool
from ._resources import get_num_processes

if TYPE_CHECKING:
    from pyphi.conf.snapshot import ConfigSnapshot

    from .fold import Fold

type Item = tuple[int, tuple[Any, ...]]
"""The position of an item in the input, and the arguments for the function."""

in_worker = ContextVar("pyphi_parallel_worker", default=False)

# The warnings from other processes that were shown already. Python shows a warning only
# once for each place in the code, unless a filter says otherwise.
_shown_warnings: dict[Any, Any] = {}


class Task(NamedTuple):
    """What to do with every item of a computation."""

    fn: Callable[..., Any]
    map_kwargs: dict[str, Any]
    stop: Callable[[Any], Any] | None

    def evaluate(
        self,
        items: Iterable[Item],
        add: Callable[[Any, int], None],
        update: Callable[[int], Any] | None = None,
        cancelled: threading.Event | None = None,
    ) -> tuple[int, bool]:
        """Evaluate items one after another.

        Returns how many were evaluated, and whether ``stop`` was true for the last.
        """
        fn, map_kwargs, stop = self
        count = 0
        for index, args in items:
            if cancelled is not None and cancelled.is_set():
                break
            value = fn(*args, **map_kwargs)
            add(value, index)
            count += 1
            if update is not None:
                update(1)
            if stop is not None and stop(value):
                return count, True
        return count, False


class Job(NamedTuple):
    """What all the chunks of a computation have in common."""

    task: Task
    fold: Fold[Any, Any, Any]
    settings: ConfigSnapshot

    def run(
        self, chunk: Sequence[Item], cancelled: threading.Event | None = None
    ) -> tuple[Any, int, bool]:
        """Evaluate a chunk in a worker and combine its results there.

        Returns the summary of the results, the number of items evaluated, and whether
        the computation can stop.
        """
        token = in_worker.set(True)
        try:
            with config._use_snapshot(self.settings):
                part = self.fold.create()
                count, stopped = self.task.evaluate(chunk, part.add, cancelled=cancelled)
                return part.summary(), count, stopped
        finally:
            in_worker.reset(token)


def _dumps(job: Job, memory_share: int | None = None) -> bytes:
    """Pickle a job together with the registered functions that its settings name.

    Unlike :mod:`pickle`, cloudpickle can send functions defined in a notebook.
    """
    entries = entries_to_send(job.settings.formalism)
    return cloudpickle.dumps((job, entries, memory_share))


@lru_cache(maxsize=1)
def _loads(data: bytes) -> Any:
    """Unpickle a job once in each worker, for all the chunks that it receives.

    A system in it then keeps what it has cached from one chunk to the next.
    """
    return pickle.loads(data)


def _run_in_process(data: bytes, chunk: Sequence[Item]) -> tuple[Any, int, bool]:
    """Evaluate a chunk in another process."""
    job, entries, memory_share = _loads(data)
    install_entries(entries)
    token = _resources.worker_share.set(memory_share)
    try:
        return job.run(chunk)
    finally:
        _resources.worker_share.reset(token)


def _run_with_warnings(
    folder: Path, data: bytes, chunk: Sequence[Item]
) -> tuple[Any, list[Any]]:
    """Evaluate a chunk in another process, and also return the warnings.

    The process works in the folder of the caller, which may have changed since the
    process started.
    """
    os.chdir(folder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        try:
            result = _run_in_process(data, chunk)
        except Exception as error:
            try:
                pickle.loads(cloudpickle.dumps(error))
            except Exception:
                # The caller would only learn that a process ended or sent damaged data.
                text = "".join(format_exception_only(error)).strip()
                raise RuntimeError(text) from error
            raise
    return result, [(w.message, w.category, w.filename, w.lineno) for w in caught]


def _cancel(futures: Iterable[Any]) -> None:
    """Cancel the chunks that have not started."""
    for future in futures:
        future.cancel()


class ProcessWorkers:
    """Processes on this computer, which stay ready for the next computation.

    They are managed by loky. The warnings that they give appear in this process.
    """

    def __init__(self, count: int) -> None:
        self.count = count

    def start(self, job: Job) -> None:
        self._folder = Path.cwd()
        self._data = _dumps(job, _resources.share_memory(self.count))
        self._pool = process_pool(self.count)

    def submit(self, chunk: Sequence[Item]) -> Any:
        return self._pool.submit(_run_with_warnings, self._folder, self._data, chunk)

    def result(self, future: Any) -> tuple[Any, int, bool]:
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

    def stop(self, futures: Iterable[Any], *, interrupted: bool) -> None:
        if interrupted:
            # Otherwise the processes finish the chunks that they have, however long that
            # takes, and the next computation has to wait for them. If futures were
            # cancelled before, loky would not manage to end the processes.
            self._pool.shutdown(wait=False, kill_workers=True)
        else:
            _cancel(futures)


class ThreadWorkers:
    """Threads, which share the memory and the caches of this process."""

    def __init__(self, count: int) -> None:
        self.count = count
        self._cancelled = threading.Event()

    def start(self, job: Job) -> None:
        self._job = job
        self._pool = thread_pool(self.count)

    def submit(self, chunk: Sequence[Item]) -> Any:
        context = copy_context()
        return self._pool.submit(context.run, self._job.run, chunk, self._cancelled)

    def result(self, future: Any) -> tuple[Any, int, bool]:
        return future.result()

    def stop(self, futures: Iterable[Any], *, interrupted: bool) -> None:  # noqa: ARG002
        self._cancelled.set()
        _cancel(futures)


class DaskWorkers:
    """The Dask cluster to which this process is connected.

    The warnings that a worker gives appear in its log.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._connected = len(client.nthreads())
        # A cluster that grows on demand can start without workers.
        self.count = self._connected or 2
        self._tasks: dict[Any, Any] = {}

    def start(self, job: Job) -> None:
        self._data: Any = _dumps(job)
        if self._connected:
            # Without `hash=False`, equal computations would have the same key, and the
            # previous one may still be releasing it.
            [self._data] = self._client.scatter([self._data], broadcast=True, hash=False)

    def submit(self, chunk: Sequence[Item]) -> Any:
        # It takes long to import, and only Dask needs it, which has imported it already.
        import asyncio

        client = self._client
        task = client.submit(_run_in_process, self._data, chunk, pure=False)
        # Results are fetched in the background. It takes a while, because the worker is
        # already busy with its next chunk.
        future = asyncio.run_coroutine_threadsafe(
            client.gather(task, asynchronous=True), client.loop.asyncio_loop
        )
        self._tasks[future] = task
        return future

    def result(self, future: Any) -> tuple[Any, int, bool]:
        # The cluster keeps the result for as long as the task is referred to.
        del self._tasks[future]
        return future.result()

    def stop(self, futures: Iterable[Any], *, interrupted: bool) -> None:  # noqa: ARG002
        # Not those that have finished: Dask would warn that it cannot fetch the result.
        tasks = [self._tasks[future] for future in futures]
        self._client.cancel([task for task in tasks if task.status == "pending"])


type Workers = ProcessWorkers | ThreadWorkers | DaskWorkers


def _dask_workers() -> DaskWorkers | None:
    """Return the workers of the Dask cluster, or ``None`` inside one of its tasks."""
    try:
        import distributed
    except ModuleNotFoundError as error:
        raise MissingOptionalDependenciesError(
            'The "dask" parallel backend requires the distributed package; '
            'install it with `pip install "pyphi[cluster]"`.'
        ) from error
    try:
        distributed.get_worker()
    except ValueError:
        pass
    else:
        # If tasks waited for other tasks, all the workers could end up waiting.
        return None
    try:
        client = distributed.get_client()
    except ValueError as error:
        raise RuntimeError(
            'The "dask" parallel backend needs an active distributed.Client; create '
            "one before computing, for example with `from distributed import Client; "
            "client = Client()` for a cluster on this computer, or `Client(address)` "
            "for a running scheduler."
        ) from error
    return DaskWorkers(client)


def connect(backend: str | None) -> Workers | None:
    """Return the workers of a backend, or ``None`` if the caller should do the work.

    ``backend`` is as for ``config.infrastructure.parallel_backend``, which applies if it
    is ``None``.
    """
    if backend is None:
        backend = config.infrastructure.parallel_backend
    if backend == "dask":
        return _dask_workers()
    if backend == "auto":
        gil = getattr(sys, "_is_gil_enabled", lambda: True)()
        backend = "process" if gil else "thread"
    if backend not in ("local", "process", "thread"):
        raise ValueError(f"unknown parallel_backend: {backend!r}")
    count = get_num_processes()
    if count == 1:
        return None
    return ThreadWorkers(count) if backend == "thread" else ProcessWorkers(count)
