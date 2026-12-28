# pyright: strict
"""Run the computation of a tool in a process of its own, which can be stopped.

The server handles all requests on one event loop, where a computation would block the
other requests. In a thread it would not block them, but it could not be stopped when
the client cancels the request.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import wait
from contextlib import suppress
from queue import LifoQueue
from typing import Any

import anyio.from_thread
import psutil
from joblib.externals.loky import (  # pyright: ignore[reportMissingTypeStubs]
    ProcessPoolExecutor,
)

from pyphi.cache import cache_utils
from pyphi.conf import config
from pyphi.parallel._pool import WORKER_ENV
from pyphi.parallel._resources import cpu_budget

#: How many computations can run at the same time. Others wait for one of them to end.
MAX_PROCESSES = min(4, cpu_budget())

#: A process without work ends after this many seconds. The next one starts slower.
_IDLE_SECONDS = 600

#: The processes that have no work, each in a pool of its own, or None for each process
#: that has not been started.
_idle: LifoQueue[Any] = LifoQueue()
for _ in range(MAX_PROCESSES):
    _idle.put(None)


def _is_running(server: int) -> bool:
    """Whether the server that started this process is still running."""
    if sys.platform == "win32":
        return psutil.pid_exists(server)
    # A process gets another parent as soon as its parent has ended.
    return os.getppid() == server


def _end_with(server: int) -> None:
    """Make this process end, with all that it started, when the server has ended."""

    def watch() -> None:
        while _is_running(server):
            time.sleep(0.5)
        for child in psutil.Process().children(recursive=True):
            with suppress(psutil.NoSuchProcess):
                child.kill()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _start() -> Any:
    """Return a new pool with one process."""
    return ProcessPoolExecutor(
        1,
        timeout=_IDLE_SECONDS,
        env=WORKER_ENV,
        initializer=_end_with,
        initargs=(os.getpid(),),
    )


def _call(settings: Any, share: int | None, fn: Callable[..., Any], args: Any) -> Any:
    """Call a function with these settings, and ``share`` as the limit of the caches."""
    cache_utils._worker_share.set(share)  # pyright: ignore[reportPrivateUsage]
    with config._use_snapshot(settings):  # pyright: ignore[reportPrivateUsage]
        return fn(*args)


def run(fn: Callable[..., Any], *args: Any) -> Any:
    """Call a function in another process, and stop it if the client cancels the request.

    The function is called with the current settings. If no server is running in this
    process, it is called here.
    """
    try:
        anyio.from_thread.check_cancelled()
    except RuntimeError:
        return fn(*args)
    pool = _idle.get()
    try:
        if pool is None or pool._flags.broken:
            pool = _start()
        settings = config.snapshot()
        share = cache_utils._local_worker_share(  # pyright: ignore[reportPrivateUsage]
            MAX_PROCESSES, settings.infrastructure
        )
        answer = pool.submit(_call, settings, share, fn, args)
        while not answer.done():
            anyio.from_thread.check_cancelled()
            wait([answer], timeout=0.1)
    except BaseException:
        if pool is not None:
            pool.shutdown(wait=False, kill_workers=True)
        pool = None
        raise
    finally:
        _idle.put(pool)
    return answer.result()
