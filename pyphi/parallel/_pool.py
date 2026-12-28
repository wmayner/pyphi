"""The worker processes that PyPhi keeps between parallel computations."""

from __future__ import annotations

import os
import threading

from joblib.externals.loky import ProcessPoolExecutor

from pyphi.parallel._resources import BLAS_ENV

_IDLE_SECONDS = 60
WORKER_ENV = {**BLAS_ENV, "PYPHI_WELCOME_OFF": "1", "PYPHI_AGENT_NOTE_OFF": "1"}

_pools: dict[tuple[int, int], ProcessPoolExecutor] = {}
_lock = threading.Lock()


def process_pool(workers: int) -> ProcessPoolExecutor:
    """Return a pool of worker processes, starting it if necessary.

    Later calls with the same number of workers return the same pool. Its
    processes end after a minute without work, and start again when they are
    needed. joblib keeps a pool as well, but ``joblib.Parallel`` fails if other
    code has used it.
    """
    # A forked process inherits this dictionary, but not the threads that
    # manage the pools in it, so it needs pools of its own.
    key = (os.getpid(), workers)
    with _lock:
        pool = _pools.get(key)
        if pool is None or pool._flags.broken or pool._flags.shutdown:
            pool = ProcessPoolExecutor(workers, timeout=_IDLE_SECONDS, env=WORKER_ENV)
            _pools[key] = pool
        return pool
