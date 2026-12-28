"""The worker processes and threads that PyPhi keeps between parallel computations."""

from __future__ import annotations

import atexit
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from pyphi.parallel._resources import BLAS_ENV

if TYPE_CHECKING:
    from joblib.externals.loky import ProcessPoolExecutor

_IDLE_SECONDS = 60
WORKER_ENV = {**BLAS_ENV, "PYPHI_WELCOME_OFF": "1", "PYPHI_AGENT_NOTE_OFF": "1"}

# A forked process inherits these dictionaries, but not the threads of the pools in
# them, so it needs pools of its own. The keys therefore contain the process id.
_process_pools: dict[tuple[int, int], ProcessPoolExecutor] = {}
_thread_pools: dict[tuple[int, int], ThreadPoolExecutor] = {}
_lock = threading.Lock()

# At the end of a program, loky prints an error if a pool still exists when Python has
# begun to take the modules apart.
atexit.register(_process_pools.clear)


def process_pool(workers: int) -> ProcessPoolExecutor:
    """Return a pool of worker processes, starting it if necessary.

    Later calls with the same number of workers return the same pool. Its
    processes end after a minute without work, and start again when they are
    needed. joblib keeps a pool as well, but ``joblib.Parallel`` fails if other
    code has used it.
    """
    # joblib takes long to import.
    from joblib.externals.loky import ProcessPoolExecutor

    key = (os.getpid(), workers)
    with _lock:
        pool = _process_pools.get(key)
        if pool is None or pool._flags.broken or pool._flags.shutdown:
            pool = ProcessPoolExecutor(workers, timeout=_IDLE_SECONDS, env=WORKER_ENV)
            _process_pools[key] = pool
        return pool


def thread_pool(workers: int) -> ThreadPoolExecutor:
    """Return a pool of threads, which is the same for the same number of workers."""
    key = (os.getpid(), workers)
    with _lock:
        if key not in _thread_pools:
            _thread_pools[key] = ThreadPoolExecutor(workers)
        return _thread_pools[key]
