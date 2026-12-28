import os
import signal
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import fields
from threading import Barrier
from threading import Timer
from threading import get_ident

import loky
import psutil
import pytest

from pyphi.conf import config
from pyphi.conf import presets
from pyphi.parallel import FilterFold
from pyphi.parallel import _resources
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce
from pyphi.parallel._resources import BLAS_ENV
from pyphi.warnings import PyPhiWarning

caller_context = ContextVar("caller_context", default="unset")


def _worker_details(value):
    settings = config.infrastructure
    flags = tuple(
        getattr(settings, field.name)["parallel"]
        for field in fields(settings)
        if field.name.startswith("parallel_") and field.name.endswith("_evaluation")
    )
    worker = (os.getpid(), get_ident())
    with config.override(parallel=True):
        nested = map_reduce(
            lambda _: (os.getpid(), get_ident()),
            [1, 2, 3],
            parallel=True,
            backend="thread",
            chunksize=1,
            progress=False,
        )
    return (
        value,
        config.formalism.iit.version,
        config.numerics.precision,
        settings.parallel,
        flags,
        nested == [worker] * 3,
        {name: os.environ.get(name) for name in BLAS_ENV},
    )


def _outer(backend):
    return map_reduce(
        _worker_details,
        list(range(6)),
        backend=backend,
        parallel=True,
        progress=False,
        chunksize=1,
    )


@pytest.mark.parametrize("backend", ["thread", "local"])
def test_worker_configuration_prevents_nested_dispatch(backend):
    formalism = "IIT_4_0_2023"
    with config.override(
        presets.by_name[formalism],
        precision=8,
        parallel=True,
        parallel_workers=2,
        parallel_partition_evaluation={"parallel": True},
        parallel_complex_evaluation={"parallel": True},
    ):
        results = _outer(backend)
        assert config.infrastructure.parallel is True
        assert config.infrastructure.parallel_partition_evaluation["parallel"] is True
    for index, (value, version, precision, enabled, flags, no_nested, env) in enumerate(
        results
    ):
        assert (value, version, precision) == (index, formalism, 8)
        assert not enabled and not any(flags) and no_nested
        if backend == "local":
            assert env == BLAS_ENV


def test_concurrent_thread_dispatch_copies_each_callers_execution_context():
    barrier = Barrier(2)

    def run(formalism, precision):
        token = caller_context.set(formalism)
        try:
            with config.override(
                **{**presets.by_name[formalism], "precision": precision}
            ):

                def worker(_):
                    barrier.wait(timeout=10)
                    return (
                        config.formalism.iit.version,
                        config.precision,
                        caller_context.get(),
                    )

                return map_reduce(
                    worker,
                    [0],
                    backend="thread",
                    parallel=True,
                    chunksize=1,
                    progress=False,
                )
        finally:
            caller_context.reset(token)

    cases = [("IIT_3_0", 6), ("IIT_4_0_2023", 9)]
    with ThreadPoolExecutor(max_workers=2) as callers:
        futures = [callers.submit(run, *case) for case in cases]
        for (formalism, precision), future in zip(cases, futures, strict=True):
            assert future.result() == [(formalism, precision, formalism)]


def test_settings_changed_in_a_worker_stay_there():
    def change(_):
        config.precision = 12
        raise LookupError("the worker failed")

    with config.override(precision=9, parallel_workers=2):
        with pytest.raises(LookupError, match="the worker failed"):
            map_reduce(change, [1, 2], backend="thread", progress=False)
        assert config.precision == 9


def _worker_budget(_):
    return (
        _resources.memory_ceiling(),
        config.infrastructure.memory_ceiling_bytes,
        os.getpid(),
    )


def test_local_processes_share_percentage_budget_only(monkeypatch):
    from pyphi.parallel import _workers

    monkeypatch.setattr(_workers, "get_num_processes", lambda: 2)
    monkeypatch.setattr(_resources, "memory_limit", lambda: 1600)
    monkeypatch.setattr(_resources, "memory_in_use", lambda: 200)

    def dispatch(backend):
        return map_reduce(
            _worker_budget,
            list(range(4)),
            backend=backend,
            parallel=True,
            chunksize=1,
            sequential_threshold=1,
            progress=False,
        )

    with config.override(
        parallel=True, parallel_workers=2, memory_ceiling_percentage=50
    ):
        assert _resources.memory_ceiling() == 800
        assert all(row == (800, None, os.getpid()) for row in dispatch("thread"))
        for limit, setting, pid in dispatch("local"):
            assert (limit, setting) == (300, None)
            assert pid != os.getpid()
        with config.override(memory_ceiling_bytes=1234):
            assert all(row[:2] == (1234, 1234) for row in dispatch("local"))
        monkeypatch.setattr(_resources, "memory_in_use", lambda: 900)
        assert all(row[:2] == (0, None) for row in dispatch("local"))
        assert _resources.memory_ceiling() == 800


def _warn_twice(value):
    for _ in range(2):
        warnings.warn(f"look at {value}", PyPhiWarning, stacklevel=1)
    return value


def _warnings_with_filter(action, compute, **filter_options):
    """Return the texts of the warnings that a computation gives the caller."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        warnings.filterwarnings(action, **filter_options)
        for _ in range(2):
            compute()
    return sorted(str(warning.message) for warning in caught)


@pytest.mark.parametrize("backend", ["thread", "local"])
@pytest.mark.parametrize("combine", ["map_reduce", "map_fold"])
def test_warnings_in_workers_reach_the_caller(backend, combine):
    """A warning about a result must not get lost with ``parallel=True``."""
    options = {"backend": backend, "parallel": True, "chunksize": 1}

    def compute():
        if combine == "map_reduce":
            return map_reduce(_warn_twice, [1, 2, 3], progress=False, **options)
        return map_fold(_warn_twice, [1, 2, 3], folder=FilterFold(), **options)

    texts = ["look at 1", "look at 2", "look at 3"]
    with config.override(parallel_workers=2, progress_bars=False):
        # Python shows a warning once for each place in the code.
        assert _warnings_with_filter("default", compute) == texts
        assert _warnings_with_filter("ignore", compute) == []
        assert (
            _warnings_with_filter("ignore", compute, module=__name__.replace(".", r"\."))
            == []
        )
        with pytest.raises(PyPhiWarning, match="look at"):
            _warnings_with_filter("error", compute)


def _wait_for(seconds):
    time.sleep(seconds)
    return os.getpid()


def _in_processes(items, **options):
    return map_reduce(
        _wait_for, items, backend="local", parallel=True, progress=False, **options
    )


def test_a_script_ends_without_a_message():
    """Python must not discard the worker processes after the modules they need."""
    # A progress bar would be shown if this takes longer than a second.
    code = (
        "from pyphi.parallel import map_reduce; "
        "print(map_reduce(abs, [-1, -2], progress=False))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYPHI_WELCOME_OFF": "1", "PYPHI_AGENT_NOTE_OFF": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "[1, 2]\n"
    assert result.stderr == ""


def test_the_pool_of_other_code_still_works_after_a_parallel_computation():
    """PyPhi must not take over the pool that loky keeps for the whole program."""
    pool = loky.get_reusable_executor(max_workers=1)
    with config.override(parallel_workers=2):
        assert os.getpid() not in _in_processes([0, 0], chunksize=1)
    assert pool.submit(abs, -1).result() == 1
    pool.shutdown()


@pytest.mark.parametrize("workers", [2, 3])
def test_no_more_processes_are_used_than_the_option_allows(workers):
    with config.override(parallel_workers=workers):
        processes = set(_in_processes([0.1] * 20, chunksize=1))
    assert os.getpid() not in processes
    assert len(processes) <= workers


def test_workers_follow_the_caller_to_another_folder(tmp_path, monkeypatch):
    for name in ("monday", "tuesday"):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        with config.override(parallel_workers=2):
            folders = map_reduce(
                os.path.abspath, ["here"] * 4, parallel=True, chunksize=1, progress=False
            )
        assert folders == [str(tmp_path / name / "here")] * 4


@pytest.fixture
def interruptible():
    """Let SIGINT raise an error, as in a process that isn't started in the background."""
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, handler)


@pytest.mark.skipif(os.name == "nt", reason="Windows interrupts processes differently")
@pytest.mark.usefixtures("interruptible")
def test_an_interruption_stops_the_workers():
    """The next computation must not wait for work that nobody needs any more."""
    with config.override(parallel_workers=2):
        workers = set(_in_processes([0.2] * 4, chunksize=1))
        Timer(0.5, os.kill, (os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            _in_processes([20] * 8, chunksize=1)
    deadline = time.monotonic() + 10
    while any(map(psutil.pid_exists, workers)):
        assert time.monotonic() < deadline, "the workers are still running"
        time.sleep(0.05)
