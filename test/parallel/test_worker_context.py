import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import fields
from threading import Barrier
from threading import get_ident

import pytest

from pyphi.conf import config
from pyphi.conf import presets
from pyphi.parallel import map_reduce
from pyphi.parallel._resources import BLAS_ENV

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
        ordered=True,
    )


@pytest.mark.parametrize("backend", ["thread", "process", "dask"])
def test_worker_configuration_prevents_nested_dispatch(backend, monkeypatch):
    if backend == "dask":
        distributed = pytest.importorskip("distributed")

        class Client:
            def scheduler_info(self):
                return {"workers": {"a": {}, "b": {}}}

            def submit(self, fn, *args, pure):
                assert pure is False
                return executor.submit(fn, *args)

        executor = ThreadPoolExecutor(max_workers=2)
        monkeypatch.setattr(distributed, "get_client", Client)

    else:
        executor = ThreadPoolExecutor(max_workers=1)
    formalism = "IIT_4_0_2023"
    with (
        executor,
        config.override(
            **presets.by_name[formalism],
            precision=8,
            parallel=True,
            parallel_workers=2,
            parallel_partition_evaluation={"parallel": True},
            parallel_complex_evaluation={"parallel": True},
        ),
    ):
        results = _outer(backend)
        assert config.infrastructure.parallel is True
        assert config.infrastructure.parallel_partition_evaluation["parallel"] is True
    for index, (value, version, precision, enabled, flags, no_nested, env) in enumerate(
        results
    ):
        assert (value, version, precision) == (index, formalism, 8)
        assert not enabled and not any(flags) and no_nested
        if backend == "process":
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


def _worker_budget(_):
    from pyphi.cache import cache_utils

    return (
        cache_utils._ceiling_bytes(),
        config.infrastructure.memory_ceiling_bytes,
        os.getpid(),
    )


def test_local_processes_share_percentage_budget_only(monkeypatch):
    from pyphi.cache import cache_utils
    from pyphi.parallel.backends import local_process

    monkeypatch.setattr(local_process, "get_num_processes", lambda: 2)
    monkeypatch.setattr(cache_utils, "memory_limit_bytes", lambda: 1600)
    monkeypatch.setattr(cache_utils._governor, "resident_bytes", lambda: 200)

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
        assert cache_utils._ceiling_bytes() == 800
        assert all(row == (800, None, os.getpid()) for row in dispatch("thread"))
        for limit, setting, pid in dispatch("process"):
            assert (limit, setting) == (300, None)
            assert pid != os.getpid()
        with config.override(memory_ceiling_bytes=1234):
            assert all(row[:2] == (1234, 1234) for row in dispatch("process"))
        monkeypatch.setattr(cache_utils._governor, "resident_bytes", lambda: 900)
        assert all(row[:2] == (0, None) for row in dispatch("process"))
        assert cache_utils._ceiling_bytes() == 800
