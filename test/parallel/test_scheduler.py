"""Tests for the Scheduler Protocol, policies, and resolver."""

from __future__ import annotations

import pytest

from pyphi.parallel.scheduler import ChunkingPolicy
from pyphi.parallel.scheduler import ProgressPolicy
from pyphi.parallel.scheduler import Scheduler
from pyphi.parallel.scheduler import ShortcircuitPolicy
from pyphi.parallel.scheduler import default_scheduler


def test_scheduler_protocol_is_runtime_checkable():
    class _Stub:
        def map_reduce(self, fn, items, *_more_items, **_kwargs):
            return list(map(fn, items))

        @property
        def supports_shared_state(self) -> bool:
            return False

    assert isinstance(_Stub(), Scheduler)


def test_chunking_policy_defaults_are_none():
    p = ChunkingPolicy()
    assert p.chunksize is None
    assert p.sequential_threshold == 1
    assert p.size_func is None


def test_progress_policy_default_is_off():
    p = ProgressPolicy()
    assert p.enabled is False
    assert p.desc == ""
    assert p.total is None


def test_shortcircuit_policy_default_never_short_circuits():
    p = ShortcircuitPolicy()
    assert p.func(0) is False
    assert p.func("anything") is False
    assert p.callback is None


def test_default_scheduler_is_callable():
    """default_scheduler() is the resolver entry point."""
    # Just verify it exists and is callable; we don't instantiate the
    # concrete schedulers until later phases.
    assert callable(default_scheduler)


def test_parallel_backend_accepts_new_values():
    """The legacy 'local' alias plus 'process'/'thread'/'dask'/'auto'."""
    from pyphi.conf import config

    for value in ("local", "process", "thread", "dask", "auto"):
        with config.override(parallel_backend=value):
            assert config.infrastructure.parallel_backend == value


def _square(x):
    """Top-level function for cloudpickle serialization."""
    return x * x


def _read_precision(_x):
    """Worker-side function reading config to verify snapshot delivery."""
    from pyphi.conf import config

    return config.numerics.precision


def test_local_process_scheduler_implements_protocol():
    from pyphi.parallel.backends.local_process import LocalProcessScheduler

    s = LocalProcessScheduler()
    assert isinstance(s, Scheduler)
    assert s.supports_shared_state is False


def test_local_process_scheduler_basic_map_reduce():
    from pyphi.parallel.backends.local_process import LocalProcessScheduler

    s = LocalProcessScheduler()
    result = s.map_reduce(_square, [1, 2, 3, 4, 5], reducer=sum)
    assert result == 1 + 4 + 9 + 16 + 25


def test_local_process_scheduler_propagates_config_override():
    """Workers see config changes captured at map_reduce dispatch time."""
    from pyphi.conf import config
    from pyphi.parallel.backends.local_process import LocalProcessScheduler

    s = LocalProcessScheduler()

    with config.override(precision=11):
        results = s.map_reduce(_read_precision, [1, 2, 3], reducer=list)

    assert all(r == 11 for r in results)


def test_local_thread_scheduler_implements_protocol():
    from pyphi.parallel.backends.local_thread import LocalThreadScheduler

    s = LocalThreadScheduler()
    assert isinstance(s, Scheduler)
    assert s.supports_shared_state is True


def test_local_thread_scheduler_basic_map_reduce():
    from pyphi.parallel.backends.local_thread import LocalThreadScheduler

    s = LocalThreadScheduler()
    result = s.map_reduce(lambda x: x + 1, [10, 20, 30], reducer=sum)
    assert result == 11 + 21 + 31


def test_local_thread_scheduler_propagates_config_override():
    """Workers see the caller's precision while the caller keeps its override."""
    from pyphi.conf import config
    from pyphi.parallel.backends.local_thread import LocalThreadScheduler

    s = LocalThreadScheduler()
    with config.override(precision=11):
        parent_view = config.numerics.precision

        def read_precision(_):
            return config.numerics.precision

        worker_views = s.map_reduce(read_precision, [1, 2, 3], reducer=list)

    assert parent_view == 11
    assert worker_views == [11, 11, 11]


def _patch_thread_progress_bar(monkeypatch):
    """Replace the thread backend's progress bar with a recorder; return the
    list of bars constructed."""
    bars = []

    class RecordingBar:
        def __init__(self, total=None, desc=""):
            self.total = total
            self.desc = desc
            self.updates = 0
            self.closed = False
            bars.append(self)

        def update(self, n=1):
            self.updates += n

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "pyphi.parallel.backends.local_thread.LocalProgressBar", RecordingBar
    )
    return bars


def test_local_thread_scheduler_progress_parallel_path(monkeypatch):
    from pyphi.parallel.backends.local_thread import LocalThreadScheduler

    bars = _patch_thread_progress_bar(monkeypatch)
    s = LocalThreadScheduler()
    result = s.map_reduce(
        lambda x: x + 1,
        [10, 20, 30],
        reducer=sum,
        progress=ProgressPolicy(enabled=True, desc="units"),
    )
    assert result == 11 + 21 + 31
    (bar,) = bars
    # Policy total is None; the bar falls back to the materialized item count.
    assert bar.total == 3
    assert bar.desc == "units"
    assert bar.updates == 3
    assert bar.closed


def test_local_thread_scheduler_progress_sequential_path(monkeypatch):
    from pyphi.parallel.backends.local_thread import LocalThreadScheduler

    bars = _patch_thread_progress_bar(monkeypatch)
    s = LocalThreadScheduler()
    result = s.map_reduce(
        lambda x: x + 1,
        [1, 2, 3, 4, 5],
        reducer=list,
        chunking=ChunkingPolicy(sequential_threshold=10),
        progress=ProgressPolicy(enabled=True),
    )
    assert result == [2, 3, 4, 5, 6]
    (bar,) = bars
    assert bar.updates == 5
    assert bar.closed


def test_local_thread_scheduler_progress_disabled(monkeypatch):
    from pyphi.parallel.backends.local_thread import LocalThreadScheduler

    bars = _patch_thread_progress_bar(monkeypatch)
    s = LocalThreadScheduler()
    s.map_reduce(lambda x: x, [1, 2, 3], reducer=list)
    s.map_reduce(
        lambda x: x, [1, 2, 3], reducer=list, progress=ProgressPolicy(enabled=False)
    )
    assert bars == []


def test_local_thread_scheduler_progress_shortcircuit(monkeypatch):
    """On short-circuit the bar closes after the collected prefix."""
    from pyphi.parallel.backends.local_thread import LocalThreadScheduler

    bars = _patch_thread_progress_bar(monkeypatch)
    s = LocalThreadScheduler()
    result = s.map_reduce(
        lambda x: x,
        [1, 2, 3, 4, 5],
        reducer=list,
        progress=ProgressPolicy(enabled=True),
        shortcircuit=ShortcircuitPolicy(func=lambda r: r == 2),
    )
    assert result == [1, 2]
    (bar,) = bars
    assert bar.updates == 2
    assert bar.closed


def test_dask_backend_lazy_import():
    """Importing the dask backend must not load dask.distributed."""
    import sys

    sys.modules.pop("dask.distributed", None)

    from pyphi.parallel.backends import dask as _dask_module  # noqa: F401

    assert "dask.distributed" not in sys.modules


# ============================================================================
# Worker configuration
# ============================================================================


def test_worker_snapshot_scoped_even_on_error():
    from pyphi.conf import config
    from pyphi.parallel.backends.local_process import _make_worker_fn

    with config.override(precision=6, parallel=True):
        snapshot = config.snapshot()

    def worker():
        assert config.numerics.precision == 6
        assert config.infrastructure.parallel is False
        config.precision = 12
        raise LookupError("worker failed")

    wrapped = _make_worker_fn(worker, snapshot)
    with config.override(precision=9, parallel=True):
        with pytest.raises(LookupError, match="worker failed"):
            wrapped()
        assert config.numerics.precision == 9
        assert config.infrastructure.parallel is True


def test_worker_wrapper_deferred_on_sequential_dispatch(monkeypatch):
    """Build the worker wrapper only when chunks are submitted."""
    from pyphi.parallel import map_reduce
    from pyphi.parallel.backends import local_process

    calls = []
    real = local_process._make_worker_fn

    def recording(fn, snapshot):
        calls.append(1)
        return real(fn, snapshot)

    monkeypatch.setattr(local_process, "_make_worker_fn", recording)

    out = map_reduce(
        _square,
        [1, 2, 3],
        parallel=True,
        backend="process",
        sequential_threshold=100,
        progress=False,
    )
    assert sorted(out) == [1, 4, 9]
    assert calls == [], "sequential dispatch must not build the worker wrapper"

    out = map_reduce(
        _square,
        list(range(8)),
        parallel=True,
        backend="process",
        sequential_threshold=1,
        chunksize=1,
        progress=False,
    )
    assert sorted(out) == [x * x for x in range(8)]
    assert calls == [1], "parallel dispatch wraps exactly once"


# ============================================================================
# Lazy generator handling (process scheduler)
# ============================================================================


def _increment(x):
    """Top-level function for cloudpickle serialization."""
    return x + 1


def test_process_scheduler_generator_shortcircuit_pulls_lazily():
    """A short-circuited generator workload must not be drained up front."""
    from pyphi.parallel import map_reduce

    produced = []

    def gen(n):
        for i in range(n):
            produced.append(i)
            yield i

    out = map_reduce(
        lambda x: x,
        gen(10_000),
        parallel=True,
        backend="process",
        progress=False,
        chunksize=64,
        sequential_threshold=2**13,
        shortcircuit_func=lambda _r: True,
    )
    assert out == [0]
    assert len(produced) == 1


def test_process_scheduler_generator_exhausting_below_threshold_is_sequential():
    from pyphi.parallel import map_reduce

    out = map_reduce(
        _increment,
        (i for i in range(10)),
        parallel=True,
        backend="process",
        progress=False,
        chunksize=64,
        sequential_threshold=2**13,
    )
    assert out == [i + 1 for i in range(10)]


def test_process_scheduler_generator_crossing_threshold_matches_sequential():
    """At the dispatch gate, the sequential prefix plus the parallel
    remainder must equal sequential evaluation."""
    from pyphi.parallel import map_reduce

    out = map_reduce(
        _increment,
        (i for i in range(50)),
        parallel=True,
        backend="process",
        progress=False,
        chunksize=5,
        sequential_threshold=8,
        ordered=True,
    )
    assert out == [i + 1 for i in range(50)]


def test_process_scheduler_generator_does_not_double_gate_remainder(monkeypatch):
    """Once a generator crosses sequential_threshold, the remainder dispatches
    in parallel even when fewer than sequential_threshold items remain."""
    from pyphi.parallel import map_reduce
    from pyphi.parallel.backends.local_process import LocalMapReduce

    parallel_calls = []
    real_run_parallel = LocalMapReduce._run_parallel

    def recording_run_parallel(self):
        parallel_calls.append(self.total)
        return real_run_parallel(self)

    monkeypatch.setattr(LocalMapReduce, "_run_parallel", recording_run_parallel)

    # 15 items with threshold=8 leaves 7 (< 8) after the prefix; those 7 must
    # still dispatch in parallel instead of being re-gated against 8.
    out = map_reduce(
        _increment,
        (i for i in range(15)),
        parallel=True,
        backend="process",
        progress=False,
        chunksize=4,
        sequential_threshold=8,
        ordered=True,
    )
    assert out == [i + 1 for i in range(15)]
    assert parallel_calls == [7]


def test_all_distinctions_respects_parallel_distinction_evaluation(monkeypatch):
    """queries.all_distinctions routes through map_reduce and matches sequential."""
    import pyphi
    from pyphi.parallel.backends.local_process import LocalMapReduce

    system = pyphi.examples.basic_system()
    with pyphi.config.override(**pyphi.iit4_2026, parallel=False, progress_bars=False):
        seq = system.all_distinctions()

    parallel_calls = []
    real_run_parallel = LocalMapReduce._run_parallel

    def recording_run_parallel(self):
        parallel_calls.append(self.total)
        return real_run_parallel(self)

    monkeypatch.setattr(LocalMapReduce, "_run_parallel", recording_run_parallel)

    with pyphi.config.override(
        **pyphi.iit4_2026,
        parallel=True,
        parallel_backend="process",
        parallel_workers=2,
        parallel_distinction_evaluation={
            "parallel": True,
            "sequential_threshold": 2,
            "chunksize": 4,
            "progress": False,
        },
        progress_bars=False,
    ):
        par = system.all_distinctions()

    assert parallel_calls == [7]
    assert par == seq


# ============================================================================
# Thread-scheduler chunking
# ============================================================================


def test_thread_scheduler_honors_chunksize(monkeypatch):
    """One future per chunk, not per item."""
    import math
    from concurrent.futures import ThreadPoolExecutor

    from pyphi.parallel import get_num_processes
    from pyphi.parallel import map_reduce

    submits = []
    original_submit = ThreadPoolExecutor.submit

    def counting_submit(self, *args, **kwargs):
        submits.append(1)
        return original_submit(self, *args, **kwargs)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", counting_submit)

    n = 10_000
    out = map_reduce(
        lambda x: x,
        list(range(n)),
        parallel=True,
        backend="thread",
        progress=False,
        chunksize=4096,
        sequential_threshold=2,
    )
    assert sorted(out) == list(range(n))
    assert len(submits) == max(math.ceil(n / 4096), get_num_processes())


def test_thread_scheduler_uses_size_func():
    from pyphi.parallel import map_reduce

    calls = []

    def size(item):
        calls.append(item)
        return 1.0

    out = map_reduce(
        lambda x: x,
        list(range(20)),
        parallel=True,
        backend="thread",
        progress=False,
        chunksize=5,
        sequential_threshold=2,
        size_func=size,
    )
    assert sorted(out) == list(range(20))
    assert len(calls) == 20


def test_thread_scheduler_chunked_ordered_results():
    from pyphi.parallel import map_reduce

    out = map_reduce(
        lambda x: x * 2,
        list(range(100)),
        parallel=True,
        backend="thread",
        progress=False,
        chunksize=7,
        sequential_threshold=2,
        ordered=True,
    )
    assert out == [x * 2 for x in range(100)]


# ============================================================================
# map_reduce backend selection
# ============================================================================
#
# ``map_reduce`` resolves its ``backend=`` through :func:`default_scheduler`,
# so ``"thread"`` runs on the thread scheduler and ``"dask"`` reaches the
# Dask backend (which requires an active client). These tests pin that
# the backend argument is actually honored.


def _double(x):
    """Top-level function for cloudpickle serialization."""
    return x * 2


@pytest.mark.parametrize("backend", ["auto", "local", "process", "thread"])
def test_map_reduce_executes_on_all_local_backends(backend):
    """map_reduce routes to the selected local backend and computes correctly."""
    from pyphi.parallel import map_reduce

    out = map_reduce(
        _double, [1, 2, 3, 4, 5], backend=backend, sequential_threshold=1, chunksize=2
    )
    assert sorted(out) == [2, 4, 6, 8, 10]


def test_map_reduce_rejects_unknown_backend():
    from pyphi.parallel import map_reduce

    with pytest.raises(ValueError, match=r"unknown parallel_backend"):
        map_reduce(_double, [1, 2, 3], backend="invalid")


def test_map_reduce_dask_backend_requires_client():
    """backend='dask' routes to the DaskScheduler, which needs a client."""
    pytest.importorskip("distributed")
    from pyphi.parallel import map_reduce

    with pytest.raises(RuntimeError, match=r"distributed\.Client"):
        map_reduce(
            _double, [1, 2, 3, 4, 5], backend="dask", sequential_threshold=1, chunksize=2
        )


def _increment(x):
    return x + 1


def _identity(x):
    return x


def test_map_reduce_sequential_matches_builtin():
    from pyphi.parallel import map_reduce

    out = map_reduce(_double, [1, 2, 3], parallel=False)
    assert sorted(out) == [2, 4, 6]


def test_map_reduce_reduce_func_min_with_kwargs():
    from pyphi.parallel import map_reduce

    # empty input + min(default=...) must return the default, mirroring AC usage
    out = map_reduce(
        _identity, [], reduce_func=min, reduce_kwargs={"default": 99}, parallel=False
    )
    assert out == 99


def test_map_reduce_parallel_equals_sequential():
    import pyphi
    from pyphi.parallel import map_reduce

    items = list(range(50))
    with pyphi.config.override(parallel=True):
        par = map_reduce(_square, items, chunksize=8)
    seq = map_reduce(_square, items, parallel=False)
    assert sorted(par) == sorted(seq)


def test_map_reduce_backend_thread_routes_to_thread_scheduler():
    from pyphi.parallel import map_reduce

    out = map_reduce(
        _increment, [1, 2, 3], backend="thread", sequential_threshold=1, chunksize=1
    )
    assert sorted(out) == [2, 3, 4]


def test_map_reduce_invokes_shortcircuit_callback_when_sequential():
    """The shortcircuit callback fires even on the sequential fallback path."""
    from pyphi.parallel import map_reduce

    seen = []
    out = map_reduce(
        _identity,
        [1, 2, 3, 4, 5],
        parallel=False,
        shortcircuit_func=lambda r: r == 3,
        shortcircuit_callback=lambda *_: seen.append("stopped"),
    )
    assert 3 in out
    assert seen == ["stopped"]


def test_thread_scheduler_gates_unknown_length_generators_lazily():
    """LocalThreadScheduler consumes unknown-length iterators up to
    sequential_threshold / short-circuit without draining an infinite source."""
    import itertools

    from pyphi.parallel import map_reduce

    pulled = 0

    def infinite():
        nonlocal pulled
        for i in itertools.count():
            pulled += 1
            yield i

    out = map_reduce(
        _identity,
        infinite(),
        backend="thread",
        sequential_threshold=10,
        shortcircuit_func=lambda x: x == 4,
    )
    assert out == [0, 1, 2, 3, 4]
    assert pulled == 5


def _pair(x, y):
    return (x, y)


def test_map_reduce_size_func_matches_cost_blind_results():
    from pyphi.parallel import map_reduce

    items = list(range(40))
    blind = map_reduce(_square, items, chunksize=4)
    weighted = map_reduce(_square, items, chunksize=4, size_func=lambda x: x + 1)
    assert sorted(blind) == sorted(weighted)  # chunking never changes results


def test_map_reduce_size_func_with_ordered_raises():
    from pyphi.parallel import map_reduce

    with pytest.raises(ValueError, match=r"size_func.*ordered"):
        map_reduce(_square, [1, 2, 3], size_func=lambda x: x, ordered=True)


def test_map_reduce_zipped_iterables_stay_aligned_under_size_func():
    from pyphi.parallel import map_reduce

    a = list(range(20))
    b = [x * 10 for x in a]
    out = map_reduce(_pair, a, b, chunksize=3, size_func=lambda x: x + 1)
    assert sorted(out) == sorted((x, x * 10) for x in a)


def test_map_reduce_mismatched_length_iterables_truncate_to_shortest():
    from pyphi.parallel import map_reduce

    a = list(range(10))
    b = list(range(5))  # shorter; chunking must not index past it
    out = map_reduce(_pair, a, b, chunksize=2)
    assert sorted(out) == sorted((x, x) for x in range(5))


def test_global_parallel_true_alone_enables_recommended_levels():
    """Setting config.parallel=True engages the five recommended per-level
    options without touching any per-level dict, while leaving
    mechanism_partitions and relations off by default."""
    from pyphi.conf import config
    from pyphi.conf import parallel_kwargs

    with config.override(parallel=True):
        infra = config.infrastructure
        for name in (
            "parallel_complex_evaluation",
            "parallel_partition_evaluation",
            "parallel_distinction_evaluation",
            "parallel_purview_evaluation",
            "parallel_macro_system_evaluation",
        ):
            assert parallel_kwargs(getattr(infra, name))["parallel"] is True, name
        assert (
            parallel_kwargs(infra.parallel_mechanism_partition_evaluation)["parallel"]
            is False
        )
        assert parallel_kwargs(infra.parallel_relation_evaluation)["parallel"] is False
    # With master switch False (default), every level resolves to False.
    infra = config.infrastructure
    assert infra.parallel is False
    for name in (
        "parallel_complex_evaluation",
        "parallel_partition_evaluation",
        "parallel_distinction_evaluation",
        "parallel_purview_evaluation",
        "parallel_macro_system_evaluation",
        "parallel_mechanism_partition_evaluation",
        "parallel_relation_evaluation",
    ):
        assert parallel_kwargs(getattr(infra, name))["parallel"] is False, name
