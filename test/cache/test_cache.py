"""The caches in memory: what they keep, for how long, and when they stop growing."""

from __future__ import annotations

import gc
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import System
from pyphi import cache
from pyphi import config
from pyphi import examples
from pyphi.cache import ObjectCache
from pyphi.conf import presets


class Owner:
    """An object that results can belong to."""


@pytest.fixture(autouse=True)
def _enough_memory():
    with config.override(maximum_cache_memory_bytes=1 << 60):
        yield


def _size(name):
    return cache.info()[name].currsize


# ---- the list of caches ----


def test_a_cached_function_is_in_the_list():
    @cache.cache(maxsize=2)
    def double(x):
        return 2 * x

    name = f"{__name__}.{double.__qualname__}"
    assert [double(x) for x in (1, 1, 2)] == [2, 2, 4]
    assert cache.info()[name] == (1, 2, 2, 2)
    cache.clear(name)
    assert cache.info()[name] == (0, 0, 2, 0)
    with pytest.raises(KeyError):
        cache.clear("no such cache")


@pytest.mark.parametrize(
    ("preset", "filled"),
    [
        ("iit4_2026", ("repertoires", "partition_table")),
        ("iit3", ("repertoires",)),
    ],
)
def test_an_analysis_fills_the_caches_and_clear_all_empties_them(preset, filled):
    cache.clear_all()
    system = examples.basic_system()
    with config.override(getattr(presets, preset)):
        system.ces()
    sizes = {name.split(".")[-1]: info.currsize for name, info in cache.info().items()}
    assert all(sizes[name] > 0 for name in filled)
    cache.clear_all()
    assert not any(_size(name) for name in cache.info() if name != "disk.results")
    assert system.state == (1, 0, 0)


@pytest.mark.parametrize("preset", ["iit4_2026", "iit3"])
def test_a_finished_analysis_keeps_no_repertoires(preset):
    """With them, it would take two to five times as much memory."""
    cache.clear_all()
    with config.override(getattr(presets, preset)):
        analysis = pyphi.analyze(examples.basic_substrate(), (1, 0, 0))
    assert cache.info()["repertoires"].misses > 0
    assert _size("repertoires") == 0
    assert not any(analysis.system._averages.values())


# ---- results that belong to an object ----


def test_each_object_has_results_of_its_own():
    results = ObjectCache("test")
    first, second = Owner(), Owner()
    assert results.get(first, "key", lambda: 1) == 1
    assert results.get(first, "key", lambda: 2) == 1
    assert results.get(first, "other key", lambda: 3) == 3
    assert results.get(second, "key", lambda: 4) == 4
    assert cache.info()["test"] == (1, 3, None, 3)
    cache.forget(first)
    assert results.get(first, "key", lambda: 5) == 5
    assert results.get(second, "key", lambda: 6) == 4


def test_results_are_deleted_with_their_object():
    """Otherwise a new object with the same ``id`` would get them."""
    results = ObjectCache("test")
    owner = Owner()
    for _ in range(3):
        results.get(owner, "key", lambda: 1)
        results.cache_clear()
    results.get(owner, "key", lambda: 1)
    del owner
    gc.collect()
    assert not results._results


def test_no_results_are_added_while_memory_is_short():
    limited, unlimited = ObjectCache("a"), ObjectCache("b", limited=False)
    owner = Owner()
    limited.get(owner, "early", lambda: 1)
    with config.override(maximum_cache_memory_bytes=1):
        assert limited.get(owner, "early", lambda: 2) == 1
        assert limited.get(owner, "late", lambda: 3) == 3
        assert unlimited.get(owner, "late", lambda: 3) == 3
    assert (_size("a"), _size("b")) == (1, 1)
    limited.get(owner, "late", lambda: 3)
    assert _size("a") == 2


def test_an_error_is_not_kept():
    results = ObjectCache("test")
    owner = Owner()
    with pytest.raises(ZeroDivisionError):
        results.get(owner, "key", lambda: 1 / 0)
    assert results.get(owner, "key", lambda: 1) == 1


def test_threads_can_use_and_empty_a_cache_at_the_same_time():
    results = ObjectCache("test")
    shared = Owner()

    def check(owner, key):
        assert results.get(owner, key, lambda: (id(owner), key)) == (id(owner), key)

    def use(thread):
        for i in range(1000):
            check(shared, i % 7)
            check(Owner(), i % 7)
            if i % 20 == thread:
                results.cache_clear()
            elif i % 20 == thread + 10:
                results.forget(shared)
            results.cache_info()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(use, range(8)))
    finally:
        sys.setswitchinterval(interval)
    gc.collect()
    assert set(results._results) == {id(shared)}


# ---- repertoires ----


def test_repertoires_are_kept_with_their_system():
    system = examples.basic_system()
    repertoire = system.cause_repertoire((0,), (1,))
    assert system.cause_repertoire((0,), (1,)) is repertoire
    system.clear_caches()
    assert not any(system._averages.values())
    again = system.cause_repertoire((0,), (1,))
    assert again is not repertoire
    np.testing.assert_array_equal(again, repertoire)


def test_no_repertoires_are_kept_with_a_limit_of_zero():
    system = examples.basic_system()
    before = _size("repertoires")
    with config.override(
        maximum_cache_memory_percentage=0, maximum_cache_memory_bytes=None
    ):
        repertoire = system.cause_repertoire((0,), (1,))
        assert system.cause_repertoire((0,), (1,)) is not repertoire
    assert _size("repertoires") == before


@pytest.mark.parametrize("direction", Direction.both())
def test_averages_over_all_states_keep_few_repertoires(direction):
    """One for each state of ``n`` units would take 4ⁿ numbers."""
    from test.golden.perf_fixtures import noisy_ring

    substrate = noisy_ring(10, seed=2026)
    system = System(substrate, (0,) * 10)
    units = system.unit_indices
    before = _size("repertoires")
    system.unconstrained_forward_repertoire(direction, units, units)
    system.forward_repertoire(direction, units, units)
    assert _size("repertoires") - before <= 2
