"""Byte-weighted LRU eviction under the cache memory ceiling."""

import numpy as np
import pytest

from pyphi import config
from pyphi.cache import cache_utils
from pyphi.cache.cache_utils import entry_weight
from pyphi.cache.content import ContentCache


class _Carrier:
    """A weakref-able stand-in for a System/Substrate source object."""


@pytest.fixture(autouse=True)
def empty_caches():
    from pyphi import cache as caches

    caches.clear_all()


@pytest.fixture
def over_ceiling(monkeypatch):
    """Report resident memory as over the cache ceiling."""
    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)


@pytest.fixture
def under_ceiling(monkeypatch):
    """Report resident memory as under the cache ceiling."""
    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)


def _fill(cache, fp, keys):
    for k in keys:
        cache.get_or_compute(fp, (k,), lambda: np.zeros(4))


def test_weight_tracks_admitted_and_evicted_entries(under_ceiling):
    cache = ContentCache("test.weight")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)
    assert cache.nbytes == 0
    value = np.zeros(8)
    cache.get_or_compute(fp, (1,), lambda: value)
    assert cache.nbytes == entry_weight(value)
    cache.evict(fp)
    assert cache.nbytes == 0
    assert cache.size == 0


def test_eviction_fires_under_a_byte_budget(monkeypatch):
    """Past the ceiling the cache stops growing but keeps admitting."""
    cache = ContentCache("test.evicts")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)

    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    _fill(cache, fp, range(20))
    bounded_at = cache.nbytes
    assert cache.size == 20

    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    _fill(cache, fp, range(100, 200))

    assert cache.evictions > 0
    assert cache.nbytes <= bounded_at
    # Still admitting: the newest key is present, unlike under a freeze.
    assert (fp, (199,)) in cache._cache


def test_working_set_survives_eviction(monkeypatch):
    """Entries kept warm by reuse outlive entries touched once."""
    cache = ContentCache("test.working_set")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)

    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    hot = list(range(5))
    _fill(cache, fp, hot)
    _fill(cache, fp, range(100, 120))

    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    for cold in range(200, 260):
        # Touch the working set, then admit an entry that has to displace
        # something. Recency must spare the reused keys.
        for k in hot:
            cache.get_or_compute(fp, (k,), lambda: pytest.fail("evicted hot key"))
        cache.get_or_compute(fp, (cold,), lambda: np.zeros(4))

    for k in hot:
        assert (fp, (k,)) in cache._cache


def test_hit_rate_stays_nonzero_past_the_budget(monkeypatch):
    """Past the ceiling, repeated access still hits rather than always missing."""
    cache = ContentCache("test.hitrate")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)

    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    _fill(cache, fp, range(50))

    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    hits_before = cache.hits
    # A working set well inside the bound, accessed repeatedly.
    for _ in range(10):
        for k in range(10):
            cache.get_or_compute(fp, (k,), lambda: np.zeros(4))
    assert cache.hits - hits_before > 0


def test_entry_larger_than_budget_is_not_admitted(over_ceiling):
    """An entry that cannot fit does not flush the cache to store itself."""
    cache = ContentCache("test.toobig")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)
    # Bound latches at zero: nothing was cached before the ceiling was reached.
    cache.get_or_compute(fp, (1,), lambda: np.zeros(1024))
    assert cache.size == 0
    assert cache.nbytes == 0
    from pyphi import cache as cache_module

    assert cache_module.info()["test.toobig"].rejections == 1
    cache.clear()
    assert cache_module.info()["test.toobig"].rejections == 0


def test_bound_lifts_when_memory_is_released(monkeypatch):
    """A bound latched during a spike does not outlive the spike."""
    cache = ContentCache("test.unlatch")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)

    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    cache.get_or_compute(fp, (1,), lambda: np.zeros(4))
    assert cache.size == 0

    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    cache.get_or_compute(fp, (2,), lambda: np.zeros(4))
    assert cache.size == 1


def test_weight_counts_payload_not_just_entries(under_ceiling):
    """Byte weight separates a large repertoire from a small one."""
    cache = ContentCache("test.bytes")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)
    cache.get_or_compute(fp, ("small",), lambda: np.zeros(2))
    small = cache.nbytes
    cache.get_or_compute(fp, ("large",), lambda: np.zeros(100_000))
    assert cache.nbytes - small > 100_000 * 8


def test_view_charges_the_buffer_it_keeps_alive():
    """Guards defect: a view was charged zero payload on the theory that its
    base is charged elsewhere — but when the cache holds only the view, the
    view keeps the whole buffer alive and the byte bound undercounted it."""
    base = np.zeros(100_000)
    view = base[:50_000]
    assert view.base is not None
    assert entry_weight(view) >= base.nbytes
    assert entry_weight(base) > 100_000 * 8


def test_view_of_view_charges_the_owning_buffer():
    base = np.zeros(100_000)
    view = base[:50_000][10:20]
    assert entry_weight(view) >= base.nbytes


def test_oversized_entry_does_not_flush_the_working_set(monkeypatch):
    """Guards defect: an entry larger than the whole budget drained every
    existing entry through the eviction loop before being refused."""
    from pyphi.cache.cache_utils import ByteBoundedStore

    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    store = ByteBoundedStore()
    for i in range(10):
        store.admit(i, np.zeros(64))
    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    store.admit("big", np.zeros(1_000_000))
    assert "big" not in store.data
    assert len(store.data) == 10
    assert store.evictions == 0


def test_clear_resets_weight_and_evictions(under_ceiling):
    cache = ContentCache("test.clear")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)
    cache.get_or_compute(fp, (1,), lambda: np.zeros(4))
    assert cache.nbytes > 0
    cache.clear()
    assert cache.nbytes == 0
    assert cache.size == 0
    assert cache.evictions == 0


def test_info_reports_bytes_and_evictions(under_ceiling):
    from pyphi import cache as cache_module

    cache = ContentCache("test.info_surface")
    fp = b"fp"
    carrier = _Carrier()
    cache.observe(carrier, fp)
    cache.get_or_compute(fp, (1,), lambda: np.zeros(8))
    info = cache_module.info()["test.info_surface"]
    assert info.currsize == 1
    assert info.nbytes == cache.nbytes > 0
    assert info.evictions == 0
    assert info.admissions == 1
    assert info.rejections == 0


def test_module_level_cache_is_byte_bounded(monkeypatch):
    """The @cache decorator evicts rather than freezing at the ceiling.

    ``max_entropy_distribution`` is keyed on a purview, so its entry count
    grows as 2ⁿ; it is the module-level cache that needs a bound.
    """
    from pyphi.distribution import max_entropy_distribution as med

    med.cache_clear()
    nodes = tuple(range(8))
    purviews = [(i,) for i in range(8)] + [(0, 1), (0, 1, 2), (0, 1, 2, 3)]

    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    for pv in purviews:
        med(nodes, pv, None)
    grown = med.cache_info()
    assert grown.currsize == len(purviews)
    assert grown.nbytes > 0
    assert grown.evictions == 0

    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    for pv in [(3, 4, 5), (2, 4, 6), (1, 5, 7), (0, 2, 4, 6), (1, 3, 5, 7)]:
        med(nodes, pv, None)
    bounded = med.cache_info()
    assert bounded.evictions > 0
    assert bounded.nbytes <= grown.nbytes
    # Still admitting past the ceiling, unlike a freeze.
    assert med(nodes, (1, 3, 5, 7), None) is not None
    assert med.cache_info().hits > grown.hits
    med.cache_clear()


def test_module_level_cache_weighs_values_not_entries():
    """A big index table outweighs many small distributions."""
    from pyphi.partition import directed_tripartition_indices as dtpi

    dtpi.cache_clear()
    dtpi(3)
    small = dtpi.cache_info().nbytes
    dtpi(9)
    large = dtpi.cache_info().nbytes - small
    assert large > 100 * small
    dtpi.cache_clear()
    assert dtpi.cache_info().nbytes == 0


def test_kernel_cache_admits_past_the_ceiling(monkeypatch):
    """The shard path keeps caching a recent working set past its budget."""
    from pyphi import examples
    from pyphi.core import repertoire_algebra

    repertoire_algebra.clear_caches()
    system = examples.basic_system()
    try:
        with config.override(memory_ceiling_bytes=1 << 60):
            system.cause_repertoire((0,), (1,))
        sizes = {n: c.size for n, c in repertoire_algebra._kernel_caches.items()}
        assert any(size > 0 for size in sizes.values())

        # Now over the ceiling: entries are traded, not refused outright.
        monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
        system.cause_repertoire((0, 1), (0, 1))
        assert any(c.size > 0 for c in repertoire_algebra._kernel_caches.values())
    finally:
        repertoire_algebra.clear_caches()


def test_empty_store_can_trade_with_a_full_one(monkeypatch):
    left = ContentCache("test.donor")
    right = ContentCache("test.newcomer")
    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    _fill(left, b"old", range(20))
    budget = left.nbytes
    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    _fill(right, b"new", range(10))
    assert right.size == left.size == 10
    assert left.nbytes + right.nbytes == budget
    assert left.evictions == 10


def test_keys_by_fp_stays_in_sync_under_lru_and_death_eviction(monkeypatch):
    """Per-fingerprint index tracks admissions, LRU evictions, death, and clear."""
    cache = ContentCache("test.fp_index")
    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    _fill(cache, b"a", range(10))
    _fill(cache, b"b", range(10))
    assert len(cache._keys_by_fp[b"a"]) == 10
    assert len(cache._keys_by_fp[b"b"]) == 10

    # Trigger LRU eviction of oldest entries (fingerprint b"a").
    monkeypatch.setattr(cache_utils, "memory_full", lambda: True)
    _fill(cache, b"c", range(10))
    assert b"a" not in cache._keys_by_fp
    assert sum(len(v) for v in cache._keys_by_fp.values()) == cache.size

    # Explicit fingerprint eviction drops only b"b" keys.
    cache.evict(b"b")
    assert b"b" not in cache._keys_by_fp
    assert cache.size == 10
    assert sum(len(v) for v in cache._keys_by_fp.values()) == cache.size

    cache.clear()
    assert not cache._keys_by_fp
    assert cache.size == 0


def test_unrelated_carrier_gc_does_not_drop_inflight_compute(monkeypatch):
    """Collecting carrier A mid-compute must not drop carrier B's in-flight entry."""
    import gc

    class _Carrier:
        pass

    cache = ContentCache("test.inflight_gc")
    monkeypatch.setattr(cache_utils, "memory_full", lambda: False)
    carrier_a = _Carrier()
    carrier_b = _Carrier()
    cache.observe(carrier_a, b"fp_a")
    cache.observe(carrier_b, b"fp_b")
    cache.get_or_compute(b"fp_a", "k", lambda: 1)

    def compute_b():
        nonlocal carrier_a
        del carrier_a
        gc.collect()
        return 42

    val = cache.get_or_compute(b"fp_b", "k", compute_b)
    assert val == 42
    assert (b"fp_b", "k") in cache._store.data
    assert (b"fp_a", "k") not in cache._store.data


def test_cache_repertoires_false_bypasses_warm_cache():
    """Disabling cache_repertoires recomputes instead of serving warm cached arrays."""
    from pyphi import examples
    from pyphi.core import repertoire_algebra as ra

    ra.clear_caches()
    system = examples.basic_system()
    try:
        with config.override(cache_repertoires=True):
            warm = ra.effect_repertoire(system, (0,), (1,))
            hits_before = sum(c.hits for c in ra._kernel_caches.values())
            hit = ra.effect_repertoire(system, (0,), (1,))
            hits_after_warm = sum(c.hits for c in ra._kernel_caches.values())
        assert hit is warm
        assert hits_after_warm > hits_before

        with config.override(cache_repertoires=False):
            cold = ra.effect_repertoire(system, (0,), (1,))
            hits_after_bypass = sum(c.hits for c in ra._kernel_caches.values())
        assert hits_after_bypass == hits_after_warm
        assert cold is not warm
        assert (cold == warm).all()
    finally:
        ra.clear_caches()
