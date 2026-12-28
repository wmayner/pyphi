"""Hash quality of every type PyPhi uses as a cache key.

A hash that satisfies the equality contract can still be useless: if distinct
keys collide, every dictionary operation on them degenerates to a linear scan
compared under ``__eq__``, and a cache holding m entries costs O(m²) to fill.
The cost is invisible to correctness tests and to call-count regression gates,
because neither the values nor the number of PyPhi-level operations change.

Two tests guard this. :func:`test_hash_separates_distinct_keys` checks the
declared key types against a generated population. :func:`test_registry_covers_
every_observed_key_type` runs real analyses with the cache instrumented and
fails if a key type appears that the registry does not declare, so a new key
type cannot enter the cache without a hash-quality check coming with it.
"""

from __future__ import annotations

import enum
import inspect
import itertools
import pickle
import sys
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import lru_cache
from types import FunctionType

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import actual
from pyphi import examples
from pyphi.cache import registry as cache_registry
from pyphi.cache.cache_utils import ByteBoundedStore
from pyphi.cache.cache_utils import _HashedSeq
from pyphi.cache.content import ContentCache
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.data_structures import FrozenMap
from pyphi.direction import Direction
from pyphi.labels import UnitLabels
from pyphi.macro.tpm import macro_tpms
from pyphi.relations import Relation
from pyphi.relations import RelationFace
from pyphi.system import System

# Types whose hash is Python's own and needs no check here.
TRUSTED = (
    bytes,
    str,
    int,
    float,
    bool,
    type(None),
    tuple,
    frozenset,
    enum.Enum,
    type,
    FunctionType,
    np.dtype,
)


def _relations():
    with config.override(**presets.iit4_2023, relation_computation="CONCRETE"):
        return tuple(System(examples.xor_substrate(), (1, 1, 0)).ces().relations)


# Every PyPhi-defined type that reaches a cache key, mapped to a generator of
# a population of distinct instances. Adding a key type means adding an entry;
# ``test_registry_covers_every_observed_key_type`` enforces that.
KEY_TYPES: dict[type, Callable[[], Sequence[object]]] = {
    FrozenMap: lambda: [
        FrozenMap(dict(enumerate(state)))
        for state in itertools.product((0, 1), repeat=8)
    ],
    UnitLabels: lambda: [
        UnitLabels(labels, indices)
        for labels in itertools.permutations("ABCD")
        for indices in ((0, 1, 2, 3), (3, 2, 1, 0))
    ],
    Relation: _relations,
    RelationFace: lambda: [face for relation in _relations() for face in relation.faces],
    Direction: lambda: list(Direction),
    Substrate: lambda: [
        Substrate(np.array([[p], [1 - p]])) for p in np.linspace(0, 0.49, 64)
    ],
    # The key wrapper built by the module-level ``@cache()`` decorator
    # (``_make_key``); its hash is the hash of the argument tuple, so it is
    # only as good as its components — which the backing-dict sweep below
    # checks by descending into it.
    _HashedSeq: lambda: [_HashedSeq((n, (0, 1), None)) for n in range(512)],
}


@pytest.mark.parametrize("key_type", list(KEY_TYPES), ids=lambda t: t.__name__)
def test_hash_separates_distinct_keys(key_type):
    population = KEY_TYPES[key_type]()
    distinct_values = len(set(population))
    assert distinct_values > 1
    distinct_hashes = len(set(map(hash, population)))
    assert distinct_hashes == distinct_values, (
        f"{key_type.__name__} maps {distinct_values} distinct keys onto "
        f"{distinct_hashes} hashes; cache operations on it are quadratic"
    )


def _trusted(t):
    return any(issubclass(t, base) and t.__hash__ is base.__hash__ for base in TRUSTED)


def test_overridden_hash_is_not_trusted():
    assert not _trusted(Relation)
    assert not _trusted(RelationFace)


def _key_component_types(key: object, into: set[type]) -> None:
    """Collect the types of a cache key's leaves, descending containers."""
    into.add(type(key))
    if isinstance(key, Mapping):
        for k, v in key.items():
            _key_component_types(k, into)
            _key_component_types(v, into)
    elif isinstance(key, (tuple, list, frozenset, set)):
        for item in key:
            _key_component_types(item, into)


def _observed_key_types(run: Callable[[], object]) -> set[type]:
    """Run ``run`` with the content cache instrumented; return key types seen."""
    observed: set[type] = set()
    original = ContentCache.get_or_compute

    def instrumented(self, fingerprint, args, compute, *, store=True):
        _key_component_types(fingerprint, observed)
        _key_component_types(args, observed)
        return original(self, fingerprint, args, compute, store=store)

    ContentCache.get_or_compute = instrumented
    try:
        run()
    finally:
        ContentCache.get_or_compute = original
    return observed


def _iit4_structure() -> None:
    with config.override(**presets.iit4_2023):
        System(
            substrate=examples.basic_substrate(),
            state=(1, 0, 0),
            subset=(0, 1, 2),
        ).ces()


def _iit3_structure() -> None:
    with config.override(**presets.iit3):
        System(
            substrate=examples.basic_substrate(),
            state=(1, 0, 0),
            subset=(0, 1, 2),
        ).ces()


def _actual_causation() -> None:
    actual.account(examples.prevention_transition())


def _macro_construction():
    from test.macro.test_macro_goldens import CG_UNITS
    from test.macro.test_macro_tpm import CG_TPM

    with config.override(**presets.iit4_2023):
        macro_tpms(Substrate(CG_TPM), CG_UNITS, ((0, 0, 0, 0),))


WORKLOADS = {
    "macro_construction": _macro_construction,
    "iit4_structure": _iit4_structure,
    "iit3_structure": _iit3_structure,
    "actual_causation": _actual_causation,
}


@pytest.mark.parametrize("name", sorted(WORKLOADS))
def test_registry_covers_every_observed_key_type(name):
    """No key type may reach the cache without a declared hash-quality check.

    Failing here means a new type became part of a cache key. Add it to
    ``KEY_TYPES`` with a generator producing a population of distinct
    instances, or to ``TRUSTED`` if its hash is Python's own.
    """
    observed = _observed_key_types(WORKLOADS[name])
    undeclared = {t for t in observed if t not in KEY_TYPES and not _trusted(t)}
    assert not undeclared, (
        "cache-key types with no declared hash-quality check: "
        f"{sorted(t.__module__ + '.' + t.__name__ for t in undeclared)}"
    )


def test_the_instrumentation_actually_sees_the_key_types():
    """Guard the guard: an instrumentation that observes nothing passes vacuously."""
    observed = _observed_key_types(_iit4_structure)
    assert FrozenMap in observed
    assert Direction in observed


def _registered_cache_backings() -> dict[str, dict]:
    """Every registered cache with an inspectable backing dict.

    Covers the module-level ``@cache()`` caches (whose ``_HashedSeq`` keys the
    ``ContentCache`` instrumentation above never sees) as well as any other
    dict-backed cache registered with the cache registry.
    """
    return {
        name: policy.backing
        for name, policy in cache_registry._registry.items()
        if getattr(policy, "backing", None) is not None
    }


# Capture production registrations during collection. Tests of the registry
# and memoization decorators may register synthetic caches under any name.
_PRODUCTION_CACHES = frozenset(_registered_cache_backings())


def test_every_key_in_every_registered_cache_is_declared(monkeypatch):
    """Inspect key components at admission, before eviction or finalization."""
    from pyphi.partition import directed_tripartition_indices

    cache_registry.clear_all()
    existing = _registered_cache_backings()
    observed = set()
    populated = set()
    admit = ByteBoundedStore.admit

    def record(store, key, value):
        _key_component_types(key, observed)
        populated.add(id(store.data))
        return admit(store, key, value)

    monkeypatch.setattr(ByteBoundedStore, "admit", record)
    for run in WORKLOADS.values():
        run()
    directed_tripartition_indices(3)
    examples.basic_system().potential_purviews(Direction.CAUSE, (0,))
    backings = _registered_cache_backings()
    required = _PRODUCTION_CACHES | (backings.keys() - existing.keys())
    missing = {name for name in required if id(backings.get(name)) not in populated}
    assert not missing, f"no admissions observed for {sorted(missing)}"
    assert not (
        undeclared := {t for t in observed if t not in KEY_TYPES and not _trusted(t)}
    ), undeclared


def _functools_workload():
    from pyphi.automorphism import substrate_canonical_form
    from pyphi.cache.disk import _warn_bypass
    from pyphi.convert import state_by_state2state_by_unit
    from pyphi.formalism.iit4 import _lagrangian_mip
    from pyphi.formalism.iit4 import _mechanism_sweep
    from pyphi.formalism.iit4 import _separable_mip
    from pyphi.measures.distribution import _cached_hamming_matrix
    from pyphi.measures.distribution import intrinsic_differentiation
    from pyphi.measures.protocols import satisfies_state_aware_measure
    from pyphi.parallel.backends._common import _loads
    from pyphi.serialize.arrays import array_to_bytes
    from pyphi.serialize.arrays import bytes_to_array

    for run in WORKLOADS.values():
        run()
    substrate = examples.basic_substrate()
    hash(System(substrate, (1, 0, 0)).find_mip(Direction.CAUSE, (0,), (1,)))
    substrate_canonical_form(substrate)
    state_by_state2state_by_unit(np.eye(32))
    _lagrangian_mip._base_splits(2)
    _lagrangian_mip._high_pairs(1, 2)
    _lagrangian_mip._masks_by_popcount(2)
    _mechanism_sweep._assignments(2, 2)
    _separable_mip.last_partition(2, 2)
    _separable_mip._set_partitions(2)
    satisfies_state_aware_measure(intrinsic_differentiation)
    _cached_hamming_matrix((3, 2))
    _warn_bypass("hash-quality probe")
    _loads(pickle.dumps("hash-quality probe"))
    bytes_to_array(array_to_bytes(np.zeros((2, 2))))


def test_functools_cache_key_types():
    """Inspect arguments on misses of every loaded, keyed PyPhi functools cache."""
    # The analyses import modules lazily. Discover their caches after warm-up.
    _functools_workload()
    wrapper_type = type(lru_cache()(lambda: None))
    functions = {
        wrapper
        for name, module in sys.modules.copy().items()
        if name.startswith("pyphi.") and module is not None
        for wrapper in vars(module).values()
        if isinstance(wrapper, wrapper_type)
        and wrapper.__module__.startswith("pyphi.")
        and inspect.signature(wrapper).parameters
    }
    codes = {fn.__wrapped__.__code__ for fn in functions}
    for fn in functions:
        fn.cache_clear()

    observed = set()
    called = set()

    def record(frame, event, arg):
        if event == "call" and frame.f_code in codes:
            called.add(frame.f_code)
            for value in frame.f_locals.values():
                _key_component_types(value, observed)

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        _functools_workload()
    finally:
        sys.setprofile(previous)
    assert functions
    missing = {
        fn.__qualname__ for fn in functions if fn.__wrapped__.__code__ not in called
    }
    assert not missing, f"no cache misses observed for {sorted(missing)}"
    assert not (
        undeclared := {t for t in observed if t not in KEY_TYPES and not _trusted(t)}
    ), undeclared
