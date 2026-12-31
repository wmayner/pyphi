"""Compare parallel backends with sequential evaluation on binary golden substrates.

The IIT 3.0 basic and XOR fixtures once triggered BrokenProcessPool when
unpickling worker caches. Require submissions at each outer level so small
fixtures cannot silently run sequentially or bypass the workers via a table.
"""

from __future__ import annotations

import threading
from itertools import product

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import examples
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism import _queries
from pyphi.formalism import iit3
from pyphi.formalism.iit4 import _purview_search
from pyphi.utils import powerset
from test.conftest import skip_if_no_emd_backend
from test.formalism.search_results import assert_same_mice

_SUBSTRATES = {
    "basic": (examples.basic_substrate, (1, 0, 0)),
    "xor": (examples.xor_substrate, (0, 0, 0)),
    "rule110": (examples.rule110_substrate, (1, 0, 1)),
    "grid3": (examples.grid3_substrate, (1, 0, 0)),
}


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize("name", _SUBSTRATES)
def test_iit3_parallel_equals_sequential(name, forced_dispatch):
    """Compare the full structure and an independent cost-balanced concept sweep."""
    factory, state = _SUBSTRATES[name]
    with config.override(**presets.iit3, parallel=False):
        seq = System(factory(), state).ces()
    with config.override(**presets.iit3), forced_dispatch():
        par = System(factory(), state).ces()
    assert seq.sia == par.sia
    assert seq.distinctions == par.distinctions

    # ces() can reuse the SIA's distinctions. Request them directly so
    # this comparison has to exercise the concept scheduler itself.
    with (
        config.override(**presets.iit3),
        forced_dispatch("parallel_distinction_evaluation", chunksize=2),
    ):
        independent = System(factory(), state).distinctions()
    assert seq.distinctions == independent


@pytest.mark.parametrize("backend", ["local", "thread", "dask"])
@pytest.mark.parametrize("name", _SUBSTRATES)
def test_iit4_sia_parallel_equals_sequential(name, backend, request, forced_dispatch):
    """The partition sweep must run on workers and equal the 2023 reference."""
    if backend == "dask":
        request.getfixturevalue("dask_client")
    factory, state = _SUBSTRATES[name]
    with config.override(**presets.iit4_2023, parallel=False):
        seq = System(factory(), state).sia()
    with config.override(**presets.iit4_2023), forced_dispatch(backend=backend):
        par = System(factory(), state).sia()
    assert seq == par


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize("version", ["iit3", "iit4_2026"])
@pytest.mark.parametrize("name", _SUBSTRATES)
def test_purviews_parallel_equals_sequential(name, version, monkeypatch):
    """Each worker searches a part of the purviews, if the version has a search."""
    parts = []
    search = _purview_search.find_mice

    def recording(system, direction, mechanism, purviews, **kwargs):
        parts.append(purviews)
        return search(system, direction, mechanism, purviews, **kwargs)

    monkeypatch.setattr(_purview_search, "find_mice", recording)
    factory, state = _SUBSTRATES[name]
    with config.override(
        **getattr(presets, version), parallel_backend="thread", parallel_workers=2
    ):
        system = System(factory(), state)
        for side in product(Direction.both(), powerset(range(3), nonempty=True)):
            expected = _queries.find_mice(system, *side, parallel=False)
            parts.clear()
            options = {"parallel": True, "sequential_threshold": 1}
            assert_same_mice(_queries.find_mice(system, *side, **options), expected)
            purviews = _queries._candidate_purviews(system, *side).purviews
            assert len(parts) == (0 if version == "iit3" else min(2, len(purviews)))


def _record_threads(monkeypatch, owner, name):
    """Return the set of threads that call a function from now on."""
    threads = set()
    original = getattr(owner, name)

    def recording(*args, **kwargs):
        threads.add(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, recording)
    return threads


@pytest.mark.emd
@skip_if_no_emd_backend
def test_iit3_partitions_are_distributed_by_default(monkeypatch):
    """Each partition of a system takes long, so a few are worth distributing."""
    ring = np.roll(np.eye(4), 1, axis=1)
    states = np.array([[i >> unit & 1 for unit in range(4)] for i in range(16)])
    substrate = Substrate(0.1 + 0.8 * (states @ ring))
    threads = _record_threads(monkeypatch, iit3, "evaluate_partition")
    with config.override(
        **presets.iit3, parallel=True, parallel_backend="thread", parallel_workers=2
    ):
        System(substrate, (1, 0, 0, 0)).sia()
    assert threads
    assert threading.get_ident() not in threads


def test_iit3_purviews_are_distributed_by_default(monkeypatch):
    """Every purview is evaluated in full, so 64 of them are worth distributing."""
    monkeypatch.setattr(_queries, "find_mip", lambda *_: threading.get_ident())
    ones = [state.bit_count() for state in range(2**7)]
    substrate = Substrate(np.outer(ones, np.full(7, 0.1)) + 0.1)
    purviews = list(powerset(range(7), nonempty=True))
    with config.override(
        **presets.iit3, parallel=True, parallel_backend="thread", parallel_workers=2
    ):
        search = _queries.search_purviews
        arguments = System(substrate, (0,) * 7), Direction.CAUSE, (0,)
        few, _ = search(*arguments, purviews[:63])
        many, _ = search(*arguments, purviews[:64])
    assert few == (threading.get_ident(),) * 63
    assert len(many) == 64
    assert threading.get_ident() not in many


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize(
    ("setting", "argument"),
    [
        pytest.param(False, None, id="setting"),
        pytest.param(True, False, id="argument"),
    ],
)
def test_iit3_runs_serially_when_parallel_is_off(setting, argument, monkeypatch):
    level = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
    threads = _record_threads(monkeypatch, System, "find_mice")
    with config.override(
        **presets.iit3,
        parallel=setting,
        parallel_backend="thread",
        parallel_workers=2,
        parallel_partition_evaluation=level,
        parallel_distinction_evaluation=level,
    ):
        examples.basic_system().sia(parallel=argument)
    assert threads == {threading.get_ident()}
