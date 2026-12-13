"""Compare parallel backends with sequential evaluation on binary golden substrates.

The IIT 3.0 basic and XOR fixtures once triggered BrokenProcessPool when
unpickling worker caches. Require submissions at each outer level so small
fixtures cannot silently run sequentially or bypass the workers via a table.
"""

from __future__ import annotations

import pytest

from pyphi import System
from pyphi import examples
from pyphi.conf import config
from pyphi.conf import presets
from test.conftest import skip_if_no_emd_backend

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
