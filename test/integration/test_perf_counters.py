"""The number of calls into PyPhi that some analyses make.

Repeated work, or a cache that no longer finds its entries, makes more calls without
changing a result. Unlike a time, the number hardly depends on the machine. When an
analysis is meant to make more or fewer calls, replace ``CALLS`` with the output of

    uv run python -m test.integration.test_perf_counters
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest import mock

import pytest

import pyphi
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi.cache import cache_utils
from pyphi.conf import presets
from test.golden.perf import FIXTURES_BY_NAME
from test.golden.perf import count_calls
from test.golden.perf import count_package_calls
from test.golden.perf import run_grain

CALLS = {
    "actual_causation::account": 5809,
    "basic::analyze": 13385,
    "basic::complexes": 9985,
    "basic_iit3_emd::sia": 39333,
    "basic_iit4_2023::mechanism_mips": 97934,
    "basic_iit4_2023::phi_structure": 13627,
    "basic_iit4_2023::repertoires": 8977,
    "basic_iit4_2023::sia": 3275,
    "basic_iit4_2026::sia": 3182,
    "macro::search": 13194,
    "multivalued_k3_tiny_iit4_2023::sia": 2660,
    # Ten units: the cost grows with the size of the system, not of a mechanism.
    "ring10_iit4_2026::specified_state": 3085,
    "rule110_iit4_2023::phi_structure": 35796,
}


def _account():
    substrate = examples.actual_causation_substrate()
    return actual.account(actual.Transition(substrate, (1, 0), (1, 0), (0, 1), (0, 1)))


def _macro_search():
    from pyphi.macro.search import SearchBounds
    from pyphi.macro.search import complexes
    from test.macro.test_macro_criteria import min_substrate

    return complexes(min_substrate(), (0, 0), bounds=SearchBounds())


# The other analyses are named after a golden fixture and a grain.
_ENTRY_POINTS = {
    "actual_causation::account": (presets.iit3, _account),
    "basic::analyze": (
        presets.iit4_2026,
        lambda: pyphi.analyze(examples.basic_substrate(), (1, 0, 0)),
    ),
    "basic::complexes": (
        presets.iit4_2026,
        lambda: examples.basic_substrate().complexes((1, 0, 0)),
    ),
    "macro::search": (presets.iit4_2026, _macro_search),
}


def _count(key):
    """Count the calls that an analysis makes when all caches are empty."""
    if key in _ENTRY_POINTS:
        preset, run = _ENTRY_POINTS[key]
    else:
        name, grain = key.split("::")
        preset, run = {}, partial(run_grain, FIXTURES_BY_NAME[name], grain)
    # Every 50 ms, the caches measure the memory in use and add up their sizes. Do it
    # once and then stop their clock, so that the count doesn't depend on the speed.
    now = cache_utils.time.monotonic()
    with (
        mock.patch.object(cache_utils, "time", SimpleNamespace(monotonic=lambda: now)),
        config.override(
            **preset, parallel=False, progress_bars=False, validate_phi_bounds=True
        ),
    ):
        # Some work is done only once in a process, such as importing a module. Leave
        # it out, so that the count doesn't depend on what ran before.
        run()
        pyphi.cache.clear_all()
        cache_utils._governor.make_room(0)
        return count_package_calls(run)


@pytest.mark.parametrize("key", CALLS)
def test_total_pyphi_calls(key, caplog):
    # Formatting a log message can visit a whole system.
    caplog.set_level("WARNING", logger="pyphi")
    count = _count(key)
    # The number varies a little between platforms and versions of Python.
    assert 0 < count <= 1.05 * CALLS[key], f"{count} calls instead of {CALLS[key]}"


def _helper(i: int) -> int:
    return i * 2


def test_count_calls_releases_profiler_after_failure():
    def fail():
        raise RuntimeError("workload failed")

    # Keep the traceback alive so collecting it cannot hide a profiler leak.
    with pytest.raises(RuntimeError, match="workload failed") as failure:
        count_calls(fail, [])

    def thunk():
        return [_helper(i) for i in range(5)]

    counts = count_calls(thunk, [("test_perf_counters", "_helper")])
    assert failure.traceback
    assert counts["test_perf_counters:_helper"] == 5


@pytest.mark.parametrize("preset", ["iit4_2026", "iit3"])
def test_inner_loops_skip_the_public_unit_coercion(preset):
    """The mechanism-partition sweep passes sorted index tuples and calls the
    kernel directly; routing it through the System methods, which coerce
    their arguments, cost a quarter of an analysis's time."""
    substrate = examples.basic_substrate()
    with config.override(**getattr(presets, preset)):
        counts = count_calls(
            lambda: pyphi.analyze(substrate, (1, 0, 0), progress=False),
            [("system.py", "forward_probability"), ("system.py", "repertoire")],
        )
    # Both run once per mechanism partition when routed through System.
    assert counts == {"system.py:forward_probability": 0, "system.py:repertoire": 0}


if __name__ == "__main__":
    for key in CALLS:
        print(f'    "{key}": {_count(key)},')
