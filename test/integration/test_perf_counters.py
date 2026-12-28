"""Deterministic call-count regression gate (cProfile-based).

Exact call counts are pinned in ``test/data/perf/call_counts.json`` for a
bounded, fast subset (each formalism x layer + k-ary + relations-heavy + AC).
The counts are deterministic, so any change fails the build; a legitimate
algorithm change regenerates the pins via ``scripts/gen_perf_counts.py``,
reviewed in the diff like a phi golden. This catches the redundant-work class
of regression (e.g. config.override per partition) that wall-time budgets miss.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import pyphi
from pyphi import config
from pyphi import examples
from pyphi.cache import cache_utils
from pyphi.conf import presets
from test.golden.perf import GATE_SUBSET
from test.golden.perf import count_calls
from test.golden.perf import pinned_counts

_PINS = json.loads(
    (Path(__file__).parent.parent / "data" / "perf" / "call_counts.json").read_text()
)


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


def test_call_counts_are_independent_of_live_analyses():
    with config.override(**presets.iit4_2023, parallel=False):
        system = examples.basic_system()
        system.ces()
        key = "basic_iit4_2023::phi_structure"
        assert pinned_counts(key) == _PINS[key]


@pytest.mark.parametrize("key", sorted(GATE_SUBSET))
def test_call_counts_pinned(key: str) -> None:
    counts = pinned_counts(key)
    expected = _PINS[key]
    variants = [expected]
    if key == "rule110_iit4_2023::phi_structure":
        # NumPy CPU dispatch can shift a provisional score by one ulp.
        # Two mechanisms verify either the singleton or the three-unit
        # rival. Both verify to the same φ. Only cache hits differ.
        frame = "frozen_map.py:__eq__"
        hits = (65, 72)
        assert expected[frame] in hits
        variants = [{**expected, frame: n} for n in hits]
    assert counts in variants, (
        f"{key} call counts changed from the pins. If this is a deliberate "
        f"algorithm change, regenerate: uv run python scripts/gen_perf_counts.py"
    )


def _run_macro_search():
    from pyphi.macro.search import SearchBounds
    from pyphi.macro.search import complexes
    from test.macro.test_macro_criteria import min_substrate

    return complexes(min_substrate(), (0, 0), bounds=SearchBounds())


_ENTRY_POINTS = {
    "macro::search": _run_macro_search,
    "basic::complexes": lambda: examples.basic_substrate().complexes((1, 0, 0)),
    "basic::analyze": lambda: pyphi.analyze(examples.basic_substrate(), (1, 0, 0)),
}

# Measured with empty registered caches. Allow 5% for interpreter, cache
# warm-up and platform differences. A reduction in work is always welcome.
_TOTAL_CALLS = {
    "actual_causation::account": 5944,
    "basic::analyze": 17697,
    "basic::complexes": 9768,
    "basic_iit3_emd::sia": 38039,
    "basic_iit4_2023::mechanism_mips": 98607,
    "basic_iit4_2023::phi_structure": 17866,
    "basic_iit4_2023::repertoires": 9093,
    "basic_iit4_2023::sia": 3456,
    "basic_iit4_2026::sia": 3477,
    "macro::search": 13424,
    "multivalued_k3_tiny_iit4_2023::sia": 2739,
    "ring10_iit4_2026::specified_state": 3555,
    "rule110_iit4_2023::phi_structure": 34741,
}


def test_pins_file_covers_the_declared_gate():
    assert set(_PINS) == GATE_SUBSET
    assert set(_TOTAL_CALLS) == GATE_SUBSET | _ENTRY_POINTS.keys()


def _total_calls(key):
    if key in GATE_SUBSET:
        return pinned_counts(key, include_total=True)["pyphi_total"]
    with config.override(**presets.iit4_2026, parallel=False):
        return count_calls(_ENTRY_POINTS[key], [], include_total=True)["pyphi_total"]


@pytest.mark.parametrize("key", sorted(_TOTAL_CALLS))
def test_total_pyphi_calls(key, caplog, monkeypatch):
    # Formatting an INFO record can traverse an entire System.
    caplog.set_level("WARNING", logger="pyphi.formalism.iit3")
    # Some work happens only once in a process, such as importing a module when it
    # is first needed. Leave it out, so that the order of the tests does not matter.
    _total_calls(key)
    pyphi.cache.clear_all()
    # The 50 ms memory poll visits every live cache. Account for it once
    # outside the profile, then hold only the cache sampler's clock fixed.
    now = cache_utils.time.monotonic()
    monkeypatch.setattr(cache_utils, "time", SimpleNamespace(monotonic=lambda: now))
    cache_utils._governor.make_room(0)
    count = _total_calls(key)
    assert 0 < count <= _TOTAL_CALLS[key] * 1.05, (key, count, _TOTAL_CALLS[key])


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
