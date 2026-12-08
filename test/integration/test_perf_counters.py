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
from functools import partial
from pathlib import Path

import pytest

import pyphi
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from test.golden.perf import FIXTURES_BY_NAME
from test.golden.perf import FRAMES
from test.golden.perf import count_calls
from test.golden.perf import run_grain

_PINS = json.loads(
    (Path(__file__).parent.parent / "data" / "perf" / "call_counts.json").read_text()
)

# The gate's coverage scope, stated independently of the pins file: deleting a
# pin must fail here rather than silently shrinking the gate.
GATE_SUBSET = frozenset(
    {
        "actual_causation::account",
        "basic_iit3_emd::sia",
        "basic_iit4_2023::mechanism_mips",
        "basic_iit4_2023::phi_structure",
        "basic_iit4_2023::repertoires",
        "basic_iit4_2023::sia",
        "basic_iit4_2026::sia",
        "multivalued_k3_tiny_iit4_2023::sia",
        "rule110_iit4_2023::phi_structure",
        # A ten-unit system: the only entry whose cost is driven by the size
        # of the system rather than of a mechanism.
        "ring10_iit4_2026::specified_state",
    }
)
_GOLDEN_KEYS = sorted(GATE_SUBSET - {"actual_causation::account"})


def test_pins_file_covers_the_declared_gate():
    assert set(_PINS) == GATE_SUBSET


def _helper(i: int) -> int:
    return i * 2


def test_count_calls_counts_a_known_frame():
    def thunk():
        return [_helper(i) for i in range(5)]

    counts = count_calls(thunk, [("test_perf_counters", "_helper")])
    assert counts["test_perf_counters:_helper"] == 5


@pytest.mark.parametrize("key", _GOLDEN_KEYS)
def test_call_counts_pinned(key: str) -> None:
    name, grain = key.split("::")
    fixture = FIXTURES_BY_NAME[name]
    counts = count_calls(lambda: run_grain(fixture, grain), FRAMES)
    assert counts == _PINS[key], (
        f"{key} call counts changed from the pins. If this is a deliberate "
        f"algorithm change, regenerate: uv run python scripts/gen_perf_counts.py"
    )


def _run_ac():
    transition = actual.Transition(
        examples.actual_causation_substrate(), (1, 0), (1, 0), (0, 1), (0, 1)
    )
    actual.account(transition)


def test_call_counts_pinned_actual_causation() -> None:
    with config.override(**presets.iit3):
        counts = count_calls(_run_ac, FRAMES)
        assert counts == _PINS["actual_causation::account"], (
            "AC account call counts changed from the pins. If deliberate, "
            "regenerate: uv run python scripts/gen_perf_counts.py"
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
    "actual_causation::account": 6067,
    "basic::analyze": 25652,
    "basic::complexes": 9595,
    "basic_iit3_emd::sia": 46081,
    "basic_iit4_2023::mechanism_mips": 103739,
    "basic_iit4_2023::phi_structure": 20459,
    "basic_iit4_2023::repertoires": 10017,
    "basic_iit4_2023::sia": 3342,
    "basic_iit4_2026::sia": 3403,
    "macro::search": 13455,
    "multivalued_k3_tiny_iit4_2023::sia": 2658,
    "ring10_iit4_2026::specified_state": 6604,
    "rule110_iit4_2023::phi_structure": 101246,
}


def _total_calls(key):
    pyphi.cache.clear_all()
    if key in _GOLDEN_KEYS:
        name, grain = key.split("::")
        workload = partial(run_grain, FIXTURES_BY_NAME[name], grain)
    elif key == "actual_causation::account":
        workload = _run_ac
    else:
        workload = _ENTRY_POINTS[key]
    preset = presets.iit3 if key == "actual_causation::account" else presets.iit4_2026
    with config.override(**preset, parallel=False):
        return count_calls(workload, [], include_total=True)["pyphi_total"]


@pytest.mark.parametrize("key", sorted(GATE_SUBSET | _ENTRY_POINTS.keys()))
def test_total_pyphi_calls(key, caplog):
    # Formatting an INFO record can traverse an entire System.
    caplog.set_level("WARNING", logger="pyphi.formalism.iit3")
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
