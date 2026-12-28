"""Tests for sharing φₛ between macro systems with identical kernels."""

import numpy as np
import pytest

from pyphi import config
from pyphi.conf import presets
from pyphi.macro import search
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import _evaluate_one
from pyphi.macro.search import _evaluate_systems
from pyphi.macro.search import _phi
from pyphi.macro.search import _PhiMemo
from pyphi.macro.search import complexes
from pyphi.macro.search import intrinsic_units
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.substrate import Substrate
from test.macro.test_macro_criteria import min_substrate
from test.macro.test_macro_search import SF_STATE
from test.macro.test_macro_search import dancing_couples
from test.macro.test_macro_search import tie_substrate
from test.macro.test_macro_tpm import CG_TPM

PAIR_STATE = (0, 0)


def exchangeable_pair():
    """Two units that excite each other and are alike in every respect.

    P(ON next) = 1/16 + 1/16·self + 5/8·partner. Every probability is a
    multiple of 1/16, so the sums and products that make the macro TPMs
    of a unit over the pair are exact in floating point, in whatever
    order they are taken. A unit that reads out one partner and the unit
    that reads out the other therefore have the same TPMs bit for bit,
    not just up to rounding.
    """
    tpm = np.zeros((4, 2))
    for row in range(4):
        state = (row & 1, (row >> 1) & 1)
        for i in range(2):
            tpm[row, i] = 1 / 16 + 1 / 16 * state[i] + 5 / 8 * state[1 - i]
    return Substrate(tpm, unit_labels=("A", "B"))


READS_A = MacroUnit((0, 1), 1, blackbox(2, 1, (0,)))
READS_B = MacroUnit((0, 1), 1, blackbox(2, 1, (1,)))
BOTH_ON = MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2}))


def _twins():
    """Three one-unit systems over the exchangeable pair, both units OFF.

    The first two read out one partner each and have one kernel. The
    third has another mapping, another kernel and another φₛ.
    """
    return [
        MacroSystem.from_micro(exchangeable_pair(), (unit,), (PAIR_STATE,))
        for unit in (READS_A, READS_B, BOTH_ON)
    ]


@pytest.fixture
def analyzed(monkeypatch):
    """The systems ``MacroSystem.sia`` is called on, in call order."""
    calls = []
    original = MacroSystem.sia

    def counting(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MacroSystem, "sia", counting)
    return calls


def test_twins_are_distinct_systems_with_one_kernel():
    first, second, other = _twins()
    assert first != second
    assert first._fingerprint == second._fingerprint
    assert first._fingerprint != other._fingerprint
    with config.override(**presets.iit4_2023):
        phi_twins, phi_other = float(first.sia().phi), float(other.sia().phi)
    # A φₛ taken from the wrong kernel would show.
    assert phi_twins > 0
    assert abs(phi_twins - phi_other) > 0.1


class TestEvaluateSystems:
    def test_one_analysis_per_kernel(self, analyzed):
        first, second, other = _twins()
        memo = _PhiMemo()
        with config.override(**presets.iit4_2023):
            _evaluate_systems([first, second, other], memo)
            batch = list(analyzed)
            reference = [float(s.sia().phi) for s in (first, second, other)]
        # Only the first system of each kernel was analyzed.
        assert batch == [first, other]
        assert list(memo) == [first, second, other]
        assert [memo[s] for s in (first, second, other)] == reference

    def test_kernel_reused_across_batches(self, analyzed):
        first, second, _other = _twins()
        memo = _PhiMemo()
        with config.override(**presets.iit4_2023):
            _evaluate_systems([first], memo)
            _evaluate_systems([second], memo)
        assert analyzed == [first]
        assert memo[second] == memo[first]

    def test_plain_mapping_shares_within_one_batch_only(self, analyzed):
        first, second, _other = _twins()
        memo = {}
        with config.override(**presets.iit4_2023):
            _evaluate_systems([first, second], memo)
        assert analyzed == [first]
        assert memo[second] == memo[first]

    def test_supplied_state_goes_to_the_analyzed_system(self, monkeypatch):
        first, second, _other = _twins()
        received = []

        def recording(self, **kwargs):
            received.append((self, kwargs))
            return type("Result", (), {"phi": 1.25})()

        monkeypatch.setattr(MacroSystem, "sia", recording)
        memo = _PhiMemo()
        _evaluate_systems(
            [first, second], memo, system_states={first: "one", second: "two"}
        )
        assert received == [(first, {"system_state": "one"})]
        assert memo == {first: 1.25, second: 1.25}

    @pytest.mark.parametrize(
        ("threshold", "each_in_parallel"),
        [
            pytest.param(3, True, id="too-few-to-distribute"),
            pytest.param(1, False, id="distributed"),
        ],
    )
    def test_parallel_runs_on_one_level(self, threshold, each_in_parallel, monkeypatch):
        """If the systems are not distributed, the parts of each one can be."""
        first, _second, other = _twins()
        settings = []

        def recording(self, **kwargs):
            settings.append(config.infrastructure.parallel)
            return type("Result", (), {"phi": 1.25})()

        monkeypatch.setattr(MacroSystem, "sia", recording)
        options = {"sequential_threshold": threshold, "chunksize": 1}
        with config.override(
            parallel=True, parallel_backend="thread", parallel_workers=2
        ):
            _evaluate_systems([first, other], _PhiMemo(), options)
        assert settings == [each_in_parallel] * 2

    def test_parallel_dispatch_sends_one_system_per_kernel(self, monkeypatch):
        import pyphi.parallel

        first, second, other = _twins()
        dispatched = []

        def recording_map_reduce(function, items, **kwargs):
            assert function is _evaluate_one
            items = list(items)
            dispatched.append(([system for system, _state in items], kwargs))
            return [function(item) for item in items]

        monkeypatch.setattr(pyphi.parallel, "map_reduce", recording_map_reduce)
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        memo = _PhiMemo()
        with config.override(**presets.iit4_2023):
            reference = [float(s.sia().phi) for s in (first, second, other)]
            with config.override(parallel=True):
                _evaluate_systems([first, second, other], memo, enabled)
                # In another run the twin arrives in a later batch. Its
                # kernel is known by then, and nothing is dispatched.
                later = _PhiMemo()
                _evaluate_systems([other, first], later, enabled)
                _evaluate_systems([second], later, enabled)
        assert [systems for systems, _kwargs in dispatched] == [
            [first, other],
            [other, first],
        ]
        assert dispatched[0][1]["total"] == 2
        assert list(memo) == [first, second, other]
        assert [memo[s] for s in (first, second, other)] == reference
        assert list(later) == [other, first, second]
        assert later[second] == reference[1]


def test_phi_helper_shares_kernels(analyzed):
    substrate = exchangeable_pair()
    memo = _PhiMemo()
    system_cache = {}
    with config.override(**presets.iit4_2023):
        first, phi_first = _phi(substrate, (READS_A,), (PAIR_STATE,), memo, system_cache)
        second, phi_second = _phi(
            substrate, (READS_B,), (PAIR_STATE,), memo, system_cache
        )
    assert analyzed == [first]
    assert first != second
    assert phi_first == phi_second
    assert list(memo) == [first, second]


# (substrate factory, micro history, bounds)
SEARCHES = {
    "exchangeable pair": (exchangeable_pair, PAIR_STATE, SearchBounds()),
    "dancing couples": (lambda: dancing_couples(0.0), SF_STATE, SearchBounds()),
    "example 1": (lambda: Substrate(CG_TPM), (0, 0, 0, 0), SearchBounds()),
    "tie": (tie_substrate, (0, 0, 0), SearchBounds(max_constituents=2)),
    "min": (min_substrate, (0, 0), SearchBounds(mappings="EXHAUSTIVE")),
    "min at grain 2": (
        min_substrate,
        ((0, 0), (0, 0)),
        SearchBounds(max_update_grain=2),
    ),
}


@pytest.mark.parametrize("name", ["exchangeable pair", "dancing couples", "example 1"])
def test_search_analyzes_each_kernel_once(name, analyzed):
    factory, history, bounds = SEARCHES[name]
    with config.override(**presets.iit4_2023):
        result = complexes(factory(), history, bounds=bounds, prune="off")
    evaluated = [record.system for record in result.records]
    kernels = {system._fingerprint for system in evaluated}
    if name == "exchangeable pair":
        # Its twins share a kernel by exact arithmetic. On the other
        # substrates shared kernels depend on how sums happen to round.
        assert len(kernels) < len(evaluated)
    # One analysis per kernel, and one more for each complex's own record.
    assert len(analyzed) == len(kernels) + len(result.complexes)


def _hex(value):
    return None if value is None else float(value).hex()


def _complexes_record(result):
    """Everything a ComplexesResult reports, with floats bit for bit."""
    return (
        [
            (
                c.unit_indices,
                c.macro_units,
                _hex(c.phi),
                c.is_maximal,
                [
                    (
                        e.unit_indices,
                        _hex(e.phi),
                        e.macro_units,
                        _hex(e.ii_ceiling),
                        e.gated,
                    )
                    for e in c.excluded
                ],
            )
            for c in result.complexes
        ],
        [(r.system, _hex(r.phi), _hex(r.ii_ceiling), r.gated) for r in result.records],
        result.ties,
    )


def _units_record(result):
    """Everything an IntrinsicUnitsResult reports, with floats bit for bit."""
    return (
        result.units,
        [
            (
                v.constituents,
                v.background_apportionment,
                v.micro_grain,
                v.verdict.valid,
                v.verdict.reason,
                _hex(v.verdict.phi),
                v.verdict.witness,
                _hex(v.verdict.witness_phi),
                v.verdict.num_competitors,
            )
            for v in result.verdicts
        ],
    )


# The default (None) uses certified pruning under IIT 4.0 (2026).
@pytest.mark.parametrize("prune", ["off", None])
@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_results_identical_with_and_without_sharing(name, preset, prune, monkeypatch):
    factory, history, bounds = SEARCHES[name]

    def run():
        with config.override(**getattr(presets, preset)):
            return (
                _complexes_record(
                    complexes(factory(), history, bounds=bounds, prune=prune)
                ),
                _units_record(
                    intrinsic_units(factory(), history, bounds=bounds, prune=prune)
                ),
            )

    shared = run()
    # A key that equals nothing else: every system is analyzed itself.
    monkeypatch.setattr(search, "_kernel_key", lambda _system: object())
    unshared = run()
    assert shared == unshared
