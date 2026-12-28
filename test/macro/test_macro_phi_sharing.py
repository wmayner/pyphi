"""Tests for how a grain search evaluates systems, once for each set of TPMs."""

import itertools
import threading

import numpy as np
import pytest

from pyphi import config
from pyphi.conf import presets
from pyphi.macro import search
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import _Search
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


def _new_search():
    """A search over the pair that has not evaluated anything yet."""
    return _Search(
        exchangeable_pair(),
        PAIR_STATE,
        SearchBounds(),
        parallel=None,
        prune=None,
        progress=None,
    )


class TestEvaluate:
    def test_one_analysis_per_kernel(self, analyzed):
        first, second, other = _twins()
        with config.override(**presets.iit4_2023):
            reference = [float(s.sia().phi) for s in (first, second, other)]
            analyzed.clear()
            search = _new_search()
            assert search.evaluate([first, second, other, first]) == [
                *reference,
                reference[0],
            ]
            # Only the first system of each kernel was analyzed.
            assert analyzed == [first, other]
            assert search.evaluate([other, second]) == [reference[2], reference[1]]
        assert analyzed == [first, other]

    def test_kernel_reused_across_batches(self, analyzed):
        first, second, _other = _twins()
        with config.override(**presets.iit4_2023):
            search = _new_search()
            assert search.phi(second) is None
            assert search.evaluate([first]) == search.evaluate([second])
        assert analyzed == [first]
        assert search.phi(second) == search.phi(first)

    def test_a_system_in_an_unreachable_state_has_no_phi(self, analyzed):
        with config.override(**presets.iit4_2023):
            assert _new_search().evaluate([None, None]) == [0.0, 0.0]
        assert not analyzed

    def test_states_found_for_the_bound_are_used_again(self, monkeypatch):
        first, second, _other = _twins()
        received = []

        def recording(self, *, system_state):
            received.append((self, system_state))
            return type("Result", (), {"phi": 1.25})()

        monkeypatch.setattr(MacroSystem, "sia", recording)
        with config.override(**presets.iit4_2026):
            search = _new_search()
            search.bound([first, second])
            assert search.evaluate([second, first]) == [1.25, 1.25]
        ((analyzed, state),) = received
        assert analyzed == second
        assert state.cause.state == state.effect.state == (0,)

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

        def recording(self, **_kwargs):
            settings.append(config.infrastructure.parallel)
            return type("Result", (), {"phi": 1.25})()

        monkeypatch.setattr(MacroSystem, "sia", recording)
        with config.override(
            **presets.iit4_2023,
            parallel=True,
            parallel_backend="thread",
            parallel_workers=2,
            parallel_macro_system_evaluation={
                "sequential_threshold": threshold,
                "chunksize": 1,
            },
        ):
            _new_search().evaluate([first, other])
        assert settings == [each_in_parallel] * 2

    @pytest.mark.parametrize("backend", ["local", "thread"])
    def test_workers_receive_one_system_per_kernel(self, backend, monkeypatch):
        systems = _twins()
        dispatched = []
        map_reduce = search.map_reduce

        def recording(function, items, *more_items, **kwargs):
            dispatched.append(items)
            return map_reduce(function, items, *more_items, **kwargs)

        monkeypatch.setattr(search, "map_reduce", recording)
        with config.override(**presets.iit4_2023):
            reference = [float(s.sia().phi) for s in systems]
            with config.override(
                parallel=True,
                parallel_backend=backend,
                parallel_workers=2,
                parallel_macro_system_evaluation={
                    "sequential_threshold": 1,
                    "chunksize": 1,
                },
            ):
                assert _new_search().evaluate(systems) == reference
                assert config.infrastructure.parallel is True
        first, _second, other = systems
        assert dispatched == [[first, other]]

    @pytest.mark.parametrize("step", ["_build", "_certified_ceiling", "_compute_phi"])
    def test_every_step_is_done_by_workers(self, step, monkeypatch):
        function = getattr(search, step)
        threads = set()

        def recording(*args, **kwargs):
            threads.add(threading.get_ident())
            return function(*args, **kwargs)

        monkeypatch.setattr(search, step, recording)
        with config.override(
            **presets.iit4_2026,
            parallel=True,
            parallel_backend="thread",
            parallel_workers=2,
            parallel_macro_system_evaluation={
                "sequential_threshold": 2,
                "chunksize": 1,
            },
        ):
            complexes(Substrate(CG_TPM), (0, 0, 0, 0))
        assert threads - {threading.get_ident()}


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
    # A key that no other system has, so that every system is analyzed itself.
    keys = itertools.count()
    monkeypatch.setattr(
        MacroSystem,
        "_fingerprint",
        property(
            lambda self: self.__dict__.setdefault("_key", b"%d" % next(keys)),
        ),
    )
    unshared = run()
    assert shared == unshared
