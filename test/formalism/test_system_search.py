"""The minimum partition of a system.

The partitions of a small system are evaluated from a table, and those of a larger one
are searched. Both are compared with the general search, which evaluates one partition
at a time and runs if the tables are switched off, and with values worked out by hand.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import math

import numpy as np
import pytest

from pyphi import FactoredTPM
from pyphi import Substrate
from pyphi import System
from pyphi import combinatorics
from pyphi import config
from pyphi.direction import Direction
from pyphi.formalism import iit4
from pyphi.formalism.iit4 import _system_mip
from pyphi.formalism.iit4 import _tables
from pyphi.formalism.iit4 import bounds
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.partition import directed_set_partitions
from test.example_substrates import noisy_copy_ring
from test.formalism.search_results import assert_same_sia
from test.formalism.search_results import assert_same_value
from test.formalism.search_systems import SEED
from test.formalism.search_systems import SYSTEMS
from test.formalism.search_systems import WITH_BACKGROUND
from test.formalism.search_systems import build
from test.formalism.search_systems import first_state
from test.formalism.search_systems import macro_systems
from test.formalism.search_systems import one_stronger_connection
from test.formalism.search_systems import random_substrate
from test.formalism.search_systems import settings

CAUSE, EFFECT = Direction.CAUSE, Direction.EFFECT


@pytest.fixture(params=["tabulated", "searched"])
def method(request, monkeypatch):
    """Use each of the two methods for systems of every size."""
    if request.param == "searched":
        monkeypatch.setattr(_system_mip, "MIN_SEARCHED_UNITS", 1)
    return request.param


def _unexpected(*_args, **_kwargs):
    """Take the place of the general search where it isn't needed."""
    pytest.fail("Every partition is evaluated.")


def _assert_agree(actual, expected, *, same_zero):
    """Compare two analyses, and the lowest signed value if that was asked for."""
    assert_same_sia(actual, expected, same_zero=same_zero)
    if (
        not config.shortcircuit_partitions
        and "SIGNED_NORMALIZED_PHI" in config.system_partition_tie_resolution
    ):
        assert_same_value(actual.signed_normalized_phi, expected.signed_normalized_phi)


def _assert_matches(method, create, **kwargs):
    """Compare one of the methods with the general search."""
    actual = create().sia(**kwargs)
    with _tables.disabled():
        expected = create().sia(**kwargs)
    _assert_agree(actual, expected, same_zero=method == "tabulated")


# ---- against the general search ----


@pytest.mark.parametrize("name", SYSTEMS)
@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("shortcircuit", [True, False])
@pytest.mark.parametrize("total", [False, True])
def test_matches_the_general_search(name, preset, shortcircuit, total, method):
    options = settings(preset, shortcircuit, system_partition_include_total=total)
    with config.override(**options):
        _assert_matches(method, lambda: build(name))


@pytest.mark.parametrize("name", WITH_BACKGROUND)
@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_matches_with_a_background_in_its_current_state(name, preset, method):
    options = settings(preset, False, background_conditioning="CONDITION_CURRENT_STATE")
    with config.override(**options):
        _assert_matches(method, lambda: build(name))


@pytest.mark.parametrize("shortcircuit", [True, False])
@pytest.mark.parametrize(
    "strategy",
    [
        ["NORMALIZED_PHI"],
        ["NORMALIZED_PHI", "NEGATIVE_PHI"],
        ["NORMALIZED_PHI", "PHI"],
        ["NORMALIZED_PHI", "PARTITION_LEX"],
        ["PHI", "PARTITION_LEX"],
        ["SIGNED_NORMALIZED_PHI", "PARTITION_LEX"],
    ],
    ids=str,
)
def test_matches_under_other_rules_for_ties(strategy, shortcircuit, method):
    options = settings(
        "iit4_2023", shortcircuit, system_partition_tie_resolution=strategy
    )
    with config.override(**options):
        for name in ("basic", "binary", "near_tied_rivals"):
            _assert_matches(method, lambda name=name: build(name))


@pytest.mark.parametrize("name", ["binary4", "mixed_233"])
@pytest.mark.parametrize("direction", Direction.both())
def test_matches_in_one_direction(name, direction, method):
    with config.override(**settings("iit4_2026", False)):
        _assert_matches(method, lambda: build(name), directions=[direction])


@pytest.mark.parametrize("grain", ["coarse-grained", "black-boxed"])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_matches_on_a_system_of_macro_units(grain, shortcircuit, method):
    with config.override(**settings("iit4_2026", shortcircuit)):
        _assert_matches(method, lambda: macro_systems()[grain])


@pytest.mark.parametrize("first", ["NORMALIZED_PHI", "PHI"])
def test_matches_if_many_partitions_nearly_tie(first, method):
    substrate, state = noisy_copy_ring(4, 1e-13)
    options = settings(
        "iit4_2023", False, system_partition_tie_resolution=[first, "PARTITION_LEX"]
    )
    with config.override(**options):
        _assert_matches(method, lambda: System(substrate, state))


def test_runner_up_uses_the_configured_precision(method):
    """Two partitions tie as the runner-up at a precision of four decimal places.

    Their normalized φ differs by about 4.7e-5, and the farther one comes first in the
    order that decides between ties.
    """
    substrate = random_substrate(3, (2, 2, 2))
    with config.override(settings("iit4_2023", False), precision=4):
        _assert_matches(method, lambda: System(substrate, (0, 0, 0)))


@pytest.mark.parametrize("general", [False, True])
def test_rules_for_ties_also_choose_the_runner_up(general, method):
    """Several partitions tie as the runner-up, with different φ.

    The rules prefer the one with the largest φ, however the units are numbered.
    """

    def runner_up(order):
        """Analyze the same four noisy gates, with the units in this order."""
        tpm = np.zeros((2,) * 4 + (4,))
        for state in np.ndindex(2, 2, 2, 2):
            a, b, c, d = (state[order.index(unit)] for unit in range(4))
            on = (a ^ b ^ d, b & d, b, a ^ b ^ c ^ d)
            tpm[state] = [0.1 + 0.8 * on[unit] for unit in order]
        system = System(Substrate(tpm), tuple((0, 1, 1, 1)[unit] for unit in order))
        with _tables.disabled() if general else contextlib.nullcontext():
            found = system.sia().runner_up
        severed = found.partition.removed_edges()
        return found, {(order[source], order[target]) for source, target in severed}

    with config.override(**settings("iit4_2023", False)):
        one, severed = runner_up((0, 1, 2, 3))
        other, same = runner_up((0, 2, 1, 3))
    assert one.normalized_phi == pytest.approx(0.139093, abs=1e-6)
    assert one.phi == pytest.approx(8 * one.normalized_phi, rel=1e-12)
    assert other.phi == pytest.approx(one.phi, rel=1e-12)
    assert severed == same


# ---- the search against the table ----


def _noisy_complement(n_units, more_reliable=0.0):
    """Return the network in which φ is as large as possible for its number of units.

    Its state (0, ..., 0) leads to itself, and so does (1, ..., 1). Every other state
    leads to the opposite one. Each unit takes the right state with the same
    probability. Very many partitions then have the same normalized φ.
    ``more_reliable`` is added to the probability of the first unit.
    """
    phi = float(bounds.intrinsic_information_upper_bound(n_units).value)
    full = (1 << n_units) - 1
    following = np.array([0, *(full ^ state for state in range(1, full)), full])
    on = (following[:, None] >> np.arange(n_units) & 1).astype(bool)
    reliability = np.full(n_units, 2.0 ** (-phi / n_units))
    reliability[0] += more_reliable
    return Substrate(np.where(on, reliability, 1.0 - reliability))


def _one_way_bridge():
    """Return two groups of three units, with one connection from the first to the second.

    Each unit is more likely to be ON the more of its inputs are.
    """
    parents = [(0, 2, 3), (0, 1, 4), (1, 2, 5), (2, 3, 5), (3, 4), (4, 5)]
    factors = []
    for inputs in parents:
        n_on = np.indices((2,) * len(inputs)).sum(axis=0)
        p_on = 0.05 + 0.85 * n_on / len(inputs)
        factors.append(np.stack([1.0 - p_on, p_on], axis=-1))
    return Substrate.from_factors(factors, parents=parents)


def _assert_search_matches_table(substrate, monkeypatch):
    state = first_state(substrate)
    monkeypatch.setattr(_system_mip, "MIN_SEARCHED_UNITS", 8)
    expected = System(substrate, state).sia()
    monkeypatch.setattr(_system_mip, "MIN_SEARCHED_UNITS", 1)
    actual = System(substrate, state).sia()
    _assert_agree(actual, expected, same_zero=False)
    return actual


@pytest.mark.parametrize("shortcircuit", [True, False])
@pytest.mark.parametrize(
    "alphabet_sizes",
    [(2,) * 5, (2,) * 6, (2,) * 7, (2, 3, 2, 3, 2), (4, 2, 3, 2)],
    ids=str,
)
def test_search_matches_the_table(alphabet_sizes, shortcircuit, monkeypatch):
    with config.override(**settings("iit4_2026", shortcircuit)):
        for density in (0.3, 0.6, 1.0):
            seed = SEED + len(alphabet_sizes)
            substrate = random_substrate(seed, alphabet_sizes, density)
            _assert_search_matches_table(substrate, monkeypatch)


@pytest.mark.parametrize("total", [False, True])
@pytest.mark.parametrize("more_reliable", [0.0, 2.0**-34])
@pytest.mark.parametrize("n_units", [5, 6])
def test_search_matches_the_table_if_very_many_partitions_tie(
    n_units, more_reliable, total, monkeypatch
):
    options = settings("iit4_2023", False, system_partition_include_total=total)
    with config.override(**options):
        substrate = _noisy_complement(n_units, more_reliable)
        _assert_search_matches_table(substrate, monkeypatch)


def test_search_finds_a_cut_in_one_direction(monkeypatch):
    with config.override(**settings("iit4_2023", False)):
        sia = _assert_search_matches_table(_one_way_bridge(), monkeypatch)
    # Only the connections from the first group to the second are severed.
    assert sia.partition.num_connections_cut() == 9


def test_search_finds_the_lowest_value_if_zero_is_rounded_up(monkeypatch):
    """φ is negative over some partitions of this ring, and exactly zero over others.

    The search comes to partitions with φ = 0 first. Summed in floats, their φ is
    about 1e-17.
    """
    rows = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7], [0.2, 0.7, 0.1]])
    # The next state of a unit depends on the unit before it and on its own state.
    table = rows[[[0, 1, 2], [2, 1, 2], [2, 1, 0]]]
    ring = Substrate.from_factors([table] * 5, [((i - 1) % 5, i) for i in range(5)])
    monkeypatch.setattr(_system_mip, "MIN_SEARCHED_UNITS", 1)
    with config.override(**settings("iit4_2023", False)):
        found = System(ring, (0, 0, 2, 0, 1)).sia()
        with _tables.disabled():
            expected = System(ring, (0, 0, 2, 0, 1)).sia()
    assert found.phi == expected.phi == 0
    assert expected.signed_normalized_phi < -0.01
    assert_same_value(found.signed_normalized_phi, expected.signed_normalized_phi)


# ---- systems too large for the table ----


@pytest.mark.parametrize("n_units", [9, 14])
def test_largest_possible_phi(n_units):
    """The minimum partition severs every connection between different units.

    The next one leaves one of them. If a unit loses k of its n inputs, its factor falls
    from the reliability a to 1 - a + (2a - 1)/2ᵏ.
    """
    substrate = _noisy_complement(n_units)
    with config.override(**settings("iit4_2026", False)):
        sia = System(substrate, (0,) * n_units).sia()
    phi = float(bounds.intrinsic_information_upper_bound(n_units).value)
    assert sia.phi == pytest.approx(phi, abs=1e-12)
    assert len(sia.ties) == 1
    assert sia.partition_margin == 0
    severed = set(sia.partition.removed_edges())
    assert severed == set(itertools.permutations(range(n_units), 2))
    assert severed - set(sia.runner_up.partition.removed_edges()) == {(0, 1)}

    a = 2.0 ** (-phi / n_units)

    def term(n_severed):
        partitioned = 1.0 - a + (2.0 * a - 1.0) / 2.0**n_severed
        return a**n_units * math.log2(a / partitioned)

    others = n_units - 1
    expected = (others * term(others) + term(others - 1)) / (n_units * others - 1)
    assert sia.runner_up.normalized_phi == pytest.approx(expected, abs=1e-13)


def _reducible_ring(n_units):
    """Return a ring in which no unit has an effect while it is OFF.

    A unit that is OFF is next ON with probability 0.1. If it is ON, this depends on the
    unit before it.
    """
    factors, cm = [], np.zeros((n_units, n_units), dtype=int)
    for unit in range(n_units):
        before = (unit - 1) % n_units
        cm[[before, unit], unit] = 1
        shape = [1] * n_units
        shape[before] = shape[unit] = 2
        p_on = np.array([[0.1, 0.1], [0.6, 0.9]])
        p_on = (p_on if unit < before else p_on.T).reshape(shape)
        factors.append(np.stack([1.0 - p_on, p_on], axis=-1))
    return Substrate(FactoredTPM(factors=factors), cm=cm)


@pytest.mark.parametrize("n_units", [11, 17])
def test_reducible_ring(n_units, monkeypatch):
    monkeypatch.setattr(iit4, "search_partitions", _unexpected)
    with config.override(**settings("iit4_2026", True)):
        sia = System(_reducible_ring(n_units), (0,) * n_units).sia()
    assert sia.phi == 0
    assert sia.effect.phi == 0
    assert sia.partition.num_connections_cut() > 0


# ---- too many ties ----


def _with_a_short_list(substrate, state, limit, monkeypatch):
    """Analyze a system with a search that lists few of many ties, and with the table."""
    monkeypatch.setattr(iit4, "search_partitions", _unexpected)
    expected = System(substrate, state).sia()
    monkeypatch.setattr(_system_mip, "MIN_SEARCHED_UNITS", 1)
    search = functools.partial(_system_mip.minimum_partitions, limit=limit)
    monkeypatch.setattr(_system_mip, "minimum_partitions", search)
    return System(substrate, state).sia(), expected


def _partitions(sia):
    return {tie.partition for tie in sia.ties}


@pytest.mark.parametrize(
    "substrate",
    [_noisy_complement(6), one_stronger_connection(6, self_connected=False)],
    ids=["all partitions tie", "those that spare one connection tie"],
)
def test_minimum_is_known_even_if_too_many_partitions_tie(substrate, monkeypatch):
    """Among partitions that tie, the one that severs the most has the largest φ."""
    with config.override(**settings("iit4_2026", False)):
        actual, expected = _with_a_short_list(substrate, (0,) * 6, 20, monkeypatch)
    assert actual.partition == expected.partition
    assert actual.signed_phi == expected.signed_phi
    assert actual.partition_margin == expected.partition_margin == 0
    assert expected.runner_up is not None
    assert actual.runner_up is None


def test_minimum_among_millions_of_ties(monkeypatch):
    """φ is a sum of equal terms for all severed connections but the stronger one.

    So all partitions that spare this connection have the same normalized φ, and φ is
    the largest over the one that severs every other connection. A severed input that is
    OFF is replaced by noise, which leaves 3/4 of the probability of staying OFF.
    """

    monkeypatch.setattr(iit4, "search_partitions", _unexpected)
    n = 9
    substrate = one_stronger_connection(n, self_connected=False)
    with config.override(**settings("iit4_2023", False)):
        sia = System(substrate, (0,) * n).sia()
    severed = set(itertools.permutations(range(n), 2)) - {(0, 1)}
    assert set(sia.partition.removed_edges()) == severed
    # The probability of the cause state, given the state of the system.
    selectivity = 1 / ((1 + 2.0**-n) * (1 + 2.0 ** (1 - n)) ** (n - 1))
    assert sia.phi == pytest.approx(
        selectivity * len(severed) * math.log2(4 / 3), abs=1e-12
    )
    assert sia.partition_margin == 0


def test_phi_is_known_even_if_too_many_partitions_have_it(monkeypatch):
    """All 15 divisions of six identical units into pairs tie, and have the same φ."""
    n_units, n_on = 6, np.indices((2,) * 6).sum(axis=0)
    p_on = np.array([0.1, 0.3, 0.1, 0.02, 0.8, 0.3, 0.9])[n_on]
    substrate = Substrate.from_factors(
        [np.stack([1 - p_on, p_on], axis=-1)] * n_units,
        [tuple(range(n_units))] * n_units,
    )
    rules = ["NORMALIZED_PHI", "NEGATIVE_PHI"]
    with config.override(
        **settings("iit4_2023", False, system_partition_tie_resolution=rules)
    ):
        actual, expected = _with_a_short_list(substrate, (1,) * n_units, 5, monkeypatch)
    assert len(expected.ties) == 15
    assert len(actual.ties) > 5
    assert _partitions(actual) <= _partitions(expected)
    assert_same_value(actual.phi, expected.phi)
    assert actual.partition_margin == 0


@pytest.mark.parametrize(
    "rules",
    [
        ["NORMALIZED_PHI"],
        ["NORMALIZED_PHI", "PHI"],
        ["NORMALIZED_PHI", "NEGATIVE_PHI"],
        ["NORMALIZED_PHI", "PARTITION_LEX"],
    ],
    ids=str,
)
def test_other_rules_if_too_many_partitions_tie(rules, monkeypatch):
    """φ is that of all partitions that tie if the rules compare it."""
    with config.override(
        **settings("iit4_2023", False, system_partition_tie_resolution=rules)
    ):
        actual, expected = _with_a_short_list(
            _noisy_complement(4), (0,) * 4, 5, monkeypatch
        )
    assert_same_value(actual.normalized_phi, expected.normalized_phi)
    assert actual.partition_margin == expected.partition_margin == 0
    if {"PHI", "NEGATIVE_PHI"} & set(rules):
        assert_same_value(actual.phi, expected.phi)
        assert _partitions(actual) <= _partitions(expected)


# ---- probabilities that are too small for a float ----


@pytest.mark.parametrize("exponent", [511, 700, 1074])
def test_very_small_probabilities(exponent, method):
    """Severing one input of a unit halves its factor, however small it is.

    Each of two units is ON with probability 2⁻ᵏ if both were ON, and never otherwise.
    So normalized φ is 1 over every partition, and φ is 2 if both units lose an input.
    """
    tpm = np.zeros((4, 2))
    tpm[-1] = 2.0**-exponent
    with config.override(**settings("iit4_2023", False)):
        system = System(Substrate(tpm), (1, 1))
        states = {CAUSE: (1, 1)}
        found = _system_mip.minimum_partition(system, states)
        assert (found.signed_phi, found.signed_normalized_phi) == (2.0, 1.0)
        assert found.margin == 0.0
        _assert_matches(
            method, lambda: System(Substrate(tpm), (1, 1)), directions=[CAUSE]
        )


def test_probabilities_that_differ_too_much():
    """A unit's factors range from one to less than the smallest float.

    With all connections severed each factor falls from 1 to 2⁻¹⁰⁷⁴/4.
    """
    tpm = np.zeros((4, 2))
    tpm[0, 0] = tpm[1, 1] = 1.0
    tpm[-1] = 2.0**-1074
    options = settings("iit4_2023", True, system_partition_include_total=True)
    with config.override(**options):
        system = System(Substrate(tpm), (1, 1))
        sia = system.sia(directions=[CAUSE])
    assert sia.cause.signed_phi == 2 * (2 - 1074)


# ---- the partitions ----


@pytest.mark.parametrize("n_units", range(1, 7))
def test_table_is_pyphis_enumeration(n_units):
    """The table holds PyPhi's partitions in its order, the total one first.

    The same partitions and the same order can be read from the rows.
    """
    units = tuple(range(n_units))
    options = settings("iit4_2026", True, system_partition_include_total=True)
    with config.override(**options):
        expected = list(directed_set_partitions(units))
        system = System(random_substrate(SEED, (2,) * n_units), (0,) * n_units)
    table = _system_mip.partition_table(n_units)
    count = combinatorics.directed_set_partition_count(n_units, include_total=True)
    assert len(table) == len(expected) == count
    specified = _system_mip.SpecifiedSystem(system, {})
    places = []
    for kept, partition in zip(table.tolist(), expected, strict=True):
        severed = partition.cut_matrix(n_units)
        assert kept == [
            sum(1 << source for source in units if not severed[source, target])
            for target in units
        ]
        places.append(specified.place(kept))
        assert specified.partition(kept) == partition
    assert places == sorted(places)
    assert len(set(places)) == len(places)


# ---- when the methods are used ----


@pytest.mark.parametrize("first", ["NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI"])
def test_choice_of_method(first):
    with config.override(
        **settings("iit4_2026", True, system_partition_tie_resolution=first)
    ):
        methods = {n: _system_mip.solver(n) for n in (1, 7, 8, 20, 21)}
    assert methods == {
        1: "tabulated",
        7: "tabulated",
        8: "searched",
        20: "searched",
        21: "enumerated",
    }


def test_choice_of_method_without_normalization():
    with config.override(
        **settings("iit4_2026", True, system_partition_tie_resolution="PHI")
    ):
        assert _system_mip.solver(8) == "tabulated"
        assert _system_mip.solver(9) == "enumerated"


def test_general_search_runs_for_other_measures_and_schemes():
    measure = generalized_intrinsic_difference
    with config.override(**settings("iit4_2026", True)):
        assert _system_mip.solver(2, "DIRECTED_SET_PARTITION", measure) == "tabulated"
        for scheme, other in [
            ("DIRECTED_SET_PARTITION", lambda *_args: None),
            ("TEMPORAL_DIRECTED_BI", measure),
        ]:
            assert _system_mip.solver(2, scheme, other) == "enumerated"
        with _tables.disabled():
            assert _system_mip.solver(2) == "enumerated"


@pytest.mark.parametrize("general", [False, True])
def test_only_results_are_evaluated_and_annotated(general, method, monkeypatch):
    """The general evaluation checks the minimum partitions of a faster search.

    How a result was computed is recorded only for the partitions that are reported.
    """
    calls = {"evaluate_partition": 0, "_attach_provenance": 0}
    for name in calls:
        original = getattr(iit4, name)

        def counting(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(iit4, name, counting)
    n_partitions = combinatorics.directed_set_partition_count(4)
    with config.override(**settings("iit4_2023", False)):
        if general:
            with _tables.disabled():
                sia = build("binary4").sia()
            assert calls["evaluate_partition"] >= n_partitions
        else:
            sia = build("binary4").sia()
            assert 0 < calls["evaluate_partition"] < 5
    assert 0 < calls["_attach_provenance"] < 10
    for tie in sia.ties:
        assert tie.provenance is not None
        assert tie.config is not None
