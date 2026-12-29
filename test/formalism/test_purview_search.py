"""The cause and the effect of a mechanism, found by the search over purviews.

The search leaves out purviews that can't win and returns the same result as an
evaluation of every purview. In some tests every purview is evaluated by the general
search, which also evaluates every partition. In larger systems only the partitions are
searched, which ``test_mechanism_search`` checks.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import analyze
from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi.conf import presets
from pyphi.formalism import _queries
from pyphi.formalism.iit4 import _dependence
from pyphi.formalism.iit4 import _mechanism_mip
from pyphi.formalism.iit4 import _purview_search
from pyphi.formalism.iit4 import _tables
from pyphi.macro import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.utils import powerset
from test.conftest import IIT_4_CONFIG
from test.formalism.search_results import assert_same_margin
from test.formalism.search_results import assert_same_mice
from test.formalism.search_systems import SEED
from test.formalism.search_systems import build
from test.formalism.search_systems import first_state
from test.formalism.search_systems import random_substrate
from test.formalism.search_systems import settings
from test.formalism.test_dependence import rule_substrate
from test.formalism.test_dependence import xor_ring

CAUSE, EFFECT = Direction.CAUSE, Direction.EFFECT
QUIET = {"parallel": False, "progress_bars": False}
IDLE = np.full((2, 2), 0.5)


def sides(system):
    """Return every direction and mechanism of a system."""
    mechanisms = powerset(system.unit_indices, nonempty=True)
    return list(itertools.product(Direction.both(), mechanisms))


def evaluate_every_purview(patch):
    """Turn off the search over purviews, but not that over partitions."""
    patch.setattr(_purview_search, "applies", lambda: False)


def assert_finds_the_best(monkeypatch, build_system, *side, purviews=None):
    """Compare the search with evaluations of every purview, and return the result."""
    found = build_system().find_mice(*side, purviews=purviews)
    with monkeypatch.context() as patch:
        evaluate_every_purview(patch)
        expected = build_system().find_mice(*side, purviews=purviews)
    assert_same_mice(found, expected)
    with _tables.disabled():
        expected = build_system().find_mice(*side, purviews=purviews)
    assert_same_mice(found, expected, same_zero=False)
    return found


# ---- against an evaluation of every purview ----


@pytest.mark.parametrize(
    "name",
    [
        "basic",
        "rule110",
        "binary",
        "binary4",
        "near_tied_rivals",
        "mixed_233",
        "binary_with_background",
        "mixed_with_background",
    ],
)
@pytest.mark.parametrize("rule", ["PHI", ["PHI", "PURVIEW_SIZE"], "NORMALIZED_PHI"])
def test_matches_the_general_search(name, rule):
    options = settings("iit4_2026", True, purview_tie_resolution=rule)
    with config.override(**options):
        system, reference = build(name), build(name)
        found = [system.find_mice(*side) for side in sides(system)]
        with _tables.disabled():
            expected = [reference.find_mice(*side) for side in sides(system)]
    for one, other in zip(found, expected, strict=True):
        assert_same_mice(one, other, same_zero=False)
    assert sum(one.phi > 0 for one in found) >= 4


@pytest.mark.parametrize(
    "options",
    [
        {"mechanism_partition_tie_resolution": ("PHI", "PARTITION_LEX")},
        {"shortcircuit_partitions": False},
        {"precision": 6},
        {"purview_state_tie_resolution": "PARTITION_LEX"},
        {"purview_state_tie_resolution": "NORMALIZED_PHI"},
        {"purview_tie_resolution": ("PHI", "NEGATIVE_PURVIEW_SIZE")},
        {"purview_tie_resolution": ("NORMALIZED_PHI",)},
        {"specification_measure": "INTRINSIC_INFORMATION"},
    ],
    ids=lambda options: "-".join(map(str, next(iter(options.items())))),
)
def test_matches_under_other_options(options):
    substrate = rule_substrate(44, (2, 2, 2, 2))
    with IIT_4_CONFIG, config.override(**QUIET, **options):
        system, reference = (System(substrate, (0,) * 4) for _ in range(2))
        for side in sides(system):
            found = system.find_mice(*side)
            with _tables.disabled():
                expected = reference.find_mice(*side)
            assert_same_mice(found, expected, same_zero=False)


def _macro_system():
    grain = MacroUnit((3, 4), 1, coarse_grain(2, on_counts={2}))
    units = (micro_unit(0), micro_unit(1), micro_unit(2), grain)
    return MacroSystem.from_micro(xor_ring(5), units, ((0,) * 5,))


def _macro_systems_of_pairs():
    substrate = random_substrate(SEED + 7, (2,) * 6, 0.7)
    state = first_state(substrate)
    pairs = (0, 1), (2, 3), (4, 5)
    grains = tuple(MacroUnit(pair, 1, coarse_grain(2, {1, 2})) for pair in pairs)
    boxes = tuple(MacroUnit(pair, 2, blackbox(2, 2, (0,))) for pair in pairs)
    return (
        MacroSystem.from_micro(substrate, grains, (state,)),
        MacroSystem.from_micro(substrate, boxes, (state, state)),
    )


LARGER_SYSTEMS = {
    "binary": lambda: System(rule_substrate(44, (2,) * 4), (0,) * 4),
    "nonbinary": lambda: System(rule_substrate(55, (3, 2, 3)), (0, 0, 0)),
    "background": lambda: System(
        rule_substrate(44, (2,) * 5), (0,) * 5, subset=(0, 1, 3, 4)
    ),
    "random": lambda: System(random_substrate(SEED, (2,) * 5, 0.6), (0,) * 5),
    "fig6d": examples.iit4_2023_fig6d_system,
    "xor-ring": lambda: System(xor_ring(6), (0,) * 6),
    "macro": _macro_system,
    "coarse-grained": lambda: _macro_systems_of_pairs()[0],
    "black-boxed": lambda: _macro_systems_of_pairs()[1],
}


@pytest.mark.parametrize(
    ("name", "preset"),
    [(name, "iit4_2026") for name in LARGER_SYSTEMS]
    + [(name, "iit4_2023") for name in ("binary", "nonbinary", "background", "macro")],
)
def test_distinctions_match(name, preset, monkeypatch):
    with config.override(getattr(presets, preset), **QUIET):
        found = LARGER_SYSTEMS[name]().ces().distinctions
        with monkeypatch.context() as patch:
            evaluate_every_purview(patch)
            expected = LARGER_SYSTEMS[name]().ces().distinctions
    assert len(found) == len(expected) > 0
    for one, other in zip(found, expected, strict=True):
        assert (one.mechanism, one.phi) == (other.mechanism, other.phi)
        assert_same_mice(one.cause, other.cause)
        assert_same_mice(one.effect, other.effect)


@pytest.mark.parametrize(
    "purviews",
    [
        # Unit 0 isn't linked with the mechanism, and purview (1,) is missing.
        [(0, 1), (1, 2), (0, 1, 2)],
        [(1,), (1,), (0, 1), (0, 1), (0, 1, 2)],
    ],
    ids=["without-linked-units", "duplicates"],
)
def test_explicit_purviews(purviews, monkeypatch):
    with IIT_4_CONFIG, config.override(**QUIET):
        assert_finds_the_best(
            monkeypatch,
            lambda: System(xor_ring(5), (0,) * 5),
            EFFECT,
            (0, 1, 2),
            purviews=purviews,
        )


def test_units_without_inputs(monkeypatch):
    """Units without inputs have a probability that depends on nothing."""
    follower = np.array([[0.9, 0.1], [0.1, 0.9]])
    substrate = Substrate.from_factors(
        [IDLE, follower, np.array([0.7, 0.3]), np.array([0.6, 0.4])],
        parents=[(0,), (0,), (), ()],
    )
    purviews = [(1,), (1, 2), (1, 3), (1, 2, 3)]
    with IIT_4_CONFIG, config.override(**QUIET):
        found = assert_finds_the_best(
            monkeypatch,
            lambda: System(substrate, (0,) * 4),
            EFFECT,
            (0,),
            purviews=purviews,
        )
    assert found.purview == (1,)
    # The most probable state of unit 2 has probability 0.7.
    assert found.purview_margin == pytest.approx(0.3 * found.phi)


def test_reducible_mechanism(monkeypatch):
    """At (0, 0), a noisy AND loses nothing if one of its inputs is severed."""
    gate = np.array([[[0.9, 0.1], [0.9, 0.1]], [[0.9, 0.1], [0.1, 0.9]]])
    other = np.full((2, 2, 2), 0.5)
    substrate = Substrate.from_factors(
        [IDLE, IDLE, gate, other, other],
        parents=[(0,), (1,), (0, 1), (0, 1), (0, 1)],
    )
    with IIT_4_CONFIG, config.override(**QUIET):
        found = assert_finds_the_best(
            monkeypatch, lambda: System(substrate, (0,) * 5), EFFECT, (0, 1)
        )
    assert found.phi == 0
    assert len(found.purview_ties) == 1


def test_progress_bar():
    with IIT_4_CONFIG, config.override(progress_bars=True, parallel=False):
        system = System(xor_ring(5), (0,) * 5)
        found = system.find_mice(EFFECT, (0, 1, 2))
    assert found.purview == (1,)
    assert found.phi > 0


# ---- what is left out ----


@pytest.mark.parametrize("name", ["binary4", "mixed_233", "binary_with_background"])
def test_complete_cut_bounds_phi(name):
    with config.override(**settings("iit4_2026", False)):
        system = build(name)
        purviews = tuple(powerset(system.unit_indices, nonempty=True))
        for direction, mechanism in sides(system):
            candidates = _purview_search._candidates(
                system, direction, mechanism, purviews, generalized_intrinsic_difference
            )
            for candidate in candidates:
                phi = system.find_mip(direction, mechanism, candidate.purview).phi
                assert phi <= candidate.bound + 1e-13


@pytest.mark.parametrize(
    "rule",
    [("NORMALIZED_PHI", "NEGATIVE_PHI"), ("PHI", "PARTITION_LEX")],
    ids=["normalized", "phi"],
)
def test_phi_over_the_linked_units_bounds_phi(rule):
    """Units that aren't linked with a mechanism only scale φ by their probability.

    Let F be those units of a purview Z, Z₀ the others, and z = (z₀, z_F) a state. Then
    φ over the minimum partition of Z in state z is at most that of Z₀ in state z₀, times
    the selectivity of z divided by that of z₀.
    """
    rng = np.random.default_rng(101)
    checked = 0
    for sizes, subset in [
        ((2, 2, 2, 2), None),
        ((2, 3, 2, 2), None),
        ((2, 2, 2, 2, 2), (0, 1, 2, 3)),
    ]:
        substrate = rule_substrate(int(rng.integers(1000)), sizes)
        state = tuple(int(rng.integers(size)) for size in sizes)
        with (
            IIT_4_CONFIG,
            config.override(**QUIET, mechanism_partition_tie_resolution=rule),
        ):
            system = System(substrate, state, subset=subset)
            purviews = tuple(powerset(system.unit_indices, nonempty=True))
            for direction, mechanism in sides(system):
                linked = _dependence.linked_positions(
                    system, direction, mechanism, purviews
                )
                for purview, positions in zip(purviews, linked, strict=True):
                    whole = system.find_mip(direction, mechanism, purview)
                    if whole.phi == 0 or len(positions) == len(purview):
                        continue
                    checked += 1
                    core = tuple(purview[i] for i in positions)
                    specified = system.intrinsic_specification(
                        direction,
                        mechanism,
                        core,
                        specification_measure=generalized_intrinsic_difference,
                    )
                    state_of_core = tuple(
                        whole.specified_state.state[i] for i in positions
                    )
                    part = system.find_mip(
                        direction,
                        mechanism,
                        core,
                        state=replace(specified, state=state_of_core),
                    )
                    scale = whole.selectivity / part.selectivity
                    assert whole.phi <= scale * part.phi + 1e-13
    assert checked > 50


def test_the_bound_holds_for_the_most_probable_state(monkeypatch):
    """Only one of two tied states has φ, and it is twice as probable as the other.

    The first two states of a target have the same intrinsic information, 1/2 · 1/2 and
    1/4 · 1. The probability of the second one doesn't depend on unit 1, so severing that
    unit loses nothing. Unit 4 isn't linked and is nearly always in one state, so it
    doesn't change φ.
    """
    p = math.sqrt(2) - 1
    target = np.array(
        [
            [[0.5, 0.25, 0.25], [0.25, 0.25, 0.5]],
            [[0.25, 0, 0.75], [p, 0, 1 - p]],
        ]
    )
    substrate = Substrate.from_factors(
        [IDLE, IDLE, target, target, _hidden_link(1 - 1e-14, 1e-14), IDLE],
        parents=[(0,), (1,), (0, 1), (0, 1), (0, 5), (5,)],
    )
    purviews = [(2,), (3,), (2, 4)]
    with IIT_4_CONFIG, config.override(**QUIET):
        found = assert_finds_the_best(
            monkeypatch,
            lambda: System(substrate, (0,) * 6),
            EFFECT,
            (0, 1),
            purviews=purviews,
        )
    assert [tie.purview for tie in found.purview_ties] == purviews
    assert [tie.phi for tie in found.state_ties] == pytest.approx([0.25])


@pytest.mark.parametrize(
    ("direction", "mechanism", "largest"),
    [(EFFECT, (0, 1, 2), 2), (CAUSE, (0, 1, 2, 3, 4), 8)],
)
def test_purviews_with_unlinked_units_are_left_out(
    direction, mechanism, largest, monkeypatch
):
    """In a ring, only purviews with at most one unlinked unit can matter."""

    def ring():
        return System(xor_ring(10), (0,) * 10)

    evaluated = []
    minimum_partition = _mechanism_mip.minimum_partition

    def record(*args, **kwargs):
        evaluated.append(args[3])
        return minimum_partition(*args, **kwargs)

    with IIT_4_CONFIG, config.override(**QUIET):
        with monkeypatch.context() as patch:
            patch.setattr(_mechanism_mip, "minimum_partition", record)
            found = ring().find_mice(direction, mechanism)
        assert max(map(len, evaluated)) <= largest
        with monkeypatch.context() as patch:
            evaluate_every_purview(patch)
            expected = ring().find_mice(direction, mechanism)
    assert_same_mice(found, expected)


@pytest.mark.parametrize("direction", Direction.both())
def test_specified_states_match(direction):
    """The states of many purviews at once are those of one purview at a time."""
    for name in ("binary4", "uniform_k3", "mixed_233", "binary_with_background"):
        with config.override(**settings("iit4_2026", True)):
            system = build(name)
            purviews = tuple(powerset(system.unit_indices, nonempty=True))
            for mechanism in purviews:
                found = _purview_search._specified_states(
                    system,
                    direction,
                    mechanism,
                    purviews,
                    generalized_intrinsic_difference,
                )
                for purview, states in zip(purviews, found, strict=True):
                    expected = system.intrinsic_specification(
                        direction,
                        mechanism,
                        purview,
                        specification_measure=generalized_intrinsic_difference,
                    )
                    objects = states.objects(system.unit_labels)
                    assert len(objects) == len(states) == len(expected.ties)
                    assert list(states) == [one.state for one in objects]
                    for one, other in zip(objects, expected.ties, strict=True):
                        assert one == other
                        assert one.runner_up_state == other.runner_up_state
                        assert one.runner_up_intrinsic_specification == pytest.approx(
                            other.runner_up_intrinsic_specification, rel=1e-13
                        )


def test_tied_states_share_one_tuple():
    """Each of 256 states refers to the same tuple of all of them."""
    with IIT_4_CONFIG:
        system = System(Substrate(np.full((256, 8), 0.5)), (0,) * 8)
        specified = system.intrinsic_specification(
            CAUSE,
            (0,),
            tuple(range(8)),
            specification_measure=generalized_intrinsic_difference,
        )
    assert len(specified.ties) == 256
    assert all(tie.ties is specified.ties for tie in specified.ties)
    assert specified.runner_up_state == (1,) + (0,) * 7


# ---- states that tie ----


def _bisect(is_below, low, high):
    """Return the largest number, to rounding, for which a condition holds."""
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if is_below(middle) else (low, middle)
    return low


def _hidden_link(p, change):
    """Return a factor whose input 0 matters only through its other input.

    Averaged over the other input, the first state has probability p.
    """
    more = [p + change, 1 - (p + change)]
    less = [p - change, 1 - (p - change)]
    return np.array([[more, less], [less, more]])


def test_a_larger_purview_wins_through_a_tied_state(monkeypatch):
    """Among tied states, normalized φ can prefer one with a smaller φ.

    A unit that isn't linked with the mechanism changes the preference. The purview then
    has a larger φ than without that unit.
    """

    def information(p, q):
        return p * math.log2(p / ((p + q + 14 * 0.001) / 16))

    second = information(0.45, 0.45)
    p = _bisect(lambda x: information(x, 0.07) < second, 0.10, 0.54)
    target = np.zeros((2, 2, 2, 2, 3))
    for state in itertools.product((0, 1), repeat=4):
        first = {(0, 0, 0, 0): p, (0, 0, 0, 1): 0.07}.get(state, 0.001)
        other = 0.45 if state in ((0, 0, 0, 0), (0, 0, 1, 1)) else 0.001
        target[state] = [first, other, 1 - first - other]
    hidden = _hidden_link(0.99, 0.01)
    substrate = Substrate.from_factors(
        [IDLE] * 4 + [target, hidden, hidden, IDLE],
        parents=[(0,), (1,), (2,), (3,), (0, 1, 2, 3), (0, 7), (0, 7), (7,)],
    )

    def build_system():
        return System(substrate, (0,) * 8)

    options = {"purview_state_tie_resolution": "NORMALIZED_PHI"}
    with IIT_4_CONFIG, config.override(**QUIET, **options):
        mechanism = (0, 1, 2, 3)
        smaller = build_system().find_mip(EFFECT, mechanism, (4,))
        larger = build_system().find_mip(EFFECT, mechanism, (4, 5))
        assert larger.phi > smaller.phi + 0.1
        found = assert_finds_the_best(
            monkeypatch,
            build_system,
            EFFECT,
            mechanism,
            purviews=[(4,), (4, 5), (4, 6)],
        )
    assert found.purview == (4, 5)
    assert found.phi == larger.phi


def _nearly_tied_effect():
    """Two effect states of units 2 and 3 differ by 1.5 · 10⁻¹³."""
    target = 0.2025 * math.log2(0.2025 / 0.0625) - 1.5e-13

    def information(p):
        return p * p * math.log2(p * p / ((p * p + 3 * 0.05**2) / 4))

    p = _bisect(lambda x: information(x) < target, 0.1, 0.54)
    factors = np.zeros((2, 2, 2, 3))
    for inputs in itertools.product((0, 1), repeat=2):
        for unit in (0, 1):
            first = 0.05 if inputs[unit] else 0.45
            second = 0.05 if any(inputs) else p
            factors[(unit, *inputs)] = [first, second, 1 - first - second]
    hidden = _hidden_link(0.5, 0.25)
    substrate = Substrate.from_factors(
        [IDLE, IDLE, *factors, hidden, hidden, IDLE],
        parents=[(0,), (1,), (0, 1), (0, 1), (0, 6), (0, 6), (6,)],
    )
    return System(substrate, (0,) * 7)


def _nearly_tied_cause():
    """Two cause states of units 2 and 3 differ by 1.5 · 10⁻¹³."""

    def likelihoods(p):
        first = np.full((3, 3), 0.05)
        first[0] = 0.45
        first[1, 1] = p
        return first, first.T

    def difference(p):
        forward = math.prod(likelihoods(p))
        selectivity = forward / forward.sum()
        information = selectivity * np.log2(selectivity * 9)
        return information[0, 0] - information[1, 1]

    p = _bisect(lambda x: difference(x) > 1.5e-13, 0.449999999, 0.45)
    # The parity of units 4, 5 and 6 changes both by 1/32. Averaged over unit 6, which
    # isn't in the purview, units 4 and 5 have no influence.
    parity = np.indices((2, 2, 2)).sum(axis=0) % 2
    change = np.where(parity, -1 / 32, 1 / 32)
    factors = []
    for table in likelihoods(p):
        shifted = table[..., None, None, None] + change
        factors.append(np.stack([shifted, 1 - shifted], axis=-1))
    third = np.full((3, 3), 1 / 3)
    substrate = Substrate.from_factors(
        [*factors, third, third, IDLE, IDLE, IDLE],
        parents=[(2, 3, 4, 5, 6)] * 2 + [(2,), (3,), (4,), (5,), (6,)],
    )
    return System(substrate, (0,) * 7)


@pytest.mark.parametrize(
    ("direction", "build_system"),
    [(EFFECT, _nearly_tied_effect), (CAUSE, _nearly_tied_cause)],
)
def test_states_that_tie_only_in_the_larger_purview(
    direction, build_system, monkeypatch
):
    """Half as large, the difference between two states is within the precision.

    Over units 2 and 3 the one with the larger intrinsic specification has φ = 0. With an
    unlinked unit of probability 1/2, both count, and the other one has φ > 0.
    """
    with IIT_4_CONFIG, config.override(**QUIET):
        assert build_system().find_mip(direction, (0, 1), (2, 3)).phi == 0
        assert build_system().find_mip(direction, (0, 1), (2, 3, 4)).phi > 0.1
        found = assert_finds_the_best(
            monkeypatch,
            build_system,
            direction,
            (0, 1),
            purviews=[(2, 3), (2, 3, 4), (2, 3, 5), (2, 3, 4, 5)],
        )
    assert found.purview == (2, 3, 4)
    assert found.phi > 0.1


def test_another_measure_of_specification(monkeypatch):
    """With intrinsic information, an unlinked unit can change the specified state."""
    target = np.array(
        [
            [[0.90, 0.095, 0.005], [0.10, 0.001, 0.899]],
            [[0.10, 0.001, 0.899], [0.10, 0.001, 0.899]],
        ]
    )
    hidden = _hidden_link(0.5, 0.25)
    substrate = Substrate.from_factors(
        [IDLE, IDLE, target, hidden, hidden, IDLE],
        parents=[(0,), (1,), (0, 1), (0, 5), (0, 5), (5,)],
    )

    def build_system():
        return System(substrate, (0,) * 6)

    options = {"specification_measure": "INTRINSIC_INFORMATION"}
    with IIT_4_CONFIG, config.override(**QUIET, **options):
        smaller = build_system().find_mip(EFFECT, (0, 1), (2,))
        larger = build_system().find_mip(EFFECT, (0, 1), (2, 3))
        assert larger.phi > smaller.phi
        found = assert_finds_the_best(
            monkeypatch,
            build_system,
            EFFECT,
            (0, 1),
            purviews=[(2,), (2, 3), (2, 4), (2, 3, 4)],
        )
    assert found.purview == (2, 3)


# ---- purviews that tie ----


def test_purviews_tie_at_the_configured_precision(monkeypatch):
    """φ over unit 1 is 1.5 · 10⁻¹³, and half of that with unit 2 or 3."""
    change = 1.04e-13
    follower = np.array([[0.5 + change, 0.5 - change], [0.5 - change, 0.5 + change]])
    hidden = _hidden_link(0.5, 0.25)
    substrate = Substrate.from_factors(
        [IDLE, follower, hidden, hidden, IDLE],
        parents=[(0,), (0,), (0, 4), (0, 4), (4,)],
    )
    with IIT_4_CONFIG, config.override(**QUIET):
        found = assert_finds_the_best(
            monkeypatch, lambda: System(substrate, (0,) * 5), EFFECT, (0,)
        )
    assert (1, 2) in [tie.purview for tie in found.purview_ties]


@pytest.mark.parametrize(
    ("rule", "purview", "ties"),
    [
        ("PHI", (1,), {(1,), (1, 2)}),
        (("PHI", "PURVIEW_SIZE"), (1, 2), {(1, 2)}),
        (("PHI", "NEGATIVE_PURVIEW_SIZE"), (1,), {(1,)}),
    ],
)
def test_nearly_deterministic_unit_ties(rule, purview, ties, monkeypatch):
    """A unit that is nearly always in one state changes φ by less than the precision.

    A unit that is always in one state has no input, and makes no purview (#164).
    """
    follower = np.array([[0.9, 0.1], [0.1, 0.9]])
    nearly = _hidden_link(1 - 1e-14, 1e-14)
    substrate = Substrate.from_factors(
        [IDLE, follower, nearly, _hidden_link(0.5, 0.25), IDLE],
        parents=[(0,), (0,), (0, 4), (0, 4), (4,)],
    )
    always = np.array([[1.0, 0.0], [1.0, 0.0]])
    constant = Substrate.from_factors([IDLE, follower, always, IDLE], parents=[(0,)] * 4)
    with IIT_4_CONFIG, config.override(**QUIET, purview_tie_resolution=rule):
        found = assert_finds_the_best(
            monkeypatch, lambda: System(substrate, (0,) * 5), EFFECT, (0,)
        )
        alone = System(constant, (0,) * 4).find_mice(EFFECT, (0,))
    assert found.purview == purview
    assert {tie.purview for tie in found.purview_ties} == ties
    if rule == "PHI":
        assert_same_margin(found.purview_margin, 0.0)
    assert [tie.purview for tie in alone.purview_ties] == [(1,)]


@pytest.mark.parametrize("size", [63, 64])
def test_purviews_nearly_tie_in_a_large_substrate(size):
    """Two units nearly tie, also if the substrate needs another way to compute it."""
    probabilities = 0.49994, 0.4999400000001
    factors = [np.array([[1 - p, p], [1.0, 0.0]]) for p in probabilities]
    factors.extend(np.array([0.5, 0.5]) for _ in range(size - 2))
    parents = [(0,), (0,)] + [()] * (size - 2)
    with IIT_4_CONFIG, config.override(**QUIET, precision=13):
        system = System(
            Substrate.from_factors(factors, parents=parents), (0,) * size, subset=(0, 1)
        )
        effect = system.mie((0,), purviews=[(0,), (1,)])
    assert [tie.purview for tie in effect.purview_ties] == [(1,)]
    assert effect.selectivity == probabilities[1]
    assert effect.purview_margin == probabilities[1] - probabilities[0]


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize(
    ("a", "b", "low", "precision", "ties", "big_phi"),
    [
        (0.4972, 0.49720000000199993, 0.0, 12, ((0,), (1,)), 1.0083243331593592),
        (0.49988, 0.49988000000020005, 0.0, 13, ((1,),), 0.5004161179312404),
        (0.42000000000000004, 0.420000000000203, 0.07, 13, None, None),
    ],
)
def test_a_tie_between_purviews_decides_big_phi(
    preset, a, b, low, precision, ties, big_phi
):
    """Whether unit 0 has one effect or two that tie changes a self-relation."""
    substrate = Substrate(np.array([[low, low], [a, b], [low, low], [0.5, 0.5]]))

    def results():
        effect = System(substrate, (1, 1)).mie((0,))
        result = analyze(substrate, (1, 1))
        found = tuple(tie.purview for tie in effect.purview_ties)
        chosen = [
            (d.mechanism, d.cause.purview, d.effect.purview) for d in result.distinctions
        ]
        return found, chosen, effect.purview_margin, result.phi, result.big_phi

    with config.override(
        getattr(presets, preset),
        **QUIET,
        precision=precision,
        relation_computation="ANALYTICAL",
    ):
        found, chosen, margin, *values = results()
        with _tables.disabled():
            expected, expected_chosen, expected_margin, *expected_values = results()
    # In the third case, the last bit of log₂ can differ between platforms.
    if ties is not None:
        assert found == ties
        assert values[-1] == pytest.approx(big_phi, abs=1e-13, rel=0)
    assert found == expected
    assert chosen == expected_chosen
    assert len(chosen) == 3
    assert_same_margin(margin, expected_margin)
    assert values == pytest.approx(expected_values, rel=1e-11)


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("extra", [False, True])
def test_purviews_differ_by_less_than_a_long_sum_can_be_off(preset, extra, monkeypatch):
    """The off-diagonal means are 0.07 + 8 · 10⁻¹⁴ and 0.07.

    A long sequential sum of the same numbers in opposite orders can give the second
    purview the lead.
    """
    n = 4096
    on = np.empty((2, 2, n))
    on[0, 0] = 0.9
    on[1, 1] = 0.07
    on[0, 1] = np.repeat([0.13, 0.01], n // 2) + 8e-14
    on[1, 0] = np.repeat([0.01, 0.13], n // 2)
    if extra:
        # A third purview wins, and the other two decide the margin.
        on = np.stack((on, np.zeros_like(on)), axis=2)
    units = tuple(range(on.ndim))
    factors = [np.stack((on, 1 - on), axis=-1)]
    factors.extend(np.full(k, 1 / k) for k in on.shape[1:])
    substrate = Substrate.from_factors(factors, parents=[units] + [()] * (on.ndim - 1))
    with config.override(getattr(presets, preset), **QUIET, precision=14):
        found = assert_finds_the_best(
            monkeypatch,
            lambda: System(substrate, first_state(substrate)),
            CAUSE,
            (0,),
            purviews=[(unit,) for unit in units[:-1]],
        )
    if extra:
        assert found.purview == (2,)
    else:
        # φ is p log₂(2p), where p is the probability of the cause state.
        assert [tie.purview for tie in found.purview_ties] == [(0,)]
        assert found.phi == pytest.approx(0.7039027626684088, abs=1e-15, rel=0)
        margin = pytest.approx(1.6202356454e-13, abs=1.5e-15, rel=0)
        assert found.purview_margin == margin


def test_tied_states_can_have_very_different_minimum_partitions(monkeypatch):
    """Two states of a purview are equally probable, and tie in normalized φ.

    Their minimum partitions sever four and two connections. Which of them is chosen
    decides whether this purview has the largest φ.
    """
    off = [0.09346984627842397, 0.12471984627855837, 0.15591381553427008]
    pair = np.array([[7 / 16, 5 / 16, 6 / 16], off, off, [5 / 16, 6 / 16, 7 / 16]])
    gain = np.array([0.25, 0.5, 0.5])
    substrate = Substrate(np.vstack([pair * (1 - gain), pair * (1 + gain)]))
    options = {"purview_state_tie_resolution": "NORMALIZED_PHI"}
    with IIT_4_CONFIG, config.override(**QUIET, precision=13, **options):
        found = assert_finds_the_best(
            monkeypatch,
            lambda: System(substrate, (1, 1, 1)),
            CAUSE,
            (0, 1, 2),
            purviews=[(0, 1), (2,)],
        )
    assert found.phi > 0


@pytest.mark.parametrize(("n_purviews", "precision"), [(2, 17), (3, 13)])
def test_order_of_the_factors_does_not_decide(n_purviews, precision, monkeypatch):
    """A product of the same three numbers in another order can have another last digit.

    With two purviews this could decide which wins, with three the margin.
    """
    on = np.tile([0.098, 0.146, 0.112], (8, 1))
    gains = [[0.24, 0.5, 0.7], [0.24, 0.7, 0.5], [0.4, 0.6, 0.75]]
    for unit, gain in enumerate(gains):
        sign = 2 * ((np.arange(8) >> unit) & 1) - 1
        on *= 1 + sign[:, None] * gain
    with IIT_4_CONFIG, config.override(**QUIET, precision=precision):
        assert_finds_the_best(
            monkeypatch,
            lambda: System(Substrate(on), (1, 1, 1)),
            CAUSE,
            (0, 1, 2),
            purviews=[(unit,) for unit in range(n_purviews)],
        )


@pytest.mark.parametrize("b", [0.10000000000010074, 0.10000000000010076])
def test_states_at_the_edge_of_the_precision(b):
    """Which states tie depends on the last digit of the averages."""
    substrate = Substrate(np.array([[0.1, b, 0.4], [0.01, 0.01, 0.4]] * 4))

    def effect():
        return System(substrate, (0, 0, 0)).mie((0,), purviews=[(0, 1), (0, 2)])

    with IIT_4_CONFIG, config.override(**QUIET, precision=13):
        found = effect()
        with _tables.disabled():
            expected = effect()
    assert found.purview == (0, 1)
    assert_same_mice(found, expected)
    np.testing.assert_array_equal(
        found.specified_state.unconstrained_repertoire,
        expected.specified_state.unconstrained_repertoire,
    )


def test_a_small_loss_does_not_end_the_search(monkeypatch):
    """The third-best partition is better than one with a very small φ.

    Each complete cut has φ near 62.7 · 10⁻⁶ and severs 42 bits. The partition that
    isolates unit 0 has φ = 0.995 · 10⁻⁶, but severs only 2. The minimum severs only the
    weak inputs. At a precision of 6 digits, all three purviews tie.
    """
    sizes = (2, 4, 4, 4, 4, 8, 8, 8, 8)
    factors = []
    parents = []
    for total in (62.6, 62.7, 62.8):
        for inputs in ((0, 1, 3, 5, 7), (0, 2, 4, 6, 8)):
            p = np.array(0.75)
            losses = (0.4975, (total - 0.995) / 2 - 0.009, 0.003, 0.003, 0.003)
            for source, loss in zip(inputs, losses, strict=True):
                k = sizes[source]
                rate = (k * 2 ** (-loss * 1e-6 / 0.75**2) - 1) / (k - 1)
                p = np.multiply.outer(p, [1.0] + [rate] * (k - 1))
            table = np.zeros((*p.shape, sizes[len(factors)]))
            table[..., 0], table[..., 1] = p, 1 - p
            factors.append(table)
            parents.append(inputs)
    for size in sizes[len(factors) :]:
        factors.append(np.full(size, 1 / size))
        parents.append(())
    substrate = Substrate.from_factors(factors, parents=parents)
    mechanism = tuple(range(len(sizes)))
    purviews = ((0, 1), (2, 3), (4, 5))

    def search():
        system = System(substrate, first_state(substrate))
        return system.mie(mechanism, purviews=purviews)

    with (
        IIT_4_CONFIG,
        config.override(**QUIET, precision=6, shortcircuit_partitions=True),
    ):
        found = search()
        with monkeypatch.context() as patch:
            evaluate_every_purview(patch)
            patch.setattr(_mechanism_mip, "MAX_TABULATED_ENTRIES", 10**8)
            expected = search()
    assert tuple(tie.purview for tie in found.purview_ties) == purviews
    assert_same_mice(found, expected)
    assert found.purview_margin == 0
    assert found.phi == pytest.approx(12e-9, abs=1e-14, rel=0)


def test_very_small_probability_of_the_mechanism(monkeypatch):
    """The probability of the mechanism's state is too small for a float."""
    base = np.ldexp([1.25, 1.0, 1.0], [-340, -341, -341])
    gains = [[9 / 16, -3 / 16, -3 / 16], [0.375] * 3, [0.5] * 3]
    on = np.tile(base, (8, 1))
    for unit, gain in enumerate(gains):
        sign = 2 * ((np.arange(8) >> unit) & 1) - 1
        on *= 1 + sign[:, None] * gain
    mechanism = (0, 1, 2)
    with IIT_4_CONFIG, config.override(**QUIET):
        found = assert_finds_the_best(
            monkeypatch,
            lambda: System(Substrate(on), (1, 1, 1)),
            CAUSE,
            mechanism,
            purviews=[(0,), (1,), (2,)],
        )
    assert found.phi > 0


def test_impossible_state_with_a_partition_that_rounds_to_zero(monkeypatch):
    """At (1, 1) a true zero is averaged with the smallest number there is."""
    small = 2.0**-49
    x = np.array([[small, np.nextafter(0.0, 1.0)], [small, 0.0]])
    y = np.array([[0.5 - small, 0.5], [0.5, 0.5 + small]])
    pair = (0, 1)
    substrate = Substrate.from_factors(
        [np.stack([1 - p, p], axis=-1) for p in (x, y)], parents=[pair, pair]
    )
    options = {
        "shortcircuit_partitions": False,
        "mechanism_partition_tie_resolution": ["NORMALIZED_PHI", "PARTITION_LEX"],
    }
    with IIT_4_CONFIG, config.override(**QUIET, precision=13, **options):
        assert_finds_the_best(
            monkeypatch, lambda: System(substrate, (1, 1)), EFFECT, pair, purviews=[pair]
        )


# ---- purviews in several parts ----


@pytest.mark.parametrize("example", ["basic_noisy_selfloop", "grid3", "rule110", "xor"])
@pytest.mark.parametrize(
    ("version", "options"),
    [
        ("iit4_2026", {}),
        # The purview that would be chosen in one part can be too far below the largest φ
        # of all, while another purview of the same part ties with it.
        (
            "iit4_2026",
            {"purview_tie_resolution": ["PHI", "PURVIEW_SIZE"], "precision": 1},
        ),
        # φ over the chosen purview needn't be the largest.
        ("iit4_2023", {"purview_tie_resolution": "NORMALIZED_PHI"}),
        ("iit4_2026", {"purview_tie_resolution": "PURVIEW_SIZE"}),
        ("iit3", {"precision": 2}),
    ],
)
def test_choice_among_several_parts_of_the_purviews(example, version, options):
    """It is the same as in one search, with the ties and the margin."""
    system = getattr(examples, f"{example}_system")()
    with config.override(**{**getattr(presets, version), **options, **QUIET}):
        for side in sides(system):
            purviews = system.potential_purviews(*side)
            expected = system.find_mice(*side, purviews=purviews)
            for count in range(1, len(purviews) + 1):
                parts = [
                    _queries.search_purviews(system, *side, purviews[i::count])
                    for i in range(count)
                ]
                # As the tasks of a campaign do.
                parts = serialize.loads(serialize.dumps(parts))
                found = _queries.find_mice(system, *side, purviews, parts=parts)
                assert_same_mice(found, expected)
