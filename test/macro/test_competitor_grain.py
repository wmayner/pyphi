"""The competitor set f(U^J, W^J, τ_J) of Marshall et al. (2026), Eq. 17. The units of
a competitor have an update grain, in micro updates, of at most the candidate's own,
and their background apportionments lie inside the candidate's."""

import itertools

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.macro import MacroUnit
from pyphi.macro import SearchBounds
from pyphi.macro import coarse_grain
from pyphi.macro import complexes
from pyphi.macro import intrinsic_units
from pyphi.macro import micro_unit
from pyphi.macro.search import competing_systems
from pyphi.substrate import Substrate

BOUNDS = SearchBounds(max_update_grain=2, max_constituents=3)


def test_competitors_have_update_grain_at_most_the_units():
    gamma = MacroUnit((0, 1, 2), 1, coarse_grain(3, {2, 3}))
    with pyphi.config.override(**pyphi.iit4_2026):
        competitors = competing_systems(
            examples.grid3_substrate(),
            gamma,
            ((0, 0, 0), (0, 0, 0)),
            bounds=BOUNDS,
        )
    assert competitors
    assert all(
        unit.micro_grain <= 1 for system in competitors for unit in system.macro_units
    )


def test_each_decomposition_is_judged_once_per_update_grain():
    with pyphi.config.override(**pyphi.iit4_2026):
        result = intrinsic_units(
            examples.grid3_substrate(),
            ((0, 0, 0), (0, 0, 0)),
            bounds=SearchBounds(max_update_grain=2, max_constituents=2),
        )
    pair = {
        v.micro_grain: v.verdict for v in result.verdicts if v.constituents == (0, 1)
    }
    assert set(pair) == {1, 2}
    # At τ_J = 1 only the micro singletons {0} and {1} compete; at τ_J = 2 the
    # grain-2 singletons and their pairings join them.
    assert pair[1].num_competitors == 2
    assert pair[2].num_competitors == 7


def test_unit_valid_at_its_own_grain_is_not_rejected_by_slower_competitors():
    """The pair {0, 1} at update grain 1 has φₛ 0.058293 and beats both micro
    units (0.029146 each), but loses at grain 2 to the grain-2 unit over {0}
    (0.118426). When every grain shared the grain-2 verdict, no unit over {0, 1}
    existed and the complexes were {0} and {1} at grain 2 and {2} at grain 1
    (φₛ 0.118426, 0.029311, 0.011319). Under Eq. 17 the grain-1 unit over
    {0, 1} is valid, and as a one-unit system it is the maximal complex."""
    tpm = (
        np.array(
            [
                [98, 2, 18],
                [64, 82, 23],
                [64, 95, 16],
                [20, 25, 32],
                [59, 98, 82],
                [52, 62, 92],
                [95, 78, 79],
                [12, 31, 22],
            ]
        )
        / 100
    )
    with pyphi.config.override(**pyphi.iit4_2026):
        result = complexes(
            Substrate(tpm),
            ((0, 0, 0), (0, 0, 0)),
            bounds=SearchBounds(max_update_grain=2),
        )
    assert [
        (c.unit_indices, tuple(u.micro_grain for u in c.macro_units))
        for c in result.complexes
    ] == [((0, 1), (1,)), ((2,), (1,))]
    assert [float(c.phi) for c in result.complexes] == pytest.approx(
        [0.30400618689010006, 0.011318656964009828], abs=1e-12
    )


@pytest.mark.parametrize("background", [(), (2,)])
@pytest.mark.parametrize("grain", [1, 2])
def test_competitors_use_only_background_that_the_unit_has(grain, background):
    """The competitors of a unit over {0, 1}, listed from the definition."""
    bounds = SearchBounds(
        max_constituents=2,
        max_update_grain=2,
        max_depth=1,
        apportionment="ENUMERATE",
        max_background=1,
    )
    substrate = Substrate(np.random.default_rng(0).integers(1, 32, (8, 3)) / 32)
    history = ((0, 0, 0), (0, 0, 0))
    ever_on = tuple(int(any(s)) for s in itertools.product((0, 1), repeat=2 * grain))
    candidate = MacroUnit((0, 1), grain, ever_on, background)
    with pyphi.config.override(**pyphi.iit4_2026):
        units = intrinsic_units(substrate, history, bounds=bounds).units
        competitors = competing_systems(
            substrate, candidate, history, bounds=bounds, prune="off"
        )

    def systems(allowed):
        """The systems whose units take background units only from ``allowed``."""
        inside = [
            unit
            for unit in dict.fromkeys(units)
            if set(unit.micro_constituents) < {0, 1}
            and set(unit.background_apportionment) <= set(allowed)
            and unit.micro_grain <= grain
        ]
        pairs = [
            {a, b}
            for a, b in itertools.combinations(inside, 2)
            if a.micro_constituents != b.micro_constituents
            and not set(a.background_apportionment) & set(b.background_apportionment)
        ]
        # The candidate is made of the two micro units, so it doesn't compete with them.
        parts = {micro_unit(0), micro_unit(1)}
        return {frozenset(s) for s in [{u} for u in inside] + pairs if s != parts}

    assert {frozenset(s.macro_units) for s in competitors} == systems(background)
    if grain == 2:
        assert systems(()) < systems((2,))
