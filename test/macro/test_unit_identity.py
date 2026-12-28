"""A macro unit is the same unit however it is divided into constituents, and a
system is the same system if the background apportioned to it has no effect.

Counted twice, a system would tie with itself and could not be a complex."""

import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import config
from pyphi.conf import presets
from pyphi.macro import MacroUnit
from pyphi.macro import Reason
from pyphi.macro import SearchBounds
from pyphi.macro import blackbox
from pyphi.macro import coarse_grain
from pyphi.macro import competing_systems
from pyphi.macro import complexes
from pyphi.macro import intrinsic_units
from pyphi.macro import micro_unit
from pyphi.macro import valid_systems
from pyphi.substrate import Substrate
from test.hypothesis_utils import example_budget
from test.macro.test_macro_tpm import CG_TPM
from test.macro.test_macro_tpm import MIN_TPM

BOTH_VERSIONS = pytest.mark.parametrize(
    "preset", [presets.iit4_2023, presets.iit4_2026], ids=["2023", "2026"]
)


def with_coin(tpm):
    """The network and one more unit, which is connected to nothing and is ON with
    probability 0.3."""
    tpm = np.asarray(tpm, dtype=float)
    return Substrate(np.column_stack([np.tile(tpm, (2, 1)), np.full(2 * len(tpm), 0.3)]))


def pair(on):
    """The TPM of two units with the same rule. ``on[own + 2 * other]`` is the probability
    that a unit is ON, given its own state and that of the other one."""
    return [[on[a + 2 * b], on[b + 2 * a]] for b in (0, 1) for a in (0, 1)]


def found(result):
    """The complexes of a search: micro units, φₛ, and the units themselves."""
    return [(c.unit_indices, float(c.phi), c.macro_units) for c in result]


def enumerate_background(**bounds):
    return SearchBounds(apportionment="ENUMERATE", max_background=1, **bounds)


@BOTH_VERSIONS
def test_background_over_one_update_does_not_hide_the_complex(preset):
    """Example 1 of Marshall et al. (2026), with an unconnected unit."""
    substrate = with_coin(MIN_TPM)
    with config.override(**preset):
        expected = complexes(substrate, (0, 0, 0))
        result = complexes(substrate, (0, 0, 0), bounds=enumerate_background())
    assert found(result) == found(expected)
    assert result[0].unit_indices == (0, 1)
    assert not result.ties
    if preset is presets.iit4_2023:
        assert float(result[0].phi) == pytest.approx(0.7883339770634884, abs=1e-13)


def test_idle_background_over_two_updates_does_not_hide_a_complex():
    """Each update of the network ABC is given by its state after it. C passes on what A
    does to A itself, so apportioning C to A raises φₛ. The unconnected unit D does
    nothing for the complex BC."""
    after = [2, 3, 4, 3, 0, 0, 5, 0]
    substrate = with_coin([[(row >> unit) & 1 for unit in range(3)] for row in after])
    history = [(0, 0, 1, 0), (0, 0, 0, 0)]
    grains = {"max_constituents": 2, "max_update_grain": 2}
    with config.override(**presets.iit4_2023):
        without = complexes(substrate, history, bounds=SearchBounds(**grains))
        result = complexes(substrate, history, bounds=enumerate_background(**grains))
    assert [c.unit_indices for c in result] == [(0,), (1, 2)]
    a, bc = result
    assert float(a.phi) == pytest.approx(0.8125, abs=1e-12)
    assert [unit.background_apportionment for unit in a.macro_units] == [(2,)]
    assert found([bc]) == found([without[1]])
    assert [unit.background_apportionment for unit in bc.macro_units] == [()]


def test_background_over_one_update_does_not_invalidate_a_unit():
    """Example 2 of Marshall et al. (2026), with an unconnected unit. The system of the two
    AND units has no equal among its competitors."""
    substrate = with_coin(CG_TPM)
    ands = {(0, 1), (2, 3)}
    bounds = enumerate_background(max_constituents=4, max_depth=2)
    with config.override(**presets.iit4_2023):
        verdicts = intrinsic_units(substrate, (0,) * 5, bounds=bounds).verdicts
    judged = [
        entry.verdict
        for entry in verdicts
        if {getattr(c, "micro_constituents", c) for c in entry.constituents} == ands
        and all(c.mapping == coarse_grain(2, {2}) for c in entry.constituents)
    ]
    assert judged
    assert {verdict.reason for verdict in judged} == {Reason.VALID}
    assert judged[0].phi == pytest.approx(1.0040208141253277, abs=1e-13)


def test_idle_background_over_two_updates_changes_no_verdict():
    """The constituents of a unit can each take two updates. Then the systems that differ
    from theirs only in background without effect are no competitors."""
    substrate = with_coin(pair((0.9, 0.98, 0.98, 0.5)))
    bounds = enumerate_background(max_constituents=2, max_update_grain=2, max_depth=2)
    with config.override(**presets.iit4_2023):
        verdicts = intrinsic_units(substrate, [(1, 1, 0)] * 4, bounds=bounds).verdicts

    def what(entry):
        return (
            tuple(
                (c.micro_constituents, c.micro_grain, c.micro_mapping)
                if isinstance(c, MacroUnit)
                else c
                for c in entry.constituents
            ),
            entry.micro_grain,
        )

    without = {
        what(entry): entry.verdict
        for entry in verdicts
        if not entry.background_apportionment
    }
    apportioned = [
        entry
        for entry in verdicts
        if entry.background_apportionment == (2,) and 2 not in entry.constituents
    ]
    assert any(
        entry.verdict.valid and len(entry.constituents) == 2 for entry in apportioned
    )
    for entry in apportioned:
        expected = without[what(entry)]
        assert entry.verdict.reason is expected.reason
        assert entry.verdict.phi == pytest.approx(expected.phi, abs=1e-13)
        assert entry.verdict.num_competitors == expected.num_competitors


def test_a_unit_over_one_update_can_need_its_background():
    """A and B reach C only by way of D, which takes two updates. So a unit made of A and B
    can make a difference to a slower unit made of C only if D is apportioned to it. This
    holds even if it takes a single update itself."""
    rule = (0.1, 0.5, 0.5, 0.5, 0.9, 0.9, 0.9, 0.1)
    substrate = Substrate(
        np.array(
            [
                [
                    rule[a + 2 * b + 4 * c],
                    rule[b + 2 * a + 4 * c],
                    0.9 if c or d else 0.1,
                    0.9 if a and b else 0.1,
                ]
                for d, c, b, a in itertools.product((0, 1), repeat=4)
            ]
        )
    )
    bounds = enumerate_background(max_constituents=2, max_update_grain=2)
    both_on = coarse_grain(2, {2})
    slow = MacroUnit((2,), 2, blackbox(1, 2, (0,)))
    with config.override(**presets.iit4_2023):
        phi = {
            system.macro_units[0].background_apportionment: float(system.sia().phi)
            for system in valid_systems(substrate, [(0, 0, 0, 0)] * 2, bounds=bounds)
            if system.macro_units[1:] == (slow,)
            and system.macro_units[0].constituents == (0, 1)
            and system.macro_units[0].update_grain == 1
            and system.macro_units[0].mapping == both_on
        }
    assert phi == {(): 0.0, (3,): pytest.approx(0.4354599132483344, abs=1e-12)}


@pytest.mark.parametrize(
    ("preset", "on", "state", "phi"),
    [
        (presets.iit4_2023, (0.98, 0.9, 0.5, 0.1), (0, 1), 0.6183475323888584),
        (presets.iit4_2026, (0.98, 0.02, 0.5, 0.98), (0, 0), 0.26810220821764774),
    ],
    ids=["2023", "2026"],
)
def test_a_unit_that_can_be_built_in_two_ways_is_one_unit(preset, on, state, phi):
    """A unit that reads A at the end of two updates can be made of A and B, or of a unit
    that reads A at each update. With two levels, the search meets it twice."""
    substrate = Substrate(np.array(pair(on)))
    history = [state] * 4
    with config.override(**preset):
        for depth in (1, 2):
            bounds = SearchBounds(
                max_constituents=2, max_update_grain=2, max_depth=depth
            )
            result = complexes(
                substrate, history[-bounds.max_micro_grain :], bounds=bounds
            )
            assert result[0].unit_indices == (0, 1)
            assert float(result[0].phi) == pytest.approx(phi, abs=1e-12)
        units = intrinsic_units(substrate, history, bounds=bounds).units
    seen = [(u.micro_constituents, u.micro_grain, u.micro_mapping) for u in units]
    assert len(seen) == len(set(seen))


def test_systems_over_one_update_are_listed_without_background():
    substrate = with_coin(MIN_TPM)
    bounds = enumerate_background()
    unit = MacroUnit((0, 1), 1, coarse_grain(2, {2}), (2,))
    with config.override(**presets.iit4_2023):
        systems = valid_systems(substrate, (0, 0, 0), bounds=bounds)
        assert systems == valid_systems(substrate, (0, 0, 0))
        rivals = competing_systems(substrate, unit, (0, 0, 0), bounds=bounds)
    assert [system.macro_units for system in rivals] == [
        (micro_unit(0),),
        (micro_unit(1),),
    ]


@settings(max_examples=example_budget(4), deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_an_unconnected_unit_makes_no_difference(seed):
    rng = np.random.default_rng(seed)
    tpm = rng.choice([0.02, 0.1, 0.5, 0.9, 0.98], size=(4, 2))
    history = [tuple(int(v) for v in rng.integers(0, 2, size=3)) for _ in range(2)]
    bounds = enumerate_background(max_constituents=2, max_update_grain=2)
    with config.override(**presets.iit4_2026):
        expected = complexes(Substrate(tpm), [s[:2] for s in history], bounds=bounds)
        result = complexes(with_coin(tpm), history, bounds=bounds)
    assert [c.unit_indices for c in result] == [c.unit_indices for c in expected]
    assert [float(c.phi) for c in result] == pytest.approx(
        [float(c.phi) for c in expected], abs=1e-12
    )
    assert len(result.ties) == len(expected.ties)
