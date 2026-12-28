"""
Component-level tests for System Irreducibility Analysis (SIA).

These tests complement the golden tests in test_big_phi.py by providing:
1. Serialization-independent phi value checks
2. Component-level validation (partitions, repertoires)
3. Better failure diagnostics
4. Fast-running regression tests

Unlike the golden tests which compare entire SIA objects against JSON
fixtures, these tests check individual components, so a data-model change
does not break them.

Expected values are extracted from the same JSON fixtures used by golden
tests, ensuring consistency.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.formalism.iit4 import _has_no_cause_or_effect
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models.explanation import NullResultReason
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import NullCut
from pyphi.models.state_specification import StateSpecification
from pyphi.partition import system_partition_types
from test.conftest import IIT_4_CONFIG

# Expected phi values extracted from JSON fixtures in test/data/sia/
# These values serve as golden references, extracted once to avoid
# repeated JSON parsing in tests.
EXPECTED_PHI_VALUES = {
    "s": 0.41503749927884376,
    "s_noised": 1.5232604640011718,
    "micro_s": 1.3317633845170522,
    "macro_s": 1.6562000000000006,
    "big_subsys_0_thru_3": 0.0,
    "big_subsys_all_complete": 0.0,
    "rule152_s": 0.8300749985576875,
}


@pytest.mark.parametrize("fixture,expected", EXPECTED_PHI_VALUES.items())
def test_phi_value(fixture, expected, request):
    """Keep a scalar oracle independent of the SIA serialization format."""
    with IIT_4_CONFIG:
        result = request.getfixturevalue(fixture).sia()
        assert float(result.phi) == pytest.approx(expected, rel=1e-13, abs=1e-13)
        if expected > 0:
            assert result.partition is not None
            assert not isinstance(result.partition, NullCut)


@pytest.mark.parametrize("fixture", ["s_empty", "reducible"])
def test_null_partition(fixture, request):
    with IIT_4_CONFIG:
        result = request.getfixturevalue(fixture).sia()
        assert isinstance(result, NullSystemIrreducibilityAnalysis)
        assert isinstance(result.partition, NullCut)
        assert result.phi == 0


def test_directional_results(s):
    """Each directional analysis describes the full system and chosen state."""
    with config.override(**presets.iit4_2026):
        result = s.sia()
        for ria, state in (
            (result.cause, result.system_state.cause),
            (result.effect, result.system_state.effect),
        ):
            assert ria.phi > 0
            assert ria.mechanism == ria.purview == s.unit_indices
            assert ria.specified_state.state == state.state


def _specification(direction, repertoire, by_chance):
    """Return a specification in which all states of the purview tie."""
    repertoire, by_chance = np.array(repertoire), np.array(by_chance)
    states = [
        StateSpecification(
            direction,
            purview=tuple(range(repertoire.ndim)),
            state=state,
            intrinsic_specification=p * math.log2(p / by_chance[state]),
            repertoire=repertoire,
            unconstrained_repertoire=by_chance,
        )
        for state, p in np.ndenumerate(repertoire)
    ]
    states[0].set_ties(states)
    return states[0]


@pytest.mark.parametrize(
    ("repertoire", "by_chance", "smallest", "specified"),
    [
        ([0.3, 0.7], [0.5, 0.5], 0.3, True),
        ([0.5, 0.5], [0.5, 0.5], 0.5, False),
        # The relative difference is 2⁻⁴⁹. Rounding can't explain it for one unit, but for two,
        ([0.5 - 2**-50, 0.5 + 2**-50], [0.5, 0.5], 0.5, True),
        ([[0.25, 0.25], [0.25 - 2**-51, 0.25 + 2**-51]], [[0.25] * 2] * 2, 0.5, False),
        # or if a probability from which they are calculated is smaller.
        ([0.5 - 2**-50, 0.5 + 2**-50], [0.5, 0.5], 0.2, False),
        # It never explains more than a millionth.
        ([0.5 - 2**-20, 0.5 + 2**-20], [0.5, 0.5], 1e-15, True),
        # The intrinsic specification of the second state is about 5e-17 in both of these.
        # In the last one it is only rounding: 0.1 * 3 is not the float closest to 0.3.
        ([1.0, 3e-17], [1.0, 1e-17], 0.5, True),
        ([0.7, 0.1 * 3], [0.7, 0.3], 0.3, False),
    ],
)
def test_no_cause_or_effect(repertoire, by_chance, smallest, specified):
    """One state that is more probable than by chance is enough for a cause or an effect."""
    units = range(np.ndim(repertoire))
    system = SimpleNamespace(
        unit_indices=units,
        proper_state=units,
        _unit_tables=lambda _: SimpleNamespace(smallest=lambda *_: smallest),
    )
    for direction, reason in (
        (Direction.CAUSE, NullResultReason.NO_CAUSE),
        (Direction.EFFECT, NullResultReason.NO_EFFECT),
    ):
        other = direction.flip()
        states = {
            direction: _specification(direction, repertoire, by_chance),
            other: _specification(other, [0.3, 0.7], [0.5, 0.5]),
        }
        expected = [] if specified else [reason]
        assert _has_no_cause_or_effect(system, states) == expected
        # A direction that isn't analyzed gives no reason.
        assert _has_no_cause_or_effect(system, {**states, other: None}) == expected


def test_sia_single_direction_with_shortcircuit():
    """A one-direction ``directions=`` restriction must not crash the
    shortcircuit path: a direction that was not requested cannot
    shortcircuit the analysis."""
    from pyphi import Direction
    from pyphi import examples
    from pyphi.formalism import FORMALISM_REGISTRY

    with config.override(**presets.iit4_2026, shortcircuit_sia=True):
        system = examples.basic_system()
        formalism = FORMALISM_REGISTRY["IIT_4_0_2026"]
        for direction in Direction.both():
            sia = formalism.evaluate_system(system, directions=[direction])
            assert float(sia.phi) >= 0.0
        # Control: the explicit two-direction call matches the default.
        both = formalism.evaluate_system(system, directions=list(Direction.both()))
        assert float(both.phi) == pytest.approx(
            float(formalism.evaluate_system(system).phi)
        )


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_given_partitions_are_evaluated_whatever_the_connections(preset):
    # A and B are both noisy copies of A, so nothing connects B to A.
    substrate = Substrate([[0.1, 0.2], [0.9, 0.8], [0.1, 0.2], [0.9, 0.8]])
    # Without the connection from A to B, B is ON with probability 1/2 and not 0.8. The
    # cause is the smaller side: state (1, 1) has probability 0.72 after two of the four
    # states, and 0.02 after the others.
    phi = 0.72 / (2 * 0.72 + 2 * 0.02) * math.log2(0.8 / 0.5)
    with config.override(**preset):
        system = System(substrate, (1, 1))
        a_to_b = DirectedBipartition(Direction.EFFECT, (0,), (1,))
        b_to_a = DirectedBipartition(Direction.EFFECT, (1,), (0,))
        found = system.sia(partitions=[a_to_b])
        assert found.partition == a_to_b
        assert found.phi == pytest.approx(phi, abs=1e-12)
        assert system.sia(partitions=[a_to_b, b_to_a]).phi == 0
        # φₛ of the system itself is 0 with every scheme.
        for scheme in system_partition_types.all():
            assert system.sia(partition_scheme=scheme).phi == 0


class TestNullSIAIntrinsicInformation:
    """Null SIAs must not fabricate a zero intrinsic differentiation.

    A null SIA carrying a real ``system_state`` (via ``sia(...,
    system_state=...)`` or the NO_VALID_PARTITIONS path) previously
    reported ``intrinsic_information == 0.0`` as if computed, even when
    the true ii(s) is nonzero. It must report ``None`` (not computed).
    """

    @staticmethod
    def _reducible_system():
        """A 2-unit substrate that is not strongly connected (A→A, A→B, B→B)
        with noisy dynamics, so ii(s) is well-defined and nonzero."""
        tpm = np.array(
            [
                [0.2, 0.1],
                [0.85, 0.6],
                [0.2, 0.4],
                [0.85, 0.9],
            ]
        )
        cm = np.array([[1, 1], [0, 1]])
        substrate = Substrate(tpm=tpm, cm=cm)
        return System(substrate, state=(1, 1))

    def test_null_sia_with_real_system_state_reports_none(self):
        from pyphi.formalism.iit4 import sia as iit4_sia
        from pyphi.formalism.iit4 import system_intrinsic_specification

        with config.override(**presets.iit4_2026):
            system = self._reducible_system()
            system_measure = resolve_system_measure(config.system_phi_measure)
            specification_measure = resolve_mechanism_measure(
                config.specification_measure
            )
            system_state = system_intrinsic_specification(
                system, specification_measure=specification_measure
            )
            result = iit4_sia(
                system,
                system_measure=system_measure,
                specification_measure=specification_measure,
                system_state=system_state,
            )
        assert isinstance(result, NullSystemIrreducibilityAnalysis)
        assert result.system_state is not None
        # The true ii(s) of this system is nonzero; a fabricated
        # {CAUSE: 0.0, EFFECT: 0.0} would misreport it as 0.0.
        assert result.intrinsic_differentiation is None
        assert result.intrinsic_information is None

    def test_null_sia_display_and_serialization_handle_none(self):
        from pyphi import serialize

        null_sia = NullSystemIrreducibilityAnalysis(unit_indices=(0, 1))
        assert null_sia.intrinsic_differentiation is None
        assert null_sia.intrinsic_information is None
        repr(null_sia)
        null_sia.explain()
        restored = serialize.loads(serialize.dumps(null_sia))
        assert restored == null_sia
        assert restored.intrinsic_differentiation is None
        assert restored.intrinsic_information is None
