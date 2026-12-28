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

import pytest

from pyphi import config
from pyphi.conf import presets
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models.partitions import NullCut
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


class TestNoCauseOrEffectShortCircuit:
    """The no-cause/no-effect short-circuit treats a noise-level intrinsic
    specification as zero."""

    @staticmethod
    def _system_state(cause_ii, effect_ii):
        from types import SimpleNamespace

        from pyphi.direction import Direction

        return {
            Direction.CAUSE: SimpleNamespace(intrinsic_specification=cause_ii, ties=()),
            Direction.EFFECT: SimpleNamespace(
                intrinsic_specification=effect_ii, ties=()
            ),
        }

    def test_small_positive_specification_runs_the_search(self):
        from pyphi.formalism.iit4 import _has_no_cause_or_effect

        assert _has_no_cause_or_effect(self._system_state(3.2e-16, 0.5)) == []

    def test_negative_noise_is_no_effect(self):
        from pyphi.formalism.iit4 import _has_no_cause_or_effect
        from pyphi.models.explanation import NullResultReason

        reasons = _has_no_cause_or_effect(self._system_state(0.5, -3.2e-16))
        assert reasons == [NullResultReason.NO_EFFECT]

    def test_genuinely_positive_ii_passes(self):
        from pyphi.formalism.iit4 import _has_no_cause_or_effect

        assert _has_no_cause_or_effect(self._system_state(0.5, 0.25)) == []

    def test_tied_family_with_a_positive_member_is_not_short_circuited(self):
        """One strictly positive specification suffices to run the search."""
        from types import SimpleNamespace

        from pyphi import numerics
        from pyphi.direction import Direction
        from pyphi.formalism.iit4 import _has_no_cause_or_effect

        tolerance = 10.0**-config.numerics.precision
        representative = SimpleNamespace(intrinsic_specification=0.0)
        peer = SimpleNamespace(intrinsic_specification=0.75 * tolerance)
        assert numerics.eq(
            representative.intrinsic_specification, peer.intrinsic_specification
        )
        representative.ties = (representative, peer)
        peer.ties = (representative, peer)
        system_state = {
            Direction.CAUSE: representative,
            Direction.EFFECT: SimpleNamespace(intrinsic_specification=0.5, ties=()),
        }
        assert _has_no_cause_or_effect(system_state) == []

    def test_tied_family_with_no_positive_member_is_short_circuited(self):
        from types import SimpleNamespace

        from pyphi.direction import Direction
        from pyphi.formalism.iit4 import _has_no_cause_or_effect
        from pyphi.models.explanation import NullResultReason

        tolerance = 10.0**-config.numerics.precision
        first = SimpleNamespace(intrinsic_specification=-0.25 * tolerance)
        second = SimpleNamespace(intrinsic_specification=0.0)
        first.ties = second.ties = (first, second)
        system_state = {
            Direction.CAUSE: SimpleNamespace(intrinsic_specification=0.5, ties=()),
            Direction.EFFECT: first,
        }
        assert _has_no_cause_or_effect(system_state) == [NullResultReason.NO_EFFECT]

    def test_unrequested_direction_gives_no_reason(self):
        from pyphi.direction import Direction
        from pyphi.formalism.iit4 import _has_no_cause_or_effect

        system_state = self._system_state(0.5, 0.25)
        system_state[Direction.CAUSE] = None
        assert _has_no_cause_or_effect(system_state) == []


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
        import numpy as np

        from pyphi import Substrate
        from pyphi import System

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
