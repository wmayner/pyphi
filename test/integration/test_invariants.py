"""Mathematical invariants under the IIT 4.0 (2026) preset."""

import pytest

from pyphi import config
from pyphi.conf import presets
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.formalism.iit4 import system_intrinsic_specification
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.models.partitions import NullCut
from pyphi.system import System
from test import example_substrates


@pytest.fixture(autouse=True)
def _pin_2026():
    with config.override(**presets.iit4_2026):
        yield


@pytest.mark.parametrize("system_fixture", ["s_empty", "reducible"])
def test_null_sia(system_fixture, request):
    result = request.getfixturevalue(system_fixture).sia()
    assert isinstance(result, NullSystemIrreducibilityAnalysis)
    assert isinstance(result.partition, NullCut)
    assert result.phi == 0


def test_single_node_without_selfloop_has_zero_phi(s_single):
    assert s_single.sia().phi == 0


@pytest.mark.parametrize("system_fixture", ["s", "micro_s", "macro_s", "s_noised"])
def test_sequential_equals_parallel(system_fixture, request, forced_dispatch):
    system = request.getfixturevalue(system_fixture)
    with config.override(parallel=False):
        sequential = system.sia()
    with forced_dispatch():
        parallel = system.sia()
    assert sequential == parallel
    assert sequential.phi == parallel.phi
    assert sequential.phi >= 0


@pytest.mark.parametrize("system_fixture", ["s", "micro_s"])
def test_cap_retains_partition_and_directional_results(system_fixture, request):
    """Here both directional losses are positive, but the cap binds at zero."""
    system = request.getfixturevalue(system_fixture)
    result = system.sia()
    assert result.unit_indices == system.unit_indices
    assert result.current_state == system.state
    assert result.partition is not None
    assert not isinstance(result.partition, NullCut)
    assert result.cause.phi > 0 and result.effect.phi > 0
    assert result.intrinsic_differentiation
    assert result.phi == result.signed_phi == result.intrinsic_information == 0
    assert result.normalized_phi == result.signed_normalized_phi == 0


class TestPermutationSymmetry:
    """Systems related by node permutation must have identical phi values.

    AND-XOR and XOR-AND have the same all-ones connectivity matrix but swap
    which node gets the AND vs XOR gate. They are related by the node
    permutation π: 0↔1. Under this permutation, state (a,b) in AND-XOR
    maps to (b,a) in XOR-AND.

    All measures must be invariant under this permutation.
    """

    @pytest.fixture
    def systems(self):
        return (
            System(example_substrates.and_xor_substrate(), (0, 1)),
            System(example_substrates.xor_and_substrate(), (1, 0)),
        )

    def test_system_intrinsic_specification_symmetric(self, systems):
        measure = resolve_mechanism_measure(config.formalism.iit.specification_measure)
        ax, xa = (
            system_intrinsic_specification(system, specification_measure=measure)
            for system in systems
        )
        for x, y in ((ax.cause, xa.cause), (ax.effect, xa.effect)):
            assert float(x.intrinsic_specification) == pytest.approx(
                float(y.intrinsic_specification)
            )

    def test_sia_phi_symmetric(self, systems):
        """Relabeling maps cause to cause and effect to effect."""
        ax, xa = (system.sia() for system in systems)
        assert ax.phi == pytest.approx(xa.phi)
        assert ax.cause.phi == pytest.approx(xa.cause.phi)
        assert ax.effect.phi == pytest.approx(xa.effect.phi)
        # Both permutations preserve the entire tied orbit. The winning
        # state on each side must be the one selected during MIP resolution.
        for sia in (ax, xa):
            cause = sia.system_state.cause
            assert len(cause.ties) == 2
            assert {t.state for t in cause.ties} == {(0, 1), (1, 0)}
            assert cause.state in {(0, 1), (1, 0)}
            assert cause.state == sia.cause.specified_state.state
            assert sia.system_state.effect.state == sia.effect.specified_state.state
        # AND off and XOR on is followed by the same state, with certainty.
        assert ax.system_state.cause.state == (1, 0)
        assert ax.system_state.effect.state == (0, 1)
        assert ax.phi == 0


@config.override(parallel=False)
def test_sia_is_deterministic_across_runs_sequential(big_subsys_all_complete):
    """Two consecutive ``.sia()`` calls return equal SIAs in sequential mode.

    The fully-connected 5-node substrate has multiple partitions tied at
    the MIP key ``(normalized_phi, -phi)``; ``PARTITION_LEX`` selects a
    canonical winner.
    """
    s1 = big_subsys_all_complete.sia()
    s2 = big_subsys_all_complete.sia()
    assert s1 == s2


def test_sia_is_deterministic_across_runs_parallel(
    big_subsys_all_complete, forced_dispatch
):
    """Two consecutive ``.sia()`` calls return equal SIAs in parallel mode.

    A short-circuiting search uses the submission-order prefix even when
    workers finish out of order. Repeated calls must select the same MIP.
    """
    with forced_dispatch():
        s1 = big_subsys_all_complete.sia()
    with forced_dispatch():
        s2 = big_subsys_all_complete.sia()
    assert s1 == s2
