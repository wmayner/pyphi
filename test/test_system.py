import copy
import pickle

import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import Substrate
from pyphi import config
from pyphi import examples
from pyphi import exceptions
from pyphi import validate
from pyphi.conf import presets
from pyphi.exceptions import StateUnreachableForwardsError
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import micro_unit
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.models import DirectedBipartition
from pyphi.models import Distinction
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models import RepertoireIrreducibilityAnalysis
from pyphi.models.partitions import NullCut
from pyphi.partition import mechanism_partitions
from pyphi.system import System

from . import example_substrates
from .conftest import IIT_3_CONFIG
from .conftest import IIT_4_CONFIG
from .conftest import skip_if_no_emd_backend


@config.override(validate_system_states=True)
def test_system_validation(s):
    # Wrong state length.
    with pytest.raises(ValueError):
        s = System(s.substrate, (0, 0), subset=s.unit_indices)
    # Wrong state values.
    with pytest.raises(ValueError):
        s = System(s.substrate, (2, 0, 0), subset=s.unit_indices)
    # Disallow impossible states at system level (we don't want to return a
    # phi-value associated with an impossible state).
    net = example_substrates.simple()
    with pytest.raises(exceptions.StateUnreachableError):
        s = System(net, (0, 1, 0), subset=s.unit_indices)


def test_validate_partition_nodes_equal_system_nodes(s):
    assert s.unit_indices == (0, 1, 2)

    cut = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))  # A-ok
    System(s.substrate, s.state, subset=s.unit_indices, partition=cut)

    cut = DirectedBipartition(Direction.EFFECT, (0,), (1,))  # missing node 2 in cut
    with pytest.raises(ValueError):
        System(s.substrate, s.state, subset=s.unit_indices, partition=cut)

    cut = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))  # missing node 2 in system
    with pytest.raises(ValueError):
        System(s.substrate, s.state, subset=(0, 1), partition=cut)


def test_empty_init(s):
    # Empty mechanism
    s = System(s.substrate, s.state, subset=())
    assert s.units == ()


def test_default_nodes(s):
    s = System(s.substrate, s.state)
    assert s.unit_indices == (0, 1, 2)


def test_eq(subsys_n0n2, subsys_n1n2):
    assert subsys_n0n2 == subsys_n0n2  # noqa: PLR0124
    assert subsys_n0n2 != subsys_n1n2
    assert subsys_n0n2 is not None
    assert subsys_n1n2 is not None


def test_len(s, big_subsys_0_thru_3, big_subsys_all):
    assert len(s) == 3
    assert len(big_subsys_0_thru_3) == 4
    assert len(big_subsys_all) == 5


def test_size(s, big_subsys_0_thru_3, big_subsys_all):
    assert s.size == 3
    assert big_subsys_0_thru_3.size == 4
    assert big_subsys_all.size == 5


def test_hash(s):
    print(hash(s))


def test_indices2units(s):
    subsys = s  # 3-unit system
    assert subsys.indices2units(()) == ()
    assert subsys.indices2units((1,)) == (subsys.units[1],)
    assert subsys.indices2units((0, 2)) == (subsys.units[0], subsys.units[2])


def test_indices2nodes_with_bad_indices(subsys_n1n2):
    with pytest.raises(ValueError):
        subsys_n1n2.indices2units((3, 4))  # indices not in substrate
    with pytest.raises(ValueError):
        subsys_n1n2.indices2units((0,))  # index n0 in substrate but not subsytem


def test_is_partitioned(s):
    assert s.is_partitioned is False
    s = System(
        s.substrate,
        s.state,
        subset=s.unit_indices,
        partition=DirectedBipartition(Direction.EFFECT, (0,), (1, 2)),
    )
    assert s.is_partitioned is True


def test_proper_state(subsys_n0n2, subsys_n1n2):
    # state == (1, 0, 0)
    assert subsys_n0n2.proper_state == (1, 0)
    assert subsys_n1n2.proper_state == (0, 0)


def test_apply_partition(s):
    cut = DirectedBipartition(Direction.EFFECT, (0, 1), (2,))
    cut_s = s.apply_partition(cut)
    assert s.substrate == cut_s.substrate
    assert s.state == cut_s.state
    assert s.unit_indices == cut_s.unit_indices
    assert cut_s.effect_marginal == s.effect_marginal
    assert cut_s.cause_marginal == s.cause_marginal
    assert np.array_equal(cut_s.cm, cut.apply_cut(s.cm))


def test_apply_partition_shares_partition_independent_caches(s):
    cut = DirectedBipartition(Direction.EFFECT, (0, 1), (2,))
    # Populate the parent's caches first.
    _ = s.cause_marginal
    _ = s.effect_marginal
    cut_s = s.apply_partition(cut)
    assert cut_s.cause_marginal is s.cause_marginal
    assert cut_s.effect_marginal is s.effect_marginal


def test_apply_partition_shares_caches_even_when_parent_is_cold(s):
    """Sharing must not depend on access order: a cut created before the
    parent's marginals were ever computed still shares them (otherwise
    every cut in a partition search recomputes its own inversion whenever
    the unpartitioned repertoires happen to come from a cross-system
    cache)."""
    cut = DirectedBipartition(Direction.EFFECT, (0, 1), (2,))
    cut_s = s.apply_partition(cut)  # no prior marginal access on s
    assert cut_s.cause_marginal is s.cause_marginal
    assert cut_s.effect_marginal is s.effect_marginal


def test_apply_partition_partition_dependent_state_still_differs(s):
    cut_a = DirectedBipartition(Direction.EFFECT, (0, 1), (2,))
    cut_b = DirectedBipartition(Direction.EFFECT, (0, 2), (1,))
    sys_a = s.apply_partition(cut_a)
    sys_b = s.apply_partition(cut_b)
    # Genuine difference: the two cuts sever different edges.
    assert not np.array_equal(sys_a.cm, sys_b.cm)
    assert not np.array_equal(
        sys_a.effect_repertoire((0, 1), (2,)), sys_b.effect_repertoire((0, 1), (2,))
    )


def test_partitioned_mechanisms(s):
    assert s.partitioned_mechanisms == ()
    partitioned = s.apply_partition(DirectedBipartition(Direction.EFFECT, (0, 1), (2,)))
    assert partitioned.partitioned_mechanisms == ((0, 2), (1, 2), (0, 1, 2))


@pytest.mark.parametrize(
    "copied", [lambda x: x, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))]
)
def test_the_arrays_of_a_system_are_read_only(copied):
    """An edited one would change φ of a system that still equals the original."""
    substrate, state = examples.iit4_2023_fig1a_substrate(), (0, 1, 1)
    units = (micro_unit(0), micro_unit(1))
    for system in (
        System(substrate, state, subset=(0, 1)),
        MacroSystem.from_micro(substrate, units, (state,)),
    ):
        connections = [system.cm.tolist(), system.proper_cm.tolist()]
        other = copied(system)
        assert [other.cm.tolist(), other.proper_cm.tolist()] == connections
        tables = map(other.cause_marginal.compact_factor, other.unit_indices)
        for array in (other.cm, other.proper_cm, *tables):
            assert not array.flags.writeable


def test_purview_units_can_be_labels(standard):
    system = System(standard, (1, 0, 0))
    expected = system.potential_purviews(Direction.CAUSE, (2,), purview_indices=(0, 1))
    assert expected == ((0,), (1,), (0, 1))
    labels = system.unit_labels.coerce_to_labels((0, 1))
    found = system.potential_purviews(Direction.CAUSE, (2,), purview_indices=labels)
    assert found == expected
    with pytest.raises(ValueError, match="out of range"):
        system.potential_purviews(Direction.CAUSE, (2,), purview_indices=(7,))


def test_specify_elements_with_labels(standard):
    substrate = Substrate(standard.joint_tpm(), unit_labels=("A", "B", "C"))
    system = System(substrate, (0, 0, 0), subset=("B", "C"))
    assert system.unit_indices == (1, 2)
    assert tuple(unit.label for unit in system.units) == ("B", "C")
    with config.override(repr_verbosity=0):
        assert str(system) == "System(BC)"


def test_null_concept(s):
    cause = MaximallyIrreducibleCause.from_analysis(
        RepertoireIrreducibilityAnalysis(
            repertoire=s.unconstrained_repertoire(Direction.CAUSE, ()),
            signed_phi=0,
            direction=Direction.CAUSE,
            mechanism=(),
            purview=(),
            partition=None,  # pyright: ignore[reportArgumentType]  # null repertoire
            partitioned_repertoire=None,
        )
    )
    effect = MaximallyIrreducibleEffect.from_analysis(
        RepertoireIrreducibilityAnalysis(
            repertoire=s.unconstrained_repertoire(Direction.EFFECT, ()),
            signed_phi=0,
            direction=Direction.EFFECT,
            mechanism=(),
            purview=(),
            partition=None,  # pyright: ignore[reportArgumentType]  # null repertoire
            partitioned_repertoire=None,
        )
    )
    assert s.null_distinction == Distinction(
        mechanism=(),
        cause=cause,
        effect=effect,
    )


def test_distinction_no_mechanism(s):
    assert s.distinction(()) == s.null_distinction


def test_distinction_nonexistent(s):
    assert not s.distinction((0, 2))


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
@pytest.mark.parametrize(
    "measure", ["GENERALIZED_INTRINSIC_DIFFERENCE", "INTRINSIC_INFORMATION"]
)
def test_intrinsic_specification_uses_the_configured_measure(s, preset, measure):
    units = (Direction.EFFECT, s.unit_indices, s.unit_indices)
    with config.override(**preset, specification_measure=measure):
        found = s.intrinsic_specification(*units)
        assert found == s.intrinsic_specification(*units, specification_measure=measure)
    # The next state is certain, so its intrinsic information is zero.
    assert (found.intrinsic_specification > 0) == (measure != "INTRINSIC_INFORMATION")


def test_iit_3_has_no_configured_measure_for_a_specified_state(s):
    units = (Direction.EFFECT, s.unit_indices, s.unit_indices)
    with IIT_3_CONFIG:
        with pytest.raises(TypeError, match="pass specification_measure="):
            s.intrinsic_specification(*units)
        measure = "GENERALIZED_INTRINSIC_DIFFERENCE"
        found = s.intrinsic_specification(*units, specification_measure=measure)
    assert found.state == (0, 0, 1)


class TestIntrinsicInformationTies:
    """Test that intrinsic_specification() correctly tracks tied states."""

    def test_tied_states_are_stored(self):
        """intrinsic_specification() should populate .ties when states tie.

        AND-XOR at state (0,1): the cause GID is 0.5 for both purview states
        (1,0) and (0,1), creating a tie. Both should appear in .ties.
        """
        net = example_substrates.and_xor_substrate()
        sub = System(net, (0, 1))
        spec = sub.intrinsic_specification(Direction.CAUSE, (0, 1), (0, 1))
        assert len(spec.ties) == 2
        tied_states = {t.state for t in spec.ties}
        assert tied_states == {(0, 1), (1, 0)}

    def test_tied_states_have_equal_ii(self):
        """All tied StateSpecifications must have the same intrinsic information."""
        net = example_substrates.and_xor_substrate()
        sub = System(net, (0, 1))
        spec = sub.intrinsic_specification(Direction.CAUSE, (0, 1), (0, 1))
        ii_values = {float(t.intrinsic_specification) for t in spec.ties}
        assert len(ii_values) == 1, f"Tied states have different II: {ii_values}"

    def test_no_ties_when_unique_max(self):
        """When a single state uniquely maximizes II, ties should have length 1."""
        net = example_substrates.and_xor_substrate()
        sub = System(net, (0, 1))
        spec = sub.intrinsic_specification(Direction.EFFECT, (0, 1), (0, 1))
        # Effect direction should have a unique max (no tie)
        assert len(spec.ties) == 1

    def test_null_sia_resolve_system_state_safe(self):
        """resolve_system_state should be a no-op for NullSIA."""
        from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

        null_sia = NullSystemIrreducibilityAnalysis()
        null_sia.resolve_system_state()  # Should not raise


def test_proper_cause_marginal_kary_returns_factored_view() -> None:
    """proper_cause_marginal for a k=3 system returns per-system-unit factors
    restricted to the system's node indices."""
    from pyphi.core.tpm.factored import FactoredTPM

    rng = np.random.default_rng(99)
    factors = []
    for _ in range(2):
        arr = rng.uniform(size=(3, 3, 3))
        factors.append(arr / arr.sum(axis=-1, keepdims=True))
    sub = Substrate(marginals=factors)
    with config.override(validate_system_states=False):
        sys = System(sub, state=(0, 0))
        proper = sys.proper_cause_marginal
    assert isinstance(proper, FactoredTPM)
    assert proper.n_units == len(sys.unit_indices)
    for i in range(proper.n_units):
        assert proper.factor(i).shape[-1] == 3


def test_proper_cause_marginal_binary_matches_legacy_slice(s) -> None:
    """For binary substrates the per-system-unit on-probability slice of
    ``proper_cause_marginal`` matches the substrate cause TPM's on-probability
    slice for the same unit."""
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.core.tpm.marginalization import CauseMarginals

    substrate_cause = s.cause_marginal
    assert isinstance(substrate_cause, CauseMarginals)
    proper = s.proper_cause_marginal
    assert isinstance(proper, FactoredTPM)
    assert proper.n_units == len(s.unit_indices)
    for slot, node in enumerate(s.unit_indices):
        proper_on = np.squeeze(proper.factor(slot)[..., 1])
        substrate_on = np.squeeze(substrate_cause.factor(node)[..., 1])
        assert np.allclose(proper_on, substrate_on, atol=1e-10)


def test_proper_effect_marginal_kary_returns_factored_view() -> None:
    """proper_effect_marginal for a k=3 system returns per-system-unit factors
    restricted to the system's node indices."""
    from pyphi.core.tpm.factored import FactoredTPM

    rng = np.random.default_rng(99)
    factors = []
    for _ in range(2):
        arr = rng.uniform(size=(3, 3, 3))
        factors.append(arr / arr.sum(axis=-1, keepdims=True))
    sub = Substrate(marginals=factors)
    with config.override(validate_system_states=False):
        sys = System(sub, state=(0, 0))
        proper = sys.proper_effect_marginal
    assert isinstance(proper, FactoredTPM)
    assert proper.n_units == len(sys.unit_indices)
    for i in range(proper.n_units):
        assert proper.factor(i).shape[-1] == 3


def test_proper_effect_marginal_binary_matches_legacy_on_probability(s) -> None:
    """For binary substrates the per-system-unit on-probability slice of
    ``proper_effect_marginal`` reproduces the legacy state-by-unit forward
    on-probability column for that unit — the substrate forward factor's
    on-probability as a function of the full input state."""
    from pyphi.core.tpm.factored import FactoredTPM

    proper = s.proper_effect_marginal
    assert isinstance(proper, FactoredTPM)
    assert proper.n_units == len(s.unit_indices)
    forward = s.substrate.factored_tpm
    for slot, node in enumerate(s.unit_indices):
        proper_on = np.squeeze(proper.factor(slot)[..., 1])
        forward_on = np.squeeze(forward.factor(node)[..., 1])
        assert np.allclose(proper_on, forward_on, atol=1e-10)


def _asymmetric_substrate() -> Substrate:
    """A fully connected, asymmetric 3-unit binary substrate."""
    rng = np.random.default_rng(11)
    return Substrate(tpm=rng.random((8, 3)))


def test_proper_marginals_condition_on_external_indices_overlap() -> None:
    """When external_indices overlaps unit_indices (as in the systems of a
    transition), the proper marginals condition on the external units — not the
    complement of the system — and drop only non-system external input dims."""
    substrate = _asymmetric_substrate()
    state = (1, 0, 1)
    with config.override(validate_system_states=False):
        sys_ = System(
            substrate,
            state,
            subset=(0, 1),
            external_indices=(1, 2),
            background_conditioning="CONDITION_CURRENT_STATE",
            background_state=state,
        )
    proper = sys_.proper_effect_marginal
    # Expected: condition on the external units {1: 0, 2: 1}, then drop only
    # the non-system external axis {2}.
    expected = substrate.factored_tpm.condition({1: 0, 2: 1})
    for slot, node in enumerate(sys_.unit_indices):
        e = np.squeeze(expected.factor(node), axis=(2,))
        assert proper.factor(slot).shape == e.shape
        assert np.allclose(proper.factor(slot), e)
    # Consistent with effect_marginal restricted to the system factors.
    effect = sys_.effect_marginal
    for slot, node in enumerate(sys_.unit_indices):
        assert np.allclose(
            proper.factor(slot), np.squeeze(effect.factor(node), axis=(2,))
        )
    # Cause side: same conditioning and squeeze semantics.
    proper_cause = sys_.proper_cause_marginal
    cause = sys_.cause_marginal
    for slot, node in enumerate(sys_.unit_indices):
        e = np.squeeze(cause.factor(node), axis=(2,))
        assert proper_cause.factor(slot).shape == e.shape
        assert np.allclose(proper_cause.factor(slot), e)


def test_proper_marginals_empty_external_no_crash() -> None:
    """external_indices=() (the AC noise-background pattern) must not crash,
    and must not clamp the non-system unit at its observed state."""
    substrate = _asymmetric_substrate()
    state = (1, 0, 1)
    with config.override(validate_system_states=False):
        sys_ = System(
            substrate,
            state,
            subset=(0, 1),
            external_indices=(),
            background_conditioning="CONDITION_CURRENT_STATE",
        )
    proper_cause = sys_.proper_cause_marginal  # raised ValueError before the fix
    proper_effect = sys_.proper_effect_marginal
    for factored in (proper_cause, proper_effect):
        for slot in range(factored.n_units):
            assert factored.factor(slot).shape == (2, 2, 2)
    # With no external conditioning, the non-system unit is marginalized
    # uniformly — not clamped at its observed state.
    forward = substrate.factored_tpm
    for slot, node in enumerate(sys_.unit_indices):
        expected = forward.factor(node).mean(axis=2)
        assert np.allclose(proper_effect.factor(slot), expected)
        clamped = forward.factor(node)[:, :, state[2], :]
        assert not np.allclose(proper_effect.factor(slot), clamped)


def test_transition_noise_background_proper_cause_marginal() -> None:
    """Public reachability of the empty-external crash:
    Transition(noise_background=True).cause_system.proper_cause_marginal."""
    from pyphi.actual import Transition

    substrate = _asymmetric_substrate()
    transition = Transition(
        substrate,
        before_state=(1, 0, 1),
        after_state=(1, 1, 1),
        cause_indices=(0,),
        effect_indices=(1,),
        noise_background=True,
    )
    proper = transition.cause_system.proper_cause_marginal  # raised before the fix
    assert proper.n_units == 2


# external_indices field tests
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_system_external_indices_default_matches_today(subsys_n1n2) -> None:
    """When external_indices=None (default), resolves to substrate - unit_indices."""
    assert subsys_n1n2.external_indices == (0,)


def test_system_external_indices_full_system_has_empty_default(s) -> None:
    """When unit_indices covers the whole substrate, default external is ()."""
    assert s.external_indices == ()


def test_system_external_indices_explicit_override_accepted(s) -> None:
    """An explicit override is stored and accepted."""
    overridden = System(
        substrate=s.substrate,
        state=s.state,
        subset=(1, 2),
        external_indices=(),
    )
    assert overridden.external_indices == ()


def test_external_units_are_given_like_other_units(s) -> None:
    b, c = s.unit_labels[1:]
    for units in ((1, 2), (2, 1), [2, 1], (c, b), np.array([1, 2])):
        system = System(s.substrate, s.state, subset=(0,), external_indices=units)
        assert system.external_indices == (1, 2)
        assert all(type(i) is int for i in system.external_indices)
    for units, message in ((99,), "range"), ((-1,), "range"), ((1, 1), "more than once"):
        with pytest.raises(ValueError, match=message):
            System(s.substrate, s.state, subset=(0,), external_indices=units)


def test_system_external_indices_included_in_eq(s) -> None:
    """Two Systems differing only in external_indices are not equal."""
    s_default = System(
        substrate=s.substrate,
        state=s.state,
        subset=(0, 1),
    )
    s_override = System(
        substrate=s.substrate,
        state=s.state,
        subset=(0, 1),
        external_indices=(),
    )
    # default resolves to (2,), override is (), so they differ.
    assert s_default.external_indices == (2,)
    assert s_override.external_indices == ()
    assert s_default != s_override


def test_system_external_indices_default_equal_to_explicit_same_value(s) -> None:
    """None-default and explicit-default-value resolve to the same field
    value and therefore compare equal."""
    s_implicit = System(
        substrate=s.substrate,
        state=s.state,
        subset=(0, 1),
    )
    s_explicit = System(
        substrate=s.substrate,
        state=s.state,
        subset=(0, 1),
        external_indices=(2,),
    )
    assert s_implicit == s_explicit
    assert hash(s_implicit) == hash(s_explicit)


def test_system_external_indices_included_in_hash(s) -> None:
    """Hash distinguishes Systems with different external_indices."""
    s1 = System(
        substrate=s.substrate,
        state=s.state,
        subset=(0, 1),
    )
    s2 = System(
        substrate=s.substrate,
        state=s.state,
        subset=(0, 1),
        external_indices=(),
    )
    assert hash(s1) != hash(s2)


def test_system_external_indices_apply_partition_propagates(s) -> None:
    """apply_partition returns new System with external_indices preserved."""
    from pyphi.models.partitions import DirectedBipartition as _DBP

    base = System(
        substrate=s.substrate,
        state=s.state,
        subset=(0, 1),
        external_indices=(),
    )
    new_cut = _DBP(Direction.EFFECT, (0,), (1,), s.substrate.unit_labels)
    cut = base.apply_partition(new_cut)
    assert cut.external_indices == ()


def test_system_external_indices_overlap_with_node_indices_allowed(s) -> None:
    """The override may overlap with unit_indices (the AC use case).

    Validation is disabled because the AC use case (freezing an in-system
    unit at observed state) creates conditioned dynamics that may not
    cover the full state. Reachability is not what this test checks.
    """
    with config.override(validate_system_states=False):
        overlapping = System(
            substrate=s.substrate,
            state=s.state,
            subset=(0, 1, 2),
            external_indices=(1,),
        )
    assert overlapping.external_indices == (1,)


def test_iit3_ces_holds_resolved_distinctions():
    """Under IIT 3.0 the structure has no tied states to resolve, so its
    distinctions are ResolvedDistinctions, not the internal
    UnresolvedDistinctions."""
    import pyphi
    from pyphi.conf import presets
    from pyphi.models import CauseEffectStructure
    from pyphi.models import ResolvedDistinctions

    with config.override(**presets.iit3, progress_bars=False):
        ces = System(pyphi.examples.basic_substrate(), (1, 0, 0)).ces()
        analysis = pyphi.analyze(pyphi.examples.basic_substrate(), (1, 0, 0))
    assert isinstance(ces, CauseEffectStructure)
    assert isinstance(ces.distinctions, ResolvedDistinctions)
    assert analysis.ces == ces
    assert len(ces.distinctions) == 4


@pytest.mark.parametrize("method", ["sia", "ces", "distinctions", "all_distinctions"])
def test_formalism_argument_checks_the_state_under_that_formalism(method):
    """A System built under the default formalism and computed with
    formalism="IIT_3_0" must reject a state IIT 3.0 cannot analyze, as
    pyphi.analyze does, instead of returning a null result."""
    import pyphi
    from pyphi import examples
    from pyphi.conf import presets

    substrate = examples.marshall_2023_fig1_substrate()
    state = (0, 0, 0, 1)
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        pyphi.analyze(substrate, state, subset=(0, 2), formalism="IIT_3_0")
    with config.override(**presets.iit4_2026):
        system = System(substrate, state, subset=(0, 2))
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        getattr(system, method)(formalism="IIT_3_0")


@pytest.mark.parametrize("version", ["iit4_2026", "iit4_2023"])
def test_distinctions_are_those_of_the_structure(version):
    """A distinction that does not agree with the state that the system specifies is
    not part of its structure (Albantakis et al. 2023, Eq. 48)."""
    import pyphi
    from pyphi import examples
    from pyphi.conf import presets

    substrate, state = examples.iit4_2023_fig1a_substrate(), (0, 1, 1)
    with config.override(**getattr(presets, version)):
        system = System(substrate, state)
        structure = system.ces()
        distinctions, every = system.distinctions(), system.all_distinctions()
        assert distinctions == structure.distinctions
        assert (len(distinctions), len(every)) == (6, 7)
        (other,) = (d for d in every if d.mechanism not in distinctions.mechanisms)
        specified = structure.sia.system_state
        assert not (
            other.cause.is_congruent(specified.cause)
            and other.effect.is_congruent(specified.effect)
        )
        assert pyphi.analyze(substrate, state, compute="distinctions") == distinctions
        assert pyphi.analyze(substrate, state, compute="all_distinctions") == every


def test_ces_rejects_results_computed_for_another_system():
    """A precomputed analysis or distinctions of other units or another state
    would silently change the cause-effect structure."""
    from pyphi import examples
    from pyphi.conf import presets

    basic = examples.basic_substrate()
    with config.override(**presets.iit4_2023):
        system = System(basic, (1, 0, 0))
        own = system.ces(sia=system.sia(), distinctions=system.distinctions())
        assert own.big_phi == pytest.approx(system.ces().big_phi)
        other_state = System(basic, (1, 1, 0))
        other_units = System(basic, (1, 0, 0), subset=(1, 2))
        with pytest.raises(ValueError, match="state"):
            system.ces(sia=other_state.sia())
        with pytest.raises(ValueError, match="units"):
            system.ces(sia=other_units.sia())
        with pytest.raises(ValueError, match="mechanism state"):
            system.ces(distinctions=other_state.distinctions())
        with pytest.raises(ValueError, match="outside"):
            other_units.ces(distinctions=system.distinctions())


def test_mic_and_mie_accept_purviews_in_any_order_or_as_labels():
    """An unsorted in-system purview returned a null MICE with φ = 0."""
    from pyphi import examples
    from pyphi.conf import presets

    with config.override(**presets.iit4_2023):
        system = System(examples.basic_substrate(), (1, 0, 0))
        for method in (system.mic, system.mie):
            expected = method((0,), purviews=[(1, 2)])
            for spelled in ([(2, 1)], [("C", "B")]):
                found = method(("A",), purviews=spelled)
                assert found.purview == expected.purview
                assert found.phi == pytest.approx(expected.phi)
        found = system.find_mice(Direction.CAUSE, (0,), purviews=[(2, 1)])
        assert found.phi == pytest.approx(system.mic((0,), purviews=[(1, 2)]).phi)
        assert system.distinction(("A",)) == system.distinction((0,))


@pytest.mark.parametrize(
    ("mechanism", "purviews", "match"),
    [
        ((0,), [(5,)], "out of range"),
        ((0, 0), None, "more than once"),
        (("Z",), None, "unknown unit labels"),
    ],
)
def test_mic_rejects_unknown_units_with_a_clear_message(mechanism, purviews, match):
    from pyphi import examples

    system = System(examples.basic_substrate(), (1, 0, 0))
    with pytest.raises(ValueError, match=match):
        system.mic(mechanism, purviews=purviews)


def test_distinction_considers_only_the_given_purviews():
    with config.override(**presets.iit4_2023):
        system = examples.basic_system()
        assert system.distinction(("C",)).phi == 0.5
        both = system.distinction(("C",), purviews=[("A", "B")])
        assert (both.cause.purview, both.effect.purview) == ((0, 1), (0, 1))
        # A list for one direction applies in place of the common one.
        for options in ({}, {"purviews": [("A", "B")]}):
            one = system.distinction(("C",), effect_purviews=[("A",)], **options)
            assert (one.cause.purview, one.effect.purview) == ((0, 1), (0,))
            one = system.distinction(("C",), cause_purviews=[("A",)], **options)
            assert one.cause.phi == one.phi == 0


def test_mip_queries_accept_a_measure_name():
    import pyphi
    from pyphi import examples

    with config.override(**pyphi.iit4_2026):
        system = System(examples.basic_substrate(), (1, 0, 0))
        named = system.find_mip(
            Direction.CAUSE,
            (0,),
            (1,),
            mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
        )
        assert named.phi == system.find_mip(Direction.CAUSE, (0,), (1,)).phi


def test_a_given_measure_replaces_the_configured_one_under_iit3():
    import pyphi
    from pyphi import examples

    units = (0, 1, 2)
    with config.override(**pyphi.iit3):
        system = System(examples.basic_noisy_selfloop_substrate(), (1, 0, 0))
        configured = system.find_mip(Direction.CAUSE, units, units)
        mip = system.find_mip(Direction.CAUSE, units, units, mechanism_measure="L1")
        partition = system.evaluate_partition(
            Direction.CAUSE,
            units,
            units,
            mip.partition,
            mechanism_measure=resolve_mechanism_measure("L1"),
        )
        with pytest.raises(ValueError, match="specification_measure"):
            system.find_mip(Direction.CAUSE, units, units, specification_measure="L1")
        with config.override(mechanism_phi_measure="L1"):
            expected = system.find_mip(Direction.CAUSE, units, units)
    assert mip.phi == partition.phi == expected.phi != configured.phi


@pytest.mark.parametrize(
    ("query", "error", "match"),
    [
        (
            lambda s: s.find_mip(Direction.CAUSE, (0,), (1,), mechanism_measure="KLD"),
            "MeasureNotCompatibleError",
            "not compatible",
        ),
        (
            lambda s: s.find_mip(Direction.CAUSE, (0,), (1,), state=(0,)),
            "TypeError",
            "specified state",
        ),
        (
            lambda s: s.find_mice("cause", (0,)),
            "ValueError",
            "Direction.CAUSE or Direction.EFFECT",
        ),
        (
            lambda s: s.sia(partition_scheme="directed_bipartition"),
            "ValueError",
            "unknown partition_scheme",
        ),
    ],
    ids=["incompatible measure", "state", "direction", "partition scheme"],
)
def test_mip_query_options_are_checked(query, error, match):
    import pyphi
    from pyphi import examples

    with config.override(**pyphi.iit4_2026):
        system = System(examples.basic_substrate(), (1, 0, 0))
        with pytest.raises(Exception, match=match) as raised:
            query(system)
    assert type(raised.value).__name__ == error


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"partitions": []}, "TypeError", "unexpected keyword argument 'partitions'"),
        ({"state": None}, "TypeError", "IIT 4.0 needs `state`"),
        ({"state": (0,)}, "TypeError", "StateSpecification"),
        ({"mechanism_measure": "KLD"}, "MeasureNotCompatibleError", "not compatible"),
        ({"mechanism_measure": "NOPE"}, "ValueError", "Unknown mechanism measure"),
        ({"direction": "cause"}, "ValueError", "Direction.CAUSE or Direction.EFFECT"),
    ],
)
def test_the_options_for_one_partition_are_checked(options, error, match):
    with config.override(**presets.iit4_2026):
        system = System(examples.basic_substrate(), (1, 0, 0))
        mip = system.find_mip(Direction.CAUSE, (0,), (1,))
        arguments = {
            "direction": Direction.CAUSE,
            "mechanism": (0,),
            "purview": (1,),
            "partition": mip.partition,
            "state": mip.specified_state,
        }
        with pytest.raises(Exception, match=match) as raised:
            system.evaluate_partition(**{**arguments, **options})
        assert type(raised.value).__name__ == error


@pytest.mark.parametrize("preset", ["iit3", "iit4_2023"])
@pytest.mark.parametrize(
    ("mechanism", "purview"), [((0,), (0, 2)), ((0, 1), (0,)), ((0, 1, 2), (0, 2))]
)
def test_partitions_of_other_units_are_refused(preset, mechanism, purview):
    """φ over a partition is about the mechanism and the purview that it divides."""
    pair = Direction.EFFECT, (0, 1), (0, 2)
    partitions = list(mechanism_partitions(mechanism, purview))
    with config.override(**getattr(presets, preset)):
        system = System(examples.basic_substrate(), (1, 0, 0))
        state = system.find_mip(*pair).specified_state
        with pytest.raises(ValueError, match=r"mechanism A,?B and purview A,?C"):
            system.find_mip(*pair, partitions=partitions)
        with pytest.raises(ValueError, match=r"mechanism A,?B and purview A,?C"):
            system.evaluate_partition(*pair, partitions[0], state=state)


@pytest.mark.parametrize(
    ("direction", "purview"), [(Direction.EFFECT, (2,)), (Direction.CAUSE, (0,))]
)
def test_a_state_of_another_purview_is_refused(direction, purview):
    with config.override(**presets.iit4_2023):
        system = System(examples.basic_substrate(), (1, 0, 0))
        state = system.find_mip(Direction.EFFECT, (0, 1), (0,)).specified_state
        mip = system.find_mip(direction, (0, 1), purview)
        with pytest.raises(ValueError, match="EFFECT purview A"):
            system.find_mip(direction, (0, 1), purview, state=state)
        with pytest.raises(ValueError, match="EFFECT purview A"):
            system.evaluate_partition(
                direction, (0, 1), purview, mip.partition, state=state
            )


@pytest.mark.parametrize(
    ("preset", "measure"),
    [("iit4_2026", "GENERALIZED_INTRINSIC_DIFFERENCE"), ("iit3", "L1")],
)
def test_one_partition_can_be_evaluated_with_a_named_measure(preset, measure):
    pair = Direction.CAUSE, (0,), (1,)
    with config.override(**getattr(presets, preset)):
        system = System(examples.basic_substrate(), (1, 0, 0))
        mip = system.find_mip(*pair, mechanism_measure=measure)
        by_name, by_object = (
            system.evaluate_partition(
                *pair,
                mip.partition,
                state=mip.specified_state,
                mechanism_measure=given,
            )
            for given in (measure, resolve_mechanism_measure(measure))
        )
    assert by_name.phi == by_object.phi == pytest.approx(mip.phi)
    assert mip.phi > 0


@pytest.mark.parametrize("value", [0, 1, np.int64(1)])
def test_a_direction_may_be_given_by_value(value):
    """Direction(value) accepts 0 and 1, and so do the mechanism queries."""
    import pyphi
    from pyphi import examples

    with config.override(**pyphi.iit4_2026):
        system = System(examples.basic_substrate(), (1, 0, 0))
        by_value = system.find_mip(value, (0,), (1,))
        assert by_value == system.find_mip(Direction(value), (0,), (1,))
        assert system.find_mice(value, (0,)) == system.find_mice(Direction(value), (0,))


@pytest.mark.parametrize("value", [2, True, "cause", None])
def test_a_direction_other_than_cause_or_effect_is_rejected(value):
    import pyphi
    from pyphi import examples

    with config.override(**pyphi.iit4_2026):
        system = System(examples.basic_substrate(), (1, 0, 0))
        with pytest.raises(ValueError, match=r"Direction\.CAUSE or Direction\.EFFECT"):
            system.find_mip(value, (0,), (1,))


@pytest.mark.parametrize("method", ["sia", "ces", "distinctions", "all_distinctions"])
def test_an_active_override_checks_the_state_under_that_formalism(method):
    """Computing under config.override(**iit3) a System built under IIT 4.0
    must reject a state IIT 3.0 cannot analyze, as formalism= does."""
    import pyphi
    from pyphi import examples
    from pyphi.conf import presets

    substrate = examples.marshall_2023_fig1_substrate()
    state = (0, 0, 0, 1)
    with config.override(**presets.iit4_2026):
        system = System(substrate, state, subset=(0, 2))
    with (
        config.override(**pyphi.iit3),
        pytest.raises(exceptions.StateUnreachableForwardsError),
    ):
        getattr(system, method)()


def test_a_system_built_without_state_validation_is_not_rechecked():
    """validate_system_states=False at construction opts the System out of
    the check, whether or not the override is still active at compute time."""
    import pyphi

    # B, C, D, A XOR B. Here AC=00 is unreachable at fixed BD=01.
    substrate = Substrate(
        np.array(
            [(b, c, d, a ^ b) for d, c, b, a in np.ndindex(2, 2, 2, 2)],
            dtype=float,
        )
    )
    state = (0, 0, 0, 1)
    with config.override(validate_system_states=False):
        system = System(substrate, state, subset=(0, 2))
    with config.override(**pyphi.iit3):
        assert system.sia().phi == 0
    with config.override(**pyphi.iit3, validate_system_states=False):
        assert system.sia().phi == 0


def test_the_partitions_of_a_system_built_without_state_validation_are_not_checked():
    """The background unit A is always OFF, but the system is analyzed with A ON."""
    import pyphi

    substrate = Substrate(
        np.array(
            [
                (0.0, 0.1 + 0.4 * a + 0.4 * c, 0.1 + 0.8 * b)
                for c, b, a in np.ndindex(2, 2, 2)
            ]
        )
    )
    # With the background held in its state, its past is not needed.
    settings = {
        **pyphi.iit4_2026,
        "background_conditioning": "CONDITION_CURRENT_STATE",
    }
    with config.override(**settings, validate_system_states=False):
        system = System(substrate, (1, 1, 1), subset=(1, 2))
        phi = system.sia().phi
    assert phi > 0
    with config.override(**settings):
        assert system.sia().phi == phi


@pytest.mark.parametrize(
    ("name", "kwargs", "state", "subset"),
    [
        ("IIT_4_0_2026", {"seed": 52, "n": 3}, (0, 0, 1), None),
        ("IIT_4_0_2026", {"seed": 18, "n": 3, "alphabet": (3, 2, 2)}, (1, 1, 1), None),
        ("IIT_4_0_2023", {"seed": 81, "n": 4, "extreme": 0.3}, (1, 0, 1, 0), (0, 1, 2)),
        pytest.param(
            "IIT_3_0",
            {"seed": 52, "n": 3},
            (0, 0, 1),
            None,
            marks=skip_if_no_emd_backend,
        ),
    ],
)
def test_ces_from_its_own_precomputed_parts_equals_the_full_computation(
    name, kwargs, state, subset
):
    """System.ces(sia=..., distinctions=...) with the system's own SIA and
    distinctions returns the structure System.ces() computes, distinctions
    and relations included."""
    from pyphi.conf import presets
    from test.hypothesis_utils import random_substrate

    substrate = random_substrate(**kwargs)
    with config.override(**presets.by_name[name]):
        system = System(substrate, state, subset=subset)
        full = system.ces()
        sia, distinctions = system.sia(), system.distinctions()
        for parts in (
            {"sia": sia},
            {"distinctions": distinctions},
            {"distinctions": system.all_distinctions()},
            {"sia": sia, "distinctions": distinctions},
        ):
            assert system.ces(**parts) == full
    assert full.sia.phi > 0 and full.distinctions


def test_named_states_of_the_system_and_the_background():
    from dataclasses import replace

    from pyphi import analyze
    from pyphi import sweep

    sub = Substrate(
        np.array([[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.8, 0.9]]),
        state_space=("off", "on"),
        unit_labels="AB",
    )
    state, bg = ("off", "on"), ("on", "off")
    sys = System(sub, state, background_state=bg)
    assert sys.state == (0, 1)
    assert sys.background_state == (1, 0)
    assert replace(sys).state == sys.state
    partitioned = sys.apply_partition(DirectedBipartition(Direction.EFFECT, (0,), (1,)))
    assert partitioned.state == sys.state
    assert partitioned.background_state == sys.background_state
    assert System(sub, (0, 1), background_state=(1, 0)) == sys
    assert analyze(sub, state, compute=lambda system: system.state) == (0, 1)
    cells = sweep(
        sub, states=[state, bg], compute=lambda system: system.state, parallel=False
    )
    assert cells.results == list(cells.df.state) == [(0, 1), (1, 0)]
    assert sub.inactivate({"B": "off"}) == sub.inactivate({1: 0})
    np.testing.assert_allclose(
        sub.inactivate({"A": "on"}).tpm.row((0, 0))[1], sub.tpm.row((1, 0))[1]
    )


CAUSE, EFFECT = Direction.CAUSE, Direction.EFFECT


@pytest.mark.parametrize("units", [(2,), ("A", "C")])
@pytest.mark.parametrize(
    "query",
    [
        lambda s, units: s.cause_repertoire(units, (0,)),
        lambda s, units: s.cause_repertoire((0,), units),
        lambda s, units: s.effect_repertoire(units, (0,)),
        lambda s, units: s.effect_repertoire((0,), units),
        lambda s, units: s.unconstrained_repertoire(CAUSE, units),
        lambda s, units: s.forward_repertoire(CAUSE, (0,), units),
        lambda s, units: s.forward_probability(CAUSE, (0,), units, (0,) * len(units)),
        lambda s, units: s.unconstrained_forward_repertoire(EFFECT, units, (0,)),
        lambda s, units: s.potential_purviews(CAUSE, units),
        lambda s, units: s.potential_purviews(CAUSE, (0,), purviews=[units]),
        lambda s, units: s.find_mip(CAUSE, units, (0,)),
        lambda s, units: s.find_mip(CAUSE, (0,), units),
        lambda s, units: s.evaluate_partition(CAUSE, (0,), units, None),
        lambda s, units: s.mic(units),
        lambda s, units: s.mie((0,), purviews=[(0,), units]),
        lambda s, units: s.distinction(units),
        lambda s, units: s.distinction((0,), cause_purviews=[units]),
    ],
)
def test_units_outside_the_system_are_rejected(query, units):
    """They belong to the background, so a mechanism or purview cannot have them."""
    with config.override(**presets.iit4_2026):
        system = System(examples.basic_substrate(), (1, 0, 0), subset=(0, 1))
        with pytest.raises(ValueError, match=r"\['C'\] are outside the system"):
            query(system, units)


def test_mixed_units_across_system_queries():
    from pyphi import examples
    from test.conftest import IIT_4_CONFIG

    with IIT_4_CONFIG:
        system = examples.iit4_2023_fig1a_system()
        direct, mixed = (0, 1), (1, "A")
        direction = Direction.EFFECT
        for method in (system.effect_repertoire, system.cause_repertoire):
            np.testing.assert_allclose(method(mixed, ("B",)), method(direct, (1,)))
        assert system.potential_purviews(
            direction, mixed, purviews=[("B",)]
        ) == system.potential_purviews(direction, direct, purviews=[(1,)])
        mip = system.find_mip(direction, direct, (1,))
        assert system.find_mip(direction, mixed, ("B",)) == mip
        opts = {
            "mechanism_measure": resolve_mechanism_measure(
                "GENERALIZED_INTRINSIC_DIFFERENCE"
            ),
            "state": mip.specified_state,
        }
        assert system.evaluate_partition(
            direction, mixed, ("B",), mip.partition, **opts
        ) == system.evaluate_partition(direction, direct, (1,), mip.partition, **opts)
        assert system.find_mice(direction, mixed) == system.find_mice(direction, direct)
        assert system.distinction(mixed) == system.distinction(direct)
        assert system.indices2units(mixed) == system.indices2units((1, 0))


def test_proper_marginals_preserve_state_space_and_cache_per_convention():
    sub = Substrate(
        np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]),
        state_space=(("off", "on"), ("lo", "hi")),
    )
    sys = System(sub, ("off", "hi"))
    assert sys.proper_effect_marginal.state_space == (("off", "on"), ("lo", "hi"))
    assert sys.proper_cause_marginal.state_space == (("off", "on"), ("lo", "hi"))
    with config.override(background_conditioning="CAUSAL_MARGINALIZATION"):
        cm_a = sys.proper_cause_marginal
        assert sys.proper_cause_marginal is cm_a
    with config.override(background_conditioning="CONDITION_CURRENT_STATE"):
        cm_b = sys.proper_cause_marginal
        assert cm_b.state_space == (("off", "on"), ("lo", "hi"))
        assert sys.proper_cause_marginal is cm_b


def test_apply_partition_skips_redundant_reachability_and_isolates_caches(monkeypatch):
    with IIT_4_CONFIG:
        sub = examples.basic_substrate()
        sys = System(sub, (1, 1, 0))
        _ = hash(sys)
        _ = sys._fingerprint
        _ = sys.cm

        calls = 0
        orig = validate.state_reachable

        def spy(s):
            nonlocal calls
            calls += 1
            return orig(s)

        monkeypatch.setattr(validate, "state_reachable", spy)
        part = DirectedBipartition(Direction.CAUSE, (0,), (1, 2))
        cut_sys = sys.apply_partition(part)
        assert calls == 0
        assert cut_sys.partition == part
        assert cut_sys.is_partitioned is True
        assert cut_sys != sys
        assert hash(cut_sys) != hash(sys)
        assert cut_sys._fingerprint != sys._fingerprint
        assert not np.array_equal(cut_sys.cm, sys.cm)
        assert cut_sys.effect_marginal is sys.effect_marginal
        assert cut_sys.cause_marginal is sys.cause_marginal

        # Applying None restores a NullCut equal to the unpartitioned system.
        uncut = cut_sys.apply_partition(None)  # type: ignore[arg-type]
        assert isinstance(uncut.partition, NullCut)
        assert uncut == sys
        assert hash(uncut) == hash(sys)

        # Mismatched partition indices are still rejected.
        bad = DirectedBipartition(Direction.CAUSE, (0,), (1,))
        with pytest.raises(ValueError, match="not equal to"):
            sys.apply_partition(bad)


def test_apply_partition_rechecks_reachability_when_conditioning_changes():
    sub = examples.basic_substrate()
    part = DirectedBipartition(Direction.CAUSE, (0,), (1,))
    with IIT_4_CONFIG:
        # (1, 1, 0) on subset (0, 1) is reachable under CAUSAL_MARGINALIZATION
        # but unreachable when holding background C=0 fixed; apply_partition
        # must recheck reachability under the new conditioning.
        sys_unreach = System(sub, (1, 1, 0), subset=(0, 1))
        with (
            config.override(background_conditioning="CONDITION_CURRENT_STATE"),
            pytest.raises(StateUnreachableForwardsError),
        ):
            sys_unreach.apply_partition(part)

        # (1, 0, 0) on subset (0, 1) is reachable under both conventions;
        # switching conditioning rechecks and updates _checked_conditioning.
        sys_reach = System(sub, (1, 0, 0), subset=(0, 1))
        with config.override(background_conditioning="CONDITION_CURRENT_STATE"):
            cut_sys = sys_reach.apply_partition(part)
            assert cut_sys._checked_conditioning == "CONDITION_CURRENT_STATE"


def test_equal_substrates_and_systems_have_the_same_hash():
    sub1 = examples.basic_substrate()
    sub2 = examples.basic_substrate()
    assert sub1 == sub2
    assert hash(sub1) == hash(sub2)

    with IIT_4_CONFIG:
        s1 = System(sub1, (1, 1, 0))
        s2 = System(sub2, (1, 1, 0))
        assert s1 == s2
        assert hash(s1) == hash(s2)


def test_system_and_substrate_ces_distinctions_options():
    sub = examples.basic_substrate()
    scope = pyphi.CESScope.up_to_order(1)
    with config.override(**pyphi.iit4_2026, progress_bars=False):
        sys = pyphi.System(sub, (1, 0, 0))
        ces_seq = sys.ces(parallel=False, progress=False)
        ces_sub = sub.ces((1, 0, 0), parallel=False, progress=False)
        assert ces_seq == ces_sub

        d_congruent = sys.distinctions(scope=scope, parallel=False, progress=False)
        d_all = sys.all_distinctions(scope=scope, parallel=False, progress=False)
        assert len(d_congruent) <= len(d_all)

        # Positional new_purview on expand_repertoire
        rep_c = sys.cause_repertoire((0,), (1,))
        rep_e = sys.effect_repertoire((0,), (1,))
        assert np.allclose(
            sys.expand_repertoire(Direction.CAUSE, rep_c, (1, 2)),
            sys.expand_repertoire(Direction.CAUSE, rep_c, new_purview=(1, 2)),
        )
        assert np.allclose(
            sys.expand_repertoire(Direction.EFFECT, rep_e, (1, 2)),
            sys.expand_repertoire(Direction.EFFECT, rep_e, new_purview=(1, 2)),
        )
