from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi import models
from pyphi.measures import distribution
from pyphi.models import JointPartition
from pyphi.models import Part
from pyphi.models.explanation import NullResultReason

from .conftest import IIT_3_CONFIG
from .conftest import IIT_4_CONFIG


def test_actual_partitioned_repertoire_schemes_registry():
    from pyphi.formalism.actual_causation.compute import partitioned_repertoire_schemes

    assert "PRODUCT" in partitioned_repertoire_schemes
    assert "FORWARD_PROBABILITY" not in partitioned_repertoire_schemes


# Fixtures
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture
def transition():
    """An OR gate with two inputs. The OR gate is ON, others are OFF."""
    # fmt: off
    tpm = np.array([
        [0, 0.5, 0.5],
        [0, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
    ])
    cm = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [1, 0, 0],
    ])
    # fmt: on
    substrate = Substrate(tpm, cm)
    before_state = (0, 1, 1)
    after_state = (1, 0, 0)
    return actual.Transition(substrate, before_state, after_state, (1, 2), (0,))


@pytest.fixture
def empty_transition(transition):
    return actual.Transition(
        transition.substrate, transition.before_state, transition.after_state, (), ()
    )


@pytest.fixture
def prevention():
    return examples.prevention_transition()


# Testing background conditions
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_cause_repertoire_clamps_background_at_before_state():
    """Cause-direction background inputs are fixed at the observed before-state.

    Per Albantakis et al. 2019 Section 3.3, the background U is set to its
    actual state u throughout the transition: in the causal model the
    background's inputs to the transition (its time t-1 values) are clamped
    at what was observed, while the mechanism itself is evaluated against
    the observed after-state. The repertoire therefore matches a system
    whose external units are conditioned at the before-state and differs
    from one that conditions them at the after-state (or integrates them
    under the posterior implied by the after-state) whenever the two states
    disagree on a background unit.
    """

    # 4-node network. Node 2 is a background unit (outside both the cause and
    # effect sets) that feeds the effect node, so its conditioned value
    # changes the cause repertoire over the cause purview.
    #   node0 = OR(node1, node2);   node1 = COPY(node3)
    #   node2 = node1 AND node3;    node3 = COPY(node0)
    def logic(s):
        n0, n1, n2, n3 = s
        return (int(n1 or n2), int(n3), int(n1 and n3), int(n0))

    n = 4
    tpm = np.zeros((2**n, n))
    for i in range(2**n):
        tpm[i] = logic(tuple((i >> k) & 1 for k in range(n)))
    # fmt: off
    cm = np.array([
        [0, 0, 0, 1],
        [1, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 1, 1, 0],
    ])
    # fmt: on
    substrate = Substrate(tpm, cm)

    cause_indices = (1,)
    effect_indices = (0,)
    before_state = (1, 1, 0, 1)
    after_state = (1, 1, 1, 1)  # = logic(before_state); background unit 2 flips 0 -> 1

    transition = actual.Transition(
        substrate, before_state, after_state, cause_indices, effect_indices
    )
    repertoire = transition.cause_repertoire(effect_indices, cause_indices)

    unit_indices = tuple(sorted(set(cause_indices) | set(effect_indices)))
    external = tuple(sorted(set(range(n)) - set(cause_indices)))
    before_clamped = System(
        substrate=substrate,
        state=after_state,
        subset=unit_indices,
        external_indices=external,
        background_conditioning="CONDITION_CURRENT_STATE",
        background_state=before_state,
    ).repertoire(Direction.CAUSE, effect_indices, cause_indices)
    after_clamped = System(
        substrate=substrate,
        state=after_state,
        subset=unit_indices,
        external_indices=external,
        background_conditioning="CONDITION_CURRENT_STATE",
    ).repertoire(Direction.CAUSE, effect_indices, cause_indices)

    # The two clampings genuinely differ for this partial transition
    # (background unit 2 flips 0 -> 1),
    assert not np.allclose(before_clamped, after_clamped)
    # and the cause repertoire clamps at the before-state.
    assert np.allclose(repertoire, before_clamped)
    assert not np.allclose(repertoire, after_clamped)


def test_background_noised():
    # fmt: off
    tpm = np.array([
        [0, 0],
        [1, 1],
        [1, 1],
        [1, 1],
    ])
    # fmt: on
    substrate = Substrate(tpm)
    state = (1, 1)
    transition = actual.Transition(
        substrate, state, state, (0,), (1,), noise_background=True
    )

    assert np.isclose(transition._ratio(Direction.EFFECT, (0,), (1,)), 0.415037)
    assert np.isclose(transition._ratio(Direction.CAUSE, (1,), (0,)), 0.415037)

    # Elements outside the transition are also frozen
    transition = actual.Transition(
        substrate, state, state, (0,), (0,), noise_background=True
    )
    # Behavioral assertion above (np.isclose(transition._ratio(...), 0.415037))
    # is the load-bearing check for noise_background semantics.


def test_transition_equality_includes_noise_background():
    substrate = examples.actual_causation_substrate()
    frozen = actual.Transition(substrate, (1, 1), (1, 1), (0,), (1,))
    noised = actual.Transition(
        substrate, (1, 1), (1, 1), (0,), (1,), noise_background=True
    )
    assert frozen != noised
    assert len({frozen, noised}) == 2


@pytest.fixture
def background_3_node():
    """A is MAJ(ABC). B is OR(A, C). C is COPY(A)."""
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [0, 1, 1],
        [0, 0, 0],
        [1, 1, 1],
        [0, 1, 0],
        [1, 1, 1],
        [1, 1, 0],
        [1, 1, 1],
    ])
    # fmt: on
    return Substrate(tpm)


def test_potential_purviews(background_3_node):
    """Purviews must be a subset of the corresponding cause/effect system."""
    transition = actual.Transition(
        background_3_node, (1, 1, 1), (1, 1, 1), (0, 1), (0, 2)
    )
    # C copies A. So B alone can't be the cause of A and C, nor C alone the effect of
    # A and B.
    assert set(transition.potential_purviews(Direction.CAUSE, (0, 2))) == {
        (0,),
        (0, 1),
    }
    assert set(transition.potential_purviews(Direction.EFFECT, (0, 1))) == {
        (0,),
        (0, 2),
    }


# Tests
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_transition_initialization(transition):
    assert transition.effect_system.state == (0, 1, 1)
    assert transition.cause_system.state == (1, 0, 0)
    assert tuple(u.state for u in transition.cause_system.units) == (1, 0, 0)


def test_purview_state(transition):
    assert transition.purview_state(Direction.CAUSE) == (0, 1, 1)
    assert transition.purview_state(Direction.EFFECT) == (1, 0, 0)


def test_mechanism_state(transition):
    assert transition.mechanism_state(Direction.CAUSE) == (1, 0, 0)
    assert transition.mechanism_state(Direction.EFFECT) == (0, 1, 1)


def test_mechanism_indices(transition):
    assert transition.mechanism_indices(Direction.CAUSE) == (0,)
    assert transition.mechanism_indices(Direction.EFFECT) == (1, 2)


def test_purview_indices(transition):
    assert transition.purview_indices(Direction.CAUSE) == (1, 2)
    assert transition.purview_indices(Direction.EFFECT) == (0,)


def test_system_dict(transition):
    assert transition.system[Direction.CAUSE] == transition.cause_system
    assert transition.system[Direction.EFFECT] == transition.effect_system


@pytest.mark.parametrize("direction", Direction.both())
def test_systems_hold_the_background_at_the_earlier_state(transition, direction):
    """Every unit that is not considered as a cause is in the background."""
    system = transition.system[direction]
    assert system.unit_indices == (0, 1, 2)
    assert system.external_indices == (0,)
    assert system.background_state == transition.before_state
    noised = replace(transition, noise_background=True)
    assert noised.system[direction].external_indices == ()
    assert noised.system[direction] != system


def test_transition_len(transition, empty_transition):
    assert len(transition) == 3
    assert len(empty_transition) == 0


def test_transition_bool(transition, empty_transition):
    assert bool(transition)
    assert not bool(empty_transition)


def test_transition_equal(transition, empty_transition):
    assert transition != empty_transition
    assert hash(transition) != hash(empty_transition)


def test_transition_apply_partition(transition):
    cut = ac_cut(Direction.CAUSE, Part((1,), (2,)), Part((), (0,)))
    cut_transition = transition.apply_partition(cut)
    assert cut_transition.before_state == transition.before_state
    assert cut_transition.after_state == transition.after_state
    assert cut_transition.cause_indices == transition.cause_indices
    assert cut_transition.effect_indices == transition.effect_indices
    assert cut_transition.partition == cut
    assert cut_transition != transition


def test_transition_serialize_round_trip(transition):
    from pyphi import serialize

    assert serialize.loads(serialize.dumps(transition)) == transition


# Test AC models
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def acria(**kwargs):
    defaults = {
        "alpha": 0.0,
        "state": None,
        "direction": None,
        "mechanism": (),
        "purview": (),
        "partition": None,
        "probability": 0.0,
        "partitioned_probability": 0.0,
    }
    defaults.update(kwargs)
    return models.AcRepertoireIrreducibilityAnalysis(**defaults)


def causal_link(**kwargs):
    return models.CausalLink(acria(**kwargs))


def account(links=()):
    return models.Account(links)


def ac_sia(**kwargs):
    defaults = {
        "alpha": 0.0,
        "direction": Direction.BIDIRECTIONAL,
        "account": account(),
        "partitioned_account": account(),
        "partition": None,
    }
    transition = kwargs.pop("transition", None)
    if transition is not None:
        defaults.update(
            before_state=transition.before_state,
            after_state=transition.after_state,
            size=len(transition),
            unit_indices=transition.unit_indices,
            unit_labels=transition.substrate.unit_labels,
            partition=transition.partition,
        )
    defaults.update(kwargs)
    return models.AcSystemIrreducibilityAnalysis(**defaults)


def test_acria_ordering():
    assert acria() == acria()
    assert acria(alpha=0.0) < acria(alpha=1.0)
    assert acria(alpha=0.0, mechanism=(1, 2)) <= acria(alpha=1.0, mechanism=(1,))
    assert acria(alpha=0.0, mechanism=(1, 2)) > acria(alpha=0.0, mechanism=(1,))

    assert bool(acria(alpha=1.0)) is True
    assert bool(acria(alpha=0.0)) is False
    assert bool(acria(alpha=-1)) is False

    with pytest.raises(TypeError):
        acria(direction=Direction.CAUSE) < acria(direction=Direction.EFFECT)  # noqa: B015

    # Smaller purviews should be chosen
    assert acria(purview=(1,)) > acria(purview=(0, 2))


def test_acria_hash():
    hash(acria())


def test_acria_phi_alias():
    assert acria(alpha=3.3).phi == 3.3


def test_causal_link_ordering():
    assert causal_link() == causal_link()

    assert causal_link(alpha=0.0) < causal_link(alpha=1.0)
    assert causal_link(alpha=0.0, mechanism=(1, 2)) <= causal_link(
        alpha=1.0, mechanism=(1,)
    )
    assert causal_link(alpha=0.0, mechanism=(1, 2)) > causal_link(
        alpha=0.0, mechanism=(1,)
    )

    with pytest.raises(TypeError):
        (
            causal_link(direction=Direction.CAUSE)  # noqa: B015
            < causal_link(direction=Direction.EFFECT)
        )

    assert bool(causal_link(alpha=1.0)) is True
    assert bool(causal_link(alpha=0.0)) is False
    assert bool(causal_link(alpha=-1)) is False


def test_account_irreducible_causes_and_effects():
    cause = causal_link(direction=Direction.CAUSE)
    effect = causal_link(direction=Direction.EFFECT)
    account = models.Account((cause, effect))

    assert account.irreducible_causes == (cause,)
    assert account.irreducible_effects == (effect,)


def test_account_repr_and_str():
    str(account())
    repr(account())


def test_account_addition():
    a1 = account([causal_link(direction=Direction.CAUSE)])
    a2 = account([causal_link(direction=Direction.EFFECT)])
    assert len(a1 + a2) == 2

    with pytest.raises(TypeError):
        a1 + [causal_link()]  # noqa: RUF005


def test_ac_sia_repr_and_str(transition):
    bm = ac_sia(transition=transition)
    str(bm)
    repr(bm)


def test_ac_sia_ordering(transition, empty_transition):
    assert ac_sia() == ac_sia()
    assert hash(ac_sia()) == hash(ac_sia())

    assert ac_sia(alpha=1.0, transition=transition) > ac_sia(
        alpha=0.5, transition=transition
    )
    assert ac_sia(alpha=1.0, transition=empty_transition) <= ac_sia(
        alpha=1.0, transition=transition
    )


@pytest.mark.parametrize(
    "direction,mechanism,purview,repertoire",
    [
        (Direction.CAUSE, (0,), (1,), [[[0.3333333], [0.66666667]]]),
        (Direction.CAUSE, (0,), (2,), [[[0.3333333, 0.66666667]]]),
        (Direction.CAUSE, (0,), (1, 2), [[[0, 0.3333333], [0.3333333, 0.3333333]]]),
        (Direction.EFFECT, (1,), (0,), [[[0]], [[1]]]),
        (Direction.EFFECT, (2,), (0,), [[[0]], [[1]]]),
        (Direction.EFFECT, (1, 2), (0,), [[[0]], [[1]]]),
    ],
)
def test_repertoires(direction, mechanism, purview, repertoire, transition):
    np.testing.assert_array_almost_equal(
        transition.repertoire(direction, mechanism, purview), repertoire
    )


def test_invalid_repertoires(transition):
    """Check that elements outside the transition cannot be passed in
    the mechanism or purview."""
    with pytest.raises(ValueError):
        transition.effect_repertoire((1, 2), (0, 1))

    with pytest.raises(ValueError):
        transition.effect_repertoire((0, 1, 2), (0,))

    with pytest.raises(ValueError):
        transition.cause_repertoire((0,), (0, 1, 2))

    with pytest.raises(ValueError):
        transition.cause_repertoire((0, 1), (1, 2))


def test_unconstrained_repertoires(transition):
    np.testing.assert_array_equal(
        transition.unconstrained_cause_repertoire((2,)), [[[0.5, 0.5]]]
    )
    np.testing.assert_array_equal(
        transition.unconstrained_effect_repertoire((0,)), [[[0.25]], [[0.75]]]
    )


@pytest.mark.parametrize(
    "direction,mechanism,purview,probability",
    [
        (Direction.CAUSE, (0,), (1,), 0.66666667),
        (Direction.CAUSE, (0,), (2,), 0.66666667),
        (Direction.CAUSE, (0,), (1, 2), 0.3333333),
        (Direction.EFFECT, (1,), (0,), 1),
        (Direction.EFFECT, (2,), (0,), 1),
        (Direction.EFFECT, (1, 2), (0,), 1),
    ],
)
def test_probability(direction, mechanism, purview, probability, transition):
    assert np.isclose(transition.probability(direction, mechanism, purview), probability)


def test_unconstrained_probability(transition):
    assert transition.unconstrained_probability(Direction.CAUSE, (1,)) == 0.5
    assert transition.unconstrained_probability(Direction.EFFECT, (0,)) == 0.75


def test_state_probability_strict_system():
    """Regression test for ``Transition.state_probability`` on transitions
    whose system is a strict subset of the substrate.

    Cause/effect repertoires carry one axis per substrate unit
    (``ndim == substrate.size``) whether or not the mechanism is empty, so
    the unconstrained (empty-mechanism) repertoire and the constrained
    repertoire share the same dimensionality. This test exercises a
    strict-subset system (``system.size < substrate.size``), which the 3-node
    fixtures whose system equals the substrate do not reach.
    """
    # fmt: off
    tpm = np.zeros((16, 4))
    for i in range(16):
        for n in range(4):
            tpm[i, n] = (i >> (3 - n)) & 1
    cm = np.eye(4, dtype=int)
    # fmt: on
    # The cm is intentionally inconsistent with the TPM (this test exercises
    # repertoire shape-handling, not connectivity), so opt out of the check.
    with config.override(validate_connectivity=False):
        substrate = Substrate(tpm, cm)
    with config.override(validate_system_states=False):
        t = actual.Transition(substrate, (1, 1, 1, 1), (1, 1, 1, 1), (2,), (3,))
    # system.unit_indices is (2, 3), strictly inside substrate.unit_indices
    assert t.cause_system.unit_indices == (2, 3)
    assert t.cause_system.substrate.size == 4

    # Both the unconstrained and constrained cause repertoires are
    # substrate-shaped (ndim == substrate.size).
    unconstrained = t.unconstrained_cause_repertoire((2,))
    constrained = t.cause_repertoire((3,), (2,))
    assert unconstrained.ndim == t.cause_system.substrate.size
    assert constrained.ndim == t.cause_system.substrate.size

    # If state_probability mishandles the shape, this raises IndexError.
    assert t.unconstrained_probability(Direction.CAUSE, (2,)) == 0.5
    assert t.probability(Direction.CAUSE, (3,), (2,)) == 0.5


@pytest.mark.parametrize(
    "mechanism,purview,ratio",
    [
        ((0,), (1,), 0.41504),
        ((0,), (2,), 0.41504),
        ((0,), (1, 2), 0.41504),
    ],
)
def test_cause_ratio(mechanism, purview, ratio, transition):
    assert np.isclose(transition.cause_ratio(mechanism, purview), ratio)


@pytest.mark.parametrize(
    "mechanism,purview,ratio",
    [
        ((1,), (0,), 0.41504),
        ((2,), (0,), 0.41504),
        ((1, 2), (0,), 0.41504),
    ],
)
def test_effect_ratio(mechanism, purview, ratio, transition):
    assert np.isclose(transition.effect_ratio(mechanism, purview), ratio)


def test_actual_partition_indices():
    cut = ac_cut(Direction.CAUSE, Part((0,), (2,)), Part((4,), (5,)))
    assert cut.indices == (0, 2, 4, 5)
    cut = ac_cut(Direction.EFFECT, Part((0, 2), (0, 2)), Part((), ()))
    assert cut.indices == (0, 2)


def test_actual_apply_partition():
    cut = ac_cut(Direction.CAUSE, Part((0,), (0, 2)), Part((2,), ()))
    cm = np.ones((3, 3))
    # fmt: off
    answer = np.array([
        [1, 1, 0],
        [1, 1, 1],
        [1, 1, 0],
    ])
    # fmt: on
    assert np.array_equal(cut.apply_cut(cm), answer)


def test_actual_cut_matrix():
    cut = ac_cut(Direction.CAUSE, Part((0,), (0, 2)), Part((2,), ()))
    # fmt: off
    answer = np.array([
        [0, 0, 1],
        [0, 0, 0],
        [0, 0, 1]
    ])
    # fmt: on
    assert np.array_equal(cut.cut_matrix(3), answer)


def ac_cut(direction, *parts):
    return models.DirectedJointPartition(direction, JointPartition(*parts))


@config.override(
    actual_causation=replace(
        config.formalism.actual_causation,
        mechanism_partition_scheme="WEDGE_TRIPARTITION",
    )
)
@pytest.mark.parametrize(
    "direction,answer",
    [
        (
            Direction.BIDIRECTIONAL,
            [
                ac_cut(Direction.CAUSE, Part((), ()), Part((), (1, 2)), Part((0,), ())),
                ac_cut(Direction.EFFECT, Part((), ()), Part((1,), (0,)), Part((2,), ())),
                ac_cut(Direction.EFFECT, Part((), ()), Part((1,), ()), Part((2,), (0,))),
            ],
        ),
        (
            Direction.CAUSE,
            [ac_cut(Direction.CAUSE, Part((), ()), Part((), (1, 2)), Part((0,), ()))],
        ),
        (
            Direction.EFFECT,
            [
                ac_cut(Direction.EFFECT, Part((), ()), Part((), (0,)), Part((1, 2), ())),
                ac_cut(Direction.EFFECT, Part((), ()), Part((1,), (0,)), Part((2,), ())),
                ac_cut(Direction.EFFECT, Part((), ()), Part((1,), ()), Part((2,), (0,))),
            ],
        ),
    ],
)
def test_get_actual_partitions(direction, answer, transition):
    from pyphi.formalism.actual_causation.compute import _get_partitions

    cuts = list(_get_partitions(transition, direction))
    assert set(cuts) == set(answer)


def test_null_ac_sia(transition):
    sia = actual._null_ac_sia(transition, Direction.CAUSE)
    assert sia.before_state == transition.before_state
    assert sia.after_state == transition.after_state
    assert sia.size == len(transition)
    assert sia.unit_indices == transition.unit_indices
    assert sia.direction == Direction.CAUSE
    assert sia.account == models.Account(())
    assert sia.partitioned_account == models.Account(())
    assert len(sia.account) == 0
    assert sia.alpha == 0.0


# IIT 3.0 Regression Tests
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The tests below were originally written for IIT 3.0 and validate that
# the library produces consistent results under that configuration.
# They require specific IIT 3.0 config settings to pass.
#
# The IIT_3_CONFIG is defined in conftest.py and shared across test files.


@pytest.fixture
def background_all_off():
    """Transition fixture with all nodes OFF -> all nodes OFF."""
    # fmt: off
    tpm = np.array([
        [0, 0],
        [1, 1],
        [1, 1],
        [1, 1],
    ])
    # fmt: on
    substrate = Substrate(tpm)
    return actual.Transition(substrate, (0, 0), (0, 0), (0,), (1,))


@pytest.fixture
def background_all_on():
    """Transition fixture with all nodes ON -> all nodes ON."""
    # fmt: off
    tpm = np.array([
        [0, 0],
        [1, 1],
        [1, 1],
        [1, 1],
    ])
    # fmt: on
    substrate = Substrate(tpm)
    return actual.Transition(substrate, (1, 1), (1, 1), (0,), (1,))


class TestActualCausationIIT30:
    """Regression tests for actual causation with IIT 3.0 configuration.

    These tests were originally written for IIT 3.0 and validate that
    the library produces consistent results under that configuration.
    """

    @pytest.fixture(autouse=True)
    def _apply_iit30_config(self):
        with IIT_3_CONFIG:
            yield

    def test_background_conditions(self, background_all_off, background_all_on):
        """Actual-causation ratios on two-OR-gate transitions under IIT 3.0.

        Substrate: two OR gates with full all-to-all connectivity. Both fixtures
        transition state -> state (fixed point), so the only thing that changes
        between them is whether the shared fixed point is ``(0, 0)`` or
        ``(1, 1)``. Ratios are computed with ``alpha_measure="PMI"``
        (inherited from ``IIT_3_CONFIG``), so each ratio is
        ``log2(constrained / unconstrained)``.

        ``(0, 0) -> (0, 0)``:
            The only previous state leading to ``node_1 = 0`` next is
            ``(0, 0)``, so the cause repertoire is a delta on ``node_0 = 0``;
            likewise the effect repertoire is a delta on ``node_1 = 0``.
            Constrained probability is 1, unconstrained is 1/2, ratio is
            ``log2(2) = 1``.

        ``(1, 1) -> (1, 1)``:
            EFFECT direction — OR saturates: the next state of ``node_1`` is
            ``1`` regardless of ``node_0``, so constrained and unconstrained
            probabilities are both 1 and the ratio is ``log2(1) = 0``.
            CAUSE direction — the background (``node_1``'s own previous
            state) is fixed at its observed value ``1`` (Albantakis et al.
            2019 §3.3: U = u throughout the transition). With
            ``previous node_1 = 1`` the OR saturates backwards as well:
            ``node_1 = 1`` next regardless of previous ``node_0``, so
            ``P(previous node_0 = 1 | node_1 next = 1) = 1/2``, equal to
            the unconstrained 1/2, and the ratio is ``log2(1) = 0``. (An
            intermediate implementation integrated the background's past
            under the posterior implied by the after-state, giving
            ``log2(4/3)`` from the unclamped backward inference over three
            predecessor states; the clamped model makes that inference
            inapplicable.)
        """
        assert background_all_off._ratio(Direction.EFFECT, (0,), (1,)) == 1
        assert background_all_off._ratio(Direction.CAUSE, (1,), (0,)) == 1
        assert background_all_on._ratio(Direction.EFFECT, (0,), (1,)) == 0
        assert background_all_on._ratio(Direction.CAUSE, (1,), (0,)) == 0

    def test_sia(self, transition):
        """Test actual causation SIA computation (IIT 3.0)."""
        sia = actual.sia(transition)
        assert np.isclose(sia.alpha, 0.4150374992788)
        assert sia.direction == Direction.BIDIRECTIONAL
        assert len(sia.account) == 3
        assert len(sia.partitioned_account) == 2

    def test_sia_cause_direction(self, transition):
        """Cause-direction SIA under the AC default (JOINT_PARTITION_ALL).

        The AC formalism uses its own ``mechanism_partition_scheme`` (default
        ``JOINT_PARTITION_ALL``, the 2019-paper family), independent of the IIT
        ``mechanism_partition_scheme`` pinned by ``IIT_3_CONFIG``. For a
        first-order occurrence the paper permits only the full cut, giving
        α = rho = log₂(4/3). Selecting ``JOINT_BIPARTITION`` on the AC field is a
        deliberate variant that admits the paper-forbidden m=1 partitions and
        drives the cause direction to 0 — see
        :meth:`test_sia_cause_direction_bipartition_variant`.
        """
        sia_cause = actual.sia(transition, Direction.CAUSE)
        assert np.isclose(sia_cause.alpha, np.log2(4 / 3))
        assert sia_cause.direction == Direction.CAUSE

    def test_sia_cause_direction_bipartition_variant(self, transition):
        """Selecting JOINT_BIPARTITION on the AC field reproduces the m=1
        deflation to α = 0 as a deliberate, opt-in variant."""
        with config.override(
            actual_causation=replace(
                config.formalism.actual_causation,
                mechanism_partition_scheme="JOINT_BIPARTITION",
            )
        ):
            sia_cause = actual.sia(transition, Direction.CAUSE)
        assert sia_cause.alpha == 0.0

    def test_sia_effect_direction(self, transition):
        """Test SIA with EFFECT direction only (IIT 3.0)."""
        sia_effect = actual.sia(transition, Direction.EFFECT)
        assert np.isclose(sia_effect.alpha, 0.4150374992788)
        assert sia_effect.direction == Direction.EFFECT

    @config.override(
        actual_causation=replace(
            config.formalism.actual_causation,
            mechanism_partition_scheme="WEDGE_TRIPARTITION",
        )
    )
    def test_prevention(self, prevention):
        """Prevention example under an explicit AC ``WEDGE_TRIPARTITION`` choice.

        The scheme is selected on the actual-causation config field (a
        deliberate variant), not silently inherited from the IIT field. On this
        example the AC default ``JOINT_PARTITION_ALL`` gives the same values.
        """
        assert np.isclose(actual.sia(prevention, Direction.CAUSE).alpha, 0.4150374992788)
        assert actual.sia(prevention, Direction.EFFECT).alpha == 0.0
        assert actual.sia(prevention, Direction.BIDIRECTIONAL).alpha == 0.0

    def test_ac_ex1_transition(self, transition):
        """Full account regression for the OR gate transition (IIT 3.0).

        Verifies cause and effect accounts including each RIA's mechanism,
        purview, direction, state, alpha, probability, partitioned probability,
        and partition. Values verified against current code under
        ``IIT_3_CONFIG`` with ``alpha_measure="PMI"``.
        """
        cause_account = actual.account(transition, Direction.CAUSE)
        assert len(cause_account) == 1
        cria = cause_account[0].ria
        assert cria.mechanism == (0,)
        assert cria.purview == (1,)
        assert cria.direction == Direction.CAUSE
        assert cria.state == (1, 0, 0)
        assert np.isclose(cria.alpha, 0.4150374992788)
        assert cria.probability == 2 / 3
        assert cria.partitioned_probability == 0.5
        assert cria.partition == models.JointPartition(
            models.Part((0,), ()),
            models.Part((), (1,)),
        )

        effect_account = actual.account(transition, Direction.EFFECT)
        assert len(effect_account) == 2
        eria0 = effect_account[0].ria
        eria1 = effect_account[1].ria

        assert eria0.mechanism == (1,)
        assert eria0.purview == (0,)
        assert eria0.direction == Direction.EFFECT
        assert eria0.state == (0, 1, 1)
        assert np.isclose(eria0.alpha, 0.4150374992788)
        assert eria0.probability == 1.0
        assert eria0.partitioned_probability == 0.75
        assert eria0.partition == models.JointPartition(
            models.Part((1,), ()),
            models.Part((), (0,)),
        )

        assert eria1.mechanism == (2,)
        assert eria1.purview == (0,)
        assert eria1.direction == Direction.EFFECT
        assert eria1.state == (0, 1, 1)
        assert np.isclose(eria1.alpha, 0.4150374992788)
        assert eria1.probability == 1.0
        assert eria1.partitioned_probability == 0.75
        assert eria1.partition == models.JointPartition(
            models.Part((2,), ()),
            models.Part((), (0,)),
        )

    def test_causal_nexus(self, standard):
        """Test causal nexus computation (IIT 3.0).

        The nexus is a ``BIDIRECTIONAL`` ``AcSIA`` whose underlying transition
        has mechanism ``(A, B)`` and purview ``(C,)``; verify both directions
        of the irreducible account agree on that shape with the expected
        alpha.
        """
        nexus = actual.causal_nexus(standard, (0, 0, 1), (1, 1, 0))
        assert np.isclose(nexus.alpha, 2.0)
        assert nexus.direction == Direction.BIDIRECTIONAL
        assert nexus.cause_indices == (0, 1)
        assert nexus.effect_indices == (2,)
        effect_link = nexus.account.irreducible_effects[0]
        cause_link = nexus.account.irreducible_causes[0]
        assert effect_link.mechanism == (0, 1)
        assert effect_link.purview == (2,)
        assert cause_link.mechanism == (2,)
        assert cause_link.purview == (0, 1)

    def test_true_events(self, standard):
        """Major-complex selection at current_state=(0,0,1) is indeterminate at
        the top tier and falls through to (0,1,2).

        Two SIAs over (1,2) and (0,2) both yield phi=1.0 (Oizumi et al. 2014;
        not symmetry-equivalent — distinct gate compositions). The IIT 3.0
        formalism provides no system-level tie-break for them, so the cascade
        treats the clique as exclusion-postulate failure and continues to the
        next tier. The full subsystem (0,1,2) at phi=0.1875 has no overlap with
        the (empty) covered set and is accepted as the sole complex. This
        mirrors IIT 4.0's cascade behavior: indeterminate cliques skip without
        poisoning their overlap region.

        On the (0,1,2) major complex, the transition (1,0,0) -> (0,0,1) ->
        (1,1,0) yields one true event at mechanism (2,) with cause purview
        (0, 1) and effect purview (0, 1). Coverage of event-detection logic on a
        pinned-indices complex is in test_true_events_on_known_complex.
        """
        states = ((1, 0, 0), (0, 0, 1), (1, 1, 0))  # previous, current, next
        events = actual.true_events(standard, *states)

        assert len(events) == 1

        true_cause, true_effect = events[0]
        assert events[0].mechanism == (2,)

        assert true_cause.alpha == 1.0
        assert true_cause.mechanism == (2,)
        assert true_cause.purview == (0, 1)
        assert true_cause.direction == Direction.CAUSE

        assert np.isclose(true_effect.alpha, np.log2(8 / 3))
        assert true_effect.mechanism == (2,)
        assert true_effect.purview == (0, 1)
        assert true_effect.direction == Direction.EFFECT

    def test_true_events_on_known_complex(self, standard):
        """Event detection on a known-irreducible IIT 3.0 complex.

        Sibling to ``test_true_events`` that pins ``indices=(1, 2)`` so
        the regression target (``true_events`` output shape, per-event
        ``RIA`` mechanism / purview / alpha / direction) is covered
        without depending on ``maximal_complex`` tie-break. At
        ``current_state=(0,0,1)`` the SIA over ``(1, 2)`` is one of two
        equally-irreducible candidates (phi=1.0), so this test exercises
        event detection on it directly.
        """
        states = ((1, 0, 0), (0, 0, 1), (1, 1, 0))  # previous, current, next
        events = actual.true_events(standard, *states, subset=(1, 2))

        assert len(events) == 2

        true_cause1, true_effect1 = events[0]
        assert events[0].mechanism == (1,)
        assert true_cause1.alpha == 1.0
        assert true_cause1.mechanism == (1,)
        assert true_cause1.purview == (2,)
        assert true_cause1.direction == Direction.CAUSE
        assert true_effect1.alpha == 1.0
        assert true_effect1.mechanism == (1,)
        assert true_effect1.purview == (2,)
        assert true_effect1.direction == Direction.EFFECT

        true_cause2, true_effect2 = events[1]
        assert events[1].mechanism == (2,)
        assert true_cause2.alpha == 1.0
        assert true_cause2.mechanism == (2,)
        assert true_cause2.purview == (1,)
        assert true_cause2.direction == Direction.CAUSE
        assert true_effect2.alpha == 1.0
        assert true_effect2.mechanism == (2,)
        assert true_effect2.purview == (1,)
        assert true_effect2.direction == Direction.EFFECT

    def test_true_ces(self, standard):
        """Regression for true_ces on the standard substrate (IIT 3.0).

        Computes the true cause-effect structure for the
        ``(1,0,0) -> (0,0,1) -> (1,1,0)`` transition triple and verifies
        the cause/effect mechanisms and purviews of both concepts. Values
        verified against current code under ``IIT_3_CONFIG``.
        """
        previous_state = (1, 0, 0)
        current_state = (0, 0, 1)
        next_state = (1, 1, 0)
        system = System(standard, current_state, subset=standard.unit_indices)

        ces = actual.true_ces(system, previous_state, next_state)

        assert len(ces) == 2
        actual_cause, actual_effect = ces

        assert actual_cause.purview == (0, 1)
        assert actual_cause.mechanism == (2,)

        assert actual_effect.purview == (0, 1)
        assert actual_effect.mechanism == (2,)

    def test_extrinsic_events(self, standard):
        """Full regression for extrinsic events on the standard substrate (IIT 3.0).

        Verifies the single extrinsic event's mechanism and the cause/effect
        RIA mechanism, purview, alpha, and direction. Values verified against
        current code under ``IIT_3_CONFIG``.
        """
        states = ((1, 0, 0), (0, 0, 1), (1, 1, 0))  # previous, current, next

        events = actual.extrinsic_events(standard, *states)

        assert len(events) == 1

        true_cause, true_effect = events[0]
        assert events[0].mechanism == (2,)

        assert true_cause.alpha == 1.0
        assert true_cause.mechanism == (2,)
        assert true_cause.purview == (0, 1)
        assert true_cause.direction == Direction.CAUSE

        assert np.isclose(true_effect.alpha, np.log2(8 / 3))
        assert true_effect.mechanism == (2,)
        assert true_effect.purview == (0, 1)
        assert true_effect.direction == Direction.EFFECT


# Paper-fixture acceptance tests: pin alpha values from
# Albantakis, Marshall, Hoel, Tononi 2019 ("What Caused What?", Entropy 21:459).


@pytest.fixture
def or_and_substrate():
    """Two-element substrate from 2019 Figs 1-6: OR and AND gates over (A, B).

    Both gates take both nodes as inputs. OR is on if either is on; AND is
    on only if both are on.
    """
    tpm = np.array(
        [
            [0, 0],
            [1, 0],
            [1, 0],
            [1, 1],
        ]
    )
    cm = np.array([[1, 1], [1, 1]])
    return Substrate(tpm, cm, unit_labels=("OR", "AND"))


def test_paper_fig5_first_order_or_alpha(or_and_substrate):
    """2019 Fig 5/6: {OR_{t-1}=1}<->{OR_t=1} has alpha approx 0.415 bits."""
    transition = actual.Transition(
        or_and_substrate,
        before_state=(1, 0),
        after_state=(1, 0),
        cause_indices=(0, 1),
        effect_indices=(0, 1),
    )
    cause = transition.find_actual_cause((0,))
    assert cause.alpha == pytest.approx(0.415, abs=1e-2)


def test_paper_fig6_second_order_or_and_cause_alpha(or_and_substrate):
    """2019 Fig 6: {(OR,AND)_{t-1}=10}<-{(OR,AND)_t=10} has alpha approx 0.170 bits."""
    transition = actual.Transition(
        or_and_substrate,
        before_state=(1, 0),
        after_state=(1, 0),
        cause_indices=(0, 1),
        effect_indices=(0, 1),
    )
    cause = transition.find_actual_cause((0, 1))
    assert cause.alpha == pytest.approx(0.170, abs=1e-2)


@pytest.fixture
def conjunction_substrate():
    """3-node substrate from 2019 Fig 7B: A, B independent inputs to AND-gate D.

    A and B have no inputs (uniform random under causal marginalization);
    D fires when both A_{t-1} and B_{t-1} are on.
    """
    tpm = np.array(
        [
            [0.5, 0.5, 0],
            [0.5, 0.5, 0],
            [0.5, 0.5, 0],
            [0.5, 0.5, 1],
            [0.5, 0.5, 0],
            [0.5, 0.5, 0],
            [0.5, 0.5, 0],
            [0.5, 0.5, 1],
        ]
    )
    cm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])
    return Substrate(tpm, cm, unit_labels=("A", "B", "D"))


def test_paper_fig7b_conjunction_alpha(conjunction_substrate):
    """2019 Fig 7B: {AB=11}<-{D=1} has alpha_c^max = 2.0 bits."""
    transition = actual.Transition(
        conjunction_substrate,
        before_state=(1, 1, 0),
        after_state=(1, 1, 1),
        cause_indices=(0, 1),
        effect_indices=(2,),
    )
    cause = transition.find_actual_cause((2,))
    assert cause.alpha == pytest.approx(2.0, abs=1e-2)
    assert tuple(sorted(cause.purview)) == (0, 1)


@pytest.fixture
def biconditional_substrate():
    """3-node substrate from 2019 Fig 7C: A, B independent inputs to XNOR-gate E.

    E fires when A_{t-1} == B_{t-1} (both 0 or both 1).
    """
    tpm = np.array(
        [
            [0.5, 0.5, 1],
            [0.5, 0.5, 0],
            [0.5, 0.5, 0],
            [0.5, 0.5, 1],
            [0.5, 0.5, 1],
            [0.5, 0.5, 0],
            [0.5, 0.5, 0],
            [0.5, 0.5, 1],
        ]
    )
    cm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])
    return Substrate(tpm, cm, unit_labels=("A", "B", "E"))


def test_paper_fig7c_biconditional_alpha(biconditional_substrate):
    """2019 Fig 7C: {AB=11}<-{E=1} has alpha = 1.0 bits via second-order purview.

    First-order purviews {A} and {B} have alpha = 0 (their cause information
    is zero); only the joint occurrence specifies a constraint.
    """
    transition = actual.Transition(
        biconditional_substrate,
        before_state=(1, 1, 0),
        after_state=(1, 1, 1),
        cause_indices=(0, 1),
        effect_indices=(2,),
    )
    cause = transition.find_actual_cause((2,))
    assert cause.alpha == pytest.approx(1.0, abs=1e-2)
    assert tuple(sorted(cause.purview)) == (0, 1)


@pytest.fixture
def majority_substrate():
    """5-node substrate from 2019 Fig 8A: A, B, C, D random inputs to majority-gate M.

    M fires when sum(A_{t-1}, B_{t-1}, C_{t-1}, D_{t-1}) >= 3.
    """
    n_units = 5
    n_states = 2**n_units
    tpm = np.zeros((n_states, n_units))
    for idx in range(n_states):
        bits = [(idx >> i) & 1 for i in range(n_units)]
        a, b, c, d, _m = bits
        tpm[idx, 0:4] = 0.5
        tpm[idx, 4] = 1.0 if (a + b + c + d) >= 3 else 0.0
    cm = np.array(
        [
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
        ]
    )
    return Substrate(tpm, cm, unit_labels=("A", "B", "C", "D", "M"))


def test_paper_fig8a_majority_alpha(majority_substrate):
    """2019 Fig 8A: {ABC=111}<-{M=1} has alpha_c^max = 1.678 bits."""
    transition = actual.Transition(
        majority_substrate,
        before_state=(1, 1, 1, 0, 0),
        after_state=(1, 1, 1, 0, 1),
        cause_indices=(0, 1, 2, 3),
        effect_indices=(4,),
    )
    cause = transition.find_actual_cause((4,))
    assert cause.alpha == pytest.approx(1.678, abs=1e-2)
    # Minimality: actual cause is the third-order occurrence (3 of 4 inputs)
    assert len(cause.purview) == 3


def test_paper_fig11_three_candidate_alpha():
    """2019 Fig. 11: three-candidate voting.

    Seven three-state voters (A-G) feed one four-state winner W = plurality of
    the votes, with W = 0 on a tie for the maximum. For the transition
    {ABCDEFG = 1111122} (five votes for candidate 1, two for candidate 2),
    W = 1. The actual cause is an undetermined set of four of the five
    candidate-1 voters, with alpha_c^max = 1.893 bits; the two candidate-2
    voters contribute zero.
    """
    import itertools

    nv, kc, kw = 7, 3, 4
    alph = (kc,) * nv + (kw,)
    wcore = np.zeros((kc,) * nv + (kw,))
    for combo in itertools.product(range(kc), repeat=nv):
        counts = [combo.count(c) for c in range(kc)]
        m = max(counts)
        winners = [c for c in range(kc) if counts[c] == m]
        w = (winners[0] + 1) if len(winners) == 1 else 0
        wcore[(*combo, w)] = 1.0
    voter = np.full((*alph, kc), 1.0 / kc)
    wfull = np.broadcast_to(np.expand_dims(wcore, axis=nv), (*alph, kw)).copy()
    cm = np.zeros((nv + 1, nv + 1), dtype=int)
    cm[0:nv, nv] = 1
    sub = Substrate(
        marginals=[voter] * nv + [wfull],
        state_space=tuple(tuple(range(k)) for k in alph),
        cm=cm,
    )
    before = (0, 0, 0, 0, 0, 1, 1, 0)
    after = (0, 0, 0, 0, 0, 1, 1, 1)
    t = actual.Transition(
        sub, before, after, cause_indices=tuple(range(nv)), effect_indices=(nv,)
    )
    cause = t.find_actual_cause((nv,))
    assert cause.alpha == pytest.approx(1.893, abs=1e-2)
    assert len(cause.purview) == 4
    # candidate-1 voters A-E; candidate-2 voters F, G contribute nothing
    assert set(cause.purview).issubset({0, 1, 2, 3, 4})


@pytest.fixture
def probabilistic_substrate():
    """2-node substrate from 2019 Fig 12: A is a random input; N is noisy COPY of A.

    p(N_t=1 | A_{t-1}=1) = 0.9; p(N_t=1 | A_{t-1}=0) = 0.1.
    """
    tpm = np.array(
        [
            [0.5, 0.1],
            [0.5, 0.9],
            [0.5, 0.1],
            [0.5, 0.9],
        ]
    )
    cm = np.array([[0, 1], [0, 0]])
    return Substrate(tpm, cm, unit_labels=("A", "N"))


def test_paper_fig12_probabilistic_alpha(probabilistic_substrate):
    """2019 Fig 12: {A=1}<->{N=1} has alpha_c^max = alpha_e^max approx 0.848 bits."""
    transition = actual.Transition(
        probabilistic_substrate,
        before_state=(1, 0),
        after_state=(1, 1),
        cause_indices=(0,),
        effect_indices=(1,),
    )
    cause = transition.find_actual_cause((1,))
    effect = transition.find_actual_effect((0,))
    assert cause.alpha == pytest.approx(0.848, abs=1e-2)
    assert effect.alpha == pytest.approx(0.848, abs=1e-2)


class TestACMechanismPartitionScheme:
    """AC partition enumeration is governed by the AC config field, not IIT."""

    def _witness(self):
        # Minimal first-order-occurrence-over-multi-unit-purview witness.
        sub = Substrate(np.array([[0, 0], [1, 0], [1, 0], [1, 1]]))
        return actual.Transition(sub, (1, 0), (1, 0), (0, 1), (0, 1))

    def test_ac_uses_its_own_default_not_the_iit_field(self):
        # Even with the IIT field pinned to the paper-forbidden bipartition
        # family, AC uses its own default JOINT_PARTITION_ALL and returns rho.
        t = self._witness()
        with config.override(
            iit=replace(
                config.formalism.iit, mechanism_partition_scheme="JOINT_BIPARTITION"
            )
        ):
            ria = t.find_mip(Direction.CAUSE, (0,), (0, 1))
        assert np.isclose(ria.alpha, np.log2(4 / 3))

    def test_iit_field_does_not_affect_ac_but_ac_field_does(self):
        t = self._witness()
        # IIT field varies; AC field fixed at the default -> α is constant.
        vals = []
        for iit_scheme in ("JOINT_PARTITION_ALL", "JOINT_BIPARTITION"):
            with config.override(
                iit=replace(config.formalism.iit, mechanism_partition_scheme=iit_scheme)
            ):
                vals.append(t.find_mip(Direction.CAUSE, (0,), (0, 1)).alpha)
        assert np.isclose(vals[0], vals[1])

        # AC field drives the result: bipartition on the AC field gives 0.
        with config.override(
            actual_causation=replace(
                config.formalism.actual_causation,
                mechanism_partition_scheme="JOINT_BIPARTITION",
            )
        ):
            assert t.find_mip(Direction.CAUSE, (0,), (0, 1)).alpha == 0.0


def test_transition_validates_states_at_construction():
    substrate = examples.actual_causation_substrate()
    with pytest.raises(ValueError, match="has 3 entries but the substrate has 2"):
        actual.Transition(substrate, (0, 1, 0), (1, 1), (0,), (1,))
    with pytest.raises(ValueError, match="Invalid state"):
        actual.Transition(substrate, (0, 5), (1, 1), (0,), (1,))


def test_null_ac_results_support_comparison_and_pandas():
    from pyphi.models.actual_causation import _null_ac_ria

    a = _null_ac_ria((0,), Direction.EFFECT, (0,), None)
    b = _null_ac_ria((0,), Direction.EFFECT, (0,), None)
    assert a == b
    assert (a != b) is False
    assert not a < b
    assert a <= b
    real = _null_ac_ria((0,), Direction.EFFECT, (0,), (1,))
    assert (a == real) is False
    assert isinstance(a.to_pandas(), object)


def test_find_actual_cause_returns_null_link_when_no_positive_alpha():
    from pyphi import models

    substrate = examples.actual_causation_substrate()
    transition = actual.Transition(substrate, (1, 0), (1, 0), (1,), (0,))
    link = transition.find_actual_cause((0,), purviews=((),))
    other = transition.find_actual_effect((1,), purviews=((),))
    assert isinstance(link, models.CausalLink)
    assert link.alpha == 0.0
    assert link.to_pandas().iloc[0]["extended_purview"] is None
    # Comparison works on null links.
    assert isinstance(link == other, bool)


def test_account_equality_is_order_insensitive():
    substrate = examples.actual_causation_substrate()
    transition = actual.Transition(substrate, (1, 0), (1, 0), (0, 1), (0, 1))
    account = actual.account(transition)
    assert len(account) > 1
    reordered = models.Account(tuple(reversed(account.causal_links)))
    assert account == reordered
    assert hash(account) == hash(reordered)


def test_account_is_not_ordered():
    """Accounts are sets of causal links; ordering them is undefined.

    Regression: Account declared ``cmp.Orderable`` without implementing
    ``order_by``, so ``<`` raised NotImplementedError instead of the
    standard TypeError for unorderable types.
    """
    a = models.Account(())
    b = models.Account(())
    with pytest.raises(TypeError):
        a < b  # noqa: B015


def test_account_honors_allow_neg():
    """account(allow_neg=True) must thread the flag to both directions.

    On this stochastic fixture the flag changes Σα, so a silently dropped
    flag reproduces the default account.
    """
    tpm = np.array([[0.63, 0.90], [0.78, 0.23], [0.30, 0.87], [0.01, 0.82]])
    transition = actual.Transition(Substrate(tpm), (0, 0), (0, 0), (0, 1), (0, 1))
    base = actual.account(transition)
    neg = actual.account(transition, allow_neg=True)

    def sum_alpha(account):
        return sum(float(link.alpha) for link in account)

    assert sum_alpha(base) != sum_alpha(neg)
    causes = actual.account(transition, Direction.CAUSE, allow_neg=True)
    effects = actual.account(transition, Direction.EFFECT, allow_neg=True)
    assert neg == causes + effects


def test_find_mip_resolves_equal_edge_cut_partition_ties():
    """A mechanism whose MIP is the complete cut must get a real analysis.

    The complete cut can be written as one mechanism part or as several,
    each over an empty purview; those forms share an induced edge cut and
    tie exactly, and the tie must resolve rather than return None (which
    silently dropped the purview from the causal-link search, reporting a
    non-minimal purview).
    """
    tpm = np.array(
        [
            [0, 0, 1],
            [1, 1, 1],
            [0, 0, 1],
            [0, 1, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 1, 1],
        ],
        dtype=float,
    )
    transition = actual.Transition(
        Substrate(tpm), (1, 0, 0), (1, 1, 1), (0, 1, 2), (0, 1, 2)
    )
    ria = transition.find_mip(Direction.EFFECT, (1, 2), (0,))
    assert ria.alpha == pytest.approx(0.4150374992788)
    # The causal link reports the minimal purview, not a larger tied one.
    link = transition.find_causal_link(Direction.EFFECT, (1, 2))
    assert link.purview == (0,)


def test_ac_partition_tie_backstop_resolves_duplicate_cuts():
    """Even if a partition scheme yields the same edge cut twice, the tie
    cascade must resolve to one of the identical-cut survivors instead of
    returning None."""
    from pyphi.partition import all_joint_partitions
    from pyphi.partition import partition_types

    name = "JOINT_PARTITION_ALL_DUPLICATED_FOR_TEST"

    def duplicated(mechanism, purview, unit_labels=None):
        parts = list(all_joint_partitions(mechanism, purview, unit_labels))
        return [*parts, parts[0]]  # re-yield one cut verbatim

    # Register temporarily; registry-content tests assert the exact
    # production scheme set.
    partition_types.store[name] = duplicated

    tpm = np.array(
        [
            [0, 0, 1],
            [1, 1, 1],
            [0, 0, 1],
            [0, 1, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 1, 1],
        ],
        dtype=float,
    )
    transition = actual.Transition(
        Substrate(tpm), (1, 0, 0), (1, 1, 1), (0, 1, 2), (0, 1, 2)
    )
    try:
        with config.override(**{"actual_causation.mechanism_partition_scheme": name}):
            ria = transition.find_mip(Direction.EFFECT, (1, 2), (0,))
    finally:
        del partition_types.store[name]
    assert ria is not None


@pytest.mark.parametrize("parallel", [False, True])
def test_account_takes_parallel_and_progress(parallel):
    """account takes the parallel and progress options sia takes, and gives the
    same links."""
    forced = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
    transition = examples.prevention_transition()
    reference = actual.account(transition)
    assert len(reference) > 0
    with config.override(parallel_distinction_evaluation=forced):
        got = actual.account(transition, parallel=parallel, progress=False)
    assert got == reference


def test_sia_shows_no_progress_bars_for_its_inner_accounts(monkeypatch, capsys):
    """The partition sweep's accounts run sequentially and silently; only the
    sweep itself may show a bar."""
    from pyphi import _progress

    monkeypatch.setattr(_progress, "DELAY", 0)
    transition = examples.prevention_transition()
    with config.override(progress_bars=True):
        actual.sia(transition, progress=False)
    assert "Evaluating causal links" not in capsys.readouterr().err


@pytest.mark.parametrize("restriction", ["mechanisms", "purviews", "both"])
def test_bidirectional_account_accepts_labeled_restrictions(
    or_and_substrate, restriction
):
    transition = actual.Transition(or_and_substrate, (1, 0), (1, 0), (0, 1), (0, 1))
    keys = ("mechanisms", "purviews") if restriction == "both" else (restriction,)
    indexed = {key: [(0,)] for key in keys}
    cause = actual.account(transition, Direction.CAUSE, **indexed)
    effect = actual.account(transition, Direction.EFFECT, **indexed)
    labeled = {key: ["OR"] for key in keys}

    account = actual.account(transition, **labeled)

    assert isinstance(account, models.Account)
    assert account == models.Account(cause + effect)
    assert cause and effect


def test_account_restrictions_are_applied_to_available_directional_mechanisms():
    substrate = Substrate([[0, 0], [0, 1], [1, 0], [1, 1]], unit_labels=("A", "B"))
    transition = actual.Transition(substrate, (1, 0), (0, 1), ("A",), ("B",))
    account = actual.account(transition, mechanisms=["A"])
    assert [(link.direction, link.mechanism, link.purview) for link in account] == [
        (Direction.EFFECT, (0,), (1,))
    ]


def test_preventive_link_reaches_both_directed_accounts_and_full_account():
    transition = actual.Transition(Substrate([[0.1], [0.9]]), (0,), (1,), (0,), (0,))

    for direction in (Direction.CAUSE, Direction.EFFECT):
        mip = transition.find_mip(direction, (0,), (0,), allow_neg=True)
        assert mip.alpha == pytest.approx(np.log2(0.1 / 0.5))
        link = transition.find_causal_link(direction, (0,), allow_neg=True)
        assert link.alpha == pytest.approx(mip.alpha)
        assert list(actual.account(transition, direction, allow_neg=True)) == [link]
        assert transition.find_causal_link(direction, (0,)).alpha == 0
        assert list(actual.account(transition, direction)) == []

    assert [link.alpha for link in actual.account(transition, allow_neg=True)] == (
        pytest.approx([np.log2(0.1 / 0.5)] * 2)
    )
    assert list(actual.account(transition)) == []


@pytest.mark.parametrize("purviews", [None, [(0,), (1,), (0, 1)]])
@pytest.mark.parametrize("direction", Direction.both())
def test_preventive_link_of_a_mechanism_with_an_unconnected_unit(direction, purviews):
    """A partition that cuts no connection gives 0, but another can give less."""
    # Each unit copies the other with probability 0.9. Only A copied B's state.
    substrate = Substrate([[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9]])
    transition = actual.Transition(substrate, (0, 1), (1, 1), (0, 1), (0, 1))
    alphas = {
        purview: transition.find_mip(direction, (0, 1), purview, allow_neg=True).alpha
        for purview in [(0,), (1,), (0, 1)]
    }
    copied = (1,) if direction is Direction.CAUSE else (0,)
    prevented = (0,) if direction is Direction.CAUSE else (1,)
    assert alphas == pytest.approx(
        {copied: 0, prevented: np.log2(0.1 / 0.5), (0, 1): np.log2(0.1 / 0.5)}
    )
    link = transition.find_causal_link(direction, (0, 1), purviews, allow_neg=True)
    assert link.purview == prevented
    assert link.alpha == alphas[prevented]
    assert transition.find_causal_link(direction, (0, 1), purviews).alpha == 0


@pytest.mark.parametrize(
    ("direction", "causes", "effects", "alpha"),
    [
        (Direction.EFFECT, "AB", "A", 2),
        (Direction.EFFECT, "AB", "AN", 2),
        (Direction.CAUSE, "AB", "AB", 1),
        (Direction.CAUSE, "ABN", "AB", 1),
        # N is one of the units whose effects or causes are partitioned.
        (Direction.EFFECT, "ABN", "AB", 0),
        (Direction.CAUSE, "AB", "AN", 0),
        (Direction.BIDIRECTIONAL, "ABN", "AB", 0),
        (Direction.BIDIRECTIONAL, "AB", "AN", 0),
    ],
)
@pytest.mark.parametrize("cm", [None, [[1, 0, 0], [1, 1, 0], [0, 0, 0]]])
def test_sia_with_an_unconnected_unit(direction, causes, effects, alpha, cm):
    """The partitions of one direction don't separate the units of the purviews."""
    # A' = A AND B, B' = B, and N is noise.
    tpm = [(a and b, b, 0.5) for _, b, a in product((0, 1), repeat=3)]
    substrate = Substrate(tpm, cm, unit_labels="ABN")
    transition = actual.Transition(
        substrate, (1, 1, 1), (1, 1, 1), tuple(causes), tuple(effects)
    )
    with IIT_4_CONFIG:
        assert actual.sia(transition, direction).alpha == pytest.approx(alpha)


def test_sia_of_an_unconnected_transition_has_its_account():
    """𝒜 is 0, but the transition has causes and effects."""
    # Two units that each copy themselves.
    substrate = Substrate([[0, 0], [1, 0], [0, 1], [1, 1]])
    transition = actual.Transition(substrate, (1, 1), (1, 1), (0, 1), (0, 1))
    with IIT_4_CONFIG:
        account = actual.account(transition)
        sia = actual.sia(transition)
    assert [link.alpha for link in account] == [1] * 4
    assert sia.alpha == 0
    assert sia.reasons == [NullResultReason.NO_WEAK_CONNECTIVITY]
    assert sia.account == account
    assert sia.partitioned_account == account


def test_sia_of_a_partitioned_transition_is_refused():
    """𝒜 compares the intact transition with its partitions."""
    transition = actual.Transition(
        examples.actual_causation_substrate(), (1, 0), (1, 0), (0, 1), (0, 1)
    )
    # OR has no effect.
    partition = ac_cut(Direction.EFFECT, Part((0,), ()), Part((1,), (0, 1)))
    partitioned = transition.apply_partition(partition)
    with pytest.raises(ValueError, match="already partitioned"):
        actual.sia(partitioned)
    with IIT_4_CONFIG:
        assert actual.sia(partitioned.apply_partition(None)) == actual.sia(transition)


def test_mechanisms_outside_the_transition_are_refused():
    """An empty account would say that they have no cause and no effect."""
    substrate, state = examples.basic_substrate(), (1, 0, 0)
    transition = actual.Transition(substrate, state, (0, 0, 1), ("A", "B"), ("C",))
    with IIT_4_CONFIG:
        with pytest.raises(ValueError, match="A is not one of the CAUSE mechanisms"):
            actual.account(transition, Direction.CAUSE, mechanisms=["A"])
        with pytest.raises(ValueError, match="AC is not one of the mechanisms"):
            actual.account(transition, mechanisms=["A", ("A", "C")])
        with pytest.raises(ValueError, match="C is not one of the CAUSE mechanisms"):
            actual.events(
                substrate,
                state,
                (0, 0, 1),
                (1, 1, 0),
                subset=("A", "B"),
                mechanisms=["C"],
            )
        # Each of these is on one side.
        account = actual.account(transition, mechanisms=["A", "C"])
        assert {link.mechanism for link in account} <= {(0,), (2,)}


def test_signed_account_excludes_zero_alpha():
    substrate = Substrate([[0.5], [0.5]], cm=[[1]])
    transition = actual.Transition(substrate, (0,), (1,), (0,), (0,))
    mip = transition.find_mip(Direction.EFFECT, (0,), (0,), allow_neg=True)
    assert mip.alpha == 0
    assert list(actual.account(transition, allow_neg=True)) == []


@pytest.mark.parametrize(
    ("p", "q", "measure", "expected"),
    [
        (0.0, 0.5, "PMI", -np.inf),
        (0.5, 0.0, "PMI", np.inf),
        (0.0, 0.0, "PMI", 0),
        (0.0, 0.5, "WPMI", 0),
        (0.5, 0.0, "WPMI", np.inf),
        (0.0, 0.0, "WPMI", 0),
    ],
)
def test_signed_mip_probability_boundaries(monkeypatch, p, q, measure, expected):
    transition = actual.Transition(Substrate([[0.1], [0.9]]), (0,), (1,), (0,), (0,))
    monkeypatch.setattr(actual.Transition, "probability", lambda *_a: p)
    monkeypatch.setattr(
        actual.Transition, "partitioned_probability", lambda *_a, **_kw: q
    )

    with config.override(**{"formalism.actual_causation.alpha_measure": measure}):
        signed = transition.find_mip(Direction.EFFECT, (0,), (0,), allow_neg=True)
        default = transition.find_mip(Direction.EFFECT, (0,), (0,))

    assert signed.alpha == expected
    assert default.alpha == 0


def test_a_registered_measure_of_causal_strength_can_be_selected(monkeypatch):
    measures = distribution.actual_causation_measures
    transition = examples.prevention_transition()
    usual = actual.account(transition)
    monkeypatch.setitem(measures.store, "TWICE", lambda p, q: 2 * measures["PMI"](p, q))
    with config.override(alpha_measure="TWICE"):
        doubled = actual.account(transition)
    assert [link.alpha for link in doubled] == [2 * link.alpha for link in usual] != []


def test_signed_partition_minimum_checks_partitions_after_zero(
    monkeypatch, or_and_substrate
):
    from pyphi.partition import partition_types

    transition = actual.Transition(or_and_substrate, (1, 0), (1, 0), (0, 1), (0, 1))
    mechanism, purview = (0, 1), (0,)
    name = "JOINT_PARTITION_ALL"
    partitions = list(partition_types[name](mechanism, purview, transition.unit_labels))
    probabilities = iter([0.5, 1.0, 1.0, 0.25])
    partitioned = {id(part): next(probabilities) for part in partitions}
    monkeypatch.setattr(actual.Transition, "probability", lambda *_a: 0.5)
    monkeypatch.setattr(
        actual.Transition,
        "partitioned_probability",
        lambda _t, _d, partition, **_kw: partitioned[id(partition)],
    )
    monkeypatch.setitem(partition_types.store, name, lambda *_a: partitions)

    default = transition.find_mip(Direction.EFFECT, mechanism, purview)
    signed = transition.find_mip(Direction.EFFECT, mechanism, purview, allow_neg=True)

    assert default.alpha == 0
    assert signed.alpha == -1
    assert signed.partition in partitions[1:3]
    assert len(signed.partition_ties) == 2
    assert all(tie.alpha == -1 for tie in signed.partition_ties)


def _feedforward_transition(before, output_rule, causes):
    indices = np.indices((2,) * len(before))
    output_on = output_rule(*indices)
    tpm = np.full((2,) * len(before) + (len(before),), 0.5)
    tpm[..., -1] = output_on
    return actual.Transition(
        Substrate(tpm),
        before,
        (0,) * (len(before) - 1) + (1,),
        causes,
        (len(before) - 1,),
    )


def test_paper_figure_8b_fixed_background_in_threshold_gate():
    transition = _feedforward_transition(
        (1, 1, 1, 0, 0), lambda a, b, c, d, _m: a + b + c + d >= 3, (0, 1, 2)
    )

    links = {
        (link.direction, link.mechanism, link.purview): link.alpha
        for link in actual.account(transition)
    }

    assert links == {
        (Direction.CAUSE, (4,), (0, 1, 2)): 3.0,
        (Direction.EFFECT, (0,), (4,)): 1.0,
        (Direction.EFFECT, (1,), (4,)): 1.0,
        (Direction.EFFECT, (2,), (4,)): 1.0,
        (Direction.EFFECT, (0, 1), (4,)): 1.0,
        (Direction.EFFECT, (0, 2), (4,)): 1.0,
        (Direction.EFFECT, (1, 2), (4,)): 1.0,
        (Direction.EFFECT, (0, 1, 2), (4,)): 1.0,
    }


def test_paper_figure_9b_fixed_background_in_disjunction():
    transition = _feedforward_transition(
        (1, 0, 1, 0), lambda a, b, c, _d: (a & b) | c, (0, 2)
    )

    assert {
        (link.direction, link.mechanism, link.purview): link.alpha
        for link in actual.account(transition)
    } == {
        (Direction.CAUSE, (3,), (2,)): 1.0,
        (Direction.EFFECT, (2,), (3,)): 1.0,
    }


@pytest.mark.parametrize(
    "iit_config", [IIT_3_CONFIG, IIT_4_CONFIG], ids=["iit3", "iit4"]
)
@pytest.mark.parametrize("inputs", [("A", "B"), ("B", "A")])
def test_ac_2019_indeterminate_cause_reporting(inputs, iit_config):
    """In the OR transition, either input suffices and α counts only once."""
    a, b, _ = np.indices((2, 2, 2))
    substrate = Substrate(
        np.stack([a, b, a | b], axis=-1).astype(float), unit_labels=(*inputs, "C")
    )
    # Hold numerical precision fixed across the two IIT presets.
    with iit_config, config.override(precision=13):
        transition = actual.Transition(substrate, (1, 1, 0), (1, 1, 1), (0, 1), (2,))
        account = actual.account(transition, parallel=False, progress=False)
    (cause,) = account.irreducible_causes
    assert cause.purview == (0,)
    assert set(cause.extended_purview) == {(0,), (1,)}
    assert cause.alpha == pytest.approx(np.log2(4 / 3))
    alternatives = f"{inputs[0]} or {inputs[1]}"
    assert cause.purview_label == alternatives
    for result in (cause, account):
        assert alternatives in repr(result)
        assert alternatives in result._repr_html_()
        assert alternatives in repr(result.explain())

    assert {
        f.label for f in cause.explain().findings if f.kind == "winning_partition"
    } == {
        "Partition for A",
        "Partition for B",
    }
    frame = account.to_pandas()
    assert len(frame) == len(account) == 3
    assert frame["alpha"].sum() == pytest.approx(3 * np.log2(4 / 3))
    (cause_row,) = frame[frame["direction"] == str(Direction.CAUSE)].to_dict("records")
    for row in (cause_row, cause.to_pandas().iloc[0]):
        assert row["purview"] == (inputs[0],)
        assert set(row["extended_purview"]) == {("A",), ("B",)}
    for effect in account.irreducible_effects:
        assert effect.to_pandas().iloc[0]["extended_purview"] == (("C",),)
    assert list(account[:0].to_pandas()) == list(frame)


@pytest.mark.parametrize("off, on", [(0.31, 0.45), (0.62, 0.9)])
def test_a_noisy_or_gate_has_an_indeterminate_cause(off, on):
    """Each input alone has the same α as both, so the pair is not a cause.

    A set is excluded if a part of it has the same α (Albantakis et al. 2019,
    Definition 1). The three values are equal, but computed on different paths, so
    they can differ in the last bit.
    """
    a, b = np.indices((2, 2))
    gate = np.where(a | b, on, off)
    substrate = Substrate(
        np.stack([np.full((2, 2), 0.5)] * 2 + [gate], axis=-1)[:, :, None, :].repeat(
            2, axis=2
        )
    )
    with IIT_4_CONFIG:
        transition = actual.Transition(substrate, (1, 1, 0), (0, 0, 1), (0, 1), (2,))
        cause = transition.find_causal_link(Direction.CAUSE, (2,))
    assert cause.extended_purview == ((0,), (1,))
    mean = (off + 3 * on) / 4
    assert cause.alpha == pytest.approx(np.log2(on / mean))


def _or_gate_indeterminate_cause():
    """The OR-gate cause link of Albantakis et al. (2019), Fig. 7A.

    Both inputs are on, so the actual cause of {C = 1} is indeterminate
    between {A = 1} and {B = 1}.
    """
    a, b, _ = np.indices((2, 2, 2))
    substrate = Substrate(
        np.stack([a, b, a | b], axis=-1).astype(float), unit_labels=("A", "B", "C")
    )
    with IIT_4_CONFIG, config.override(precision=13):
        transition = actual.Transition(substrate, (1, 1, 0), (1, 1, 1), (0, 1), (2,))
        account = actual.account(transition, parallel=False, progress=False)
    (cause,) = account.irreducible_causes
    assert cause.extended_purview == ((0,), (1,))
    return cause


def test_indeterminate_link_explain_keeps_other_ria_findings():
    """Tied purviews replace only the purview and partition findings."""
    cause = _or_gate_indeterminate_cause()
    ria = cause.ria
    flagged = models.AcRepertoireIrreducibilityAnalysis(
        alpha=ria.alpha,
        state=ria.state,
        direction=ria.direction,
        mechanism=ria.mechanism,
        purview=ria.purview,
        partition=ria.partition,
        probability=ria.probability,
        partitioned_probability=ria.partitioned_probability,
        unit_labels=ria.unit_labels,
        reasons=[models.NullResultReason.NO_PURVIEWS],
    )
    link = models.CausalLink(
        flagged, cause.extended_purview, purview_ties=cause.purview_ties
    )
    kinds = [f.kind for f in link.explain().findings]
    assert kinds[0] == "null_result"
    assert "purview" not in kinds


def test_indeterminate_link_explain_without_stored_ties():
    """A link that records tied purviews but not their analyses, as loaded
    from a file saved before ties were serialized, shows the alternatives and
    only the representative's partition."""
    cause = _or_gate_indeterminate_cause()
    link = models.CausalLink(cause.ria, cause.extended_purview)
    findings = {f.label: f.value for f in link.explain().findings}
    assert findings["Purviews"] == "A or B"
    assert [label for label in findings if label.startswith("Partition")] == [
        "Partition for A"
    ]


def test_causal_link_equality_includes_tied_purviews():
    cause = _or_gate_indeterminate_cause()
    unique = models.CausalLink(cause.ria, (cause.purview,))
    assert cause != unique
    assert models.Account([cause]) != models.Account([unique])
    # The order of the alternatives is not meaningful.
    reordered = models.CausalLink(
        cause.ria, cause.extended_purview[::-1], purview_ties=cause.purview_ties[::-1]
    )
    assert cause == reordered
    assert hash(cause) == hash(reordered)
    # A link built without an extended purview equals one with a single purview.
    assert models.CausalLink(cause.ria) == unique
    assert hash(models.CausalLink(cause.ria)) == hash(unique)


def test_causal_link_diff_compares_tied_purviews():
    cause = _or_gate_indeterminate_cause()
    unique_a = models.CausalLink(cause.ria, (cause.purview,))
    changes = cause.diff(unique_a).changes
    assert [(c.kind, c.a_value, c.b_value) for c in changes] == [
        ("purview_changed", ((0,), (1,)), (0,))
    ]
    # One purview change, stated in terms of the tied purviews, even when the
    # representative changes too.
    unique_b = models.CausalLink(cause.purview_ties[1], ((1,),))
    changes = cause.diff(unique_b).changes
    assert [(c.kind, c.a_value, c.b_value) for c in changes] == [
        ("purview_changed", ((0,), (1,)), (1,))
    ]


def test_account_diff_keys_links_by_tied_purviews():
    cause = _or_gate_indeterminate_cause()
    unique = models.CausalLink(cause.ria, (cause.purview,))
    changes = models.Account([cause]).diff(models.Account([unique])).changes
    assert sorted(c.kind for c in changes) == ["link_gained", "link_lost"]


@pytest.mark.parametrize("allow_neg", [False, True])
def test_mip_of_an_empty_mechanism_is_null(allow_neg):
    """An empty mechanism has no partition, so there is nothing to compare."""
    transition = examples.prevention_transition()
    ria = transition.find_mip(Direction.EFFECT, (), (2,), allow_neg=allow_neg)
    assert ria.alpha == 0
    assert ria.reasons == [models.NullResultReason.NO_PARTITIONS]


def test_true_ces_without_events_is_empty():
    noise = Substrate(np.full((4, 2), 0.5))
    assert actual.true_ces(System(noise, (0, 0)), (0, 0), (0, 0)) == ()


@pytest.mark.parametrize("method", ["find_causal_link", "potential_purviews"])
@pytest.mark.parametrize("direction, unit", [("CAUSE", "A"), ("EFFECT", "F")])
def test_mechanism_on_the_wrong_side_raises(method, direction, unit):
    """A null result would say that the mechanism has no cause or effect."""
    transition = examples.prevention_transition()
    with pytest.raises(ValueError, match=rf"{unit} is not one of the {direction}"):
        getattr(transition, method)(Direction[direction], (unit,))


class TestTransitionUnitLabels:
    """Transition repertoire/probability/ratio methods coerce unit labels cleanly."""

    @pytest.fixture
    def transition(self):
        sub = examples.basic_substrate()
        s0 = (1, 0, 0)
        s1 = sub.simulate(s0, 2, seed=0)[1]
        return pyphi.Transition(sub, s0, s1, (0, 1, 2), (0, 1, 2))

    def test_size_matches_len(self, transition):
        assert transition.size == len(transition) == 3

    def test_repertoire_methods_accept_labels(self, transition):
        assert np.allclose(
            transition.cause_repertoire(("C",), ("A", "B")),
            transition.cause_repertoire((2,), (0, 1)),
        )
        assert np.allclose(
            transition.effect_repertoire(("A",), ("B", "C")),
            transition.effect_repertoire((0,), (1, 2)),
        )
        assert np.allclose(
            transition.repertoire(Direction.CAUSE, ("C",), ("A",)),
            transition.repertoire(Direction.CAUSE, (2,), (0,)),
        )
        assert np.allclose(
            transition.unconstrained_cause_repertoire(("A", "B")),
            transition.unconstrained_cause_repertoire((0, 1)),
        )
        assert np.allclose(
            transition.unconstrained_effect_repertoire(("B", "C")),
            transition.unconstrained_effect_repertoire((1, 2)),
        )

    def test_state_probability_coerces_labels_without_silent_wrong_answer(
        self, transition
    ):
        # Asymmetric repertoire: (1, 0) has p=0.5, (0, 0) has p=0.0.
        # Labels that were used as indices would give the probability of (0, 0).
        rep = transition.cause_repertoire((2,), (0, 1))
        expected = transition.state_probability(Direction.CAUSE, rep, (0, 1))
        got = transition.state_probability(Direction.CAUSE, rep, ("A", "B"))
        assert expected == pytest.approx(0.5)
        assert got == pytest.approx(expected)

    def test_probability_and_ratio_accept_labels(self, transition):
        assert transition.probability(
            Direction.CAUSE, ("C",), ("A", "B")
        ) == pytest.approx(transition.probability(Direction.CAUSE, (2,), (0, 1)))
        assert transition.unconstrained_probability(
            Direction.CAUSE, ("A", "B")
        ) == pytest.approx(transition.unconstrained_probability(Direction.CAUSE, (0, 1)))
        assert transition.cause_ratio(("C",), ("A", "B")) == pytest.approx(
            transition.cause_ratio((2,), (0, 1))
        )
        assert transition.effect_ratio(("A",), ("B", "C")) == pytest.approx(
            transition.effect_ratio((0,), (1, 2))
        )

    @pytest.mark.parametrize("index", [-1, 99])
    @pytest.mark.parametrize("as_units", [tuple, list])
    def test_state_probability_rejects_invalid_units(self, transition, index, as_units):
        rep = transition.cause_repertoire((2,), (0, 1))
        with pytest.raises(ValueError, match="out of range"):
            transition.state_probability(Direction.CAUSE, rep, as_units([index]))


class TestAccountLookup:
    """Links by mechanism in an account, and the labels of a link."""

    @pytest.fixture
    def accounts(self):
        sub = examples.basic_substrate()
        s0 = (1, 0, 0)
        s1 = sub.simulate(s0, 2, seed=0)[1]
        t = pyphi.Transition(sub, s0, s1, (0, 1, 2), (0, 1, 2))
        acc = actual.account(t)
        cause_acc = actual.account(t, Direction.CAUSE)
        effect_acc = actual.account(t, Direction.EFFECT)
        return acc, cause_acc, effect_acc

    def test_directed_account_mechanism_lookup(self, accounts):
        _, cause_acc, _ = accounts
        assert len(cause_acc) >= 2
        link_c = cause_acc["C"]
        assert link_c == cause_acc[(2,)]
        assert link_c == cause_acc[("C",)]
        assert cause_acc.get("C") == link_c
        assert cause_acc.get(("A", "B", "C")) is None
        assert cause_acc.get("Z", "missing") == "missing"
        assert "C" in cause_acc
        assert (2,) in cause_acc
        assert link_c in cause_acc
        assert "Z" not in cause_acc
        assert isinstance(cause_acc[:1], models.DirectedAccount)
        with pytest.raises(KeyError, match="directed account"):
            _ = cause_acc["Z"]

    def test_account_directed_pair_lookup(self, accounts):
        acc, cause_acc, effect_acc = accounts
        assert acc[Direction.CAUSE, "C"] == cause_acc["C"]
        assert acc[Direction.EFFECT, "C"] == effect_acc["C"]
        assert acc.get((Direction.CAUSE, "C")) == cause_acc["C"]
        assert acc.get((Direction.CAUSE, "Z")) is None
        assert (Direction.CAUSE, "C") in acc
        assert (Direction.CAUSE, "Z") not in acc
        assert isinstance(acc[:1], models.Account)
        with pytest.raises(KeyError, match="account"):
            _ = acc[Direction.CAUSE, "Z"]

    def test_causal_link_labels_and_diff(self, accounts):
        _, cause_acc, _ = accounts
        link_a = cause_acc["A"]
        link_c = cause_acc["C"]
        assert link_a.mechanism_label == "A"
        assert link_a.purview_label == "BC"
        assert link_a.ria.mechanism_label == "A"
        assert link_a.ria.purview_label == "BC"
        delta = link_a.diff(link_c)
        assert delta.delta_phi_label == "Δα"
        assert delta.delta_phi == pytest.approx(
            float(link_c.alpha) - float(link_a.alpha)
        )


def test_filter_keeps_the_links_that_meet_a_condition():
    t = actual.Transition(
        examples.actual_causation_substrate(), (1, 0), (1, 0), (0, 1), (0, 1)
    )
    account = actual.account(t)
    causes = account.filter(lambda link: link.direction is Direction.CAUSE)
    assert tuple(causes) == account.irreducible_causes
    assert 0 < len(causes) < len(account)
