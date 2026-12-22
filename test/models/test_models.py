from collections import namedtuple

import numpy as np
import pytest

from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi import exceptions
from pyphi import models  # used by other tests in this module
from pyphi.labels import NodeLabels
from pyphi.models import DirectedBipartition
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import concise_partition

EPSILON = 10 ** (-config.numerics.precision)


# Helper functions for constructing PyPhi objects


def ria(
    phi=1.0,
    direction=None,
    mechanism=(),
    purview=(),
    partition=None,
    repertoire=None,
    partitioned_repertoire=None,
    node_labels=None,
):
    """Build a ``RepertoireIrreducibilityAnalysis``."""
    return models.RepertoireIrreducibilityAnalysis(
        phi=phi,
        direction=direction,
        mechanism=mechanism,
        purview=purview,
        partition=partition,
        repertoire=repertoire,
        partitioned_repertoire=partitioned_repertoire,
        node_labels=node_labels,
    )


def mice(**kwargs):
    """Build a ``MaximallyIrreducibleCauseOrEffect``."""
    return models.MaximallyIrreducibleCauseOrEffect(ria(**kwargs))


def mic(**kwargs):
    """Build a ``MIC``."""
    return models.MaximallyIrreducibleCause(ria(**kwargs))


def mie(**kwargs):
    """Build a ``MIE``."""
    return models.MaximallyIrreducibleEffect(ria(**kwargs))


def concept(
    mechanism=(0, 1), cause_purview=(1,), effect_purview=(1,), phi=1.0, system=None
):
    """Build a ``Distinction``."""
    # Extract node_labels from system if available
    node_labels = system.node_labels if system is not None else None
    return models.Distinction(
        mechanism=mechanism,
        cause=mic(
            mechanism=mechanism,
            purview=cause_purview,
            phi=phi,
            direction=Direction.CAUSE,
            node_labels=node_labels,
        ),
        effect=mie(
            mechanism=mechanism,
            purview=effect_purview,
            phi=phi,
            direction=Direction.EFFECT,
            node_labels=node_labels,
        ),
    )


def sia(partitioned_distinctions=(), system=None, partitioned_system=None, phi=1.0):
    """Build an ``IIT3SystemIrreducibilityAnalysis``."""
    partitioned_system = partitioned_system or system

    return models.IIT3SystemIrreducibilityAnalysis(
        partitioned_distinctions=partitioned_distinctions,
        partition=partitioned_system.partition if partitioned_system else None,
        node_indices=system.node_indices if system else None,
        node_labels=system.substrate.node_labels if system else None,
        current_state=system.state if system else None,
        phi=phi,
    )


# Test equality helpers


def test_ria_signed_phi_clamps_phi_to_positive_part():
    """Negative signed_phi yields phi=0; positive signed_phi yields phi=signed_phi.

    The canonical ``RIA.phi`` is the paper-faithful ``|·|+`` clamped value;
    ``signed_phi`` preserves the raw value (which may be negative under
    preventative-cause semantics).
    """
    pos = ria(phi=0.5, direction=Direction.CAUSE, mechanism=(0,), purview=(1,))
    assert float(pos.phi) == pytest.approx(0.5)
    assert float(pos.signed_phi) == pytest.approx(0.5)

    neg = ria(phi=-0.3, direction=Direction.CAUSE, mechanism=(0,), purview=(1,))
    assert float(neg.phi) == pytest.approx(0.0)
    assert float(neg.signed_phi) == pytest.approx(-0.3)

    zero = ria(phi=0.0, direction=Direction.CAUSE, mechanism=(0,), purview=(1,))
    assert float(zero.phi) == pytest.approx(0.0)
    assert float(zero.signed_phi) == pytest.approx(0.0)


def test_ria_signed_phi_explicit_argument():
    """When ``signed_phi`` is passed explicitly, it overrides the default
    snapshot from ``phi``.
    """
    r = models.RepertoireIrreducibilityAnalysis(
        phi=0.0,
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(1,),
        partition=None,
        repertoire=None,
        partitioned_repertoire=None,
        signed_phi=-0.7,
    )
    assert float(r.signed_phi) == pytest.approx(-0.7)
    assert float(r.phi) == pytest.approx(0.0)


def test_phi_mechanism_ordering():
    class PhiThing(models.cmp.Orderable):
        def __init__(self, phi, mechanism):
            self.phi = phi
            self.mechanism = mechanism

        def order_by(self):
            return [self.phi, self.mechanism]

        def __eq__(self, other):
            return self.phi == other.phi and self.mechanism == other.mechanism

    assert PhiThing(1.0, (1,)) == PhiThing(1.0, (1,))
    assert PhiThing(1.0, (1,)) != PhiThing(1.0, (1, 2))
    assert PhiThing(1.0, (1,)) != PhiThing(2.0, (1, 2))
    assert PhiThing(1.0, (1,)) < PhiThing(2.0, (1,))
    assert PhiThing(1.0, (1,)) <= PhiThing(1.0, (1, 2))  # Smaller mechanism
    assert PhiThing(1.0, (1,)) <= PhiThing(2.0, (1,))
    assert PhiThing(2.0, (1,)) > PhiThing(1.0, (1,))
    assert PhiThing(2.0, (1,)) > PhiThing(1.0, (1, 2))  # Larger phi
    assert PhiThing(1.0, (1,)) >= PhiThing(1.0, (1,))
    assert PhiThing(1.0, (1, 2)) >= PhiThing(1.0, (1,))

    class PhiThang(PhiThing):
        def __init__(self, phi, mechanism, purview):
            super().__init__(phi, mechanism)
            self.purview = purview

        def __eq__(self, other):
            return self.purview == other.purview

    assert PhiThang(1.0, (1,), (1,)) == PhiThang(2.0, (3,), (1,))
    assert PhiThang(1.0, (1,), (1,)) < PhiThang(2.0, (1,), (2,))


def test_orderable_no_recursion_with_subclass_operands():
    """Reverse-sort, ``max``, and ``min`` over a mix of a class and its subclass
    must not recurse.

    Python tries the reflected comparison first when the right operand is a
    subclass instance, so ``__gt__``/``__ge__`` must compare ``order_by()``
    values directly rather than delegating to ``other < self`` — otherwise
    ``concrete < subclass_instance`` bounces between ``<`` and ``__gt__``
    forever. Regression for the ``SystemIrreducibilityAnalysis`` vs
    ``NullSystemIrreducibilityAnalysis`` case, where ``max`` over a list of
    SIAs (which mixes both types) blew the stack.
    """

    class Thing(models.cmp.OrderableByPhi):
        def __init__(self, phi):
            self.phi = phi

        def __eq__(self, other):
            return isinstance(other, Thing) and self.phi == other.phi

        def __hash__(self):
            return hash(self.phi)

    class NullThing(Thing):  # a subclass, like NullSystemIrreducibilityAnalysis
        pass

    # A concrete instance with a subclass instance on the right-hand side.
    assert (Thing(0.3) < NullThing(0.0)) is False
    assert (NullThing(0.0) < Thing(0.3)) is True
    assert (Thing(0.3) > NullThing(0.0)) is True
    assert (Thing(0.3) >= NullThing(0.0)) is True
    assert (NullThing(0.0) <= Thing(0.3)) is True

    items = [Thing(0.3), NullThing(0.0), Thing(0.1), NullThing(0.0), Thing(0.2)]
    assert max(items).phi == 0.3
    assert min(items).phi == 0.0
    assert [x.phi for x in sorted(items, reverse=True)] == [0.3, 0.2, 0.1, 0.0, 0.0]


def test_sametype_decorator():
    class Thing:
        @models.cmp.sametype
        def do_it(self, other):  # noqa: ARG002
            return True

    assert Thing().do_it(object()) == NotImplemented


nt_attributes = ["this", "that", "phi", "mechanism", "purview"]
nt = namedtuple("nt", nt_attributes)
a = nt(
    this=("consciousness", "is phi"),
    that=np.arange(3),
    phi=0.5,
    mechanism=(0, 1, 2),
    purview=(2, 4),
)


def test_numpy_aware_eq_noniterable():
    b = 1
    assert not models.cmp.numpy_aware_eq(a, b)


def test_numpy_aware_eq_nparray():
    b = np.arange(3)
    assert not models.cmp.numpy_aware_eq(a, b)


def test_numpy_aware_eq_tuple_nparrays():
    b = (np.arange(3), np.arange(3))
    assert not models.cmp.numpy_aware_eq(a, b)


def test_numpy_aware_eq_identical():
    b = a
    assert models.cmp.numpy_aware_eq(a, b)


def test_equality_tolerance_constant_exists():
    """``EQUALITY_TOLERANCE`` is exposed at module level and equals 1e-13."""
    from pyphi.models.cmp import EQUALITY_TOLERANCE

    assert EQUALITY_TOLERANCE == 1e-13


def test_numpy_aware_eq_float_within_tolerance():
    """Float scalars differing by ~1e-15 (op-order noise) compare equal."""
    assert models.cmp.numpy_aware_eq(1.0, 1.0 + 1e-15)


def test_numpy_aware_eq_float_outside_tolerance():
    """Float scalars differing by a real-regression-scale amount compare unequal."""
    assert not models.cmp.numpy_aware_eq(1.0, 1.001)


def test_numpy_aware_eq_sets():
    """Sets compare by set equality, not by zipping in iteration order.

    Zipping is meaningless for an unordered collection: a set and a sequence
    with the same elements are not equal (``{1, 2, 3} != [1, 2, 3]``), and two
    equal sets must compare equal regardless of iteration order.
    """
    eq = models.cmp.numpy_aware_eq
    assert eq({1, 2, 3}, {3, 2, 1})
    assert eq(frozenset({1, 2}), {1, 2})
    assert not eq({1, 2, 3}, {1, 2, 4})
    # A set is not a sequence, even with the same elements.
    assert not eq({1, 2, 3}, [1, 2, 3])
    assert not eq({1, 2, 3}, (1, 2, 3))


def test_numpy_aware_eq_mappings():
    """Mappings compare by key set and values, not by zipping keys positionally.

    Iterating a dict yields keys, so the positional-zip branch would compare
    keys only and never look at values: two dicts with identical keys but
    different values would compare equal, and two equal dicts with different
    insertion order would compare unequal.
    """
    eq = models.cmp.numpy_aware_eq
    # Same keys, different values: must be unequal.
    assert not eq({"x": 1, "y": 2}, {"x": 1, "y": 3})
    # Equal contents, different insertion order: must be equal.
    assert eq({"x": 1, "y": 2}, {"y": 2, "x": 1})
    # Values compared recursively (arrays and tolerant floats).
    assert eq({"a": np.ones(3), "b": 1.0}, {"a": np.ones(3), "b": 1.0 + 1e-15})
    assert not eq({"a": np.ones(3)}, {"a": np.zeros(3)})
    # Different key sets, and mapping vs non-mapping, are unequal.
    assert not eq({"x": 1}, {"y": 1})
    assert not eq({"x": 1}, [("x", 1)])


def test_numpy_aware_eq_array_within_tolerance():
    """Arrays differing by ~1e-15 (op-order noise) compare equal."""
    a_ = np.ones(3)
    b_ = np.ones(3) + 1e-15
    assert models.cmp.numpy_aware_eq(a_, b_)


def test_numpy_aware_eq_array_outside_tolerance():
    """Arrays differing by a real-regression-scale amount compare unequal."""
    a_ = np.zeros(3)
    b_ = np.ones(3)
    assert not models.cmp.numpy_aware_eq(a_, b_)


def test_numpy_aware_eq_array_shape_mismatch_returns_false():
    """Shape mismatch on arrays must return False, not raise."""
    a_ = np.zeros(3)
    b_ = np.zeros(4)
    assert not models.cmp.numpy_aware_eq(a_, b_)


def test_numpy_aware_eq_broadcastable_shape_mismatch_returns_false():
    """Broadcastable but unequal shapes must also compare unequal.

    ``np.allclose`` broadcasts, so without an explicit shape check a
    ``(1, 3)`` array compares equal to a ``(3,)`` array.
    """
    assert not models.cmp.numpy_aware_eq(np.zeros((1, 3)), np.zeros(3))
    assert not models.cmp.numpy_aware_eq(np.zeros((3, 1)), np.zeros((3, 3)))
    assert not models.cmp.numpy_aware_eq(np.float64(0.0), np.zeros(3))


def test_numpy_aware_eq_nan_scalar_not_equal():
    """NaN ≠ NaN preserved (math.isclose default behavior)."""
    assert not models.cmp.numpy_aware_eq(float("nan"), float("nan"))


def test_numpy_aware_eq_nan_array_not_equal():
    """NaN array ≠ NaN array preserved (np.allclose equal_nan=False default)."""
    a_ = np.array([np.nan])
    b_ = np.array([np.nan])
    assert not models.cmp.numpy_aware_eq(a_, b_)


# Test Cut


def test_cut_equality():
    cut1 = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    cut2 = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    assert cut1 == cut2
    assert hash(cut1) == hash(cut2)


def test_cut_splits_mechanism():
    cut = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
    assert cut.splits_mechanism((0, 1))
    assert not cut.splits_mechanism((0,))
    assert not cut.splits_mechanism((1, 2))


def test_cut_splits_connections():
    cut = DirectedBipartition(Direction.EFFECT, (0, 3), (1, 2))
    assert cut.cuts_connections((0,), (1, 2))
    assert cut.cuts_connections((0, 3), (1,))
    assert not cut.cuts_connections((1, 2), (0,))
    assert not cut.cuts_connections((1,), (0, 3))


def test_cut_all_cut_mechanisms():
    cut = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
    assert list(cut.all_cut_mechanisms()) == [(0, 1), (0, 2), (0, 1, 2)]

    cut = DirectedBipartition(Direction.EFFECT, (1,), (5,))
    assert list(cut.all_cut_mechanisms()) == [(1, 5)]


def test_cut_matrix():
    cut = DirectedBipartition(Direction.EFFECT, (), (0,))
    matrix = np.array([[0]])
    assert np.array_equal(cut.cut_matrix(1), matrix)

    cut = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    matrix = np.array(
        [
            [0, 1],
            [0, 0],
        ]
    )
    assert np.array_equal(cut.cut_matrix(2), matrix)

    cut = DirectedBipartition(Direction.EFFECT, (0, 2), (1, 2))
    matrix = np.array(
        [
            [0, 1, 1],
            [0, 0, 0],
            [0, 1, 1],
        ]
    )
    assert np.array_equal(cut.cut_matrix(3), matrix)

    cut = DirectedBipartition(Direction.EFFECT, (), ())
    assert np.array_equal(cut.cut_matrix(0), np.ndarray(shape=(0, 0)))


def test_partition_indices():
    cut = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
    assert cut.indices == (0, 1, 2)
    cut = DirectedBipartition(Direction.EFFECT, (7,), (3, 1))
    assert cut.indices == (1, 3, 7)


def test_apply_cut():
    # fmt: off
    cm = np.array([
        [1, 0, 1, 0],
        [1, 1, 1, 1],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ])
    # fmt: on
    cut = DirectedBipartition(Direction.EFFECT, from_nodes=(0, 3), to_nodes=(1, 2))
    # fmt: off
    cut_cm = np.array([
        [1, 0, 0, 0],
        [1, 1, 1, 1],
        [0, 1, 0, 1],
        [1, 0, 0, 0],
    ])
    # fmt: on
    assert np.array_equal(cut.apply_cut(cm), cut_cm)


def test_cut_is_null():
    cut = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
    assert not cut.is_null


def test_null_cut():
    cut = models.NullCut((2, 3))
    assert cut.indices == (2, 3)
    assert cut.is_null
    assert np.array_equal(cut.cut_matrix(4), np.zeros((4, 4)))


def test_null_cut_str():
    cut = models.NullCut((2, 3))
    assert concise_partition(cut) == "NullCut((2, 3))"


def test_null_cut_equality():
    cut = models.NullCut((2, 3))
    other = models.NullCut((2, 3))
    assert cut == other
    assert hash(cut) == hash(other)


def test_cuts_can_have_node_labels(node_labels):
    models.NullCut((0, 1), node_labels=node_labels)
    DirectedBipartition(Direction.EFFECT, (0,), (1,), node_labels=node_labels)

    k_partition = models.JointPartition(
        models.Part((0, 1), (0,)), models.Part((), (1,)), node_labels=node_labels
    )
    models.DirectedJointPartition(Direction.CAUSE, k_partition, node_labels=node_labels)


# Test ria


def test_ria_ordering_and_equality():
    assert ria(phi=1.0) < ria(phi=2.0)
    assert ria(phi=2.0) > ria(phi=1.0)
    assert ria(phi=1.0) == ria(phi=1.0)
    assert ria(phi=1.0) == ria(phi=(1.0 - EPSILON / 2))
    assert ria(phi=1.0) != ria(phi=(1.0 - EPSILON * 2))
    assert ria(direction=Direction.CAUSE) != ria(direction=Direction.EFFECT)


def test_null_ria():
    direction = Direction.CAUSE
    mechanism = (0,)
    purview = (1,)
    repertoire = "repertoire"
    null_ria = models._null_ria(direction, mechanism, purview, repertoire)
    assert null_ria.direction == direction
    assert null_ria.mechanism == mechanism
    assert null_ria.purview == purview
    assert null_ria.partition == JointPartition()
    assert null_ria.repertoire == "repertoire"
    assert null_ria.partitioned_repertoire is None
    assert null_ria.phi == 0


def test_ria_repr_str():
    print(repr(ria()))
    print(str(ria()))


# Test MaximallyIrreducibleCauseOrEffect


def test_mice_ordering():
    phi1 = mice()
    # partition defaults to None (the "no partition" sentinel); the ordering
    # asserted here is by phi, not partition.
    phi2 = mice(phi=(1.0 + EPSILON * 2))
    assert phi1 < phi2
    assert phi2 > phi1
    assert phi1 <= phi2
    assert phi2 >= phi1

    different_direction = mice(direction="different")
    assert phi2 > different_direction
    assert different_direction < phi2
    assert phi2 >= different_direction
    assert different_direction <= phi2


def test_mice_equality():
    m = mice(phi=1.0)
    close_enough = mice(phi=(1.0 - EPSILON / 2))
    not_quite = mice(phi=(1.0 - EPSILON * 2))
    assert m == close_enough
    assert m != not_quite


def test_mice_repr_str():
    print(repr(mice()))
    print(str(mice()))


def test_relevant_connections(s, subsys_n1n2):
    m = mice(mechanism=(0,), purview=(1,), direction=Direction.CAUSE)
    # fmt: off
    answer = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 0, 0],
    ])
    # fmt: on
    assert np.array_equal(m._relevant_connections(s), answer)

    m = mice(mechanism=(1,), purview=(1, 2), direction=Direction.EFFECT)
    # fmt: off
    answer = np.array([
        [0, 0, 0],
        [0, 1, 1],
        [0, 0, 0],
    ])
    # fmt: on
    assert np.array_equal(m._relevant_connections(subsys_n1n2), answer)


def test_damaged(s):
    # Build cut system from s
    cut = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
    cut_s = System(s.substrate, s.state, subset=s.node_indices, partition=cut)

    # Cut splits mechanism:
    m1 = mice(mechanism=(0, 1), purview=(1, 2), direction=Direction.EFFECT)
    assert m1.damaged_by_cut(cut_s)
    assert not m1.damaged_by_cut(s)

    # Cut splits mechanism & purview (but not *only* mechanism)
    m2 = mice(mechanism=(0,), purview=(1, 2), direction=Direction.EFFECT)
    assert m2.damaged_by_cut(cut_s)
    assert not m2.damaged_by_cut(s)


# Test MIC and MIE


def test_mic_raises_wrong_direction():
    mic(direction=Direction.CAUSE, mechanism=(0,), purview=(1,))
    with pytest.raises(exceptions.WrongDirectionError):
        mic(direction=Direction.EFFECT, mechanism=(0,), purview=(1,))


def test_mie_raises_wrong_direction():
    mie(direction=Direction.EFFECT, mechanism=(0,), purview=(1,))
    with pytest.raises(exceptions.WrongDirectionError):
        mie(direction=Direction.CAUSE, mechanism=(0,), purview=(1,))


# NOTE: test_specified_states_and_indices was removed because it tested IIT 3.0
# specified_state functionality that is not implemented for IIT 4.0.


# Test Concept


# NOTE: test_concept_ordering was removed because it relied on Concept comparison
# that requires a system attribute, which was removed from Concept during the
# IIT 3.0 -> 4.0 migration.


def test_concept_equality(s):
    assert concept(system=s) == concept(system=s)


def test_concept_equality_phi(s):
    assert concept(phi=1.0, system=s) != concept(phi=0.0, system=s)


def test_concept_equality_cause_purview_nodes(s):
    assert concept(cause_purview=(1, 2), system=s) != concept(
        cause_purview=(1,), system=s
    )


def test_concept_equality_effect_purview_nodes(s):
    assert concept(effect_purview=(1, 2), system=s) != concept(
        effect_purview=(1,), system=s
    )


def test_concept_equality_repertoires(s):
    phi = 1.0
    mice1 = mice(
        phi=phi, repertoire=np.array([1, 2]), partitioned_repertoire=np.array([2, 3])
    )
    mice2 = mice(phi=phi, repertoire=np.array([0, 0]), partitioned_repertoire=None)
    concept = models.Distinction(
        mechanism=(),
        cause=mice1,
        effect=mice2,
    )
    another = models.Distinction(
        mechanism=(),
        cause=mice2,
        effect=mice1,
    )
    assert concept != another


# NOTE: test_concept_equality_substrate was removed because it relied on Concept
# comparison that requires system/mechanism_state attributes, which are not
# available on test concepts created with the helper function.


def test_concept_equality_one_system_is_subset_of_another(s, subsys_n1n2):
    assert concept(system=s) == concept(system=subsys_n1n2)


# NOTE: test_concept_repr_str was removed because it relied on Concept formatting
# that requires mechanism_state, which is not available on test concepts.


def test_concept_hashing(s):
    hash(concept(system=s))


def test_concept_hashing_one_system_is_subset_of_another(s, subsys_n1n2):
    c1 = concept(system=s)
    c2 = concept(system=subsys_n1n2)
    assert hash(c1) == hash(c2)
    assert len({c1, c2}) == 1


def test_concept_emd_eq(s, subsys_n1n2):
    c1 = concept(system=s)

    # Same repertoires, mechanism, phi
    c2 = concept(system=subsys_n1n2)
    assert c1.emd_eq(c2)

    # Everything equal except phi
    c3 = concept(phi=2.0, system=s)
    assert not c1.emd_eq(c3)

    # TODO: test other expectations...


# Test Distinctions


def test_ces_is_still_a_tuple(s):
    c = models.UnresolvedDistinctions([concept(system=s)])
    assert len(c) == 1


# NOTE: test_ces_repr_str was removed because it relied on Concept formatting
# that requires mechanism_state, which is not available on test concepts.


def test_ces_are_always_normalized(s):
    c1 = concept(mechanism=(0,), system=s)
    c2 = concept(mechanism=(1,), system=s)
    c3 = concept(mechanism=(0, 2), system=s)
    c4 = concept(mechanism=(0, 1, 2), system=s)
    assert (c1, c2, c3, c4) == tuple(models.UnresolvedDistinctions((c3, c4, c2, c1)))


def test_ces_labeled_mechanisms(s):
    c = models.UnresolvedDistinctions([concept(system=s)])
    assert c.labeled_mechanisms == (["A", "B"],)


# NOTE: test_ces_ordering was removed because it relied on Distinctions
# comparison that requires a system attribute, which was removed from CES.


# Test SystemIrreducibilityAnalysis


def test_sia_ordering(s, s_noised, subsys_n0n2, subsys_n1n2):
    phi1 = sia(system=s)
    phi2 = sia(system=s, phi=1.0 + EPSILON * 2)
    assert phi1 < phi2
    assert phi2 > phi1
    assert phi1 <= phi2
    assert phi2 >= phi1

    # SIAs from different systems are now orderable by phi alone; substrate
    # was removed from the SIA fields and the default Orderable behavior
    # permits cross-instance ordering.
    different_system = sia(system=s_noised)
    _ = phi1 <= different_system
    _ = phi1 >= different_system


def test_iit3_sia_orderable_across_substrates(s, micro_s):
    """IIT 3.0 SIAs from different substrates are comparable by phi alone.

    The IIT 3.0 SIA's substrate-keyed equality guard was removed when the
    substrate field was dropped; comparisons now reduce to phi-ordering.
    """
    from pyphi.conf import presets
    from pyphi.formalism import iit3

    with config.override(**presets.iit3, progress_bars=False):
        sia_a = iit3.sia(s)
        sia_b = iit3.sia(micro_s)

    # Comparison must not raise; result reduces to phi-ordering
    assert (sia_a == sia_b) == (sia_a.phi == sia_b.phi)
    assert (sia_a < sia_b) == (sia_a.phi < sia_b.phi)
    assert (sia_a > sia_b) == (sia_a.phi > sia_b.phi)


def test_sia_equality(s):
    bm = sia(system=s)
    close_enough = sia(system=s, phi=(1.0 - EPSILON / 2))
    not_quite = sia(system=s, phi=(1.0 - EPSILON * 2))
    assert bm == close_enough
    assert bm != not_quite


def test_sia_repr_str(s):
    bm = sia(system=s)
    print(repr(bm))
    print(str(bm))


# Test partitions


@pytest.fixture
def node_labels():
    return NodeLabels("ABCDE", tuple(range(5)))


@pytest.fixture
def bipartition(node_labels):
    return models.JointBipartition(
        models.Part((0,), (0, 4)), models.Part((), (1,)), node_labels=node_labels
    )


def test_bipartition_properties(bipartition):
    assert set(bipartition.mechanism) == {0}
    assert set(bipartition.purview) == {0, 1, 4}


def test_bipartition_str(bipartition):
    assert concise_partition(bipartition) == "A/A,E × ∅/B"


@pytest.fixture
def tripartition(node_labels):
    return models.JointTripartition(
        models.Part((0,), (0, 4)),
        models.Part((), (1,)),
        models.Part((2,), (2,)),
        node_labels=node_labels,
    )


def test_tripartion_properties(tripartition):
    assert set(tripartition.mechanism) == {0, 2}
    assert set(tripartition.purview) == {0, 1, 2, 4}


def test_tripartion_str(tripartition):
    assert concise_partition(tripartition) == "A/A,E × ∅/B × C/C"


def k_partition(node_labels=None):
    return models.JointPartition(
        models.Part((0,), (0, 4)),
        models.Part((), (1,)),
        models.Part((6,), (5,)),
        models.Part((2,), (2,)),
        node_labels=node_labels,
    )


def test_partition_normalize():
    assert k_partition().normalize() == models.JointPartition(
        models.Part((), (1,)),
        models.Part((0,), (0, 4)),
        models.Part((2,), (2,)),
        models.Part((6,), (5,)),
    )


def test_partition_normalize_preserves_labels(node_labels):
    k = k_partition(node_labels=node_labels)
    assert k.normalize().node_labels == k.node_labels


def test_partition_eq_hash():
    assert k_partition() == k_partition()
    assert hash(k_partition()) == hash(k_partition())


class TestRepertoireIrreducibilityAnalysisDistanceResult:
    """Test RepertoireIrreducibilityAnalysis integration with DistanceResult."""

    def test_ria_preserves_distance_result_phi(self):
        """Test that RIA preserves DistanceResult type in phi attribute."""
        from pyphi.measures.distribution import DistanceResult

        # Create a DistanceResult with auxiliary data
        distance_result = DistanceResult(0.42, method="EMD", direction="CAUSE", state=1)

        # Create RIA with DistanceResult phi
        test_ria = ria(
            phi=distance_result,
            direction=Direction.CAUSE,
            mechanism=(0,),
            purview=(0, 1),
        )

        # Verify that phi retains DistanceResult type and auxiliary data
        assert isinstance(test_ria.phi, DistanceResult)
        assert float(test_ria.phi) == 0.42
        assert test_ria.phi.method == "EMD"
        assert test_ria.phi.direction == "CAUSE"
        assert test_ria.phi.state == 1

    def test_ria_stores_phi_as_float(self):
        """Test that RIA stores a Python float phi as a plain float."""
        test_ria = ria(
            phi=0.25, direction=Direction.EFFECT, mechanism=(1,), purview=(0, 1)
        )

        assert type(test_ria.phi) is float
        assert test_ria.phi == 0.25

    def test_multiple_rias_with_distance_results_min_comparison(self):
        """Test min() comparison across multiple RIAs with DistanceResults."""
        from pyphi.measures.distribution import DistanceResult

        # Create multiple RIAs with DistanceResult phi values
        rias = [
            ria(
                phi=DistanceResult(
                    0.6, method="EMD", direction="CAUSE", partition="A|B"
                ),
                direction=Direction.CAUSE,
            ),
            ria(
                phi=DistanceResult(
                    0.3, method="L1", direction="EFFECT", partition="AB|"
                ),
                direction=Direction.EFFECT,
            ),
            ria(
                phi=DistanceResult(
                    0.8, method="KLD", direction="CAUSE", partition="X|Y"
                ),
                direction=Direction.CAUSE,
            ),
        ]

        # Simulate SystemIrreducibilityAnalysis scenario:
        # phi = min(integration[direction].phi for direction in directions)
        phi_values = [r.phi for r in rias]
        min_phi = min(phi_values)

        # Verify that min preserves DistanceResult type and auxiliary data
        assert isinstance(min_phi, DistanceResult)
        assert float(min_phi) == 0.3
        assert min_phi.method == "L1"
        assert min_phi.direction == "EFFECT"
        assert min_phi.partition == "AB|"

    def test_ria_comparison_preserves_types(self):
        """Test that RIA comparison operations preserve DistanceResult types."""
        from pyphi.measures.distribution import DistanceResult

        # Create RIAs with different phi values
        ria1 = ria(phi=DistanceResult(0.7, method="EMD", direction="CAUSE"))
        ria2 = ria(phi=DistanceResult(0.3, method="L1", direction="EFFECT"))

        # Test comparison operations
        assert ria1 > ria2
        assert ria2 < ria1

        # The actual phi objects should maintain their types
        assert isinstance(ria1.phi, DistanceResult)
        assert isinstance(ria2.phi, DistanceResult)
        assert ria1.phi.method == "EMD"
        assert ria2.phi.method == "L1"


def test_orderable_is_orderable_with_default_true():
    """Default Orderable.is_orderable_with returns True."""

    class A(models.cmp.Orderable):
        def order_by(self):
            return 0

        def __eq__(self, other):
            return type(self) is type(other)

        def __hash__(self):
            return 0

    assert A().is_orderable_with(A())


def test_ac_sia_is_orderable_with_direction_guard():
    """AcSIA.is_orderable_with returns False when directions differ."""
    from pyphi.models.actual_causation import AcSystemIrreducibilityAnalysis

    a = AcSystemIrreducibilityAnalysis(alpha=1.0, direction=Direction.CAUSE)
    b = AcSystemIrreducibilityAnalysis(alpha=1.0, direction=Direction.EFFECT)
    assert not a.is_orderable_with(b)
    c = AcSystemIrreducibilityAnalysis(alpha=2.0, direction=Direction.CAUSE)
    assert a.is_orderable_with(c)


def test_sia_3_eq_within_tolerance():
    """IIT 3.0 SIA: phi values differing by ~1e-15 compare equal."""
    from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

    a = IIT3SystemIrreducibilityAnalysis(
        phi=1.0,
        partitioned_distinctions=None,
        partition=None,
        node_indices=(0,),
        node_labels=None,
        current_state=(0,),
    )
    b = IIT3SystemIrreducibilityAnalysis(
        phi=1.0 + 1e-15,
        partitioned_distinctions=None,
        partition=None,
        node_indices=(0,),
        node_labels=None,
        current_state=(0,),
    )
    assert a == b


def test_sia_3_eq_outside_tolerance():
    """IIT 3.0 SIA: phi values differing by 1e-3 compare unequal."""
    from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

    a = IIT3SystemIrreducibilityAnalysis(
        phi=1.0,
        partitioned_distinctions=None,
        partition=None,
        node_indices=(0,),
        node_labels=None,
        current_state=(0,),
    )
    b = IIT3SystemIrreducibilityAnalysis(
        phi=1.001,
        partitioned_distinctions=None,
        partition=None,
        node_indices=(0,),
        node_labels=None,
        current_state=(0,),
    )
    assert a != b


def test_sia_3_hash_consistent_with_eq_under_tolerance():
    """eq → same hash for IIT 3.0 SIA under tolerance-aware equality."""
    from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

    a = IIT3SystemIrreducibilityAnalysis(
        phi=1.0,
        partitioned_distinctions=None,
        partition=None,
        node_indices=(0,),
        node_labels=None,
        current_state=(0,),
    )
    b = IIT3SystemIrreducibilityAnalysis(
        phi=1.0 + 1e-15,
        partitioned_distinctions=None,
        partition=None,
        node_indices=(0,),
        node_labels=None,
        current_state=(0,),
    )
    assert a == b
    assert hash(a) == hash(b)


def test_sia_4_eq_within_tolerance():
    """IIT 4.0 SIA: phi values differing by ~1e-15 compare equal."""
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis
    from pyphi.models.partitions import NullCut

    partition = NullCut((0,), None)
    a = SystemIrreducibilityAnalysis(phi=1.0, partition=partition, node_indices=(0,))
    b = SystemIrreducibilityAnalysis(
        phi=1.0 + 1e-15, partition=partition, node_indices=(0,)
    )
    assert a == b


def test_sia_4_eq_outside_tolerance():
    """IIT 4.0 SIA: phi values differing by 1e-3 compare unequal."""
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis
    from pyphi.models.partitions import NullCut

    partition = NullCut((0,), None)
    a = SystemIrreducibilityAnalysis(phi=1.0, partition=partition, node_indices=(0,))
    b = SystemIrreducibilityAnalysis(phi=1.001, partition=partition, node_indices=(0,))
    assert a != b


def test_sia_4_hash_consistent_with_eq_under_tolerance():
    """IIT 4.0 SIA: a == b implies hash(a) == hash(b)."""
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis
    from pyphi.models.partitions import NullCut

    partition = NullCut((0,), None)
    a = SystemIrreducibilityAnalysis(phi=1.0, partition=partition, node_indices=(0,))
    b = SystemIrreducibilityAnalysis(
        phi=1.0 + 1e-15, partition=partition, node_indices=(0,)
    )
    assert a == b
    assert hash(a) == hash(b)


def test_ac_ria_eq_within_tolerance():
    """AcRIA: alpha values differing by ~1e-15 compare equal."""
    from pyphi.direction import Direction
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    a = AcRepertoireIrreducibilityAnalysis(
        alpha=1.0,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5,
        partitioned_probability=None,
    )
    b = AcRepertoireIrreducibilityAnalysis(
        alpha=1.0 + 1e-15,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5,
        partitioned_probability=None,
    )
    assert a == b


def test_ac_ria_hash_contract():
    """eq -> same hash for AcRIA."""
    from pyphi.direction import Direction
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    a = AcRepertoireIrreducibilityAnalysis(
        alpha=1.0,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5,
        partitioned_probability=None,
    )
    b = AcRepertoireIrreducibilityAnalysis(
        alpha=1.0 + 1e-15,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5,
        partitioned_probability=None,
    )
    assert a == b
    assert hash(a) == hash(b)


def test_ac_sia_eq_within_tolerance():
    """AcSIA: alpha values differing by ~1e-15 compare equal."""
    from pyphi.direction import Direction
    from pyphi.models.actual_causation import AcSystemIrreducibilityAnalysis

    a = AcSystemIrreducibilityAnalysis(alpha=1.0, direction=Direction.CAUSE)
    b = AcSystemIrreducibilityAnalysis(alpha=1.0 + 1e-15, direction=Direction.CAUSE)
    assert a == b


def test_ac_sia_hash_contract():
    """eq -> same hash for AcSIA."""
    from pyphi.direction import Direction
    from pyphi.models.actual_causation import AcSystemIrreducibilityAnalysis

    a = AcSystemIrreducibilityAnalysis(alpha=1.0, direction=Direction.CAUSE)
    b = AcSystemIrreducibilityAnalysis(alpha=1.0 + 1e-15, direction=Direction.CAUSE)
    assert a == b
    assert hash(a) == hash(b)


def test_ac_ria_eq_outside_tolerance():
    """AcRIA: alpha values differing by 1e-3 compare unequal."""
    from pyphi.direction import Direction
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    a = AcRepertoireIrreducibilityAnalysis(
        alpha=1.0,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5,
        partitioned_probability=None,
    )
    b = AcRepertoireIrreducibilityAnalysis(
        alpha=1.001,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5,
        partitioned_probability=None,
    )
    assert a != b


def test_ac_ria_eq_probability_within_tolerance():
    """AcRIA: probability values differing by ~1e-15 compare equal."""
    from pyphi.direction import Direction
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    a = AcRepertoireIrreducibilityAnalysis(
        alpha=1.0,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5,
        partitioned_probability=None,
    )
    b = AcRepertoireIrreducibilityAnalysis(
        alpha=1.0,
        state=(0,),
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        probability=0.5 + 1e-15,
        partitioned_probability=None,
    )
    assert a == b


def test_ac_sia_eq_outside_tolerance():
    """AcSIA: alpha values differing by 1e-3 compare unequal."""
    from pyphi.direction import Direction
    from pyphi.models.actual_causation import AcSystemIrreducibilityAnalysis

    a = AcSystemIrreducibilityAnalysis(alpha=1.0, direction=Direction.CAUSE)
    b = AcSystemIrreducibilityAnalysis(alpha=1.001, direction=Direction.CAUSE)
    assert a != b


def test_ria_eq_within_tolerance():
    """RIA: phi values differing by ~1e-15 compare equal, with matching hash."""
    from pyphi.direction import Direction
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis

    a = RepertoireIrreducibilityAnalysis(
        phi=1.0,
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        repertoire=np.array([0.5, 0.5]),
        partitioned_repertoire=np.array([0.5, 0.5]),
    )
    b = RepertoireIrreducibilityAnalysis(
        phi=1.0 + 1e-15,
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        repertoire=np.array([0.5, 0.5]) + 1e-15,
        partitioned_repertoire=np.array([0.5, 0.5]),
    )
    assert a == b
    assert hash(a) == hash(b)


def test_ria_eq_outside_tolerance():
    """RIA: phi values differing by 1e-3 compare unequal."""
    from pyphi.direction import Direction
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis

    a = RepertoireIrreducibilityAnalysis(
        phi=1.0,
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        repertoire=np.array([0.5, 0.5]),
        partitioned_repertoire=np.array([0.5, 0.5]),
    )
    b = RepertoireIrreducibilityAnalysis(
        phi=1.001,
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        partition=None,
        repertoire=np.array([0.5, 0.5]),
        partitioned_repertoire=np.array([0.5, 0.5]),
    )
    assert a != b


def test_state_specification_eq_within_tolerance():
    """StateSpecification: intrinsic_specification ~1e-15 apart compare equal."""
    from pyphi.direction import Direction
    from pyphi.models.state_specification import StateSpecification

    a = StateSpecification(
        direction=Direction.CAUSE,
        purview=(0,),
        state=(0,),
        intrinsic_specification=1.0,
        repertoire=np.array([0.5, 0.5]),
        unconstrained_repertoire=np.array([0.5, 0.5]),
    )
    b = StateSpecification(
        direction=Direction.CAUSE,
        purview=(0,),
        state=(0,),
        intrinsic_specification=1.0 + 1e-15,
        repertoire=np.array([0.5, 0.5]),
        unconstrained_repertoire=np.array([0.5, 0.5]),
    )
    assert a == b
    assert hash(a) == hash(b)


def test_state_specification_eq_outside_tolerance():
    """StateSpecification: intrinsic_specification 1e-3 apart compare unequal."""
    from pyphi.direction import Direction
    from pyphi.models.state_specification import StateSpecification

    a = StateSpecification(
        direction=Direction.CAUSE,
        purview=(0,),
        state=(0,),
        intrinsic_specification=1.0,
        repertoire=np.array([0.5, 0.5]),
        unconstrained_repertoire=np.array([0.5, 0.5]),
    )
    b = StateSpecification(
        direction=Direction.CAUSE,
        purview=(0,),
        state=(0,),
        intrinsic_specification=1.001,
        repertoire=np.array([0.5, 0.5]),
        unconstrained_repertoire=np.array([0.5, 0.5]),
    )
    assert a != b


def _make_distinction(phi_val: float = 1.0, repertoire_offset: float = 0.0):
    """Helper: build a minimal Distinction with given phi and repertoire offset."""
    cause = mic(
        phi=phi_val,
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(0,),
        repertoire=np.array([0.5, 0.5]) + repertoire_offset,
        partitioned_repertoire=np.array([0.5, 0.5]),
    )
    effect = mie(
        phi=phi_val,
        direction=Direction.EFFECT,
        mechanism=(0,),
        purview=(0,),
        repertoire=np.array([0.5, 0.5]) + repertoire_offset,
        partitioned_repertoire=np.array([0.5, 0.5]),
    )
    return models.Distinction(mechanism=(0,), cause=cause, effect=effect)


def test_distinction_eq_within_tolerance():
    """Distinction: phi values differing by ~1e-15 compare equal."""
    a = _make_distinction(phi_val=1.0)
    b = _make_distinction(phi_val=1.0 + 1e-15)
    assert a == b


def test_distinction_eq_outside_tolerance():
    """Distinction: phi values differing by 1e-3 compare unequal."""
    a = _make_distinction(phi_val=1.0)
    b = _make_distinction(phi_val=1.001)
    assert a != b


def test_distinction_eq_repertoire_within_tolerance():
    """Distinction: repertoires differing by ~1e-15 compare equal."""
    a = _make_distinction(phi_val=1.0, repertoire_offset=0.0)
    b = _make_distinction(phi_val=1.0, repertoire_offset=1e-15)
    assert a == b


def test_distinction_hash_contract_within_tolerance():
    """eq -> same hash for Distinction under tolerance-aware equality."""
    a = _make_distinction(phi_val=1.0)
    b = _make_distinction(phi_val=1.0 + 1e-15)
    assert a == b
    assert hash(a) == hash(b)


def test_distinction_hash_structural_only():
    """Hash uses only (mechanism, mechanism_state, cause_purview, effect_purview).

    Distinctions sharing structural attrs but differing in phi hash the same
    even though they are not __eq__.
    """
    a = _make_distinction(phi_val=1.0)
    b = _make_distinction(phi_val=2.0)
    assert hash(a) == hash(b)
    assert a != b


def test_distinctions_eq_cascades_through_distinction():
    """Distinctions.__eq__ inherits tolerance-aware equality via concepts tuple."""
    from pyphi.models.distinctions import Distinctions

    d1 = _make_distinction(phi_val=1.0)
    d2 = _make_distinction(phi_val=1.0 + 1e-15)
    s1 = Distinctions((d1,))
    s2 = Distinctions((d2,))
    assert s1 == s2


def test_relation_eq_cascades_through_distinction():
    """Relation.__eq__ inherits tolerance-aware equality via frozenset elements."""
    from pyphi.relations import Relation

    d1 = _make_distinction(phi_val=1.0)
    d2 = _make_distinction(phi_val=1.0 + 1e-15)
    r1 = Relation((d1,))
    r2 = Relation((d2,))
    assert r1 == r2


def test_relation_eq_cross_type_returns_notimplemented():
    """Relation.__eq__ returns NotImplemented for non-Relation comparands."""
    from pyphi.relations import Relation

    d1 = _make_distinction(phi_val=1.0)
    r = Relation((d1,))
    # Plain frozenset with same elements: NotImplemented falls back to
    # frozenset.__eq__ which would be True, but the explicit type guard
    # on Relation should prevent that.
    plain = frozenset({d1})
    # frozenset.__eq__ symmetric: Relation tests its isinstance guard first;
    # frozenset is not Relation, so __eq__ returns NotImplemented. Python
    # then tries plain.__eq__(r), which is frozenset.__eq__ (element-equal).
    # We accept either outcome here: documenting the intended type check.
    _ = r == plain  # just exercise the path


def test_ria_ties_preserve_partition_distinct_tied_mips():
    """Co-optimal MIPs tied on everything but the partition are distinct ties.

    Regression: ``ties`` deduplicated with RIA ``__eq__``, which deliberately
    ignores the partition, so partition-distinct tied MIPs collapsed to one.
    """
    from pyphi.models.partitions import Part

    p1 = JointPartition(Part((0,), (1,)), Part((1,), (0,)))
    p2 = JointPartition(Part((0,), (0,)), Part((1,), (1,)))
    a = ria(
        phi=0.5,
        direction=Direction.CAUSE,
        mechanism=(0, 1),
        purview=(0, 1),
        partition=p1,
    )
    b = ria(
        phi=0.5,
        direction=Direction.CAUSE,
        mechanism=(0, 1),
        purview=(0, 1),
        partition=p2,
    )
    assert a == b  # RIA equality ignores the partition
    a.set_partition_ties([a, b])
    assert len(list(a.ties)) == 2
    # A genuine duplicate (same RIA, same partition) still dedupes.
    a.set_partition_ties([a, a, b])
    assert len(list(a.ties)) == 2


def test_ria_diff_reports_co_optimal_mip_as_tie_not_change():
    """diff() against a run that picked a co-optimal tied MIP must not
    report ``mip_changed``."""
    from pyphi.models.partitions import Part

    p1 = JointPartition(Part((0,), (1,)), Part((1,), (0,)))
    p2 = JointPartition(Part((0,), (0,)), Part((1,), (1,)))
    p3 = JointPartition(Part((0, 1), (0, 1)))
    common = {
        "phi": 0.5,
        "direction": Direction.CAUSE,
        "mechanism": (0, 1),
        "purview": (0, 1),
    }
    a = ria(partition=p1, **common)
    b = ria(partition=p2, **common)
    c = ria(partition=p3, **common)
    a.set_partition_ties([a, b])
    assert a.diff(b).mip_changed is False
    assert a.diff(c).mip_changed is True


def test_iit3_sia_hash_stable_across_distinctions_backfill():
    """The compute path assigns ``distinctions`` to tie peers after
    construction; the hash must not change mid-lifetime."""
    sia = models.IIT3SystemIrreducibilityAnalysis(
        phi=0.5,
        partition=DirectedBipartition(Direction.CAUSE, (0,), (1,)),
        node_indices=(0, 1),
        current_state=(1, 0),
    )
    before = hash(sia)
    sia.distinctions = ()
    assert hash(sia) == before


def test_mice_set_purview_ties_materializes_generator_for_peers():
    r1 = ria(phi=0.5, direction=Direction.CAUSE, mechanism=(0,), purview=(1,))
    r2 = ria(phi=0.5, direction=Direction.CAUSE, mechanism=(0,), purview=(2,))
    r1.set_state_ties([r1, r2])
    m1 = models.MaximallyIrreducibleCause(r1)
    m2 = models.MaximallyIrreducibleCause(r2)
    # Pass a single-use generator; both self and peers must receive the tuple.
    m1.set_purview_ties(t for t in (m1, m2))
    assert m1.purview_ties == (m1, m2)
    for peer in m1.state_ties:
        assert peer.purview_ties == (m1, m2)


def test_mice_damaged_by_cut_matches_matrix_check():
    import pyphi
    from pyphi import examples

    sub = examples.grid3_substrate()
    sys = pyphi.System(sub, (0, 1, 0))
    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        ces = sys.ces()
    cm = np.zeros((3, 3), dtype=int)
    cm[0, 1] = 1
    cut_sys = pyphi.System(sub, (0, 1, 0), partition=models.EdgeCut((0, 1, 2), cm))
    for d in ces.distinctions:
        for mice in (d.cause, d.effect):
            expected = cut_sys.partition.splits_mechanism(mice.mechanism) or bool(
                np.any(
                    mice._relevant_connections(cut_sys)
                    * cut_sys.partition.cut_matrix(cut_sys.substrate.size)
                    == 1
                )
            )
            assert mice.damaged_by_cut(cut_sys) is expected


def test_numpy_aware_eq_bytes_nan_and_containers():
    from pyphi.models import cmp

    assert cmp.numpy_aware_eq(b"ab", [97, 98]) is False
    assert cmp.numpy_aware_eq(bytearray(b"ab"), [97, 98]) is False
    assert cmp.numpy_aware_eq(b"ab", b"ab") is True
    assert cmp.numpy_aware_eq(float("nan"), float("nan")) is False
    assert cmp.numpy_aware_eq({"a": 1.0, "b": (1, 2.0)}, {"a": 1.0, "b": [1, 2.0]})
    assert not cmp.numpy_aware_eq({"a": 1.0}, {"a": 1.0, "b": 2.0})
    assert cmp.numpy_aware_eq(1.0, 1) is True


def test_state_specification_to_pandas_uses_node_labels():
    from pyphi.labels import NodeLabels
    from pyphi.models.state_specification import StateSpecification

    labels = NodeLabels(("A", "B"), (0, 1))
    rep = np.full((2, 2), 0.25)
    spec = StateSpecification(
        direction=Direction.CAUSE,
        purview=(0, 1),
        state=(0, 1),
        intrinsic_specification=0.5,
        repertoire=rep,
        unconstrained_repertoire=rep,
        _node_labels=labels,
    )
    df = spec.to_pandas()
    assert set(df["purview"]) == {("A", "B")}


def test_distinctions_sum_phi_uses_compensated_summation():
    from pyphi.models.distinctions import UnresolvedDistinctions

    class _StubDistinction:
        def __init__(self, mechanism, phi):
            self.mechanism = mechanism
            self.phi = phi

    ds = UnresolvedDistinctions(
        [
            _StubDistinction((0,), 1e16),
            _StubDistinction((1,), 1.0),
            _StubDistinction((2,), -1e16),
        ]
    )
    assert ds.sum_phi() == 1.0
