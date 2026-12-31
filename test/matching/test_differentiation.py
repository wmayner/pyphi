"""Tests for Differentiation (cross-structure projection; D and D_p)."""

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest

import pyphi
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.matching import Differentiation
from pyphi.matching import PerceptualSystem
from pyphi.matching.perception import Perception
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.mice import MaximallyIrreducibleCause
from pyphi.models.mice import MaximallyIrreducibleEffect
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.models.state_specification import StateSpecification
from pyphi.relations import relations as compute_relations

# --- Hand-computed checks on duck-typed stand-ins ---------------------------
# The grid3 fixture's two structures share no components, so the
# max-over-structures path is anchored here with controlled overlap.


class FakeDistinction:
    """Stand-in for a distinction: the fields that set its identity, and φ.

    Instances compare by object identity, so two instances built with the
    same arguments are different objects that are the same component.
    """

    def __init__(self, mechanism, phi, cause_state=(1,), effect_state=(1,)):
        self.mechanism = mechanism
        self.mechanism_state = (1,) * len(mechanism)
        self.phi = phi
        self.cause_purview = mechanism
        self.effect_purview = mechanism
        self.cause = SimpleNamespace(specified_state=SimpleNamespace(state=cause_state))
        self.effect = SimpleNamespace(
            specified_state=SimpleNamespace(state=effect_state)
        )


class FakeRelation:
    """Stand-in for a relation: its relata, and φ. Compares by identity."""

    def __init__(self, relata, phi):
        self.relata = tuple(relata)
        self.phi = phi

    def __iter__(self):
        return iter(self.relata)


class FakeCES:
    def __init__(self, distinctions, relations):
        self.distinctions = distinctions
        self.relations = relations


class FakePerception:
    """Duck-typed Perception with fixed per-component perception values."""

    def __init__(self, distinctions, relations, values):
        self.ces = FakeCES(distinctions, relations)
        self._values = values

    def distinction_perception(self, distinction):
        return self._values[distinction]

    def relation_perception(self, relation):
        return self._values[relation]

    @property
    def _relations(self):
        """Return the relations for consistency with real Perception."""
        return self.ces.relations


A = FakeDistinction((0,), phi=1.0)
B = FakeDistinction((1,), phi=2.0)
R = FakeRelation([A], phi=0.5)


def _fake_structures():
    s1 = FakePerception([A, B], [R], {A: 0.3, B: 0.8, R: 0.1})
    s2 = FakePerception([A], [R], {A: 0.5, R: 0.05})
    return (s1, s2)


def test_differentiation_hand_computed():
    d = Differentiation(_fake_structures())  # pyright: ignore[reportArgumentType]
    # Unique components: a, b, r -> D = 1.0 + 2.0 + 0.5
    assert d.differentiation == pytest.approx(3.5)


def test_perceptual_differentiation_hand_computed():
    d = Differentiation(_fake_structures())  # pyright: ignore[reportArgumentType]
    # Max perception per component: a -> 0.5, b -> 0.8, r -> 0.1
    assert d.perceptual_differentiation == pytest.approx(1.4)


def test_projection_hand_computed():
    d = Differentiation(_fake_structures())  # pyright: ignore[reportArgumentType]
    assert d.projection == {A: 0.5, B: 0.8, R: 0.1}


def test_empty_differentiation_is_zero():
    d = Differentiation(())
    assert d.differentiation == 0.0
    assert d.perceptual_differentiation == 0.0
    assert d.projection == {}


# --- When are two components the same one? -----------------------------------


def test_equal_components_in_different_objects_count_once():
    # The second structure holds its own objects for the distinction on
    # mechanism (0,) and for its relation, equal in every identifying field.
    a2 = FakeDistinction((0,), phi=1.0)
    r2 = FakeRelation([a2], phi=0.5)
    s1 = FakePerception([A, B], [R], {A: 0.3, B: 0.8, R: 0.1})
    s2 = FakePerception([a2], [r2], {a2: 0.5, r2: 0.05})
    for structures in [(s1, s2), (s2, s1)]:
        d = Differentiation(structures)  # pyright: ignore[reportArgumentType]
        assert len(d.projection) == 3
        assert d.differentiation == 3.5
        assert d.perceptual_differentiation == pytest.approx(1.4)


@pytest.mark.parametrize(
    "other",
    [
        FakeDistinction((0,), phi=1.5),
        FakeDistinction((0,), phi=1.0, cause_state=(0,)),
        FakeDistinction((0,), phi=1.0, effect_state=(0,)),
        FakeDistinction((0, 1), phi=1.0),
    ],
    ids=["phi", "cause state", "effect state", "mechanism"],
)
def test_distinctions_differing_in_an_identifying_field_count_twice(other):
    s1 = FakePerception([A], [], {A: 0.3})
    s2 = FakePerception([other], [], {other: 0.2})
    d = Differentiation((s1, s2))  # pyright: ignore[reportArgumentType]
    assert len(d.projection) == 2
    assert d.differentiation == pytest.approx(A.phi + other.phi)
    assert d.perceptual_differentiation == pytest.approx(0.5)


def test_relations_are_identified_by_their_relata():
    # Two structures with the same two distinctions; the relation binds both
    # in one structure and only one of them in the other.
    a2, b2 = FakeDistinction((0,), phi=1.0), FakeDistinction((1,), phi=2.0)
    pair = FakeRelation([A, B], phi=0.5)
    pair_again = FakeRelation([b2, a2], phi=0.5)
    single = FakeRelation([a2], phi=0.25)
    s1 = FakePerception([A, B], [pair], {A: 0.0, B: 0.0, pair: 0.1})
    s2 = FakePerception(
        [a2, b2],
        [pair_again, single],
        {a2: 0.0, b2: 0.0, pair_again: 0.3, single: 0.2},
    )
    d = Differentiation((s1, s2))  # pyright: ignore[reportArgumentType]
    # Components: two distinctions, the pair relation (once), the single one.
    assert len(d.projection) == 4
    assert d.differentiation == pytest.approx(1.0 + 2.0 + 0.5 + 0.25)
    assert d.perceptual_differentiation == pytest.approx(0.3 + 0.2)


def _real_distinction(phi, cause_repertoire=(0.75, 0.25)):
    """A ``Distinction`` over mechanism (0,) with disjoint purviews."""

    def side(mice_class, direction, unit, repertoire):
        return mice_class(
            direction=direction,
            mechanism=(0,),
            purview=(unit,),
            partition=JointPartition(Part((0,), (unit,))),
            signed_phi=phi,
            mechanism_state=(0,),
            repertoire=np.array(repertoire),
            specified_state=StateSpecification(
                direction=direction,
                purview=(unit,),
                state=(0,),
                intrinsic_specification=1.0,
                repertoire=None,
                unconstrained_repertoire=None,
            ),
        )

    return Distinction(
        (0,),
        side(MaximallyIrreducibleCause, Direction.CAUSE, 0, cause_repertoire),
        side(MaximallyIrreducibleEffect, Direction.EFFECT, 1, (0.75, 0.25)),
    )


def _single_distinction_perception(distinction, perception=None):
    """A structure holding one distinction and no relations."""
    value = float(distinction.phi) if perception is None else perception
    return SimpleNamespace(
        ces=SimpleNamespace(distinctions=ResolvedDistinctions((distinction,))),
        _relations=(),
        distinction_perception=lambda _: value,
    )


def test_repertoires_are_not_part_of_component_identity():
    # The two distinctions agree in mechanism, state, purviews, specified
    # states and φ, and differ only in the cause repertoire.
    with config.override(**presets.iit4_2026):
        first = _real_distinction(0.5, cause_repertoire=(0.75, 0.25))
        second = _real_distinction(0.5, cause_repertoire=(0.6, 0.4))
        assert first != second
        d = Differentiation(
            (
                _single_distinction_perception(first, 0.1),
                _single_distinction_perception(second, 0.3),
            )  # pyright: ignore[reportArgumentType]
        )
        assert len(d.projection) == 1
        assert d.differentiation == 0.5
        assert d.perceptual_differentiation == 0.3


def test_results_do_not_depend_on_the_order_of_the_structures():
    # φ values 0.5, 0.5 + 0.75ε and 0.5 + 1.5ε: the first and second are equal
    # within tolerance, the second and third too, the first and third not.
    with config.override(**presets.iit4_2026):
        epsilon = 10.0**-config.numerics.precision
        a, b, c = (
            _real_distinction(phi)
            for phi in (0.5, 0.5 + 0.75 * epsilon, 0.5 + 1.5 * epsilon)
        )
        assert a == b
        assert b == c
        assert a != c
        results = set()
        for order in itertools.permutations((a, b, c)):
            d = Differentiation(
                tuple(_single_distinction_perception(x) for x in order)  # pyright: ignore[reportArgumentType]
            )
            results.add(
                (
                    len(d.projection),
                    d.differentiation,
                    d.perceptual_differentiation,
                )
            )
        # One component, joined by the chain of equalities, carrying the
        # largest φ and the largest perception among its instances.
        largest = float(c.phi)
        assert results == {(1, largest, largest)}


def test_perceptual_differentiation_never_exceeds_differentiation():
    # The instance with the smaller φ has the larger triggering coefficient.
    with config.override(**presets.iit4_2026):
        epsilon = 10.0**-config.numerics.precision
        low, high = _real_distinction(0.5), _real_distinction(0.5 + 0.5 * epsilon)
        d = Differentiation(
            (
                _single_distinction_perception(low, 0.5),
                _single_distinction_perception(high, 0.1),
            )  # pyright: ignore[reportArgumentType]
        )
        assert d.perceptual_differentiation <= d.differentiation
        assert d.differentiation == float(high.phi)


def test_sums_are_correctly_rounded():
    # A naive left-to-right sum of these φ values loses the small ones.
    values = [1e16, 1.0, -1e16, 1.0]
    distinctions = [FakeDistinction((i,), phi=value) for i, value in enumerate(values)]
    for order in itertools.permutations(distinctions):
        structure = FakePerception(list(order), [], dict.fromkeys(order, 0.0))
        d = Differentiation((structure,))  # pyright: ignore[reportArgumentType]
        assert d.differentiation == math.fsum(values) == 2.0


# --- Invariants on real Perceptions (grid3 fixture) -------------------------


def _full_state(sensory_indices, system_indices, x, y):
    n = len(sensory_indices) + len(system_indices)
    full = [0] * n
    for i, xi in zip(sensory_indices, x, strict=True):
        full[i] = xi
    for i, yi in zip(system_indices, y, strict=True):
        full[i] = yi
    return tuple(full)


@pytest.fixture(scope="module")
def perceptions():
    substrate = examples.grid3_substrate()
    sensory, system = (0,), (1, 2)
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    ttpm = ps.triggered_tpm(tau=2, tau_clamp=1)
    result = {}
    with pyphi.config.override(**presets.iit4_2026):
        for stimulus in [(0,), (1,)]:
            y = ttpm.argmax_state(stimulus)
            ces = substrate.ces(
                state=_full_state(sensory, system, stimulus, y), subset=system
            )
            result[stimulus] = Perception(ces=ces, triggered_tpm=ttpm, stimulus=stimulus)
    return result


def test_single_structure_differentiation_is_big_phi(perceptions):
    p = perceptions[(0,)]
    d = Differentiation((p,))
    assert d.differentiation == pytest.approx(float(p.ces.big_phi))


def test_single_structure_perceptual_differentiation_is_richness(perceptions):
    p = perceptions[(0,)]
    d = Differentiation((p,))
    assert d.perceptual_differentiation == pytest.approx(p.richness)


def test_duplicate_structure_is_idempotent(perceptions):
    p = perceptions[(0,)]
    once = Differentiation((p,))
    twice = Differentiation((p, p))
    assert twice.differentiation == pytest.approx(once.differentiation)
    assert twice.perceptual_differentiation == pytest.approx(
        once.perceptual_differentiation
    )


def test_disjoint_structures_sum_exactly(perceptions):
    # grid3's two stimuli trigger different states, so the structures share
    # no components and the union sums both D and D_p exactly.
    p0, p1 = perceptions[(0,)], perceptions[(1,)]
    d = Differentiation((p0, p1))
    assert d.differentiation == pytest.approx(
        float(p0.ces.big_phi) + float(p1.ces.big_phi)
    )
    assert d.perceptual_differentiation == pytest.approx(p0.richness + p1.richness)


def test_perceptual_differentiation_at_most_sum_of_richness(perceptions):
    d = Differentiation(tuple(perceptions.values()))
    total = sum(p.richness for p in perceptions.values())
    assert d.perceptual_differentiation <= total + 1e-12


def test_structures_without_relations_sum_their_distinctions():
    """IIT 3.0 concepts specify no purview states and have no relations."""
    substrate = examples.grid3_substrate()
    sensory, system = (0,), (1, 2)
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    ttpm = ps.triggered_tpm(tau=2, tau_clamp=1)
    structures = []
    with pyphi.config.override(**presets.iit3):
        for stimulus in [(0,), (1,)]:
            y = ttpm.argmax_state(stimulus)
            ces = substrate.ces(
                state=_full_state(sensory, system, stimulus, y), subset=system
            )
            structures.append(Perception(ces=ces, triggered_tpm=ttpm, stimulus=stimulus))
        d = Differentiation(tuple(structures))
        assert d.differentiation > 0
        assert d.differentiation == pytest.approx(
            sum(float(c.phi) for p in structures for c in p.ces.distinctions)
        )


# --- Structures that hold every relation -------------------------------------


def _cut(perception, part, relation_computation):
    """The structure of some of the distinctions, with all their relations."""
    distinctions = ResolvedDistinctions(list(perception.ces.distinctions)[part])
    return Perception(
        ces=CauseEffectStructure(
            sia=perception.ces.sia,
            distinctions=distinctions,
            relations=compute_relations(distinctions, relation_computation),
        ),
        triggered_tpm=perception.triggered_tpm,
        stimulus=perception.stimulus,
    )


@pytest.mark.parametrize(
    "parts",
    [
        [slice(None), slice(-1)],
        [slice(-1), slice(1, None)],
        [slice(-1), slice(1, None), slice(None, None, 2)],
    ],
    ids=["one inside the other", "two", "three"],
)
def test_structures_with_a_common_part_equal_the_listed_ones(perceptions, parts):
    """D and D_p are the same whether the relations are listed or not."""
    whole = max(perceptions.values(), key=lambda p: len(p.ces.distinctions))
    assert len(whole.ces.distinctions) >= 3
    closed, listed = (
        Differentiation(tuple(_cut(whole, part, computation) for part in parts))
        for computation in ("ANALYTICAL", "CONCRETE")
    )
    assert closed.differentiation == pytest.approx(listed.differentiation, rel=1e-14)
    assert closed.perceptual_differentiation == pytest.approx(
        listed.perceptual_differentiation, rel=1e-14
    )
