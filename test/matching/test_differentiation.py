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
from pyphi.matching import Differentiation
from pyphi.matching import PerceptualSystem
from pyphi.matching.perception import Perception
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import ResolvedDistinctions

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

    def side(unit, repertoire):
        return SimpleNamespace(
            phi=phi,
            purview=(unit,),
            mechanism_state=(0,),
            repertoire=np.array(repertoire),
            purview_units=frozenset({(unit, 0)}),
            specified_state=SimpleNamespace(state=(0,)),
        )

    return Distinction((0,), side(0, cause_repertoire), side(1, (0.75, 0.25)))  # pyright: ignore[reportArgumentType]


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
        assert d.analytical_differentiation == 0.5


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
                    d.analytical_differentiation,
                )
            )
        # One component, joined by the chain of equalities, carrying the
        # largest φ and the largest perception among its instances.
        largest = float(c.phi)
        assert results == {(1, largest, largest, largest)}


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


# --- Analytical differentiation (closed-form D) -----------------------------


def test_analytical_matches_concrete_disjoint(perceptions):
    # grid3's two structures are disjoint: the |T|>=2 cross terms vanish, so
    # analytical D = sum of each structure's big_phi, same as concrete.
    d = Differentiation(tuple(perceptions.values()))
    assert d.analytical_differentiation == pytest.approx(d.differentiation)


def test_analytical_single_structure_is_big_phi(perceptions):
    p = perceptions[(0,)]
    d = Differentiation((p,))
    assert d.analytical_differentiation == pytest.approx(float(p.ces.big_phi))


def test_analytical_duplicate_structure_is_idempotent(perceptions):
    p = perceptions[(0,)]
    once = Differentiation((p,))
    twice = Differentiation((p, p))
    assert twice.analytical_differentiation == pytest.approx(
        once.analytical_differentiation
    )


def test_analytical_empty_is_zero():
    assert Differentiation(()).analytical_differentiation == 0.0


def _concrete_ces_subset(ces, n_keep=None, indices=None):
    """A CES over a subset of ``ces``'s distinctions, concrete relations.

    Selects the first ``n_keep`` distinctions, or the given ``indices``.
    """
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.relations import relations as compute_relations

    all_distinctions = list(ces.distinctions)
    if indices is None:
        selected = all_distinctions[:n_keep]
    else:
        selected = [all_distinctions[i] for i in indices]
    sub_distinctions = ResolvedDistinctions(selected)
    sub_relations = compute_relations(sub_distinctions, "CONCRETE")
    return CauseEffectStructure(
        sia=ces.sia, distinctions=sub_distinctions, relations=sub_relations
    )


def test_analytical_partial_overlap_matches_concrete(perceptions):
    # A structure and a strict sub-structure of it: the union is the full
    # structure, so D = big_phi(full). The |T|=2 term restricts to the shared
    # (sub) distinctions, exercising the common-distinction restriction + sign.
    full = perceptions[(0,)]
    sub_ces = _concrete_ces_subset(full.ces, len(full.ces.distinctions) - 1)
    sub = Perception(ces=sub_ces, triggered_tpm=full.triggered_tpm, stimulus=(0,))
    d = Differentiation((full, sub))
    assert d.analytical_differentiation == pytest.approx(d.differentiation)
    assert d.analytical_differentiation == pytest.approx(float(full.ces.big_phi))


def test_analytical_non_nested_overlap_matches_concrete(perceptions):
    """Non-nested pair: each structure has distinctions the other lacks.

    The nested case above cannot catch a cross-term sign or restriction
    error that cancels when one structure contains the other; here the
    intersection is a strict subset of both.
    """
    full = perceptions[(0,)]
    n = len(full.ces.distinctions)
    assert n >= 3, "fixture must have >= 3 distinctions for a non-nested pair"
    ces_a = _concrete_ces_subset(full.ces, indices=range(n - 1))  # drop last
    ces_b = _concrete_ces_subset(full.ces, indices=range(1, n))  # drop first
    pa = Perception(ces=ces_a, triggered_tpm=full.triggered_tpm, stimulus=(0,))
    pb = Perception(ces=ces_b, triggered_tpm=full.triggered_tpm, stimulus=(0,))
    d = Differentiation((pa, pb))
    assert d.analytical_differentiation == pytest.approx(d.differentiation)


def test_analytical_three_structure_inclusion_exclusion_matches_concrete(perceptions):
    """Three overlapping structures exercise the |T|=3 inclusion-exclusion
    term, which the pairwise cases never reach."""
    full = perceptions[(0,)]
    n = len(full.ces.distinctions)
    assert n >= 3
    subsets = [range(n - 1), range(1, n), [0, n - 1]]
    ps = tuple(
        Perception(
            ces=_concrete_ces_subset(full.ces, indices=idx),
            triggered_tpm=full.triggered_tpm,
            stimulus=(0,),
        )
        for idx in subsets
    )
    d = Differentiation(ps)
    assert d.analytical_differentiation == pytest.approx(d.differentiation)
    # Genuine-difference guard: the union differs from every member, so the
    # cross terms carry real mass.
    assert d.differentiation > 0


def test_differentiation_agrees_with_analytical_on_analytical_relations(perceptions):
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.relations import AnalyticalRelations

    concrete = perceptions[(0,)]
    analytical_ces = CauseEffectStructure(
        sia=concrete.ces.sia,
        distinctions=concrete.ces.distinctions,
        relations=AnalyticalRelations(concrete.ces.distinctions),
    )
    analytical_p = Perception(
        ces=analytical_ces,
        triggered_tpm=concrete.triggered_tpm,
        stimulus=(0,),
    )
    d_analytical = Differentiation((analytical_p,))
    d_concrete = Differentiation((concrete,))
    # Both paths run and agree, since analytical relations materialize transparently.
    assert d_analytical.analytical_differentiation == pytest.approx(
        d_concrete.differentiation
    )
    # The concrete path also works with analytical relations.
    assert d_analytical.differentiation == pytest.approx(d_concrete.differentiation)


# --- Analytical differentiation at its limits --------------------------------


def test_analytical_handles_structures_without_relations():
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
        assert d.analytical_differentiation == pytest.approx(d.differentiation)
        assert d.analytical_differentiation == pytest.approx(
            sum(float(c.phi) for p in structures for c in p.ces.distinctions)
        )


class _OverlappingStub:
    """A distinction of φ = 1 whose purview is one unit shared by all stubs."""

    def __init__(self, index, *, with_states=True):
        self.mechanism = (index,)
        self.mechanism_state = (1,)
        self.cause_purview = (0,)
        self.effect_purview = (0,)
        self.phi = 1.0
        self.purview_union = {("unit", 0)}
        specification = SimpleNamespace(state=(1,)) if with_states else None
        # No self-relation: the sides list no purview units of their own.
        side = SimpleNamespace(purview_units=frozenset(), specified_state=specification)
        self.cause = side
        self.effect = side


def _stub_structures(*groups):
    return tuple(
        SimpleNamespace(ces=SimpleNamespace(distinctions=tuple(group)))
        for group in groups
    )


def test_analytical_inclusion_exclusion_hand_count():
    # Every subset of two or more distinctions is a relation with φ = 1, so a
    # structure of n distinctions has 2**n − n − 1 relations.
    stubs = [_OverlappingStub(i) for i in range(16)]
    d = Differentiation(_stub_structures(stubs[:12], stubs[4:]))  # pyright: ignore[reportArgumentType]
    relations = 2 * (2**12 - 13) - (2**8 - 9)
    assert d.analytical_differentiation == 16 + relations


def test_analytical_is_infinite_not_nan_when_relation_sums_overflow():
    # Two structures of 1,100 distinctions sharing 1,050: each relation sum
    # is about 2**1100, beyond the floating-point range.
    stubs = [_OverlappingStub(i) for i in range(1150)]
    d = Differentiation(_stub_structures(stubs[:1100], stubs[50:]))  # pyright: ignore[reportArgumentType]
    assert d.analytical_differentiation == math.inf
    alone = Differentiation(_stub_structures(stubs[:1100]))  # pyright: ignore[reportArgumentType]
    assert alone.analytical_differentiation == math.inf


def test_analytical_rejects_a_mix_of_structures_with_and_without_states():
    stubs = [
        _OverlappingStub(0),
        _OverlappingStub(1, with_states=False),
    ]
    d = Differentiation(_stub_structures(stubs))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match=r"IIT 4\.0.*IIT 3\.0"):
        _ = d.analytical_differentiation
