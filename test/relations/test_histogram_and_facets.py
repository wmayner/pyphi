"""The φ_r histogram, the maximal relations and faces of a Φ-fold, and the
existence criterion for self-relations: each must give the same answer
whichever backend holds the relations, and that answer must be the one
obtained by enumerating the relations.
"""

import math
import random
from collections import Counter

from pyphi import config
from pyphi import numerics
from pyphi import relations as R
from pyphi.models.ces import CauseEffectStructure
from test.relations.oracle import Oracle
from test.relations.oracle import make_distinctions
from test.relations.oracle import mechanisms
from test.relations.oracle import random_specs

SEED = 20261207


def enumerate_relations(distinctions):
    return R.ConcreteRelations(R.all_relations(distinctions))


def incident(relations, seeds):
    seeds = set(seeds)
    return R.ConcreteRelations(r for r in relations if not seeds.isdisjoint(r))


def near_tied_phi(rng):
    """φ values that produce φ_r equal up to precision but not bit for bit."""
    base = rng.choice([0.3, 0.6, 1.2])
    return rng.choice(
        [
            base,
            0.1 + 0.2,
            math.nextafter(base, 0.0),
            math.nextafter(base, 2.0),
            base * (1 + 3e-14),
            rng.uniform(0.01, 3.0),
        ]
    )


def reference_histogram(values):
    """Cluster ``values`` as the documented rule says, written out directly:
    sort, start a new bucket whenever a value is not equal up to precision
    to the one before it, and key each bucket by its smallest value rounded
    to the configured precision."""
    histogram: dict[float, int] = {}
    key = None
    previous = None
    for value in sorted(values):
        if previous is None or not numerics.eq(previous, value):
            key = numerics.round_to_precision(value)
        histogram[key] = histogram.get(key, 0) + 1
        previous = value
    return histogram


# --- phi_histogram ----------------------------------------------------------


def test_values_straddling_a_rounding_boundary_share_a_bucket():
    """Two densities two units in the last place apart, on either side of a
    13th-decimal rounding boundary once doubled by the overlap size."""
    boundary = 0.24681357913575
    a = math.nextafter(boundary / 2, 0.0)
    b = math.nextafter(boundary / 2, 1.0)
    assert numerics.eq(a, b)
    assert numerics.round_to_precision(2 * a) != numerics.round_to_precision(2 * b)

    side = {0: 1, 1: 1}
    distinctions = make_distinctions(
        [
            ((0,), 2 * a, side, side),
            ((1,), 2 * b, side, side),
            ((2,), 1.8, side, side),
        ]
    )
    first, _, third = distinctions
    # Seven relations: six with φ_r = 2a or 2b, and the self-relation of
    # the third distinction with φ_r = 1.8.
    expected = {numerics.round_to_precision(2 * a): 6, 1.8: 1}
    enumerated = enumerate_relations(distinctions)
    analytical = R.AnalyticalRelations(distinctions)
    assert enumerated.phi_histogram() == expected
    assert analytical.phi_histogram() == expected

    for seed, expected_fold in (
        (first, {numerics.round_to_precision(2 * a): 4}),
        (third, {numerics.round_to_precision(2 * a): 3, 1.8: 1}),
    ):
        fold = R.AnalyticalFoldRelations(distinctions, [seed])
        assert fold.phi_histogram() == expected_fold
        assert incident(enumerated, [seed]).phi_histogram() == expected_fold


def test_histogram_is_binned_after_scaling_by_the_overlap_size():
    """A density whose rounding moves when it is multiplied by the overlap
    size: the bucket key is the rounded φ_r, not the overlap size times the
    rounded density."""
    density = 0.12345678901234567
    assert 3 * numerics.round_to_precision(density) != numerics.round_to_precision(
        3 * density
    )
    side = {0: 1, 1: 1, 2: 1}
    distinctions = make_distinctions(
        [((0,), 3 * density, side, side), ((1,), 3 * density, side, side)]
    )
    phi_r = float(3 * (3 * density / 3))
    expected = {numerics.round_to_precision(phi_r): 3}
    assert R.AnalyticalRelations(distinctions).phi_histogram() == expected
    assert enumerate_relations(distinctions).phi_histogram() == expected


def test_histograms_agree_across_backends():
    rng = random.Random(SEED)
    merged = 0
    for _ in range(120):
        specs = random_specs(rng, rng.randint(0, 7), rng.randint(2, 4), near_tied_phi)
        distinctions = make_distinctions(specs)
        listed = list(distinctions)
        enumerated = enumerate_relations(distinctions)
        analytical = R.AnalyticalRelations(distinctions)
        values = [float(r.phi) for r in enumerated]
        expected = reference_histogram(values)
        assert enumerated.phi_histogram() == expected
        assert analytical.phi_histogram() == expected
        assert sum(expected.values()) == analytical.num_relations()
        merged += len(set(values)) - len(expected)
        if not listed:
            continue
        for _ in range(3):
            seeds = rng.sample(listed, rng.randint(1, len(listed)))
            fold = R.AnalyticalFoldRelations(distinctions, seeds)
            held = incident(enumerated, seeds)
            assert fold.phi_histogram() == held.phi_histogram()
            assert sum(fold.phi_histogram().values()) == fold.num_relations()
    # The inputs did produce values that differ in the last bits and merge.
    assert merged > 50


def test_cluster_histogram_does_not_depend_on_order():
    rng = random.Random(SEED + 1)
    raw = Counter()
    for _ in range(200):
        base = rng.choice([0.25, 0.5, 1.0, 3.0])
        raw[base * (1 + rng.randint(-3, 3) * 2e-14)] += rng.randint(1, 5)
    reference = R._cluster_histogram(raw)
    assert sum(reference.values()) == sum(raw.values())
    assert len(reference) == 4
    for _ in range(20):
        items = list(raw.items())
        rng.shuffle(items)
        assert R._cluster_histogram(dict(items)) == reference


def test_cluster_histogram_follows_the_configured_precision():
    raw = {1.0: 1, 1.0 + 1e-9: 2, 2.0: 4}
    assert R._cluster_histogram(raw) == {1.0: 1, 1.000000001: 2, 2.0: 4}
    with config.override(precision=6):
        assert R._cluster_histogram(raw) == {1.0: 3, 2.0: 4}
    # Buckets with no relations are dropped.
    assert R._cluster_histogram({1.0: 0, 2.0: 4}) == {2.0: 4}


# --- maximal relations and faces of a fold ---------------------------------


def maximal_sets(sets):
    """Return the sets that no other set of the family strictly contains.

    Larger sets are examined first, so each candidate has only to be
    compared with the maximal sets already found.
    """
    kept: list[frozenset] = []
    for candidate in sorted(set(sets), key=len, reverse=True):
        if not any(candidate < other for other in kept):
            kept.append(candidate)
    return set(kept)


def maximal_by_enumeration(relations):
    """The inclusion-maximal relations of degree ≥ 2 and the
    inclusion-maximal faces of those relations, taken over every enumerated
    relation and every one of its faces."""
    maximal = maximal_sets(frozenset(r) for r in relations if len(r) >= 2)
    maximal_faces = maximal_sets(
        frozenset(face) for r in relations if len(r) >= 2 for face in r.faces
    )
    return maximal, maximal_faces


def as_sets(relations_or_faces):
    return {frozenset(item) for item in relations_or_faces}


def sparse_specs(rng, n, n_units):
    """Return ``n`` random distinction specs whose causes and effects each
    specify one or two units, so that many unit-states are shared by only
    some of the distinctions and a fold leaves part of the structure out."""

    def side():
        units = rng.sample(range(n_units), rng.randint(1, 2))
        return {unit: (1 if rng.random() < 0.85 else 0) for unit in units}

    return [
        (mechanism, rng.uniform(0.1, 2.0), side(), side()) for mechanism in mechanisms(n)
    ]


def test_concrete_fold_reports_only_incident_maximal_relations():
    """Three distinctions that overlap pairwise on three different
    unit-states: the fold of the first holds two of the three pairs, and the
    third pair is not one of its maximal relations."""
    distinctions = make_distinctions(
        [
            ((0,), 0.5, {0: 1}, {1: 1}),
            ((1,), 0.5, {0: 1}, {2: 1}),
            ((2,), 0.5, {1: 1}, {2: 1}),
        ]
    )
    a, b, c = distinctions
    expected = {frozenset([a, b]), frozenset([a, c])}
    folds = {}
    for name, relations in (
        ("analytical", R.AnalyticalRelations(distinctions)),
        ("concrete", enumerate_relations(distinctions)),
    ):
        structure = CauseEffectStructure(
            sia=None, distinctions=distinctions, relations=relations
        )
        assert as_sets(structure.relations.maximal_relations()) == expected | {
            frozenset([b, c])
        }
        folds[name] = structure.fold([a]).relations
        assert folds[name].num_relations() == 2
        assert as_sets(folds[name].maximal_relations()) == expected
        by_distinction = folds[name].maximal_relations_by_distinction([a, b, c])
        assert [len(facets) for facets in by_distinction] == [2, 1, 1]
    assert isinstance(folds["concrete"], R.ConcreteRelations)
    assert isinstance(folds["analytical"], R.AnalyticalFoldRelations)
    assert as_sets(folds["concrete"].maximal_faces()) == as_sets(
        folds["analytical"].maximal_faces()
    )
    assert len(folds["concrete"].maximal_faces()) == 2


def test_maximal_relations_and_faces_match_enumeration():
    """Full structures and folds, on both backends, against a pairwise
    comparison of every enumerated relation and face."""
    rng = random.Random(SEED + 2)
    folds_with_fewer_facets = 0
    for trial in range(100):
        if trial % 2:
            specs = sparse_specs(rng, rng.randint(2, 7), rng.randint(3, 6))
        else:
            specs = random_specs(
                rng, rng.randint(1, 6), rng.randint(2, 5), lambda r: r.uniform(0.1, 2.0)
            )
        distinctions = make_distinctions(specs)
        listed = list(distinctions)
        enumerated = enumerate_relations(distinctions)
        analytical = R.AnalyticalRelations(distinctions)
        maximal, maximal_faces = maximal_by_enumeration(enumerated)
        for backend in (enumerated, analytical):
            assert as_sets(backend.maximal_relations()) == maximal
            assert as_sets(backend.maximal_faces()) == maximal_faces
        # The module-level functions and the oracle agree as well.
        oracle = Oracle(distinctions)
        assert {
            frozenset(listed[i] for i in relation)
            for relation in oracle.maximal_relations()
        } == maximal

        for _ in range(3):
            seeds = rng.sample(listed, rng.randint(1, len(listed)))
            held = incident(enumerated, seeds)
            fold_maximal, fold_faces = maximal_by_enumeration(held)
            fold = R.AnalyticalFoldRelations(distinctions, seeds)
            for backend in (held, fold):
                assert as_sets(backend.maximal_relations()) == fold_maximal
                assert as_sets(backend.maximal_faces()) == fold_faces
            folds_with_fewer_facets += fold_maximal != maximal
    # The folds did leave maximal relations of the full structure out.
    assert folds_with_fewer_facets >= 25, folds_with_fewer_facets


def test_maximal_faces_carry_the_phi_of_their_relation():
    rng = random.Random(SEED + 3)
    for _ in range(30):
        specs = random_specs(
            rng, rng.randint(2, 6), rng.randint(2, 4), lambda r: r.uniform(0.1, 2.0)
        )
        distinctions = make_distinctions(specs)
        enumerated = enumerate_relations(distinctions)
        phi_of_face = {
            frozenset(face): float(face.phi)
            for relation in enumerated
            if len(relation) >= 2
            for face in relation.faces
        }
        for face in R.AnalyticalRelations(distinctions).maximal_faces():
            assert float(face.phi) == phi_of_face[frozenset(face)]


def test_maximal_faces_exclude_faces_of_self_relations():
    """The first distinction's cause and effect share a unit-state that no
    other distinction specifies: that pairing is a face of its
    self-relation only, and is not reported."""
    distinctions = make_distinctions(
        [
            ((0,), 0.5, {1: 1}, {0: 1, 1: 1}),
            ((1,), 0.5, {0: 1}, {2: 1}),
        ]
    )
    first, second = distinctions
    enumerated = enumerate_relations(distinctions)
    self_relation = next(r for r in enumerated if frozenset(r) == {first})
    (self_face,) = self_relation.faces
    assert frozenset(self_face) == {first.cause, first.effect}

    expected = {frozenset([first.effect, second.cause])}
    assert as_sets(R.maximal_faces(distinctions)) == expected
    assert as_sets(R.AnalyticalRelations(distinctions).maximal_faces()) == expected
    assert as_sets(enumerated.maximal_faces()) == expected
    assert as_sets(R.maximal_relations(distinctions)) == {frozenset([first, second])}


def test_maximal_relations_of_a_degree_capped_set():
    """On a set filtered by degree, only the members that are the whole
    group of distinctions on a unit-state are reported."""
    distinctions = make_distinctions(
        [
            ((0,), 0.5, {0: 1}, {0: 1}),
            ((1,), 0.5, {0: 1}, {0: 1}),
            ((2,), 0.5, {0: 1}, {0: 1}),
            ((3,), 0.5, {1: 1}, {1: 1}),
            ((4,), 0.5, {1: 1}, {1: 1}),
        ]
    )
    a, b, c, d, e = distinctions
    full = enumerate_relations(distinctions)
    assert as_sets(full.maximal_relations()) == {
        frozenset([a, b, c]),
        frozenset([d, e]),
    }
    capped = full.materialize(max_degree=2)
    assert frozenset([a, b, c]) not in as_sets(capped)
    assert as_sets(capped.maximal_relations()) == {frozenset([d, e])}


# --- Existence of self-relations -------------------------------------------


def test_self_relation_below_precision_exists_like_any_other_relation():
    """φ_d = 4 × 10⁻¹³ over eight unit-states gives φ_r = 5 × 10⁻¹⁴, below
    the precision but positive: the two self-relations exist, as the
    degree-2 relation with the same φ_r does."""
    distinctions = make_distinctions(
        [
            ((0,), 4e-13, {0: 1, 1: 1, 2: 1, 3: 1, 4: 1}, {0: 1, 5: 1, 6: 1, 7: 1}),
            ((1,), 4e-13, {0: 1, 1: 0, 2: 0, 3: 0, 4: 0}, {0: 1, 5: 0, 6: 0, 7: 0}),
        ]
    )
    assert not numerics.is_positive(5e-14)
    oracle = Oracle(distinctions)
    assert sorted(len(s) for s in oracle.relations) == [1, 1, 2]
    enumerated = enumerate_relations(distinctions)
    analytical = R.AnalyticalRelations(distinctions)
    assert sorted(len(r) for r in enumerated) == [1, 1, 2]
    assert analytical.num_relations() == 3
    assert analytical.num_relations_of_degree(1) == 2
    assert len(analytical.self_relations) == 2
    assert all(float(r.phi) == 5e-14 for r in enumerated)
    assert analytical.sum_phi() == enumerated.sum_phi() == 3 * 5e-14
    assert analytical.phi_histogram() == enumerated.phi_histogram()


def test_self_relation_requires_a_congruent_overlap():
    """A distinction whose cause and effect specify a unit in opposite
    states, or no common unit, has no self-relation."""
    distinctions = make_distinctions(
        [
            ((0,), 1.0, {0: 1}, {0: 0}),
            ((1,), 1.0, {0: 1}, {1: 1}),
            ((2,), 1.0, {2: 1}, {2: 1}),
        ]
    )
    analytical = R.AnalyticalRelations(distinctions)
    assert [tuple(d.mechanism) for r in analytical.self_relations for d in r] == [(2,)]
    assert analytical.num_relations_of_degree(1) == 1
    assert sum(1 for r in enumerate_relations(distinctions) if len(r) == 1) == 1
    assert sum(1 for s in Oracle(distinctions).relations if len(s) == 1) == 1


def test_relations_with_large_purviews_are_counted():
    """The subsets of a large purview are not listed when there are few distinctions."""
    causes, effects = dict.fromkeys(range(40), 0), dict.fromkeys(range(40), 1)
    distinctions = make_distinctions(
        [((i,), phi, causes, effects) for i, phi in enumerate((0.25, 0.5, 1.0))],
        n_units=40,
    )
    analytical = R.AnalyticalRelations(distinctions)
    assert analytical.num_relations() == 4
    assert analytical.num_faces() == 8
    assert analytical.phi_histogram() == {0.25: 3, 0.5: 1}
    assert [analytical.num_relations_of_degree(k) for k in range(5)] == [0, 0, 3, 1, 0]
