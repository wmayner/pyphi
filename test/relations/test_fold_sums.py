"""Sums of φ_r over the relations that contain a seed distinction (a Φ-fold)
and per-distinction incident sums, against brute-force enumeration.

The closed forms sum only non-negative terms, so their error must not
depend on how much larger the rest of the structure's Σφ_r is. The
enumerable cases compare every fold query with
:class:`test.relations.oracle.Oracle`; the cases with 2⁵⁶ and more relations
elsewhere in the structure have answers known from their construction.
"""

import itertools
import math
import random
from fractions import Fraction

import pytest

from pyphi import relations as R
from pyphi.models.ces import CauseEffectStructure
from test.relations.oracle import Oracle
from test.relations.oracle import make_distinctions
from test.relations.oracle import mechanisms
from test.relations.oracle import random_specs
from test.relations.oracle import relative_error

SEED = 20261207

# One rounding of an exact sum.
ONE_ROUNDING = 2.0**-52
# Sums whose inputs are rounded before they are added (a density squared, a
# value divided by a subset-size factor, a float φ_r per enumerated relation).
FEW_ROUNDINGS = 1e-14


def uniform_phi(rng):
    return rng.uniform(0.01, 3.0)


def wide_phi(rng):
    """φ at 1e16, at 1e-2, or exactly tied, mixed within one structure."""
    return rng.choice(
        [rng.uniform(1e16, 3e16), rng.uniform(1e-2, 3e-2), 1e16, 1e-2, 0.25]
    )


def seed_subsets(rng, n):
    """Every non-empty subset of ``range(n)`` when there are few, otherwise
    every singleton, the full set and twelve random subsets."""
    every = [
        subset
        for size in range(1, n + 1)
        for subset in itertools.combinations(range(n), size)
    ]
    if len(every) <= 31:
        return every
    chosen = {(i,) for i in range(n)} | {tuple(range(n))}
    chosen.update(rng.sample(every, 12))
    return sorted(chosen)


def atom_key(atom):
    return (atom.index, atom.state)


def assert_close(got, exact, tolerance, context):
    error = relative_error(got, exact)
    assert error <= tolerance, (error, got, float(exact), context)
    return error


def check_fold(distinctions, listed, oracle, seeds):
    """Compare every sum-valued and count-valued fold query with the
    oracle restricted to the relations that contain a seed."""
    view = oracle.incident(seeds)
    fold = R.AnalyticalFoldRelations(
        R.AnalyticalRelations(distinctions), [listed[i] for i in seeds]
    )
    context = (oracle.mechanisms, seeds)

    assert fold.num_relations() == view.num_relations(), context
    assert fold.num_faces() == view.num_faces(), context
    assert_close(fold.sum_phi(), view.sum_phi(), ONE_ROUNDING, context)
    shares = fold._sum_shares([oracle.mechanisms[i] for i in seeds])
    assert shares == float(view.share_weighted_sum_phi(seeds)), context
    for degree in range(oracle.n + 2):
        assert fold.num_relations_of_degree(degree) == view.num_relations_of_degree(
            degree
        ), (context, degree)
        assert_close(
            fold.sum_phi_of_degree(degree),
            view.sum_phi_of_degree(degree),
            ONE_ROUNDING,
            (context, degree),
        )
    assert fold.sum_phi_by_distinction() == tuple(
        map(float, view.sum_phi_by_distinction())
    ), context

    binding = fold.binding_matrix()
    assert list(binding.index) == list(binding.columns)
    matrix = binding.to_numpy()
    atoms = [atom_key(atom) for atom in binding.index]
    exact_binding = view.binding()
    for i, a in enumerate(atoms):
        for j, b in enumerate(atoms):
            exact = exact_binding.get((a, b), Fraction(0))
            assert_close(float(matrix[i, j]), exact, ONE_ROUNDING, (context, a, b))
    assert all(a in atoms and b in atoms for a, b in exact_binding), context
    return fold, view


@pytest.mark.parametrize("phis", [uniform_phi, wide_phi])
def test_fold_queries_match_enumeration(phis):
    rng = random.Random(SEED)
    folds = 0
    for _ in range(24):
        specs = random_specs(rng, rng.randint(1, 7), rng.randint(2, 4), phis)
        distinctions = make_distinctions(specs)
        listed = list(distinctions)
        oracle = Oracle(distinctions)
        for seeds in seed_subsets(rng, len(listed)):
            check_fold(distinctions, listed, oracle, seeds)
            folds += 1
    assert folds > 150


@pytest.mark.parametrize("phis", [uniform_phi, wide_phi])
def test_sum_phi_by_distinction_matches_enumeration(phis):
    rng = random.Random(SEED + 1)
    # A distinction that is not in any of the structures below.
    (stranger,) = make_distinctions([((7,), 1.0, {0: 1}, {0: 1})])
    for _ in range(150):
        specs = random_specs(rng, rng.randint(1, 7), rng.randint(2, 4), phis)
        distinctions = make_distinctions(specs)
        oracle = Oracle(distinctions)
        exact = oracle.sum_phi_by_distinction()
        analytical = R.AnalyticalRelations(distinctions)
        assert analytical.sum_phi_by_distinction() == tuple(map(float, exact)), specs
        enumerated = R.ConcreteRelations(R.all_relations(distinctions))
        for got, want in zip(
            enumerated.sum_phi_by_distinction(distinctions), exact, strict=True
        ):
            assert_close(got, want, FEW_ROUNDINGS, specs)
        assert analytical.sum_phi_by_distinction([stranger]) == (0.0,)


def test_a_fold_of_every_distinction_is_the_whole_structure():
    rng = random.Random(SEED + 2)
    for _ in range(40):
        specs = random_specs(rng, rng.randint(1, 7), rng.randint(2, 4), uniform_phi)
        distinctions = make_distinctions(specs)
        full = R.AnalyticalRelations(distinctions)
        fold = R.AnalyticalFoldRelations(
            R.AnalyticalRelations(distinctions), list(distinctions)
        )
        assert fold.sum_phi_scaled() == full.sum_phi_scaled()
        assert fold.sum_phi() == full.sum_phi()
        assert fold.sum_phi_by_distinction() == full.sum_phi_by_distinction()
        assert fold.num_relations() == full.num_relations()
        # Every relation is shared out in full among its relata.
        shares = fold._sum_shares(distinctions.mechanisms)
        assert math.isclose(shares, full.sum_phi(), rel_tol=FEW_ROUNDINGS)


def test_a_fold_of_a_fold_has_the_relations_that_it_has_in_the_structure():
    rng = random.Random(SEED + 8)
    for _ in range(20):
        specs = random_specs(rng, 6, 3, uniform_phi)
        distinctions = make_distinctions(specs)
        ces = CauseEffectStructure(
            None, distinctions, R.AnalyticalRelations(distinctions)
        )
        direct = ces.fold(distinctions[:2]).relations
        nested = ces.fold(distinctions[:4]).fold(distinctions[:2]).relations
        assert nested == direct
        assert nested.phi_histogram() == direct.phi_histogram()
        assert nested.degree_spectrum() == direct.degree_spectrum()
        assert nested.phi_mean_std() == direct.phi_mean_std()
        assert nested.binding_matrix().equals(direct.binding_matrix())
        assert nested.sum_phi() == direct.sum_phi()


def test_single_distinction_folds_share_out_the_structure():
    """The seeds' shares of φ_r over the folds of a partition of the
    distinctions add up to Σφ_r."""
    rng = random.Random(SEED + 3)
    for _ in range(40):
        specs = random_specs(rng, rng.randint(1, 7), rng.randint(2, 4), wide_phi)
        distinctions = make_distinctions(specs)
        full = R.AnalyticalRelations(distinctions)
        total = math.fsum(
            R.AnalyticalFoldRelations(full, [d])._sum_shares([d.mechanism])
            for d in distinctions
        )
        exact = Oracle(distinctions).sum_phi()
        assert_close(total, exact, FEW_ROUNDINGS, specs)


@pytest.mark.parametrize("phis", [uniform_phi, wide_phi])
def test_batched_importance_matches_single_folds_and_enumeration(phis):
    from test.conftest import IIT_4_CONFIG

    rng = random.Random(SEED + 7)
    with IIT_4_CONFIG:
        for n in range(1, 9):
            specs = random_specs(rng, n, 4, phis)
            ds = make_distinctions(specs)
            oracle = Oracle(ds)
            ces = CauseEffectStructure(None, ds, R.AnalyticalRelations(ds))
            for view in (ces, ces.fold(ds[::2])):
                ranking = view.distinction_importance()
                assert len(ranking) == len(view)
                for d, value in ranking:
                    assert value == ces.fold([d]).big_phi_contribution
                    seed = {ds.index(d)}
                    share = oracle.incident(seed).share_weighted_sum_phi(seed)
                    assert value == d.phi + float(share), specs


@pytest.mark.parametrize("max_degree", [None, 3])
def test_concrete_totals_use_stored_strengths_and_round_after_sharing(max_degree):
    from test.conftest import IIT_4_CONFIG

    # Dividing a tiny strength by any degree > 1 rounds to zero. Ordinary
    # strengths test accumulation across a filtered set of relations.
    tiny = math.ulp(0.0)
    specs = [
        (m, tiny if max_degree is None else (i + 1) / 10, {0: 1}, {0: 1})
        for i, m in enumerate(mechanisms(8))
    ]
    with IIT_4_CONFIG:
        ds = make_distinctions(specs)
        rel = R.ConcreteRelations(R.all_relations(ds, max_degree=max_degree))
        ces = CauseEffectStructure(None, ds, rel)
        terms = [(r, Fraction(r.phi) / len(r)) for r in rel]
        assert rel.sum_phi_by_distinction(ds) == tuple(
            math.fsum(r.phi for r in rel if d in r) for d in ds
        )
        for d, score in ces.distinction_importance():
            share = float(sum(v for r, v in terms if d in r))
            assert score == d.phi + share
            assert ces.fold([d]).sum_phi_relations_contribution == share
        seeds = ds[::2]
        expected = sum(v * len(r.intersection(seeds)) for r, v in terms)
        assert ces.fold(seeds).sum_phi_relations_contribution == float(expected)


@pytest.mark.parametrize("n", [64, 512])
def test_symmetric_rankings_break_ties_only_by_mechanism(n):
    from test.conftest import IIT_4_CONFIG

    names = mechanisms(n, n_units=10)
    with IIT_4_CONFIG:
        ds = make_distinctions([(m, 1.0, {0: 1}, {0: 1}) for m in names], n_units=10)
        relations = R.AnalyticalRelations(ds)
        ces = CauseEffectStructure(None, ds, relations)
        # One bit for each nonempty subset, shared equally by symmetry.
        expected = 1.0 + ((1 << len(names)) - 1) / len(names)
        assert [(d.mechanism, score) for d, score in ces.distinction_importance()] == [
            (m, expected) for m in sorted(names)
        ]
        # Half of all subsets contain a given distinction.
        assert relations.sum_phi_by_distinction() == (2.0 ** (n - 1),) * n


# --- A small fold inside a structure with a huge Σφ_r ----------------------


def cluster_structure(k, cluster_phi=0.5, small=(0.3, 0.7)):
    """``k`` distinctions that all specify unit 0 in state 1 (2^k − 1
    relations among themselves), and two distinctions A and B that specify
    only unit 1 in state 1 and so share nothing with the cluster.

    The only relations that contain A are its self-relation and {A, B},
    whatever ``k`` is.
    """
    names = mechanisms(k + 2)
    specs = [
        (names[0], small[0], {1: 1}, {1: 1}),
        (names[1], small[1], {1: 1}, {1: 1}),
    ]
    specs += [
        (names[i + 2], cluster_phi * (1 + 0.02 * i), {0: 1}, {0: 1}) for i in range(k)
    ]
    distinctions = make_distinctions(specs)
    by_mechanism = {tuple(d.mechanism): d for d in distinctions}
    return distinctions, by_mechanism[names[0]], by_mechanism[names[1]]


@pytest.mark.parametrize("k", [2, 16, 52, 56, 64, 200])
def test_fold_sum_is_exact_whatever_the_rest_of_the_structure_sums_to(k):
    distinctions, a, b = cluster_structure(k)
    q_a, q_b = Fraction(0.3), Fraction(0.7)
    fold = R.AnalyticalFoldRelations(R.AnalyticalRelations(distinctions), [a])
    assert fold.num_relations() == 2
    # Self-relation of A plus {A, B}.
    assert fold.sum_phi() == 0.6
    assert_close(fold.sum_phi(), 2 * q_a, ONE_ROUNDING, k)
    assert_close(fold._sum_shares([a.mechanism]), q_a * 3 / 2, FEW_ROUNDINGS, k)
    assert fold.sum_phi_of_degree(1) == 0.3
    assert fold.sum_phi_of_degree(2) == 0.3
    assert fold.sum_phi_of_degree(3) == 0.0
    assert fold.phi_mean_std() == (0.3, 0.0)
    assert fold.phi_histogram() == {0.3: 2}

    full = R.AnalyticalRelations(distinctions)
    by_distinction = full.sum_phi_by_distinction([a, b])
    assert by_distinction[0] == 0.6
    assert_close(by_distinction[1], q_b + q_a, ONE_ROUNDING, k)
    assert fold.sum_phi_by_distinction([a, b]) == (0.6, 0.3)

    # The fold of the cluster carries everything else, to one rounding.
    cluster = [d for d in distinctions if d is not a and d is not b]
    rest = R.AnalyticalFoldRelations(R.AnalyticalRelations(distinctions), cluster)
    exact_rest = Fraction(0)
    densities = sorted((float(d.phi) for d in cluster), reverse=True)
    for above, density in enumerate(densities):
        exact_rest += Fraction(density) * (2**above - 1) + Fraction(density)
    assert_close(rest.sum_phi(), exact_rest, ONE_ROUNDING, k)
    assert_close(full.sum_phi(), exact_rest + 2 * q_a + q_b, ONE_ROUNDING, k)


def test_fold_importance_through_the_structure_api():
    """A distinction's contribution to Φ, read through
    ``CauseEffectStructure.fold``, at 2⁶⁰ relations elsewhere."""
    distinctions, a, b = cluster_structure(60)
    structure = CauseEffectStructure(
        sia=None,
        distinctions=distinctions,
        relations=R.AnalyticalRelations(distinctions),
    )
    fold = structure.fold([a])
    assert fold.relations.sum_phi() == 0.6
    # φ_d + self-relation + half of {A, B}.
    assert math.isclose(fold.sum_phi_relations_contribution, 0.45, rel_tol=1e-15)
    assert math.isclose(fold.big_phi_contribution, 0.75, rel_tol=1e-15)
    fold = structure.fold([b])
    assert math.isclose(fold.sum_phi_relations_contribution, 0.85, rel_tol=1e-15)
    assert math.isclose(fold.big_phi_contribution, 1.55, rel_tol=1e-15)


@pytest.mark.parametrize(
    ("cluster_phi", "small"),
    [(1e16, (1e-2, 3e-2)), (1e16, (0.3, 0.7)), (1.0, (1e-18, 3e-18))],
)
def test_fold_sum_with_sixteen_or_more_orders_of_magnitude_elsewhere(cluster_phi, small):
    """Twelve distinctions at ``cluster_phi`` (4,095 relations among them)
    beside a pair whose φ is sixteen or more orders of magnitude smaller."""
    distinctions, a, b = cluster_structure(12, cluster_phi=cluster_phi, small=small)
    q_a, q_b = Fraction(small[0]), Fraction(small[1])
    fold = R.AnalyticalFoldRelations(R.AnalyticalRelations(distinctions), [a])
    assert fold.sum_phi() == 2 * small[0]
    assert_close(fold._sum_shares([a.mechanism]), q_a * 3 / 2, FEW_ROUNDINGS, small)
    full = R.AnalyticalRelations(distinctions)
    assert full.sum_phi_by_distinction([a])[0] == 2 * small[0]
    assert_close(full.sum_phi_by_distinction([b])[0], q_a + q_b, ONE_ROUNDING, small)
    # The same values through enumeration.
    enumerated = R.ConcreteRelations(R.all_relations(distinctions))
    incident = math.fsum(float(r.phi) for r in enumerated if a in r)
    assert fold.sum_phi() == incident


def test_seed_inside_a_group_of_much_larger_distinctions():
    """A seed that shares its unit-state with distinctions 10¹⁸ times
    larger: each of its relations has the seed's own density as minimum."""
    k = 30
    names = mechanisms(k + 1)
    specs = [(names[0], 1e-2, {0: 1}, {0: 1})]
    specs += [(names[i + 1], 1e16 * (1 + 0.01 * i), {0: 1}, {0: 1}) for i in range(k)]
    distinctions = make_distinctions(specs)
    seed = next(d for d in distinctions if tuple(d.mechanism) == names[0])
    fold = R.AnalyticalFoldRelations(R.AnalyticalRelations(distinctions), [seed])
    # 2^k subsets of the others, each joined with the seed (the empty one
    # is the seed's self-relation).
    exact = Fraction(1e-2) * 2**k
    assert fold.num_relations() == 2**k
    assert_close(fold.sum_phi(), exact, ONE_ROUNDING, k)
    assert_close(
        R.AnalyticalRelations(distinctions).sum_phi_by_distinction([seed])[0],
        exact,
        ONE_ROUNDING,
        k,
    )
    # A large distinction in the same group: a relation that contains it
    # takes the density of its lowest-ranked member, which is the small
    # distinction in half of them.
    middle = names[k // 2]
    large = next(d for d in distinctions if tuple(d.mechanism) == middle)
    by_distinction = R.AnalyticalRelations(distinctions).sum_phi_by_distinction([large])
    densities = sorted(
        (float(d.phi), tuple(d.mechanism) == middle) for d in distinctions
    )
    exact = Fraction(0)
    rank = next(i for i, (_, is_large) in enumerate(densities) if is_large)
    for i, (density, _) in enumerate(densities):
        above = len(densities) - 1 - i
        if i < rank:
            exact += Fraction(density) * 2 ** (above - 1)
        elif i == rank:
            # Its own relations with higher ranks, and its self-relation.
            exact += Fraction(density) * 2**above
    assert_close(by_distinction[0], exact, ONE_ROUNDING, k)
