"""Parity and invariant tests for the relations query surface.

The iterating backend (``ConcreteRelations``) and the closed-form backend
(``AnalyticalRelations``) must answer every query identically on systems
small enough to enumerate.
"""

import math

import numpy as np
import pytest

from pyphi import config
from pyphi import examples
from pyphi import numerics
from pyphi import relations
from pyphi.exceptions import WorkLimitExceeded
from test.relations.oracle import make_distinctions

NETWORKS = ["xor", "basic", "rule110", "iit3_2014_fig4", "grid3"]


@pytest.fixture(scope="module", params=NETWORKS)
def structures(request):
    name = request.param
    # Pinned to the complete IIT 4.0 (2023) preset: under the ambient 2026
    # default, rule110's CES is empty (0 distinctions, 0 relations), which
    # made every parity test on that fixture vacuous. Under 2023, every
    # fixture produces relations, and the assertions below keep it that way.
    from test.conftest import IIT_4_CONFIG

    with IIT_4_CONFIG, config.override(parallel=False):
        system = getattr(examples, f"{name}_system")()
        distinctions = system.ces().distinctions
        concrete = relations.ConcreteRelations(relations.all_relations(distinctions))
        analytical = relations.AnalyticalRelations(distinctions)
    # Non-vacuity: each fixture must actually exercise the parity comparisons.
    # A fixture with no relations (or no maximal relations) makes the whole
    # parametrization on it a silent no-op; fail loudly instead.
    assert concrete.num_relations() > 0, f"{name}: no relations — parity is vacuous"
    assert any(not r.is_self_relation for r in concrete), (
        f"{name}: only self-relations — maximal-relation parity is vacuous"
    )
    assert set(concrete.maximal_relations()), (
        f"{name}: no maximal relations — facet parity is vacuous"
    )
    return name, distinctions, concrete, analytical


# --- Base (iterating) implementations, exercised via ConcreteRelations ---


def test_concrete_sum_phi_moment_first_moment_is_sum_phi(structures):
    _, _, concrete, _ = structures
    assert concrete.sum_phi_moment(1) == pytest.approx(concrete.sum_phi())


def test_concrete_phi_mean_std_matches_manual(structures):
    _, _, concrete, _ = structures
    if concrete.num_relations() == 0:
        with pytest.raises(ValueError):
            concrete.phi_mean_std()
        return
    phis = [float(r.phi) for r in concrete]
    mean, std = concrete.phi_mean_std()
    assert mean == pytest.approx(sum(phis) / len(phis))
    assert std == pytest.approx(
        math.sqrt(sum(p**2 for p in phis) / len(phis) - (sum(phis) / len(phis)) ** 2)
    )


def test_concrete_degree_spectrum_totals(structures):
    _, _, concrete, _ = structures
    spectrum = concrete.degree_spectrum()
    assert sum(count for count, _ in spectrum.values()) == concrete.num_relations()
    assert math.fsum(s for _, s in spectrum.values()) == pytest.approx(
        concrete.sum_phi()
    )
    assert all(count > 0 for count, _ in spectrum.values())


def test_concrete_degree_queries_match_iteration(structures):
    _, _, concrete, _ = structures
    for degree in range(1, max((len(r) for r in concrete), default=0) + 2):
        expected_count = sum(1 for r in concrete if len(r) == degree)
        expected_sum = math.fsum(float(r.phi) for r in concrete if len(r) == degree)
        assert concrete.num_relations_of_degree(degree) == expected_count
        assert concrete.sum_phi_of_degree(degree) == pytest.approx(expected_sum)


def test_concrete_max_phi(structures):
    _, _, concrete, _ = structures
    if concrete.num_relations() == 0:
        assert concrete.max_phi() == 0.0
        return
    assert concrete.max_phi() == pytest.approx(max(float(r.phi) for r in concrete))


def test_concrete_phi_histogram_totals(structures):
    _, _, concrete, _ = structures
    hist = concrete.phi_histogram()
    assert sum(hist.values()) == concrete.num_relations()
    assert math.fsum(phi * count for phi, count in hist.items()) == pytest.approx(
        concrete.sum_phi()
    )


def test_concrete_num_faces_matches_iteration(structures):
    _, _, concrete, _ = structures
    assert concrete.num_faces() == sum(r.num_faces for r in concrete)


def test_concrete_strongest_is_descending_and_complete(structures):
    _, _, concrete, _ = structures
    stream = list(concrete.strongest())
    phis = [float(r.phi) for r in stream]
    assert phis == sorted(phis, reverse=True)
    assert set(stream) == set(concrete)


def test_concrete_strongest_options(structures):
    _, _, concrete, _ = structures
    if concrete.num_relations() == 0:
        assert list(concrete.strongest(k=3)) == []
        return
    top3 = list(concrete.strongest(k=3))
    assert len(top3) == min(3, concrete.num_relations())
    pairs_only = list(concrete.strongest(max_degree=2))
    assert all(len(r) <= 2 for r in pairs_only)
    threshold = float(top3[-1].phi)
    above = list(concrete.strongest(min_phi=threshold))
    assert all(
        float(r.phi) > threshold or numerics.eq(float(r.phi), threshold) for r in above
    )


def test_concrete_materialize_filters(structures):
    _, _, concrete, _ = structures
    assert concrete.materialize() == concrete
    capped = concrete.materialize(max_degree=2)
    assert capped == relations.ConcreteRelations(r for r in concrete if len(r) <= 2)


def test_base_sample_not_implemented(structures):
    _, _, concrete, _ = structures
    with pytest.raises(NotImplementedError):
        concrete.sample(10, seed=0)


def test_null_relations_query_defaults():
    nr = relations.NullRelations()
    assert nr.sum_phi_moment(2) == 0.0
    assert nr.degree_spectrum() == {}
    assert nr.num_relations_of_degree(2) == 0
    assert nr.sum_phi_of_degree(2) == 0.0
    assert nr.max_phi() == 0.0
    assert nr.phi_histogram() == {}
    assert nr.binding_matrix().empty
    assert nr.num_faces() == 0
    assert list(nr.strongest()) == []
    assert nr.materialize() == relations.ConcreteRelations(())
    with pytest.raises(ValueError):
        nr.phi_mean_std()


# --- Analytical closed forms: parity with concrete enumeration ---


@pytest.mark.parametrize("k", [1, 2, 3])
def test_analytical_moments_match_concrete(structures, k):
    _, _, concrete, analytical = structures
    assert analytical.sum_phi_moment(k) == pytest.approx(concrete.sum_phi_moment(k))


def test_analytical_phi_mean_std_matches_concrete(structures):
    _, _, concrete, analytical = structures
    if concrete.num_relations() == 0:
        with pytest.raises(ValueError):
            analytical.phi_mean_std()
        return
    assert analytical.phi_mean_std() == pytest.approx(concrete.phi_mean_std())


def test_analytical_degree_queries_match_concrete(structures):
    _, _, concrete, analytical = structures
    for degree in range(1, max((len(r) for r in concrete), default=0) + 2):
        assert analytical.num_relations_of_degree(
            degree
        ) == concrete.num_relations_of_degree(degree)
        assert analytical.sum_phi_of_degree(degree) == pytest.approx(
            concrete.sum_phi_of_degree(degree)
        )


def test_analytical_degree_spectrum_matches_concrete(structures):
    _, _, concrete, analytical = structures
    analytical_spectrum = analytical.degree_spectrum()
    concrete_spectrum = concrete.degree_spectrum()
    assert analytical_spectrum.keys() == concrete_spectrum.keys()
    for degree in concrete_spectrum:
        assert analytical_spectrum[degree][0] == concrete_spectrum[degree][0]
        assert analytical_spectrum[degree][1] == pytest.approx(
            concrete_spectrum[degree][1]
        )


def test_analytical_max_phi_matches_concrete(structures):
    _, _, concrete, analytical = structures
    assert analytical.max_phi() == pytest.approx(concrete.max_phi())


def _assert_histograms_match(left, right):
    """Histograms match if their sorted (key, count) sequences align with
    approx-equal keys and equal counts (keys are precision-rounded floats,
    so the two backends may differ by one unit in the last rounded place)."""
    left_items = sorted(left.items())
    right_items = sorted(right.items())
    assert len(left_items) == len(right_items)
    for (left_phi, left_count), (right_phi, right_count) in zip(
        left_items, right_items, strict=True
    ):
        assert left_phi == pytest.approx(right_phi, abs=1e-12)
        assert left_count == right_count


def test_analytical_phi_histogram_matches_concrete(structures):
    _, _, concrete, analytical = structures
    _assert_histograms_match(analytical.phi_histogram(), concrete.phi_histogram())


def test_analytical_phi_histogram_totals(structures):
    _, _, _, analytical = structures
    hist = analytical.phi_histogram()
    assert sum(hist.values()) == analytical.num_relations()
    assert math.fsum(phi * count for phi, count in hist.items()) == pytest.approx(
        analytical.sum_phi()
    )


def test_binding_matrix_parity(structures):
    _, _, concrete, analytical = structures
    concrete_matrix = concrete.binding_matrix()
    analytical_matrix = analytical.binding_matrix()
    assert list(concrete_matrix.index) == list(analytical_matrix.index)
    assert np.allclose(
        concrete_matrix.to_numpy(), analytical_matrix.to_numpy(), atol=1e-10
    )


def test_binding_matrix_is_symmetric_with_positive_diagonal(structures):
    _, _, _, analytical = structures
    matrix = analytical.binding_matrix()
    values = matrix.to_numpy()
    assert np.allclose(values, values.T, atol=1e-12)
    assert (np.diag(values) > 0).all()


def test_analytical_num_faces_matches_concrete(structures):
    _, _, concrete, analytical = structures
    assert analytical.num_faces() == concrete.num_faces()


def test_analytical_strongest_matches_sorted_concrete(structures):
    _, _, concrete, analytical = structures
    analytical_stream = list(analytical.strongest())
    concrete_sorted = sorted(concrete, key=lambda r: float(r.phi), reverse=True)
    assert [float(r.phi) for r in analytical_stream] == pytest.approx(
        [float(r.phi) for r in concrete_sorted]
    )
    assert set(analytical_stream) == set(concrete)


def test_analytical_strongest_top_k(structures):
    _, _, concrete, analytical = structures
    k = 5
    top = list(analytical.strongest(k=k))
    assert len(top) == min(k, concrete.num_relations())
    concrete_top_phis = sorted((float(r.phi) for r in concrete), reverse=True)[
        : len(top)
    ]
    assert [float(r.phi) for r in top] == pytest.approx(concrete_top_phis)


def test_analytical_strongest_min_phi_and_max_degree(structures):
    _, _, concrete, analytical = structures
    if concrete.num_relations() == 0:
        assert list(analytical.strongest()) == []
        return
    phis = sorted((float(r.phi) for r in concrete), reverse=True)
    threshold = phis[len(phis) // 2]
    above = list(analytical.strongest(min_phi=threshold))
    expected = [p for p in phis if p > threshold or numerics.eq(p, threshold)]
    assert [float(r.phi) for r in above] == pytest.approx(expected)
    pairs = list(analytical.strongest(max_degree=2))
    assert all(len(r) <= 2 for r in pairs)
    expected_pairs = sorted(
        (float(r.phi) for r in concrete if len(r) <= 2), reverse=True
    )
    assert [float(r.phi) for r in pairs] == pytest.approx(expected_pairs)


# --- Sampling ---


def test_sample_is_seed_reproducible(structures):
    _, _, _, analytical = structures
    first = analytical.sample(200, seed=42)
    second = analytical.sample(200, seed=42)
    assert first.sum_phi() == second.sum_phi()
    assert first.num_relations() == second.num_relations()
    assert analytical.sample(200, seed=7).relations != first.relations or (
        analytical.num_relations() <= 1
    )


def test_sample_estimates_are_accurate(structures):
    _, _, concrete, analytical = structures
    sample = analytical.sample(2000, seed=42)
    exact_count = concrete.num_relations()
    exact_sum = concrete.sum_phi()
    count_estimate, count_stderr = sample.num_relations()
    sum_estimate, sum_stderr = sample.sum_phi()
    # Deterministic given the seed; generous but meaningful bounds.
    assert abs(count_estimate - exact_count) <= max(5 * count_stderr, 0.05 * exact_count)
    assert abs(sum_estimate - exact_sum) <= max(5 * sum_stderr, 0.05 * exact_sum)


def test_sample_estimate_of_predicate(structures):
    _, _, concrete, analytical = structures
    sample = analytical.sample(2000, seed=42)
    exact = sum(1 for r in concrete if not r.is_self_relation and len(r) == 2)
    estimate, stderr = sample.estimate(lambda r: 1.0 if len(r) == 2 else 0.0)
    assert abs(estimate - exact) <= max(5 * stderr, 0.05 * exact + 1.0)


def test_sample_metadata(structures):
    _, _, _, analytical = structures
    sample = analytical.sample(50, seed=3)
    assert sample.seed == 3
    # A structure with no non-self relations has normalization 0 and draws
    # nothing.
    assert len(sample) == (50 if sample.normalization > 0 else 0)
    assert all(len(r) >= 2 for r in sample)
    assert isinstance(sample.normalization, int)


def test_sample_requires_seed_keyword(structures):
    _, _, _, analytical = structures
    with pytest.raises(TypeError):
        analytical.sample(10, 42)  # seed must be keyword-only


def test_analytical_materialize_equals_concrete(structures):
    _, _, concrete, analytical = structures
    assert analytical.materialize() == concrete


def test_analytical_materialize_bounds(structures):
    _, _, concrete, analytical = structures
    capped = analytical.materialize(max_degree=2)
    assert capped == relations.ConcreteRelations(r for r in concrete if len(r) <= 2)
    for threshold in (concrete.max_phi(), 0.5 * concrete.max_phi()):
        top = analytical.materialize(min_phi=threshold)
        assert top == concrete.materialize(min_phi=threshold)
        assert len(top) >= 1


def test_materialize_lists_only_the_relations_at_or_above_min_phi():
    """There are 2**60 − 1 relations, and seven of them reach the threshold."""
    strengths = [1.0] * 3 + [0.5] * 57
    distinctions = make_distinctions(
        [((i,), phi, {0: 0}, {0: 0}) for i, phi in enumerate(strengths)], n_units=60
    )
    analytical = relations.AnalyticalRelations(distinctions)
    assert analytical.num_relations() == 2**60 - 1
    top = analytical.materialize(min_phi=1.0)
    assert sorted(len(relation) for relation in top) == [1, 1, 1, 2, 2, 2, 3]


def _same_purview(n):
    """Return ``n`` distinctions that are all related: they have 2ⁿ − 1 relations."""
    return make_distinctions([((i,), 1.0, {0: 0}, {0: 0}) for i in range(n)], n_units=n)


def test_too_many_relations_are_not_listed():
    """Two billion relations don't fit into memory. Their number is known at once."""
    distinctions = _same_purview(31)
    analytical = relations.AnalyticalRelations(distinctions)
    for list_all in (
        analytical.materialize,
        relations.AnalyticalFoldRelations(distinctions, distinctions[:1]).materialize,
        lambda: relations.concrete_relations(distinctions),
    ):
        with pytest.raises(WorkLimitExceeded, match=r"relations \(limit 10,000,000\)"):
            list_all()
    assert len(analytical.materialize(max_degree=1)) == 31
    assert len(relations.concrete_relations(distinctions, max_degree=1)) == 31


def test_as_many_relations_as_the_limit_are_listed(monkeypatch):
    distinctions = _same_purview(5)
    analytical = relations.AnalyticalRelations(distinctions)
    monkeypatch.setattr(relations, "MAX_LISTED_RELATIONS", 31)
    assert len(analytical.materialize()) == 31
    assert len(relations.concrete_relations(distinctions)) == 31
    monkeypatch.setattr(relations, "MAX_LISTED_RELATIONS", 30)
    for list_all in (
        analytical.materialize,
        lambda: relations.concrete_relations(distinctions),
    ):
        with pytest.raises(WorkLimitExceeded):
            list_all()
    assert len(analytical.materialize(min_phi=0.0)) == 31


def test_degree_guard_parity(structures):
    _, _, concrete, analytical = structures
    for degree in (0, -1):
        assert (
            analytical.num_relations_of_degree(degree)
            == concrete.num_relations_of_degree(degree)
            == 0
        )
        assert (
            analytical.sum_phi_of_degree(degree)
            == concrete.sum_phi_of_degree(degree)
            == 0.0
        )


def test_sum_phi_moment_zero_raises(structures):
    _, _, concrete, analytical = structures
    for backend in (concrete, analytical):
        with pytest.raises(ValueError):
            backend.sum_phi_moment(0)


def test_strongest_k_zero_yields_nothing(structures):
    _, _, concrete, analytical = structures
    for backend in (concrete, analytical):
        assert list(backend.strongest(k=0)) == []


# --- Folds: every query restricted to incident relations ---


@pytest.fixture(scope="module", params=[1, 2])
def fold_structures(structures, request):
    name, distinctions, concrete, _ = structures
    all_distinctions = list(distinctions)
    seeds = all_distinctions[: min(request.param, len(all_distinctions))]
    seed_set = set(seeds)
    fold = relations.AnalyticalFoldRelations(distinctions, seeds)
    incident_concrete = relations.ConcreteRelations(
        r for r in concrete if not seed_set.isdisjoint(r)
    )
    return name, seeds, fold, incident_concrete


def test_fold_moments_match_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    for k in (1, 2):
        assert fold.sum_phi_moment(k) == pytest.approx(incident.sum_phi_moment(k))


def test_fold_phi_mean_std_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    if incident.num_relations() == 0:
        with pytest.raises(ValueError):
            fold.phi_mean_std()
        return
    assert fold.phi_mean_std() == pytest.approx(incident.phi_mean_std())


def test_fold_degree_spectrum_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    fold_spectrum = fold.degree_spectrum()
    incident_spectrum = incident.degree_spectrum()
    assert fold_spectrum.keys() == incident_spectrum.keys()
    for degree in incident_spectrum:
        assert fold_spectrum[degree][0] == incident_spectrum[degree][0]
        assert fold_spectrum[degree][1] == pytest.approx(incident_spectrum[degree][1])


def test_fold_max_phi_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    assert fold.max_phi() == pytest.approx(incident.max_phi())


def test_fold_phi_histogram_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    _assert_histograms_match(fold.phi_histogram(), incident.phi_histogram())


def test_fold_num_faces_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    assert fold.num_faces() == incident.num_faces()


def test_fold_binding_matrix_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    fold_matrix = fold.binding_matrix()
    incident_matrix = incident.binding_matrix()
    assert set(incident_matrix.index) <= set(fold_matrix.index)
    aligned = incident_matrix.reindex(
        index=fold_matrix.index, columns=fold_matrix.columns, fill_value=0.0
    )
    assert np.allclose(fold_matrix.to_numpy(), aligned.to_numpy(), atol=1e-10)


def test_fold_strongest_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    stream = list(fold.strongest())
    assert [float(r.phi) for r in stream] == pytest.approx(
        sorted((float(r.phi) for r in incident), reverse=True)
    )
    assert set(stream) == set(incident)


def test_fold_materialize_matches_incident_concrete(fold_structures):
    _, _, fold, incident = fold_structures
    assert fold.materialize() == incident


def test_fold_sample_not_implemented(fold_structures):
    _, _, fold, _ = fold_structures
    with pytest.raises(NotImplementedError):
        fold.sample(10, seed=0)


def test_sum_phi_by_distinction_parity(structures):
    """Per-distinction incident Σφ_r agrees between the iterating and
    closed-form backends, and the iterating sum conserves Σ_r φ_r·degree(r)."""
    _, distinctions, concrete, analytical = structures
    dl = list(distinctions)
    conc = concrete.sum_phi_by_distinction(dl)
    anal = analytical.sum_phi_by_distinction(dl)
    assert len(conc) == len(dl)
    for c, a in zip(conc, anal, strict=True):
        assert c == pytest.approx(a)
    # Independent oracle: each relation contributes φ_r to each of its relata.
    assert sum(conc) == pytest.approx(sum(float(r.phi) * len(r) for r in concrete))


def test_incident_sum_keeps_repeated_query_positions(structures):
    _, distinctions, concrete, analytical = structures
    for backend in (concrete, analytical):
        expected = backend.sum_phi_by_distinction(distinctions)
        repeated = iter([*distinctions, *distinctions])
        assert backend.sum_phi_by_distinction(repeated) == expected * 2


def test_analytical_sum_phi_by_distinction_defaults_to_its_distinctions(structures):
    _, _, concrete, analytical = structures
    assert analytical.sum_phi_by_distinction() == analytical.sum_phi_by_distinction(
        list(analytical.distinctions)
    )
    assert any(v > 0 for v in analytical.sum_phi_by_distinction())
    with pytest.raises(TypeError, match="distinctions"):
        concrete.sum_phi_by_distinction()


def test_fold_sum_phi_by_distinction_matches_incident_concrete(
    fold_structures, structures
):
    """Per-distinction incident Σφ_r on a fold equals iterating the fold's
    concrete incident relations."""
    _, _, fold, incident = fold_structures
    _, distinctions, _, _ = structures
    dl = list(distinctions)
    expected = incident.sum_phi_by_distinction(dl)
    actual = fold.sum_phi_by_distinction(dl)
    for a, e in zip(actual, expected, strict=True):
        assert a == pytest.approx(e)


# --- Maximal relations and maximal faces (facets of the relation complex) ---


class _StubMICE:
    """Minimal stand-in for a cause/effect side: a parent and purview units."""

    def __init__(self, label, parent, purview_units):
        self._label = label
        self.parent = parent
        self.purview_units = frozenset(purview_units)

    def __repr__(self):
        return self._label


class _StubDistinction:
    """Minimal stand-in for a distinction, enough for Relation/RelationFace."""

    def __init__(self, mechanism, phi, cause_units, effect_units):
        self.mechanism = mechanism
        self.phi = phi
        self.cause = _StubMICE(f"{mechanism}.cause", self, cause_units)
        self.effect = _StubMICE(f"{mechanism}.effect", self, effect_units)

    @property
    def purview_union(self):
        return self.cause.purview_units | self.effect.purview_units

    @property
    def purview_intersection(self):
        return self.cause.purview_units & self.effect.purview_units

    def __repr__(self):
        return f"D{self.mechanism}"


@pytest.fixture
def stub_distinctions():
    """Three overlapping distinctions plus one isolated one.

    Z(x) = {A, B, C}, Z(y) = {A, B}, Z(z) = {E} (isolated).
    The maximal face at atom y has parents {A, B} — a NON-maximal relation —
    because A's cause side (the only side of A containing y) does not
    contain x, so M(y) is not a subset of M(x).
    """
    a = _StubDistinction((0,), 1.0, cause_units={"y"}, effect_units={"x"})
    b = _StubDistinction((1,), 1.0, cause_units={"x", "y"}, effect_units={"x"})
    c = _StubDistinction((2,), 1.0, cause_units={"x"}, effect_units={"x"})
    e = _StubDistinction((3,), 1.0, cause_units={"z"}, effect_units={"z"})
    return a, b, c, e


def test_maximal_relations_stub(stub_distinctions):
    a, b, c, e = stub_distinctions
    result = relations.maximal_relations([a, b, c, e])
    assert isinstance(result, relations.ConcreteRelations)
    assert {frozenset(r) for r in result} == {frozenset({a, b, c})}
    (facet,) = result
    # φ_r(ABC) = |{x}| · min(1/2, 1/2, 1)
    assert float(facet.phi) == pytest.approx(0.5)


def test_maximal_faces_stub_parent_relation_may_be_non_maximal(stub_distinctions):
    a, b, c, e = stub_distinctions
    faces = relations.maximal_faces([a, b, c, e])
    m_x = frozenset({a.effect, b.cause, b.effect, c.cause, c.effect})
    m_y = frozenset({a.cause, b.cause})
    assert {frozenset(f) for f in faces} == {m_x, m_y}
    by_content = {frozenset(f): f for f in faces}
    # M(x) carries φ_r(Z(x)) = φ_r({A,B,C}); M(y) carries φ_r(Z(y)) = φ_r({A,B}).
    assert float(by_content[m_x].phi) == pytest.approx(0.5)
    assert float(by_content[m_y].phi) == pytest.approx(1.0)
    # The key property: M(y)'s parents {A, B} are NOT a maximal relation.
    maximal_relata = {frozenset(r) for r in relations.maximal_relations([a, b, c, e])}
    assert frozenset({a, b}) not in maximal_relata


def test_maximal_functions_empty_and_isolated(stub_distinctions):
    *_, e = stub_distinctions
    assert set(relations.maximal_relations([])) == set()
    assert relations.maximal_faces([]) == frozenset()
    # A lone distinction relates to nothing: no degree-2 group exists.
    assert set(relations.maximal_relations([e])) == set()
    assert relations.maximal_faces([e]) == frozenset()


def test_maximal_relations_atom_filter(stub_distinctions):
    a, b, c, e = stub_distinctions
    # Restricting to atom y keeps only Z(y) = {A, B}.
    result = relations.maximal_relations([a, b, c, e], atoms={"y"})
    assert {frozenset(r) for r in result} == {frozenset({a, b})}


def _brute_force_maximal_relations(concrete):
    rels = [r for r in concrete if not r.is_self_relation]
    sets = [frozenset(r) for r in rels]
    return {r for r, s in zip(rels, sets, strict=True) if not any(s < t for t in sets)}


def _brute_force_maximal_faces(concrete):
    all_faces = {f for r in concrete if not r.is_self_relation for f in r.faces}
    face_sets = [frozenset(f) for f in all_faces]
    return {f for f in all_faces if not any(frozenset(f) < g for g in face_sets)}


def test_maximal_relations_match_brute_force(structures):
    _, _, concrete, analytical = structures
    expected = _brute_force_maximal_relations(concrete)
    assert set(analytical.maximal_relations()) == expected
    assert set(concrete.maximal_relations()) == expected
    for facet in analytical.maximal_relations():
        twin = next(r for r in expected if frozenset(r) == frozenset(facet))
        assert float(facet.phi) == pytest.approx(float(twin.phi))


def test_maximal_relations_cover_all_relations(structures):
    _, _, concrete, analytical = structures
    facets = [frozenset(f) for f in analytical.maximal_relations()]
    for r in concrete:
        if not r.is_self_relation:
            assert any(frozenset(r) <= f for f in facets)
    # No facet is a proper subset of another.
    assert not any(a < b for a in facets for b in facets)


def test_maximal_faces_match_brute_force(structures):
    _, _, concrete, analytical = structures
    expected = _brute_force_maximal_faces(concrete)
    assert analytical.maximal_faces() == expected
    assert concrete.maximal_faces() == expected
    expected_phi = {frozenset(f): float(f.phi) for f in expected}
    for face in analytical.maximal_faces():
        assert float(face.phi) == pytest.approx(expected_phi[frozenset(face)])


def test_maximal_relations_by_distinction(structures):
    _, distinctions, concrete, analytical = structures
    dlist = list(distinctions)
    facets = set(analytical.maximal_relations())
    membership = analytical.maximal_relations_by_distinction(dlist)
    assert len(membership) == len(dlist)
    for d, facets_of_d in zip(dlist, membership, strict=True):
        assert set(facets_of_d) == {f for f in facets if d in f}
    assert membership == concrete.maximal_relations_by_distinction(dlist)


def test_fold_maximal_relations_match_incident_brute_force(fold_structures):
    _, _, fold, incident = fold_structures
    assert set(fold.maximal_relations()) == _brute_force_maximal_relations(incident)


def test_fold_maximal_faces_match_incident_brute_force(fold_structures):
    _, _, fold, incident = fold_structures
    assert fold.maximal_faces() == _brute_force_maximal_faces(incident)


def test_null_relations_maximal_queries_empty():
    null = relations.NullRelations()
    assert set(null.maximal_relations()) == set()
    assert null.maximal_faces() == frozenset()
    assert null.maximal_relations_by_distinction([]) == ()


@pytest.mark.parametrize(
    ("kwargs", "state", "subset"),
    [
        ({"seed": 52, "n": 3}, (0, 0, 1), None),
        ({"seed": 18, "n": 3, "alphabet": (3, 2, 2)}, (1, 1, 1), None),
        ({"seed": 81, "n": 4, "extreme": 0.3}, (1, 0, 1, 0), (0, 1, 2)),
    ],
    ids=["binary", "kary", "subset"],
)
@pytest.mark.parametrize("name", ["IIT_4_0_2026", "IIT_4_0_2023"])
def test_analytical_relations_equal_concrete_ones_and_satisfy_eq59(
    name, kwargs, state, subset
):
    """On binary, k-ary and subset systems, the analytical relations of an
    analysis materialize to the relations computed concretely, their counts
    and φ sums agree by degree, and Φ = Σφ_d + Σφ_r (Albantakis et al. 2023,
    Eq. 59) under both relation computations."""
    import pyphi
    from pyphi.conf import presets
    from test.hypothesis_utils import random_substrate

    def approx(x):
        return pytest.approx(x, rel=1e-10, abs=1e-10)

    substrate = random_substrate(**kwargs)
    with config.override(**presets.by_name[name], parallel=False):
        analytical = pyphi.analyze(substrate, state, subset=subset, progress=False)
        with config.override(relation_computation="CONCRETE"):
            concrete = pyphi.analyze(substrate, state, subset=subset, progress=False)
    ra, rc = analytical.ces.relations, concrete.ces.relations
    assert isinstance(ra, relations.AnalyticalRelations)
    assert isinstance(rc, relations.ConcreteRelations)
    assert rc.num_relations() > 0 and concrete.big_phi > 0
    assert analytical.ces.distinctions == concrete.ces.distinctions
    assert ra.materialize() == rc
    assert ra.num_relations() == len(rc)
    assert ra.sum_phi() == approx(sum(float(r.phi) for r in rc))
    for degree in range(1, len(concrete.ces.distinctions) + 1):
        of_degree = [float(r.phi) for r in rc if len(r) == degree]
        assert ra.num_relations_of_degree(degree) == len(of_degree)
        assert ra.sum_phi_of_degree(degree) == approx(sum(of_degree))
    assert analytical.big_phi == approx(concrete.big_phi)
    for analysis in (analytical, concrete):
        ces = analysis.ces
        assert ces.sum_phi_distinctions == approx(
            sum(float(d.phi) for d in ces.distinctions)
        )
        assert analysis.big_phi == approx(
            ces.sum_phi_distinctions + ces.relations.sum_phi()
        )


def test_sum_phi_moment_and_sample_input_validation(structures):
    _, _, concrete, analytical = structures
    for bad_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            concrete.sum_phi_moment(bad_k)
        with pytest.raises(ValueError, match="positive integer"):
            analytical.sum_phi_moment(bad_k)
    # Nothing can be estimated from a sample without draws.
    for bad_n in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            analytical.sample(bad_n, seed=0)


def test_sample_is_exact_if_no_two_distinctions_are_related():
    distinctions = make_distinctions(
        [((0,), 0.5, {0: 0}, {0: 0}), ((1,), 0.25, {1: 0}, {1: 0})]
    )
    sample = relations.AnalyticalRelations(distinctions).sample(10, seed=0)
    assert len(sample) == 0
    assert sample.num_relations() == (2, 0)
    assert sample.sum_phi() == (0.75, 0)


def test_analytical_higher_moments_and_weak_fold_exact_parity():
    """Verify multinomial moment folding (k=1..4) and direct incident-only
    AnalyticalFoldRelations.strongest/materialize on a multi-density structure
    whose weak seed sits below stronger non-seed relations."""
    import random

    from pyphi.models.distinctions import ResolvedDistinctions

    rng = random.Random(314)
    ds = []
    for i in range(10):
        c = {a for a in range(5) if rng.random() < 0.4} or {i % 5}
        e = {a for a in range(5) if rng.random() < 0.4} or {(i + 1) % 5}
        ds.append(_StubDistinction((i,), round(rng.uniform(0.05, 1.0), 3), c, e))
    rd = ResolvedDistinctions(ds)
    ar = relations.AnalyticalRelations(rd)
    cr = ar.materialize()
    for k in (1, 2, 3, 4):
        assert ar.sum_phi_moment(k) == pytest.approx(cr.sum_phi_moment(k), rel=1e-11)

    weak = [min(ds, key=lambda d: d.phi / len(d.purview_union))]
    fold = relations.AnalyticalFoldRelations(rd, weak)
    incident = relations.ConcreteRelations(r for r in cr if weak[0] in r)
    assert fold.materialize() == incident
    assert fold.materialize(max_degree=0) == relations.ConcreteRelations()
    assert fold.materialize(max_degree=2) == relations.ConcreteRelations(
        r for r in incident if len(r) <= 2
    )
    assert fold.max_phi() == pytest.approx(incident.max_phi())
    stream = list(fold.strongest())
    assert [float(r.phi) for r in stream] == pytest.approx(
        sorted((float(r.phi) for r in incident), reverse=True)
    )
    assert set(stream) == set(incident)
    top5 = list(fold.strongest(k=5))
    assert [float(r.phi) for r in top5] == pytest.approx(
        sorted((float(r.phi) for r in incident), reverse=True)[:5]
    )
