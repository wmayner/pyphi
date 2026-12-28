"""Σφ_r at any magnitude: ``sum_phi_scaled``, ``log2_sum_phi``,
``phi_mean_std`` and ``sample`` on every relations backend.

Small structures are checked against a brute-force enumeration of the
relations (:class:`test.relations.oracle.Oracle`); structures with more than
a thousand distinctions on one unit-state, where ``sum_phi()`` is beyond
float64 range, are checked against the closed form evaluated with big
integers.
"""

import math
import random
from fractions import Fraction

import pytest

from pyphi import config
from pyphi import examples
from pyphi import relations as R
from pyphi.formalism import iit4
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from test.conftest import IIT_4_CONFIG
from test.relations.oracle import Oracle
from test.relations.oracle import enumerate_relations
from test.relations.oracle import make_distinctions
from test.relations.oracle import mechanisms
from test.relations.oracle import random_specs
from test.relations.oracle import relative_error
from test.relations.oracle import ulps

SEED = 20261207
MECHANISMS = mechanisms(2047, n_units=11)


def uniform_phi(rng):
    return rng.uniform(0.01, 3.0)


def synthetic_sets(seed, count, phis=uniform_phi):
    """Yield ``count`` seeded random sets of 0-7 distinctions over 2-4 units."""
    rng = random.Random(seed)
    for _ in range(count):
        specs = random_specs(rng, rng.randint(0, 7), rng.randint(2, 4), phis)
        yield make_distinctions(specs)


def assert_scaled(pair):
    mantissa, exponent = pair
    assert isinstance(mantissa, float)
    assert isinstance(exponent, int)
    assert pair == (0.0, 0) or 0.5 <= mantissa < 1.0


def one_atom(m, phi=0.5):
    """Return ``m`` distinctions that all specify unit 0 in state 1 and
    nothing else, so that every non-empty subset of them is a relation
    over that one unit-state with φ_r = ``phi``."""
    return make_distinctions(
        [(MECHANISMS[i], phi, {0: 1}, {0: 1}) for i in range(m)], n_units=11
    )


# --- Against brute-force enumeration --------------------------------------


def test_tiny_self_relation_breaks_rounding_tie():
    """One unit below the 256-bit window decides the low bit of the sum."""
    distinctions = make_distinctions(
        [
            ((0,), 2.0**-256, {0: 1}, {0: 1}),
            ((1,), 1.0, {0: 0}, {0: 0}),
            ((2,), 1.0, {0: 0}, {0: 0, 1: 0, 2: 0}),
        ],
        n_units=3,
    )
    exact = Oracle(distinctions).sum_phi()
    assert exact == 1 + 2 * Fraction(1 / 3) + Fraction(1, 1 << 256)
    assert R.AnalyticalRelations(distinctions).sum_phi() == float(exact)


def test_sum_phi_scaled_matches_enumeration():
    worst = 0.0
    nonempty = 0
    for distinctions in synthetic_sets(SEED, 150):
        oracle = Oracle(distinctions)
        exact = oracle.sum_phi()
        analytical = R.AnalyticalRelations(distinctions)
        scaled = analytical.sum_phi_scaled()
        assert_scaled(scaled)
        # The closed form is the exact sum of the same float inputs, rounded
        # once.
        error = ulps(*scaled, exact)
        assert error <= 0.5
        worst = max(worst, error)
        assert math.ldexp(*scaled) == analytical.sum_phi()
        if exact:
            nonempty += 1
            assert analytical.log2_sum_phi() == math.log2(analytical.sum_phi())
        else:
            assert scaled == (0.0, 0)
            assert analytical.log2_sum_phi() == -math.inf

        # Enumerated relations carry one float φ_r each (overlap size times
        # density, rounded); their exact sum, rounded once, is what both the
        # scaled and the float totals return.
        enumerated = enumerate_relations(distinctions)
        assert enumerated.num_relations() == oracle.num_relations()
        scaled = enumerated.sum_phi_scaled()
        assert_scaled(scaled)
        assert math.ldexp(*scaled) == enumerated.sum_phi()
        assert relative_error(enumerated.sum_phi(), exact) <= 1e-14
        assert enumerated.log2_sum_phi() == (
            math.log2(enumerated.sum_phi()) if exact else -math.inf
        )
    assert nonempty > 100
    assert worst > 0.0


def test_fold_sum_phi_scaled_matches_enumeration():
    rng = random.Random(SEED + 1)
    checked = 0
    for distinctions in synthetic_sets(SEED + 1, 80):
        listed = list(distinctions)
        if not listed:
            continue
        oracle = Oracle(distinctions)
        for _ in range(4):
            seeds = rng.sample(range(len(listed)), rng.randint(1, len(listed)))
            fold = R.AnalyticalFoldRelations(
                R.AnalyticalRelations(distinctions), [listed[i] for i in seeds]
            )
            exact = oracle.incident(seeds).sum_phi()
            scaled = fold.sum_phi_scaled()
            assert_scaled(scaled)
            assert ulps(*scaled, exact) <= 0.5
            assert math.ldexp(*scaled) == fold.sum_phi()
            checked += 1
    assert checked > 200


def test_null_and_empty_relations():
    null = R.NullRelations()
    assert null.sum_phi_scaled() == (0.0, 0)
    assert null.log2_sum_phi() == -math.inf
    for empty in (
        R.AnalyticalRelations(make_distinctions([])),
        R.ConcreteRelations(),
    ):
        assert empty.sum_phi_scaled() == (0.0, 0)
        assert empty.log2_sum_phi() == -math.inf
        assert empty.sum_phi() == 0.0


def test_mantissa_and_exponent_of_a_known_sum():
    analytical = R.AnalyticalRelations(one_atom(12))
    assert analytical.sum_phi_scaled() == (0.5 * (2**12 - 1) / 2**11, 11)
    assert analytical.sum_phi() == 0.5 * (2**12 - 1)


@pytest.fixture(scope="module", params=["basic", "xor", "grid3"])
def real_structure(request):
    """The distinctions of a real system under the IIT 4.0 (2023) preset."""
    with IIT_4_CONFIG, config.override(parallel=False, progress_bars=False):
        system = getattr(examples, f"{request.param}_system")()
        distinctions = iit4.ces(
            system,
            system_measure=resolve_system_measure(
                config.formalism.iit.system_phi_measure
            ),
            specification_measure=resolve_mechanism_measure(
                config.formalism.iit.specification_measure
            ),
        ).distinctions
        enumerated = enumerate_relations(distinctions)
    assert enumerated.num_relations() > 0, f"{request.param}: no relations"
    return distinctions, enumerated


def test_scaled_forms_on_real_structures(real_structure):
    distinctions, enumerated = real_structure
    analytical = R.AnalyticalRelations(distinctions)
    exact = Oracle(distinctions).sum_phi()
    assert ulps(*analytical.sum_phi_scaled(), exact) <= 0.5
    assert math.ldexp(*analytical.sum_phi_scaled()) == analytical.sum_phi()
    assert math.ldexp(*enumerated.sum_phi_scaled()) == enumerated.sum_phi()
    assert analytical.log2_sum_phi() == math.log2(analytical.sum_phi())
    assert relative_error(enumerated.sum_phi(), exact) <= 1e-14
    assert math.isclose(
        analytical.log2_sum_phi(), enumerated.log2_sum_phi(), rel_tol=1e-14
    )


# --- Beyond float64 range ---------------------------------------------------


@pytest.mark.parametrize("m", [1023, 1024, 1100, 2047])
def test_known_total_beyond_float64_range(m):
    """``m`` distinctions on one unit-state with φ_d = 0.5: every non-empty
    subset is a relation with φ_r = 0.5, so Σφ_r = 0.5 · (2^m − 1) and the
    mean φ_r is 0.5 with no spread."""
    analytical = R.AnalyticalRelations(one_atom(m))
    assert analytical.num_relations() == 2**m - 1
    scaled = analytical.sum_phi_scaled()
    assert ulps(*scaled, Fraction(2**m - 1, 2)) <= 0.5
    assert scaled == (0.5, m)
    assert analytical.log2_sum_phi() == m - 1.0
    if m <= 1024:
        assert analytical.sum_phi() == 2.0 ** (m - 1)
    else:
        assert analytical.sum_phi() == math.inf
    assert analytical.phi_mean_std() == (0.5, 0.0)


def test_random_total_beyond_float64_range():
    """1,100 distinctions with random φ over four unit-states, against the
    closed form evaluated in exact integers."""
    rng = random.Random(SEED + 2)
    specs = []
    for i in range(1100):
        cause = {0: 1, **{u: 1 for u in (1, 2, 3) if rng.random() < 0.5}}
        effect = {
            0: 1,
            **{u: rng.randint(0, 1) for u in (1, 2, 3) if rng.random() < 0.5},
        }
        specs.append((MECHANISMS[i], rng.uniform(0.05, 2.0), cause, effect))
    analytical = R.AnalyticalRelations(make_distinctions(specs, n_units=11))

    # The reference is built from the specifications alone.
    groups: dict[tuple[int, int], list[float]] = {}
    exact = Fraction(0)
    for _, phi, cause, effect in specs:
        union = set(cause.items()) | set(effect.items())
        density = phi / len(union)
        for atom in union:
            groups.setdefault(atom, []).append(density)
        shared = set(cause.items()) & set(effect.items())
        exact += Fraction(len(shared) * density)
    for densities in groups.values():
        for above, density in enumerate(sorted(densities, reverse=True)):
            exact += Fraction(density) * (2**above - 1)

    scaled = analytical.sum_phi_scaled()
    assert ulps(*scaled, exact) <= 0.5
    assert scaled[1] > 1024
    assert analytical.sum_phi() == math.inf
    reference_log2 = math.log2(exact.numerator) - math.log2(exact.denominator)
    assert abs(analytical.log2_sum_phi() - reference_log2) <= 2 * math.ulp(
        reference_log2
    )
    mean, std = analytical.phi_mean_std()
    assert 0.0 < mean < 8.0
    assert 0.0 <= std < 8.0


def test_scaled_sums_separate_structures_that_sum_phi_cannot():
    """Two structures whose Σφ_r both saturate ``sum_phi()`` remain
    distinguishable in scaled form."""
    base = [(MECHANISMS[i], 0.5, {0: 1}, {0: 1}) for i in range(1100)]
    changed = [(MECHANISMS[0], 0.25, {0: 1}, {0: 1}), *base[1:]]
    first = R.AnalyticalRelations(make_distinctions(base, n_units=11))
    second = R.AnalyticalRelations(make_distinctions(changed, n_units=11))
    assert first.sum_phi() == second.sum_phi() == math.inf
    assert first.sum_phi_scaled() == (0.5, 1100)
    # The distinction with φ_d = 0.25 is the minimum of half of all subsets.
    assert second.sum_phi_scaled() == (0.75, 1099)
    assert second.log2_sum_phi() < first.log2_sum_phi()


# --- phi_mean_std -----------------------------------------------------------


def test_phi_mean_std_matches_enumeration():
    checked = 0
    for distinctions in synthetic_sets(SEED + 3, 120):
        oracle = Oracle(distinctions)
        count = oracle.num_relations()
        for backend in (
            R.AnalyticalRelations(distinctions),
            enumerate_relations(distinctions),
        ):
            if count == 0:
                with pytest.raises(ValueError, match="no relations"):
                    backend.phi_mean_std()
                continue
            exact_mean = oracle.sum_phi() / count
            exact_variance = oracle.sum_phi_moment(2) / count - exact_mean**2
            mean, std = backend.phi_mean_std()
            assert relative_error(mean, exact_mean) <= 1e-15
            assert math.isclose(
                std, math.sqrt(exact_variance), rel_tol=1e-14, abs_tol=1e-15
            )
            checked += 1
    assert checked > 150


@pytest.mark.parametrize("m", [2, 7, 1100])
def test_equal_relations_have_no_spread(m):
    """For two distinctions with 0.7, the mean of the squares minus the square of the
    mean is not 0."""
    distinctions = one_atom(m, phi=0.7)
    assert R.AnalyticalRelations(distinctions).phi_mean_std() == (0.7, 0.0)
    if m < 10:
        assert enumerate_relations(distinctions).phi_mean_std() == (0.7, 0.0)


def test_spread_of_relations_that_differ_little():
    """The standard deviation is right even if it is 10⁻⁹ times the mean."""
    specs = [((0,), 0.7, {0: 1}, {0: 1}), ((1,), 0.7 * (1 + 1e-9), {1: 1}, {1: 1})]
    distinctions = make_distinctions(specs)
    phis = [Fraction(phi) for _, phi, _, _ in specs]
    expected = float(phis[1] - phis[0]) / 2
    for backend in (
        R.AnalyticalRelations(distinctions),
        enumerate_relations(distinctions),
    ):
        mean, std = backend.phi_mean_std()
        assert mean == float(sum(phis) / 2)
        assert math.isclose(std, expected, rel_tol=1e-6)


# --- sample -----------------------------------------------------------------


def test_sample_with_weights_beyond_float64_range():
    """At 1,024 distinctions on one unit-state the coverage weight
    2^1024 − 1025 is not a float; the draw is made in integer arithmetic."""
    analytical = R.AnalyticalRelations(one_atom(1024))
    sample = analytical.sample(40, seed=SEED)
    assert sample.normalization == 2**1024 - 1025
    assert sample.seed == SEED
    assert len(sample) == 40
    assert all(len(relation) >= 2 for relation in sample)
    assert sample.num_self_relations == 1024
    assert sample.sum_phi_self_relations == 512.0
    # Every relation has φ_r = 0.5 over one unit-state, so the estimate is
    # exact: 0.5 · (2^1024 − 1025) + 512 = 2^1023 − 0.5, within float64.
    estimate, stderr = sample.sum_phi()
    assert estimate == 2.0**1023
    assert stderr == 0.0
    # The number of relations, 2^1024 − 1, is not: it saturates.
    estimate, stderr = sample.num_relations()
    assert estimate == math.inf
    assert stderr == 0.0


def test_sample_is_reproducible_from_its_seed():
    distinctions = one_atom(40)
    analytical = R.AnalyticalRelations(distinctions)
    first = analytical.sample(25, seed=7)
    again = R.AnalyticalRelations(distinctions).sample(25, seed=7)
    other = analytical.sample(25, seed=8)
    assert first.relations == again.relations
    assert first.relations != other.relations


def test_sample_draws_only_relations_and_estimates_without_bias():
    """On structures small enough to enumerate: every draw is a relation of
    degree ≥ 2 (an atom that only one distinction specifies has weight zero
    and is never drawn), the normalization is the exact coverage total, and
    the estimates are within five standard errors of the exact values."""
    rng = random.Random(SEED + 4)
    checked = 0
    for distinctions in synthetic_sets(SEED + 4, 40):
        listed = list(distinctions)
        oracle = Oracle(distinctions)
        position = {tuple(d.mechanism): i for i, d in enumerate(listed)}
        non_self = {s: r for s, r in oracle.relations.items() if len(s) >= 2}
        sample = R.AnalyticalRelations(distinctions).sample(
            2000, seed=rng.randrange(2**32)
        )
        assert sample.normalization == sum(len(r["purview"]) for r in non_self.values())
        if not non_self:
            assert len(sample) == 0
            continue
        assert len(sample) == 2000
        for relation in sample:
            members = frozenset(position[tuple(d.mechanism)] for d in relation)
            assert members in non_self
        estimate, stderr = sample.sum_phi()
        exact = float(oracle.sum_phi())
        assert abs(estimate - exact) <= 5 * stderr + 1e-9 * exact
        estimate, stderr = sample.num_relations()
        assert abs(estimate - oracle.num_relations()) <= 5 * stderr + 1e-9
        checked += 1
    assert checked >= 20
