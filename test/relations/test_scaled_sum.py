"""Exact scaled accumulation and the closed-form subset sums built on it.

Every closed form in ``pyphi.combinatorics`` that sums a minimum over subsets
is checked against the same sum taken subset by subset in exact rational
arithmetic. The forms whose coefficients are integers must be correctly
rounded (at most half a unit in the last place); the forms whose coefficients
are rational divide once in floating point and are held to a few units.
"""

import itertools
import math
import random
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import combinatorics
from pyphi.combinatorics import ScaledSum
from test.hypothesis_utils import example_budget
from test.relations.oracle import ulps

SEED = 20261207

# A correctly rounded result is within half a unit in the last place.
CORRECTLY_ROUNDED = 0.5
# The apportioned forms round each value once more, when it is divided by a
# subset-size factor, and the marked apportioned form subtracts two such
# terms; see the Notes of the ``accumulate_*`` functions.
RATIONAL_FORM = 4.0


def brute(values, weight=None, marked=None, containing=None, size=None):
    """Return Σ weight(S) · min(S) over the admissible subsets, exactly.

    The subsets have more than one element (or exactly ``size`` elements),
    contain at least one marked element when ``marked`` is given, and
    contain position ``containing`` when that is given.
    """
    exact = [Fraction(v) for v in values]
    marks = None
    if marked is not None:
        marks = {i for i, flag in enumerate(marked) if flag}
    if size is None:
        sizes = range(2, len(values) + 1)
    else:
        sizes = [size] if 1 <= size <= len(values) else []
    total = Fraction(0)
    for k in sizes:
        for subset in itertools.combinations(range(len(values)), k):
            if marks is not None and marks.isdisjoint(subset):
                continue
            if containing is not None and containing not in subset:
                continue
            minimum = min(exact[i] for i in subset)
            total += minimum if weight is None else weight(subset, marks) * minimum
    return total


def inverse_size(subset, marks):
    return Fraction(1, len(subset))


def marked_share(subset, marks):
    return Fraction(len(marks.intersection(subset)), len(subset))


def random_values(rng, n):
    """Draw ``n`` non-negative values of one of several kinds: ordinary,
    heavily tied, spanning 120 binary orders of magnitude, or with zeros."""
    kind = rng.choice(["uniform", "tied", "wide", "zeros"])
    if kind == "uniform":
        return [rng.uniform(0.0, 3.0) for _ in range(n)]
    if kind == "tied":
        pool = [0.1 + 0.2, 0.3, 0.25, 1.0]
        return [rng.choice(pool) for _ in range(n)]
    if kind == "wide":
        return [
            math.ldexp(rng.uniform(0.5, 1.0), rng.randint(-60, 60)) for _ in range(n)
        ]
    return [rng.choice([0.0, rng.uniform(0.0, 1.0)]) for _ in range(n)]


def random_marks(rng, n):
    p = rng.choice([0.0, 0.3, 0.7, 1.0])
    return [rng.random() < p for _ in range(n)]


def scaled(accumulate, *args):
    total = ScaledSum()
    accumulate(total, *args)
    return total.result()


def check(result, exact, bound, context):
    mantissa, exponent = result
    assert mantissa == 0.0 or 0.5 <= mantissa < 1.0, context
    error = ulps(mantissa, exponent, exact)
    assert error <= bound, (error, context)
    return error


# --- ScaledSum itself ---------------------------------------------------


def test_scaled_sum_empty_and_zero():
    assert ScaledSum().result() == (0.0, 0)
    total = ScaledSum()
    total.add([])
    total.add([0.0, 0.0], shifts=5000)
    total.add([0.0], coefficients=[10**400])
    total.add([1.5], coefficients=[0])
    assert total.result() == (0.0, 0)


def test_scaled_sum_cancels_to_zero():
    total = ScaledSum()
    total.add([1.0, 0.75], shifts=[3000, -3000])
    total.add([-1.0, -0.75], shifts=[3000, -3000])
    assert total.result() == (0.0, 0)


def test_scaled_sum_normalizes_the_mantissa():
    total = ScaledSum()
    total.add([3.0], shifts=10)
    assert total.result() == (0.75, 12)
    total = ScaledSum()
    total.add([-3.0], shifts=10)
    assert total.result() == (-0.75, 12)


def test_scaled_sum_exponent_is_unbounded():
    # 2**(2**21) + 2**(2**21): far outside float64, exact in scaled form.
    total = ScaledSum()
    total.add([1.0, 1.0], shifts=2**21)
    assert total.result() == (0.5, 2**21 + 2)
    total = ScaledSum()
    total.add([1.0], shifts=-(2**21))
    assert total.result() == (0.5, -(2**21) + 1)


@pytest.mark.parametrize("shift", [2**63 - 1, -(2**63), 2**100, -(2**100)])
def test_scaled_sum_crosses_machine_exponent_limits(shift):
    total = ScaledSum()
    total.add([2.0, 0.25], shifts=shift)
    assert total.result() == (0.5625, shift + 2)
    total.add([-0.25], shifts=shift, coefficients=[9])
    assert total.result() == (0.0, 0)


def test_scaled_sum_mixes_machine_and_arbitrary_precision_shifts():
    total = ScaledSum()
    total.add([1.0, 1.0], shifts=[2**63 + 1, -1])
    total.add([-2.0], shifts=2**63)
    total.add([0.25])
    assert total.result() == (0.75, 0)


def test_scaled_sum_rounds_once_with_a_sticky_bit():
    # 2**53 + 1 is a rounding tie between 2**53 and 2**53 + 2. Anything
    # added to it, however small, must break the tie upward, and anything
    # subtracted must break it downward; only the bare tie goes to even.
    def total_of(*extra):
        total = ScaledSum()
        total.add([1.0], shifts=53)
        total.add([1.0])
        for value, shift in extra:
            total.add([value], shifts=shift)
        return total.result()

    assert total_of() == (0.5, 54)
    assert total_of((1.0, -200)) == ((2**53 + 2) / 2**54, 54)
    assert total_of((-1.0, -200)) == (0.5, 54)
    # The same tie one step up rounds to even upward.
    total = ScaledSum()
    total.add([1.0, 3.0], shifts=[53, 0])
    assert total.result() == ((2**53 + 4) / 2**54, 54)


@pytest.mark.parametrize("sign", [-1, 1])
def test_scaled_sum_keeps_distant_terms_through_cancellation(sign):
    gap = 10**12  # Materializing the intervening bits would be infeasible.
    total = ScaledSum()
    total.add([sign, sign, sign, 0], shifts=[53, 0, -gap, 0])
    assert total.result() == math.frexp(sign * (2**53 + 2))
    total.add([-sign], coefficients=[2**53 + 1])
    assert total.result() == (sign * 0.5, 1 - gap)


def test_scaled_sum_rounds_integer_coefficients_after_cancellation():
    total = ScaledSum()
    total.add([1, -1, 1], coefficients=[2**600 + 1, 2**600, 2**53])
    assert total.result() == (0.5, 54)
    total.add([1], shifts=-600, coefficients=[3])
    assert total.result() == math.frexp(2**53 + 2)


@settings(max_examples=example_budget(80), deadline=None)
@given(
    terms=st.lists(
        st.tuples(st.integers(-8, 8), st.integers(-700, 700)), min_size=1, max_size=16
    ),
    shift=st.integers(-(10**9), 10**9),
    coefficient=st.integers(-(1 << 160), 1 << 160),
)
def test_scaled_sum_rounds_signed_terms_once(terms, shift, coefficient):
    """Translate the whole sum to exercise exponents far outside float range."""
    total = ScaledSum()
    total.add([m for m, _ in terms], [shift + e for _, e in terms])
    total.add([1.0], shifts=shift, coefficients=[coefficient])
    exact = sum((m * Fraction(2) ** e for m, e in terms), Fraction(coefficient))
    m, e = math.frexp(float(exact))
    assert total.result() == (m, e + shift if m else 0)


def test_scaled_sum_integer_coefficients_of_any_size():
    total = ScaledSum()
    total.add([0.1, 0.7], coefficients=[10**400, 3])
    exact = Fraction(0.1) * 10**400 + Fraction(0.7) * 3
    assert ulps(*total.result(), exact) <= CORRECTLY_ROUNDED
    total = ScaledSum()
    total.add([0.1], shifts=7, coefficients=[-(10**400)])
    mantissa, exponent = total.result()
    assert mantissa < 0
    assert ulps(-mantissa, exponent, Fraction(0.1) * 10**400 * 2**7) <= 0.5


def test_scaled_sum_shifts_broadcast_and_align():
    total = ScaledSum()
    total.add([0.5, 0.25, 0.125], shifts=4)
    total.add([0.5, 0.25], shifts=np.array([1, 2]))
    assert total.result() == (0.5, 5)  # 14 + 2 = 16
    # A length mismatch raises and leaves the accumulator as it was.
    with pytest.raises(ValueError):
        total.add([0.5, 0.25], coefficients=[1])
    assert total.result() == (0.5, 5)


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_scaled_sum_rejects_non_finite_values(bad):
    total = ScaledSum()
    total.add([1.0, bad])
    with pytest.raises(ValueError, match="finite"):
        total.result()
    with pytest.raises(ValueError, match="finite"):
        ScaledSum().add([1.0, bad], coefficients=[1, 1])


def test_scaled_sum_matches_exact_rational_arithmetic():
    """Random signed terms inside a 150-bit window, where no bit is
    discarded: the result is the exact sum, rounded once."""
    rng = random.Random(SEED)
    worst = 0.0
    for _ in range(400):
        base = rng.randint(-3000, 3000)
        total = ScaledSum()
        exact = Fraction(0)
        for _ in range(rng.randint(1, 12)):
            values = [rng.uniform(-2.0, 2.0) for _ in range(rng.randint(1, 6))]
            shifts = [base + rng.randint(0, 90) for _ in values]
            if rng.random() < 0.5:
                coefficients = [rng.randint(-(2**40), 2**40) for _ in values]
                total.add(values, shifts=shifts, coefficients=coefficients)
            else:
                coefficients = [1] * len(values)
                total.add(values, shifts=shifts)
            for value, shift, coefficient in zip(
                values, shifts, coefficients, strict=True
            ):
                exact += Fraction(value) * coefficient * Fraction(2) ** shift
        mantissa, exponent = total.result()
        if exact == 0:
            assert (mantissa, exponent) == (0.0, 0)
            continue
        sign = 1 if exact > 0 else -1
        assert mantissa * sign > 0
        worst = max(worst, ulps(mantissa * sign, exponent, exact * sign))
    assert worst <= CORRECTLY_ROUNDED


def test_scaled_sum_ignores_terms_far_below_the_leading_one():
    # A term 2**1000 times smaller than the total cannot move a 53-bit
    # mantissa; the sum stays correctly rounded and costs nothing extra.
    total = ScaledSum()
    total.add([0.3], shifts=1000)
    total.add([0.7] * 1000)
    exact = Fraction(0.3) * 2**1000 + Fraction(0.7) * 1000
    assert ulps(*total.result(), exact) <= CORRECTLY_ROUNDED


def test_scaled_to_float_saturates_without_raising():
    assert combinatorics.scaled_to_float(0.5, 1024) == 2.0**1023
    assert combinatorics.scaled_to_float(0.5, 1025) == math.inf
    assert combinatorics.scaled_to_float(-0.5, 1025) == -math.inf
    assert combinatorics.scaled_to_float(0.75, 2**21) == math.inf
    assert combinatorics.scaled_to_float(0.75, -5000) == 0.0
    assert combinatorics.scaled_to_float(0.0, 0) == 0.0


def test_scaled_log2():
    assert combinatorics.scaled_log2(0.0, 0) == -math.inf
    assert combinatorics.scaled_log2(0.5, 1) == 0.0
    assert combinatorics.scaled_log2(0.5, 2**21 + 1) == float(2**21)
    assert combinatorics.scaled_log2(0.75, 5000) == 5000 + math.log2(0.75)
    # Near log₂ = 0 the value is converted first, so the logarithm keeps its
    # relative accuracy; exponent + log₂(mantissa) would lose it.
    just_above_one = (0.5 + 2.0**-53, 1)
    assert combinatorics.scaled_log2(*just_above_one) == math.log2(1 + 2.0**-52)
    assert combinatorics.scaled_log2(*just_above_one) > 0.0


# --- The closed-form subset sums against brute force ---------------------


def test_subset_minimum_sums_match_brute_force():
    """All six closed forms, with and without marked elements, on 250
    seeded random value sets of up to 8 elements."""
    rng = random.Random(SEED + 1)
    worst = dict.fromkeys(
        [
            "all",
            "marked",
            "size",
            "size marked",
            "over size",
            "over size marked",
            "marked share",
            "containing",
            "containing marked",
        ],
        0.0,
    )

    def record(name, result, exact, bound, context):
        worst[name] = max(worst[name], check(result, exact, bound, (name, context)))

    for _ in range(250):
        n = rng.randint(0, 8)
        values = random_values(rng, n)
        marked = random_marks(rng, n)
        context = (values, marked)

        record(
            "all",
            scaled(combinatorics.accumulate_minimum_among_subsets, values),
            brute(values),
            CORRECTLY_ROUNDED,
            context,
        )
        record(
            "marked",
            scaled(combinatorics.accumulate_minimum_among_subsets, values, marked),
            brute(values, marked=marked),
            CORRECTLY_ROUNDED,
            context,
        )
        for size in range(n + 2):
            record(
                "size",
                scaled(
                    combinatorics.accumulate_minimum_of_size_among_subsets,
                    values,
                    size,
                ),
                brute(values, size=size),
                CORRECTLY_ROUNDED,
                (context, size),
            )
            record(
                "size marked",
                scaled(
                    combinatorics.accumulate_minimum_of_size_among_subsets,
                    values,
                    size,
                    marked,
                ),
                brute(values, size=size, marked=marked),
                CORRECTLY_ROUNDED,
                (context, size),
            )
        record(
            "over size",
            scaled(combinatorics.accumulate_minimum_over_size_among_subsets, values),
            brute(values, weight=inverse_size),
            RATIONAL_FORM,
            context,
        )
        record(
            "over size marked",
            scaled(
                combinatorics.accumulate_minimum_over_size_among_subsets,
                values,
                marked,
            ),
            brute(values, weight=inverse_size, marked=marked),
            RATIONAL_FORM,
            context,
        )
        record(
            "marked share",
            scaled(
                combinatorics.accumulate_marked_share_of_minimum_among_subsets,
                values,
                marked,
            ),
            brute(values, weight=marked_share, marked=marked),
            RATIONAL_FORM,
            context,
        )
        for index in range(n):
            record(
                "containing",
                scaled(
                    combinatorics.accumulate_minimum_among_subsets_containing,
                    values,
                    index,
                ),
                brute(values, containing=index),
                CORRECTLY_ROUNDED,
                (context, index),
            )
            record(
                "containing marked",
                scaled(
                    combinatorics.accumulate_minimum_among_subsets_containing,
                    values,
                    index,
                    marked,
                ),
                brute(values, containing=index, marked=marked),
                CORRECTLY_ROUNDED,
                (context, index),
            )
    # Every form was exercised on a non-trivial sum.
    assert all(error > 0.0 for error in worst.values()), worst


def test_marked_sums_partition_the_unmarked_sum():
    """The subsets with a marked element and the subsets of the unmarked
    elements alone partition all subsets, so the two sums add up exactly."""
    rng = random.Random(SEED + 2)
    for _ in range(100):
        n = rng.randint(2, 40)
        values = [rng.uniform(0.01, 2.0) for _ in range(n)]
        marked = [rng.random() < 0.3 for _ in range(n)]
        unmarked_values = [v for v, flag in zip(values, marked, strict=True) if not flag]
        parts = ScaledSum()
        combinatorics.accumulate_minimum_among_subsets(parts, values, marked)
        combinatorics.accumulate_minimum_among_subsets(parts, unmarked_values)
        whole = scaled(combinatorics.accumulate_minimum_among_subsets, values)
        assert parts.result() == whole


def test_float_wrappers_agree_with_the_scaled_forms():
    rng = random.Random(SEED + 3)
    for _ in range(50):
        values = [rng.uniform(0.0, 2.0) for _ in range(rng.randint(0, 30))]
        assert combinatorics.sum_of_minimum_among_subsets(values) == math.ldexp(
            *scaled(combinatorics.accumulate_minimum_among_subsets, values)
        )
        assert combinatorics.sum_of_minimum_over_size_among_subsets(
            values
        ) == math.ldexp(
            *scaled(combinatorics.accumulate_minimum_over_size_among_subsets, values)
        )
        size = rng.randint(0, 6)
        assert combinatorics.sum_of_minimum_of_size_among_subsets(
            values, size
        ) == math.ldexp(
            *scaled(combinatorics.accumulate_minimum_of_size_among_subsets, values, size)
        )
    assert combinatorics.sum_of_minimum_among_subsets([]) == 0.0
    assert combinatorics.sum_of_minimum_among_subsets([0.7]) == 0.0
    assert combinatorics.sum_of_minimum_over_size_among_subsets([0.7]) == 0.0


# --- Counts beyond float64 range, totals within it -----------------------


def test_small_value_times_unrepresentable_count_is_finite():
    """A value is scaled by its count in exact arithmetic, so a total inside
    float64 range is returned even when the count alone is not
    representable (``2.0 ** 1025`` and ``C(1034, 517)`` overflow)."""
    value = 0.001
    n = 1025
    got = combinatorics.sum_of_minimum_among_subsets([value] * n)
    exact = Fraction(value) * (2**n - n - 1)
    assert math.isfinite(got)
    assert got == float(exact)

    n, size = 1034, 517
    assert math.comb(n, size) > 2**1024
    got = combinatorics.sum_of_minimum_of_size_among_subsets([value] * n, size)
    assert math.isfinite(got)
    assert got == float(Fraction(value) * math.comb(n, size))

    n = 1040
    got = combinatorics.sum_of_minimum_over_size_among_subsets([value] * n)
    exact = Fraction(value) * sum(Fraction(math.comb(n, k), k) for k in range(2, n + 1))
    assert math.isfinite(got)
    assert ulps(*math.frexp(got), exact) <= RATIONAL_FORM


def test_totals_beyond_float64_saturate_to_inf():
    values = [1.0] * 1100
    assert combinatorics.sum_of_minimum_among_subsets(values) == math.inf
    assert combinatorics.sum_of_minimum_over_size_among_subsets(values) == math.inf
    assert combinatorics.sum_of_minimum_of_size_among_subsets(values, 550) == math.inf
    # The same sums stay exact in scaled form: 2**1100 − 1101.
    mantissa, exponent = scaled(combinatorics.accumulate_minimum_among_subsets, values)
    assert ulps(mantissa, exponent, Fraction(2**1100 - 1101)) <= CORRECTLY_ROUNDED


@pytest.mark.parametrize("n", [60, 1023, 1024, 1100, 3000])
def test_large_groups_match_the_exact_closed_form(n):
    """Groups too large to enumerate, against the closed form evaluated
    with big integers: Σᵢ vᵢ · (2^aᵢ − 1) and its marked variant."""
    rng = random.Random(SEED + n)
    values = [rng.uniform(0.05, 2.0) for _ in range(n)]
    marked = [rng.random() < 0.01 for _ in range(n)]
    ranked = sorted(zip(values, marked, strict=True))
    exact = Fraction(0)
    exact_marked = Fraction(0)
    seeds_above = 0
    for above, (value, flag) in enumerate(reversed(ranked)):
        exact += Fraction(value) * (2**above - 1)
        if flag:
            exact_marked += Fraction(value) * (2**above - 1)
        else:
            exact_marked += Fraction(value) * (
                2 ** (above - seeds_above) * (2**seeds_above - 1)
            )
        seeds_above += flag
    result = scaled(combinatorics.accumulate_minimum_among_subsets, values)
    assert ulps(*result, exact) <= CORRECTLY_ROUNDED
    result = scaled(combinatorics.accumulate_minimum_among_subsets, values, marked)
    assert ulps(*result, exact_marked) <= CORRECTLY_ROUNDED


def test_sum_at_the_size_of_a_21_unit_structure():
    """Σφ_r for four atoms, each shared by 2²¹ − 1 distinctions (every
    non-empty mechanism of 21 units), within one unit in the last place.

    The reference is the closed form over the 1,200 smallest densities of
    each atom, in exact integers; the terms left out are below 2⁻¹¹⁰⁰ of the
    total and cannot move a 53-bit mantissa.
    """
    rng = np.random.default_rng(SEED)
    group_size = 2**21 - 1
    groups = [rng.uniform(0.01, 2.0, size=group_size) for _ in range(4)]

    total = ScaledSum()
    for densities in groups:
        combinatorics.accumulate_minimum_among_subsets(total, densities)
    mantissa, exponent = total.result()

    kept = 1200
    # Reference, in units of 2**(group_size − kept).
    reference = Fraction(0)
    for densities in groups:
        smallest = np.sort(densities)[:kept]
        for rank, density in enumerate(smallest.tolist()):
            reference += Fraction(density) * 2 ** (kept - 1 - rank)
    error = ulps(mantissa, exponent - (group_size - kept), reference)
    assert error < 1.0
    assert 0.5 <= mantissa < 1.0
    # 4 atoms × densities in [0.01, 2] × up to 2**(2**21 − 2) subsets each.
    assert 2**21 - 8 <= exponent <= 2**21 + 3

    # The float total saturates; the logarithm does not.
    assert combinatorics.scaled_to_float(mantissa, exponent) == math.inf
    log2_total = combinatorics.scaled_log2(mantissa, exponent)
    log2_reference = (
        group_size
        - kept
        + math.log2(reference.numerator)
        - math.log2(reference.denominator)
    )
    assert abs(log2_total - log2_reference) <= 2 * math.ulp(log2_reference)
