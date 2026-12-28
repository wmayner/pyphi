"""The average over background units (Albantakis et al. 2023, Eq. 4)."""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import exceptions
from pyphi import validate
from pyphi.core.tpm import _support
from pyphi.core.tpm import marginalization
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.marginalization import CauseMarginals
from pyphi.core.tpm.marginalization import averaging_entries
from pyphi.core.tpm.marginalization import cause_marginal
from pyphi.macro import macro_tpms
from pyphi.macro import micro_unit
from pyphi.substrate import Substrate
from test.example_substrates import noisy_copy_grid

from .inversion_oracle import dense_cause_marginal_reference as _dense_factors


def _normalized(raw: np.ndarray) -> np.ndarray:
    return raw / raw.sum(axis=-1, keepdims=True)


def _asymmetric_binary_factored(seed: int = 5) -> FactoredTPM:
    """5 binary units with deliberately unequal parent sets.

    parents: 0 <- {0, 3}; 1 <- {0, 1}; 2 <- {1}; 3 <- {2, 3, 4}; 4 <- {4}.
    Asymmetric on purpose: symmetric fixtures hide axis-order errors.
    """
    rng = np.random.default_rng(seed)
    parent_sets = [{0, 3}, {0, 1}, {1}, {2, 3, 4}, {4}]
    factors = []
    for parents in parent_sets:
        shape = tuple(2 if j in parents else 1 for j in range(5))
        factors.append(_normalized(rng.random((*shape, 2)) + 1e-3))
    return FactoredTPM(factors=factors)


def _kary_factored(seed: int = 7) -> FactoredTPM:
    """4 units with alphabets (2, 3, 2, 4) and unequal parent sets."""
    rng = np.random.default_rng(seed)
    alphabets = (2, 3, 2, 4)
    parent_sets = [{0, 1}, {1, 3}, {0, 2, 3}, {2}]
    factors = []
    for i, parents in enumerate(parent_sets):
        shape = tuple(alphabets[j] if j in parents else 1 for j in range(4))
        factors.append(_normalized(rng.random((*shape, alphabets[i])) + 1e-3))
    return FactoredTPM(
        factors=factors,
        state_space=tuple(tuple(range(a)) for a in alphabets),
    )


@pytest.mark.parametrize("state", [(0, 1, 0, 1, 0), (1, 0, 1, 1, 1)])
@pytest.mark.parametrize("system", [(1, 2), (0, 3, 4), (2,)])
def test_reduced_matches_dense_asymmetric_binary(state, system):
    factored = _asymmetric_binary_factored()
    reduced = cause_marginal(factored, state, system)
    dense = _dense_factors(factored, state, system)
    assert reduced.indices == system
    for i in system:
        assert reduced.factor(i).shape == dense[i].shape
        np.testing.assert_allclose(reduced.factor(i), dense[i], rtol=0, atol=1e-13)


@pytest.mark.parametrize("state", [(0, 2, 1, 3), (1, 0, 0, 2)])
@pytest.mark.parametrize("system", [(0, 2), (1,), (1, 2, 3)])
def test_reduced_matches_dense_kary(state, system):
    factored = _kary_factored()
    reduced = cause_marginal(factored, state, system)
    dense = _dense_factors(factored, state, system)
    for i in system:
        assert reduced.factor(i).shape == dense[i].shape
        np.testing.assert_allclose(reduced.factor(i), dense[i], rtol=0, atol=1e-13)


def test_background_units_with_a_common_output_are_weighed_together():
    """What is known about one background unit also bears on another.

    S1 has the input W1 and S2 has the input W2. Both drive B, so once B's state is
    known, W1 and W2 are no longer independent, and the state of S2 changes the
    probability of W1.
    """
    s1, s2 = np.array([0.1, 0.7]), np.array([0.2, 0.9])
    b = np.array([[0.1, 0.8], [0.7, 0.3]])
    on = [s1, s2, np.array(0.5), np.array(0.5), b]
    tpm = FactoredTPM.from_factors(
        [np.stack([1 - p, p], axis=-1) for p in on],
        parents=[(2,), (3,), (), (), (2, 3)],
    )
    # Row: W1, column: W2. The states of W1 and W2 are noise.
    weights = np.outer(s1, s2) * b
    (off, on_1) = cause_marginal(tpm, (1, 1, 0, 0, 1), (0, 1)).factor(0).ravel()
    assert on_1 == pytest.approx((s1 @ weights).sum() / weights.sum(), abs=1e-15)
    assert off == pytest.approx(1 - on_1, abs=1e-15)


def test_different_states_give_different_marginals():
    """Genuine-difference guard: the comparison tests above must not be
    vacuously passing on state-independent outputs."""
    factored = _asymmetric_binary_factored()
    system = (1, 2)
    a = cause_marginal(factored, (0, 1, 0, 1, 0), system)
    b = cause_marginal(factored, (1, 0, 1, 1, 1), system)
    assert any(not np.allclose(a.factor(i), b.factor(i)) for i in system)


def test_full_substrate_system_is_bit_identical_to_dense():
    """With no background units the weight is exactly 1.0, so the reduced
    path must reproduce the dense path bit-for-bit."""
    factored = _asymmetric_binary_factored()
    state = (0, 1, 1, 0, 1)
    system = (0, 1, 2, 3, 4)
    reduced = cause_marginal(factored, state, system)
    dense = _dense_factors(factored, state, system)
    for i in system:
        assert np.array_equal(reduced.factor(i), dense[i])


def test_unreachable_state_raises():
    factors = [np.zeros((2, 2, 2)) for _ in range(2)]
    for f in factors:
        f[..., 0] = 1.0  # every unit always outputs 0
    factored = FactoredTPM(factors=factors)
    with pytest.raises(exceptions.StateUnreachableBackwardsError):
        cause_marginal(factored, state=(1, 1), unit_indices=(0, 1))


def test_unreachable_state_raises_among_very_small_probabilities():
    # The second unit affects all others. When it is OFF, two of them are OFF next with
    # probabilities whose product is smaller than any float, and a third is always ON.
    # When it is ON, the last one is always ON.
    rare = [[1e-200, 1], [1, 0]]
    factors = [rare, [0.5, 0.5], rare, [[0, 1], [1, 0]], [[1, 0], [0, 1]]]
    tpm = FactoredTPM.from_factors(
        [np.array(f, dtype=float) for f in factors],
        parents=[(1,), (), (1,), (1,), (1,)],
    )
    with pytest.raises(exceptions.StateUnreachableBackwardsError):
        cause_marginal(tpm, (0, 0, 0, 0, 0), (0,))


def _grid_parents(m=3):
    # Each input occurs together with every other in a row-column union.
    return [
        tuple(j for j in range(m * m) if j // m == i // m or j % m == i % m)
        for i in range(m * m)
    ]


@pytest.mark.parametrize("bit", [0, 1])
def test_constant_predecessor_avoids_full_grid_contraction(monkeypatch, bit):
    parents = _grid_parents()
    on = (np.indices((2,) * 5).sum(axis=0) >= 3).astype(float)
    tpm = FactoredTPM.from_factors(
        [np.stack((1 - on, on), axis=-1)] * 9, parents=parents
    )
    state = (bit,) * 9
    system = tuple(range(9))

    def unexpected_pivot(*args, **kwargs):
        pytest.fail("Boolean elimination should not be necessary")

    monkeypatch.setattr(_support, "_eliminate", unexpected_pivot)
    assert validate._state_in_image(tpm, state)
    monkeypatch.setattr(marginalization, "_MAX_INTERMEDIATE_ELEMENTS", 256)
    marginals = cause_marginal(tpm, state, system)
    for i in system:
        np.testing.assert_array_equal(marginals.factor(i), tpm.factor(i))
        np.testing.assert_array_equal(marginals.compact_factor(i), tpm.compact_factor(i))
        assert marginals.parents(i) == parents[i]


@pytest.mark.parametrize("majority", [False, True])
def test_wide_grid_search(monkeypatch, majority):
    # Each of 25 outputs has 512 input rows. The first union has 2**25.
    parents = _grid_parents(5)
    bits = np.indices((2,) * 9)
    if majority:
        tables = [np.eye(2)[(bits.sum(axis=0) >= 5).astype(int)]] * 25
        # The strictly lower triangle produces this smaller triangle.
        state = tuple(int(i // 5 - i % 5 >= 2) for i in range(25))
    else:
        # For input 0, one parity has 256 * 128**8 == 2**64 local
        # choices. Machine-integer products would reject this witness.
        tables = [np.eye(2)[bits[s.index(i)]] for i, s in enumerate(parents)]
        state = (0, 1) * 12 + (0,)
    tpm = FactoredTPM.from_factors(tables, parents=parents)
    split = _support._split
    visits = 0

    def counted(rows, uses):
        nonlocal visits
        visits += 1
        assert visits <= 2 * len(state), "excessive backtracking"
        return split(rows, uses)

    monkeypatch.setattr(_support, "_split", counted)
    assert validate._state_in_image(tpm, state)
    assert visits > 0


@pytest.mark.parametrize("limit", [511, 512])
def test_mixed_grid_predecessor_at_union_limit(monkeypatch, limit):
    parents = _grid_parents()
    # Unit 2 copies input 0, as does unit 0. All other units copy themselves.
    bits = np.indices((2,) * 5)
    tpm = FactoredTPM.from_factors(
        [
            np.eye(2)[bits[scope.index(0 if i == 2 else i)]]
            for i, scope in enumerate(parents)
        ],
        parents=parents,
    )
    system = tuple(range(9))
    state = (0, 1, 0) * 3
    impossible = (0, 1, 1, *state[3:])
    searches = 0
    search = _support._search

    def counted(factors):
        nonlocal searches
        searches += 1
        return search(factors)

    monkeypatch.setattr(_support, "_MAX_UNION_SIZE", limit)
    monkeypatch.setattr(_support, "_search", counted)
    monkeypatch.setattr(marginalization, "_MAX_INTERMEDIATE_ELEMENTS", 256)
    assert validate._state_in_image(tpm, state)
    assert not validate._state_in_image(tpm, impossible)
    assert searches == (2 if limit < 512 else 0)
    marginals = cause_marginal(tpm, state, system)
    for i in system:
        np.testing.assert_array_equal(marginals.compact_factor(i), tpm.compact_factor(i))
    with pytest.raises(exceptions.StateUnreachableBackwardsError):
        cause_marginal(tpm, impossible, system)


def test_constant_predecessor_must_be_shared():
    # The two outputs require opposite states of the same input.
    tpm = FactoredTPM.from_factors([np.eye(2)] * 2, parents=[(0,), (0,)])
    state = (0, 1)
    assert not validate._state_in_image(tpm, state)
    with pytest.raises(exceptions.StateUnreachableBackwardsError):
        cause_marginal(tpm, state, (0, 1))
    units = [micro_unit(0), micro_unit(1)]
    with pytest.raises(exceptions.StateUnreachableBackwardsError):
        macro_tpms(Substrate(tpm), units, state)


def test_mixed_predecessor_without_background_parents():
    # The second unit sits outside the system but its observed output still
    # participates in reachability. Only the mixed predecessor (0, 1) works.
    tpm = FactoredTPM.from_factors([np.eye(2)] * 2, parents=[(0,), (1,)])
    state = (0, 1)
    assert validate._state_in_image(tpm, state)
    marginals = cause_marginal(tpm, state, (0,))
    np.testing.assert_array_equal(marginals.factor(0), tpm.factor(0))
    np.testing.assert_array_equal(marginals.compact_factor(0), tpm.compact_factor(0))
    assert marginals.indices == marginals.parents(0) == (0,)


@pytest.mark.parametrize("bit", [0, 1])
def test_a_state_with_a_probability_below_the_smallest_float_is_reachable(bit):
    # Only the past state in which every unit is ``bit`` leads to the current one. The
    # probability that it does, 2⁻²¹⁶⁰⁰, rounds to zero.
    n = 36
    t = 2.0**-600
    table = np.array([[t, 1.0], [0.0, 1.0]])
    if bit:
        table = table[::-1]
    tpm = FactoredTPM.from_factors([table] * n, parents=[(i,) for i in range(n)])
    cause, _ = macro_tpms(Substrate(tpm), [micro_unit(0)], (0,) * n)
    np.testing.assert_array_equal(cause.factor(0), table)


@pytest.mark.parametrize("seed", range(4))
def test_the_averages_go_through_as_many_entries_as_counted(seed, monkeypatch):
    """The products that are summed over a unit, and the tables of the system's units."""
    rng = np.random.default_rng(seed)
    sizes = [2, 3, 2, 2, 3, 2, 2, 4, 2]
    parents = [tuple(sorted(rng.choice(9, size=3, replace=False))) for _ in sizes]
    tables = [
        _normalized(rng.random([*(sizes[p] for p in own), size]) + 1e-3)
        for own, size in zip(parents, sizes, strict=True)
    ]
    tpm = FactoredTPM.from_factors(tables, parents)
    entries = []

    def counted(function):
        def wrapper(table, *args):
            entries.append(table.size)
            return function(table, *args)

        return wrapper

    for name in ("_sum_out", "_sum_background"):
        monkeypatch.setattr(
            marginalization, name, counted(getattr(marginalization, name))
        )
    monkeypatch.setattr(marginalization, "_SMALL_PRODUCT", 0)
    cause_marginal(tpm, state=(0,) * 9, unit_indices=(0, 1, 2))
    assert averaging_entries(tpm, (0, 1, 2)) == sum(entries) > 0
    assert averaging_entries(tpm, range(9)) == 0


def test_intractable_contraction_is_refused_before_it_starts(monkeypatch):
    """Two small sums come first in the order, and then one that is too large."""
    rng = np.random.default_rng(12)
    dense = (0, 1, 2, 3)
    parents = [dense, dense, dense, dense, (0, 4), (4, 5)]
    tables = [_normalized(rng.random((2,) * (len(p) + 1)) + 1e-3) for p in parents]
    tpm = FactoredTPM.from_factors(tables, parents)

    def no_product(*args):
        pytest.fail("multiplied tables before the check of all sizes")

    monkeypatch.setattr(marginalization, "_SMALL_PRODUCT", 1)
    monkeypatch.setattr(marginalization, "_MAX_INTERMEDIATE_ELEMENTS", 8)
    monkeypatch.setattr(marginalization, "_multiply", no_product)
    with pytest.raises(exceptions.IntractableCauseInversionError, match="more than 8 n"):
        cause_marginal(tpm, state=(0,) * 6, unit_indices=(0,))


def test_the_order_of_the_sums_does_not_change_the_average(monkeypatch):
    """A grid of 6 by 6 units with inputs from themselves and the four next to them."""
    rng = np.random.default_rng(8)
    parents = [noisy_copy_grid(6)[0].tpm.parents(unit) for unit in range(36)]
    tables = [_normalized(rng.random((2,) * (len(p) + 1)) + 1e-3) for p in parents]
    tpm = FactoredTPM.from_factors(tables, parents)
    expected = cause_marginal(tpm, state=(0,) * 36, unit_indices=(0, 1))
    # Only the order from the ends of the grid keeps the tables so small.
    monkeypatch.setattr(marginalization, "_MAX_INTERMEDIATE_ELEMENTS", 2**13)
    actual = cause_marginal(tpm, state=(0,) * 36, unit_indices=(0, 1))
    for unit in (0, 1):
        np.testing.assert_allclose(
            actual.compact_factor(unit), expected.compact_factor(unit), rtol=1e-13
        )


def test_cause_marginals_value_semantics():
    rng = np.random.default_rng(3)
    f = rng.random((2, 2))
    a = CauseMarginals({0: f}, {0: (1,)}, 3)
    b = CauseMarginals({0: f.copy()}, {0: (1,)}, 3)
    assert a == b
    assert hash(a) == hash(b)
    assert a != CauseMarginals({0: rng.random((2, 2))}, {0: (1,)}, 3)
    assert a != CauseMarginals({0: f}, {0: (2,)}, 3)
    assert a != CauseMarginals({1: f}, {1: (1,)}, 3)
    assert a.indices == (0,)
    assert a.compact_factor(0) is f
    np.testing.assert_array_equal(a.factor(0), f.reshape(1, 2, 1, 2))
