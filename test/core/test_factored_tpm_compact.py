"""Parent-only storage of ``FactoredTPM``.

Each unit's factor is stored over its parents alone. These tests check the
compact accessors against the full-rank layout and the dense joint on small
TPMs, where both exist, and then on substrates too large for either: the
full-rank layout needs one array axis per unit, which NumPy caps at 64.
"""

from __future__ import annotations

import pickle
import time

import numpy as np
import pytest

from pyphi import utils
from pyphi.core.tpm import _node_ops
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.factored import _factored_tpm_from_pickle
from pyphi.display import LOW
from pyphi.exceptions import InvalidTPM


def _random_table(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    table = rng.random(shape)
    return table / table.sum(axis=-1, keepdims=True)


def _random_sparse(
    seed: int, sizes: tuple[int, ...], max_parents: int
) -> tuple[list[np.ndarray], list[tuple[int, ...]]]:
    """Seeded tables over randomly chosen parents, for the given alphabets."""
    rng = np.random.default_rng(seed)
    n = len(sizes)
    tables = []
    parents = []
    for i in range(n):
        degree = int(rng.integers(0, max_parents + 1))
        unit_parents = tuple(
            sorted(int(p) for p in rng.choice(n, size=degree, replace=False))
        )
        tables.append(_random_table(rng, (*(sizes[p] for p in unit_parents), sizes[i])))
        parents.append(unit_parents)
    return tables, parents


def _full_rank(table: np.ndarray, parents: tuple[int, ...], sizes) -> np.ndarray:
    shape = [1] * len(sizes)
    for p in parents:
        shape[p] = sizes[p]
    return table.reshape((*shape, table.shape[-1]))


SIZES = [(2, 2, 2, 2), (3, 2, 4), (2, 3, 2, 3, 2)]


@pytest.mark.parametrize("sizes", SIZES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_compact_and_full_rank_constructors_agree(sizes, seed):
    tables, parents = _random_sparse(seed, sizes, max_parents=len(sizes))
    compact = FactoredTPM.from_factors(tables, parents)
    full = FactoredTPM(
        [_full_rank(t, p, sizes) for t, p in zip(tables, parents, strict=True)]
    )
    assert compact == full
    assert hash(compact) == hash(full)
    for i in range(len(sizes)):
        assert compact.parents(i) == parents[i] == full.parents(i)
        assert compact.compact_factor(i).shape == tables[i].shape
        np.testing.assert_array_equal(compact.compact_factor(i), tables[i])
        np.testing.assert_array_equal(full.compact_factor(i), tables[i])
        # The full-rank view has the constructor's layout and values.
        expected = _full_rank(tables[i], parents[i], sizes)
        assert full.factor(i).shape == expected.shape
        np.testing.assert_array_equal(full.factor(i), expected)
        assert np.shares_memory(full.factor(i), full.compact_factor(i))


def test_from_factors_orders_parents_ascending():
    rng = np.random.default_rng(3)
    sizes = (2, 3, 4)
    # Unit 0's table is given over parents (2, 0, 1), in that axis order.
    given = _random_table(rng, (4, 2, 3, 2))
    others = [_random_table(rng, (3,)), _random_table(rng, (4,))]
    tpm = FactoredTPM.from_factors([given, *others], [(2, 0, 1), (), ()])
    assert tpm.parents(0) == (0, 1, 2)
    assert tpm.alphabet_sizes == sizes
    for state in utils.all_states(sizes):
        np.testing.assert_array_equal(
            tpm.compact_factor(0)[state], given[state[2], state[0], state[1]]
        )


@pytest.mark.parametrize("sizes", SIZES)
@pytest.mark.parametrize("seed", [0, 1])
def test_row_is_the_joint_slice(sizes, seed):
    tables, parents = _random_sparse(seed, sizes, max_parents=len(sizes))
    tpm = FactoredTPM.from_factors(tables, parents)
    joint = tpm.to_joint()
    for state in utils.all_states(sizes):
        row = tpm.row(state)
        assert row.shape == (len(sizes), max(sizes))
        np.testing.assert_array_equal(row, joint[state])
        np.testing.assert_array_equal(tpm[state], row)
        # Each unit's entries are that unit's own distribution, zero-padded.
        for i, size in enumerate(sizes):
            parent_state = tuple(state[p] for p in parents[i])
            np.testing.assert_array_equal(row[i, :size], tables[i][parent_state])
            assert not row[i, size:].any()


def test_row_returns_a_detached_array():
    tables, parents = _random_sparse(4, (2, 2, 2), max_parents=3)
    tpm = FactoredTPM.from_factors(tables, parents)
    before = tpm.row((0, 1, 0)).copy()
    row = tpm.row((0, 1, 0))
    row[...] = 7.0
    np.testing.assert_array_equal(tpm.row((0, 1, 0)), before)


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ((0, 0), ValueError),
        ((0, 0, 0, 0), ValueError),
        ((0, 3, 0), ValueError),
        ((0, -1, 0), ValueError),
        ((0, 0.5, 0), TypeError),
        (("a", "b", "c"), TypeError),
    ],
)
def test_row_rejects_states_that_are_not_states(state, error):
    tables, parents = _random_sparse(5, (2, 3, 2), max_parents=3)
    tpm = FactoredTPM.from_factors(tables, parents)
    with pytest.raises(error):
        tpm.row(state)
    with pytest.raises(error):
        tpm.transition_probability((0, 0, 0), state)


@pytest.mark.parametrize("sizes", SIZES)
def test_transition_probability_is_the_product_over_units(sizes):
    tables, parents = _random_sparse(6, sizes, max_parents=len(sizes))
    tpm = FactoredTPM.from_factors(tables, parents)
    for current in utils.all_states(sizes):
        total = 0.0
        for following in utils.all_states(sizes):
            expected = 1.0
            for i in range(len(sizes)):
                parent_state = tuple(current[p] for p in parents[i])
                expected *= tables[i][parent_state][following[i]]
            got = tpm.transition_probability(current, following)
            assert got == pytest.approx(expected, rel=1e-14, abs=0)
            total += got
        assert total == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("sizes", SIZES)
def test_condition_selects_the_fixed_states(sizes):
    tables, parents = _random_sparse(7, sizes, max_parents=len(sizes))
    tpm = FactoredTPM.from_factors(tables, parents)
    fixed = {0: sizes[0] - 1, len(sizes) - 1: 0}
    conditioned = tpm.condition(fixed)
    assert conditioned.alphabet_sizes == sizes
    for i in range(len(sizes)):
        assert conditioned.parents(i) == tuple(p for p in parents[i] if p not in fixed)
        index = tuple(
            slice(None) if tpm.factor(i).shape[j] == 1 or j not in fixed else fixed[j]
            for j in range(len(sizes))
        )
        # The full-rank factor indexed at the fixed states, fixed axes kept.
        expected = tpm.factor(i)[index]
        for j in sorted(fixed):
            if tpm.factor(i).shape[j] != 1:
                expected = np.expand_dims(expected, axis=j)
        np.testing.assert_array_equal(conditioned.factor(i), expected)
        np.testing.assert_array_equal(tpm.condition_factor(i, fixed), expected)
    # Conditioning is a selection of rows of the joint.
    for state in utils.all_states(sizes):
        clamped = tuple(fixed.get(j, s) for j, s in enumerate(state))
        np.testing.assert_array_equal(conditioned.row(state), tpm.row(clamped))


def test_condition_rejects_units_and_states_out_of_range():
    tables, parents = _random_sparse(8, (2, 3, 2), max_parents=3)
    tpm = FactoredTPM.from_factors(tables, parents)
    for fixed in ({3: 0}, {-1: 0}, {1: 3}, {0: -1}, {0: 0.5}):
        with pytest.raises(IndexError):
            tpm.condition(fixed)


@pytest.mark.parametrize("sizes", SIZES)
@pytest.mark.parametrize("units", [(0,), (1, 2), (0, 1, 2)])
def test_marginalize_out_matches_the_full_rank_average(sizes, units):
    tables, parents = _random_sparse(9, sizes, max_parents=len(sizes))
    tpm = FactoredTPM.from_factors(tables, parents)
    marginal = tpm.marginalize_out(units)
    for i in range(len(sizes)):
        assert marginal.parents(i) == tuple(p for p in parents[i] if p not in units)
        expected = _node_ops.marginalize_out(tpm.factor(i), units)
        # Bit for bit: the same averages, taken along the same axes in order.
        np.testing.assert_array_equal(marginal.factor(i), expected)
    for i in range(len(sizes)):
        sums = marginal.compact_factor(i).sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, rtol=0, atol=1e-15)


def test_marginalize_out_rejects_a_unit_out_of_range():
    tables, parents = _random_sparse(10, (2, 2, 2), max_parents=3)
    with pytest.raises(IndexError):
        FactoredTPM.from_factors(tables, parents).marginalize_out((3,))


@pytest.mark.parametrize("sizes", SIZES)
def test_permute_nodes_matches_the_full_rank_transpose(sizes):
    tables, parents = _random_sparse(11, sizes, max_parents=len(sizes))
    tpm = FactoredTPM.from_factors(tables, parents, node_labels=[f"u{i}" for i in sizes])
    n = len(sizes)
    perm = tuple(int(p) for p in np.random.default_rng(12).permutation(n))
    permuted = tpm.permute_nodes(perm)
    assert permuted.alphabet_sizes == tuple(sizes[p] for p in perm)
    assert permuted.node_labels == tuple(tpm.node_labels[p] for p in perm)
    for new, old in enumerate(perm):
        expected = np.transpose(tpm.factor(old), (*perm, n))
        np.testing.assert_array_equal(permuted.factor(new), expected)
    inverse = tuple(int(i) for i in np.argsort(perm))
    assert permuted.permute_nodes(inverse) == tpm
    with pytest.raises(ValueError, match="permutation"):
        tpm.permute_nodes((0,) * n)


@pytest.mark.parametrize("sizes", SIZES)
def test_subtpm_matches_conditioning_then_dropping(sizes):
    tables, parents = _random_sparse(13, sizes, max_parents=len(sizes))
    tpm = FactoredTPM.from_factors(tables, parents)
    sub = tpm.subtpm((1,), (sizes[1] - 1,))
    conditioned = tpm.condition({1: sizes[1] - 1})
    free = [i for i in range(len(sizes)) if i != 1]
    assert sub.n_nodes == len(free)
    assert sub.alphabet_sizes == tuple(sizes[i] for i in free)
    for new, old in enumerate(free):
        np.testing.assert_array_equal(
            sub.factor(new), np.squeeze(conditioned.factor(old), axis=1)
        )


def test_infer_cm_reads_only_real_dependence():
    rng = np.random.default_rng(14)
    # Unit 0 is declared over (0, 1) but varies only with unit 1.
    over_one = _random_table(rng, (3, 2))
    declared = np.broadcast_to(over_one, (2, 3, 2)).copy()
    tables = [declared, _random_table(rng, (2, 3)), _random_table(rng, (2,))]
    tpm = FactoredTPM.from_factors(tables, [(0, 1), (0,), ()])
    assert tpm.parents(0) == (0, 1)
    np.testing.assert_array_equal(tpm.infer_cm(), [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    assert not tpm.infer_edge(0, 0)
    assert tpm.infer_edge(1, 0)
    assert not tpm.infer_edge(2, 0)


def test_declared_parents_are_part_of_equality():
    """A factor declared over a parent it does not vary with is stored over
    that parent, and is a different TPM from the one declared without it."""
    rng = np.random.default_rng(15)
    over_one = _random_table(rng, (2, 2))
    other = _random_table(rng, (2, 2))
    sparse = FactoredTPM.from_factors([over_one, other], [(1,), (0,)])
    dense = FactoredTPM.from_factors(
        [np.broadcast_to(over_one, (2, 2, 2)).copy(), other], [(0, 1), (0,)]
    )
    assert sparse != dense
    np.testing.assert_array_equal(sparse.to_joint(), dense.to_joint())
    np.testing.assert_array_equal(sparse.infer_cm(), dense.infer_cm())


def test_equality_and_hash_ignore_the_sign_of_zero():
    table = np.array([[0.0, 1.0], [0.5, 0.5]])
    negative = table.copy()
    negative[0, 0] = -0.0
    a = FactoredTPM.from_factors([table, table], [(1,), (0,)])
    b = FactoredTPM.from_factors([negative, table], [(1,), (0,)])
    assert np.signbit(b.compact_factor(0)[0, 0])
    assert a == b
    assert hash(a) == hash(b)


@pytest.mark.parametrize("sizes", SIZES)
def test_pickle_round_trip_keeps_the_compact_layout(sizes):
    tables, parents = _random_sparse(16, sizes, max_parents=len(sizes))
    tpm = FactoredTPM.from_factors(
        tables, parents, node_labels=[f"u{i}" for i in range(len(sizes))]
    )
    restored = pickle.loads(pickle.dumps(tpm))
    assert restored == tpm
    assert hash(restored) == hash(tpm)
    assert restored.node_labels == tpm.node_labels
    assert [restored.parents(i) for i in range(len(sizes))] == parents
    assert not restored.compact_factor(0).flags.writeable


def test_pickles_in_the_full_rank_layout_still_load():
    tables, parents = _random_sparse(17, (2, 3, 2), max_parents=3)
    tpm = FactoredTPM.from_factors(tables, parents, node_labels=("A", "B", "C"))
    restored = _factored_tpm_from_pickle(
        tuple(np.array(f) for f in tpm.factors),
        tpm.state_space,
        "ndarray",
        tpm.node_labels,
    )
    assert restored == tpm
    assert restored.node_labels == ("A", "B", "C")


# --- from_state_by_node ---------------------------------------------------


def test_from_state_by_node_accepts_both_layouts():
    rng = np.random.default_rng(18)
    multidimensional = rng.random((2, 2, 2, 3))
    two_dimensional = multidimensional.reshape((8, 3), order="F")
    reference = FactoredTPM.from_joint(multidimensional)
    assert FactoredTPM.from_state_by_node(multidimensional) == reference
    assert FactoredTPM.from_state_by_node(two_dimensional) == reference
    np.testing.assert_array_equal(np.asarray(reference), two_dimensional)
    labelled = FactoredTPM.from_state_by_node(two_dimensional, node_labels="ABC")
    assert labelled.node_labels == ("A", "B", "C")
    with pytest.raises(ValueError, match="state-by-node"):
        FactoredTPM.from_state_by_node(np.zeros((3, 2)))


def test_from_state_by_node_stores_over_the_given_parents():
    rng = np.random.default_rng(19)
    n = 4
    parents = [(3, 1), (0,), (), (2, 3)]
    columns = []
    for unit_parents in parents:
        shape = [2 if j in unit_parents else 1 for j in range(n)]
        columns.append(np.broadcast_to(rng.random(shape), (2,) * n))
    state_by_node = np.stack(columns, axis=-1)
    tpm = FactoredTPM.from_state_by_node(state_by_node, parents=parents)
    dense = FactoredTPM.from_joint(state_by_node)
    for i, unit_parents in enumerate(parents):
        assert tpm.parents(i) == tuple(sorted(unit_parents))
        assert tpm.compact_factor(i).shape == (2,) * (len(unit_parents) + 1)
    np.testing.assert_array_equal(tpm.to_joint(), dense.to_joint())
    np.testing.assert_array_equal(np.asarray(tpm), np.asarray(dense))


def test_from_state_by_node_rejects_dependence_outside_the_parents():
    state_by_node = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    # Unit 0 copies itself and unit 1 copies itself.
    FactoredTPM.from_state_by_node(state_by_node, parents=[(0,), (1,)])
    with pytest.raises(InvalidTPM, match="outside its parents"):
        FactoredTPM.from_state_by_node(state_by_node, parents=[(1,), (1,)])


# --- validation of from_factors -------------------------------------------


def test_from_factors_validates_its_arguments():
    good = np.array([[0.9, 0.1], [0.2, 0.8]])
    with pytest.raises(InvalidTPM, match="parents has 1 entries"):
        FactoredTPM.from_factors([good, good], [(1,)])
    with pytest.raises(InvalidTPM, match="distinct unit indices"):
        FactoredTPM.from_factors([good, good], [(2,), (0,)])
    with pytest.raises(InvalidTPM, match="distinct unit indices"):
        FactoredTPM.from_factors(
            [np.broadcast_to(good, (2, 2, 2)).copy(), good], [(1, 1), (0,)]
        )
    with pytest.raises(InvalidTPM, match="axes"):
        FactoredTPM.from_factors([good, good], [(0, 1), (0,)])
    with pytest.raises(InvalidTPM, match="shape"):
        FactoredTPM.from_factors(
            [np.full((3, 2), 0.5), good], [(1,), (0,)], state_space=(0, 1)
        )
    with pytest.raises(InvalidTPM, match="sum to"):
        FactoredTPM.from_factors([good * 0.5, good], [(1,), (0,)])
    with pytest.raises(InvalidTPM, match=r"unit 0 at input state \(0, 1\)"):
        FactoredTPM.from_factors(
            [np.array([[0.5, 0.5], [1.5, -0.5]]), good], [(1,), (0,)]
        )
    with pytest.raises(InvalidTPM, match="alphabet"):
        FactoredTPM.from_factors([np.ones((2, 1)), good], [(1,), (0,)])
    with pytest.raises(InvalidTPM, match="node_labels"):
        FactoredTPM.from_factors([good, good], [(1,), (0,)], node_labels=("A",))


def test_from_factors_never_aliases_the_tables_it_is_given():
    table = np.array([[0.9, 0.1], [0.2, 0.8]])
    tpm = FactoredTPM.from_factors([table, table], [(1,), (0,)])
    h = hash(tpm)
    table[...] = 0.5
    np.testing.assert_array_equal(tpm.compact_factor(0), [[0.9, 0.1], [0.2, 0.8]])
    assert hash(tpm) == h


# --- beyond the 64-dimension limit ----------------------------------------


def _ring(n: int, seed: int) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """A seeded binary ring: each unit reads its two neighbours."""
    rng = np.random.default_rng(seed)
    parents = [tuple(sorted(((i - 1) % n, (i + 1) % n))) for i in range(n)]
    tables = []
    for _ in range(n):
        p = rng.random((2, 2))
        tables.append(np.stack([1.0 - p, p], axis=-1))
    return tables, parents


def test_sixty_three_units_keep_the_full_rank_view():
    """63 units is the largest TPM whose full-rank layout fits in an array."""
    n = 63
    tables, parents = _ring(n, seed=20)
    tpm = FactoredTPM.from_factors(tables, parents)
    full = FactoredTPM(
        [_full_rank(t, p, (2,) * n) for t, p in zip(tables, parents, strict=True)]
    )
    assert tpm == full
    factor = tpm.factor(5)
    assert factor.ndim == n + 1
    assert factor.shape == (1, 1, 1, 1, 2, 1, 2, *(1,) * (n - 7), 2)
    assert tpm.compact_factor(5).ndim == 3
    assert tpm._flat.size == n * 8


@pytest.mark.parametrize("n", [64, 100, 1000])
def test_large_sparse_tpm_is_built_and_queried(n):
    tables, parents = _ring(n, seed=21)
    start = time.perf_counter()
    tpm = FactoredTPM.from_factors(tables, parents)
    rng = np.random.default_rng(22)
    states = rng.integers(0, 2, size=(50, n))
    for state in states:
        row = tpm.row(state)
        expected = np.array(
            [tables[i][state[parents[i][0]], state[parents[i][1]]] for i in range(n)]
        )
        np.testing.assert_array_equal(row, expected)
    elapsed = time.perf_counter() - start
    # Storage is linear in the number of units: eight entries per unit.
    assert tpm.n_nodes == n
    assert tpm._flat.size == 8 * n
    assert all(tpm.compact_factor(i).shape == (2, 2, 2) for i in range(n))
    assert tpm.shape == (*(2,) * n, n)
    # A generous bound: the work is a few array operations per row. A
    # representation that grew with the number of states could not finish.
    assert elapsed < 30.0

    current, following = states[0], states[1]
    expected = np.prod(
        [
            tables[i][current[parents[i][0]], current[parents[i][1]]][following[i]]
            for i in range(n)
        ]
    )
    got = tpm.transition_probability(current, following)
    assert got == pytest.approx(expected, rel=1e-12, abs=0)

    conditioned = tpm.condition({0: 1, n // 2: 0})
    assert conditioned.parents(1) == (2,)
    np.testing.assert_array_equal(conditioned.compact_factor(1), tables[1][1])
    clamped = current.copy()
    clamped[0], clamped[n // 2] = 1, 0
    np.testing.assert_array_equal(conditioned.row(current), tpm.row(clamped))

    marginal = tpm.marginalize_out((2,))
    assert marginal.parents(1) == (0,)
    np.testing.assert_allclose(
        marginal.compact_factor(1), tables[1].mean(axis=1), rtol=0, atol=1e-16
    )

    cm = tpm.infer_cm()
    assert cm.shape == (n, n)
    assert cm.sum() == 2 * n
    assert all(cm[p, i] for i in range(n) for p in parents[i])

    assert hash(tpm) == hash(FactoredTPM.from_factors(tables, parents))
    assert pickle.loads(pickle.dumps(tpm)) == tpm
    assert not tpm.is_deterministic()

    reverse = tuple(reversed(range(n)))
    assert tpm.permute_nodes(reverse).permute_nodes(reverse) == tpm
    sub = tpm.subtpm((0,), (1,))
    assert sub.n_nodes == n - 1
    assert sub.parents(0) == (1,)

    assert f"n_nodes={n}" in tpm._describe(LOW).compact


def test_dense_forms_of_a_large_tpm_fail_clearly():
    tables, parents = _ring(100, seed=23)
    tpm = FactoredTPM.from_factors(tables, parents)
    with pytest.raises(ValueError, match=r"compact_factor\(3\)"):
        tpm.factor(3)
    with pytest.raises(ValueError, match="compact_factor"):
        _ = tpm.factors
    with pytest.raises(ValueError, match="compact_factor"):
        tpm.condition_factor(3, {0: 1})
    for materialize in (tpm.to_joint, tpm.to_array, tpm.to_pandas, tpm.__array__):
        with pytest.raises(MemoryError, match="without materializing"):
            materialize()
    # The display card is capped by rows and needs no dense form.
    assert "100 units" in repr(tpm)


def test_joint_too_large_for_memory_is_refused_before_allocation():
    """40 dense binary units fit in an array's dimensions but not in memory."""
    n = 40
    tables = [np.full((2, 2), 0.5)] * n
    tpm = FactoredTPM.from_factors(tables, [(i,) for i in range(n)])
    assert tpm.factor(0).ndim == n + 1
    with pytest.raises(MemoryError, match="joint TPM"):
        tpm.to_joint()


def test_repertoire_computation_on_over_63_unit_substrate_fails_clearly():
    import pyphi

    tables, parents = _ring(70, seed=24)
    sub = pyphi.Substrate.from_factors(tables, parents)
    sys_obj = pyphi.System(sub, (0,) * 70, subset=(0, 1, 2))
    with pytest.raises(ValueError, match=r"at most 63 substrate units.*subtpm"):
        sys_obj.cause_repertoire((0,), (1,))
    with pytest.raises(ValueError, match=r"at most 63 substrate units.*subtpm"):
        sys_obj.effect_repertoire((0,), (1,))
    # Whole-system exact SIA over >63 units still fails early with the 63-unit
    # guard, while a <=63-unit subset uses compact Eq. 4 factors cleanly.
    full_sys = pyphi.System(sub, (0,) * 70)
    with pytest.raises(ValueError, match=r"at most 63 substrate units.*subtpm"):
        full_sys.sia()
    assert sys_obj.sia().phi >= 0.0
