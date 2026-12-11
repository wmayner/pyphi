import numpy as np

from pyphi import connectivity


def test_subadjacency():
    cm = np.arange(7 * 7).reshape(7, 7)
    assert np.array_equal(
        connectivity.subadjacency(cm, (3, 4)), np.array([[24, 25], [31, 32]])
    )
    assert np.array_equal(
        connectivity.subadjacency(cm, (3, 4), (1, 2)), np.array([[22, 23], [29, 30]])
    )


def test_get_inputs_from_cm():
    # fmt: off
    cm = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 0, 0],
    ])
    # fmt: on
    assert connectivity.get_inputs_from_cm(0, cm) == (1,)
    assert connectivity.get_inputs_from_cm(1, cm) == (0, 1)
    assert connectivity.get_inputs_from_cm(2, cm) == (1,)


def test_get_outputs_from_cm():
    # fmt: off
    cm = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 0, 0],
    ])
    # fmt: on
    assert connectivity.get_outputs_from_cm(0, cm) == (1,)
    assert connectivity.get_outputs_from_cm(1, cm) == (0, 1, 2)
    assert connectivity.get_outputs_from_cm(2, cm) == ()


def test_causally_significant_nodes():
    # fmt: off
    cm = np.array([
        [0, 0],
        [1, 0]
    ])
    # fmt: on
    assert connectivity.causally_significant_nodes(cm) == ()

    # fmt: off
    cm = np.array([
        [0, 1],
        [1, 0]
    ])
    # fmt: on
    assert connectivity.causally_significant_nodes(cm) == (0, 1)

    # fmt: off
    cm = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 1],
    ])
    # fmt: on
    assert connectivity.causally_significant_nodes(cm) == (1, 2)


def test_relevant_connections():
    cm = connectivity.relevant_connections(2, (0, 1), (1,))
    # fmt: off
    answer = np.array([
        [0, 1],
        [0, 1],
    ])
    # fmt: on
    assert np.array_equal(cm, answer)
    cm = connectivity.relevant_connections(3, (0, 1), (0, 2))
    # fmt: off
    answer = np.array([
        [1, 0, 1],
        [1, 0, 1],
        [0, 0, 0],
    ])
    # fmt: on
    assert np.array_equal(cm, answer)


def test_block_cm():
    # fmt: off
    cm1 = np.array([
        [1, 0, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1],
        [0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 1],
    ])
    cm2 = np.array([
        [1, 0, 0],
        [0, 1, 1],
        [0, 1, 1],
    ])
    cm3 = np.array([
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
    ])
    cm4 = np.array([
        [1, 1, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1],
        [1, 0, 0, 0, 0],
    ])
    cm5 = np.array([
        [1, 1],
        [0, 1],
    ])
    # fmt: on
    assert not connectivity.block_cm(cm1)
    assert connectivity.block_cm(cm2)
    assert connectivity.block_cm(cm3)
    assert not connectivity.block_cm(cm4)
    assert not connectivity.block_cm(cm5)


def test_block_reducible():
    # fmt: off
    cm1 = np.array([
        [1, 0, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1],
        [0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0],
    ])
    cm2 = np.array([
        [1, 0, 0],
        [0, 1, 1],
        [0, 1, 1],
    ])
    cm3 = np.array([
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
    ])
    cm4 = np.array([
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ])
    # fmt: on
    assert not connectivity.block_reducible(
        cm1, tuple(range(cm1.shape[0] - 1)), tuple(range(cm1.shape[1]))
    )
    assert connectivity.block_reducible(cm2, (0, 1, 2), (0, 1, 2))
    assert connectivity.block_reducible(cm3, (0, 1), (0, 1, 2, 3, 4))
    assert not connectivity.block_reducible(cm4, (0, 1), (1, 2))


def test_is_strong():
    # Strongly connected
    # fmt: off
    cm = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
    ])
    # fmt: on
    assert connectivity.is_strong(cm)

    # Disconnected
    # fmt: off
    cm = np.array([
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
    ])
    # fmt: on
    assert not connectivity.is_strong(cm)

    # Weakly connected
    # fmt: off
    cm = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 0],
    ])
    # fmt: on
    assert not connectivity.is_strong(cm)

    # Nodes (0, 1) are strongly connected
    # fmt: off
    cm = np.array([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 0],
    ])
    # fmt: on
    assert connectivity.is_strong(cm, (0, 1))


def test_is_full():
    # fmt: off
    cm = np.array([
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 0],
    ])
    # fmt: on
    assert not connectivity.is_full(cm, (0,), (0, 1, 2))
    assert not connectivity.is_full(cm, (2,), (2,))
    assert not connectivity.is_full(cm, (0, 1), (1, 2))
    assert connectivity.is_full(cm, (), (0, 1, 2))
    assert connectivity.is_full(cm, (0,), ())
    assert connectivity.is_full(cm, (0, 1), (0, 2))
    assert connectivity.is_full(cm, (1, 2), (1, 2))
    assert connectivity.is_full(cm, (0, 1, 2), (0, 1, 2))


def test_apply_boundary_conditions():
    # fmt: off
    cm = np.array([
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 0],
    ])
    answer = np.array([
        [0, 0, 1],
        [0, 0, 0],
        [1, 0, 0],
    ])
    # fmt: on
    assert np.array_equal(connectivity.apply_boundary_conditions_to_cm((1,), cm), answer)


def _array_reducible(cm, source, target):
    if not source or not target:
        return True
    edges = cm[np.ix_(source, target)]
    if not edges.sum(0).all() or not edges.sum(1).all():
        return True
    return len(source) > 1 and len(target) > 1 and connectivity.block_cm(edges)


def test_exhaustive_bipartite_graphs_through_five_by_five():
    from itertools import combinations_with_replacement
    from itertools import permutations

    # The induced submatrix is the entire input to the old predicate.
    # Independent row and column permutations simply relabel its vertices.
    for ncols in range(1, 6):
        bits = np.arange(ncols)
        masks = range(1 << ncols)
        column_permutations = [
            [
                sum(1 << order[j] for j in range(ncols) if mask & (1 << j))
                for mask in masks
            ]
            for order in permutations(range(ncols))
        ]
        for nrows in range(1, 6):
            seen = set()
            for rows in combinations_with_replacement(masks, nrows):
                if rows in seen:
                    continue
                seen.update(
                    tuple(sorted(order[r] for r in rows))
                    for order in column_permutations
                )
                cm = (np.array(rows)[:, None] >> bits) & 1
                source, target = tuple(range(nrows)), tuple(range(ncols))
                assert connectivity.block_reducible(
                    cm, source, target
                ) == _array_reducible(cm, source, target)


def test_random_submatrices_and_mutations():
    rng = np.random.default_rng(80231)
    for n in range(1, 21):
        for density in (0, 0.1, 0.5, 0.9, 1):
            cm = rng.random((n, n)) < density
            for _ in range(16):
                source = tuple(rng.permutation(n)[: rng.integers(n + 1)])
                target = tuple(rng.permutation(n)[: rng.integers(n + 1)])
                assert connectivity.block_reducible(
                    cm, source, target
                ) == _array_reducible(cm, source, target)
            cm[0, 0] = False
            assert connectivity.block_reducible(cm, (0,), (0,))
            cm[0, 0] = True
            assert not connectivity.block_reducible(cm, (0,), (0,))


def test_is_strong_and_is_weak_match_scipy_connected_components():
    from scipy.sparse.csgraph import connected_components

    assert connectivity.is_strong(np.zeros((0, 0), dtype=int))
    assert connectivity.is_weak(np.zeros((0, 0), dtype=int))
    assert connectivity.is_strong(np.zeros((1, 1), dtype=int))
    assert connectivity.is_weak(np.zeros((1, 1), dtype=int))

    rng = np.random.default_rng(12345)
    for n in (2, 3, 5, 8, 14):
        for density in (0.0, 0.15, 0.35, 0.7, 1.0):
            cm = (rng.random((n, n)) < density).astype(int)
            for conn, fn in (
                ("strong", connectivity.is_strong),
                ("weak", connectivity.is_weak),
            ):
                expected = connected_components(cm, connection=conn)[0] < 2
                assert fn(cm) is expected
            subset = tuple(sorted(rng.choice(n, size=max(1, n // 2), replace=False)))
            sub_cm = connectivity.subadjacency(cm, subset)
            for conn, fn in (
                ("strong", connectivity.is_strong),
                ("weak", connectivity.is_weak),
            ):
                expected = connected_components(sub_cm, connection=conn)[0] < 2
                assert fn(cm, subset) is expected
