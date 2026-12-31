import numpy as np
import pytest

from pyphi import Direction
from pyphi import connectivity


def test_subadjacency():
    cm = np.arange(7 * 7).reshape(7, 7)
    assert np.array_equal(
        connectivity.subadjacency(cm, (3, 4)), np.array([[24, 25], [31, 32]])
    )
    assert np.array_equal(
        connectivity.subadjacency(cm, (3, 4), (1, 2)), np.array([[22, 23], [29, 30]])
    )


def test_causally_significant_nodes():
    # fmt: off
    cm = np.array([
        [0, 0],
        [1, 0]
    ])
    # fmt: on
    assert connectivity.causally_significant_units(cm) == ()

    # fmt: off
    cm = np.array([
        [0, 1],
        [1, 0]
    ])
    # fmt: on
    assert connectivity.causally_significant_units(cm) == (0, 1)

    # fmt: off
    cm = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 1],
    ])
    # fmt: on
    assert connectivity.causally_significant_units(cm) == (1, 2)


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


def _bipartite_reducible_oracle(cm, source, target):
    """Independent bipartite connected-components oracle via scipy."""
    from scipy.sparse.csgraph import connected_components

    if not source or not target:
        return True
    edges = np.asarray(cm)[np.ix_(source, target)] != 0
    nrows, ncols = edges.shape
    if not edges.any(axis=0).all() or not edges.any(axis=1).all():
        return True
    adj = np.zeros((nrows + ncols, nrows + ncols), dtype=int)
    adj[:nrows, nrows:] = edges
    adj[nrows:, :nrows] = edges.T
    return int(connected_components(adj, directed=False)[0]) > 1


def _allows_phi(cm, direction, mechanism, purview):
    """Independent check of ``irreducibility_test``: units with no link are left out."""
    source, target = direction.order(mechanism, purview)
    links = cm[np.ix_(source, target)]
    linked = links.any(axis=1 if direction == Direction.CAUSE else 0)
    core = tuple(u for u, link in zip(purview, linked, strict=True) if link)
    return not _bipartite_reducible_oracle(cm, *direction.order(mechanism, core))


def test_exhaustive_bipartite_graphs_through_four_by_four():
    from itertools import combinations_with_replacement
    from itertools import permutations

    # Independent row and column permutations simply relabel the bipartite
    # vertices. Test every non-isomorphic matrix up to 4x4 against the
    # independent connected-components oracle.
    for ncols in range(1, 5):
        bits = np.arange(ncols)
        masks = range(1 << ncols)
        column_permutations = [
            [
                sum(1 << order[j] for j in range(ncols) if mask & (1 << j))
                for mask in masks
            ]
            for order in permutations(range(ncols))
        ]
        for nrows in range(1, 5):
            seen = set()
            for rows in combinations_with_replacement(masks, nrows):
                if rows in seen:
                    continue
                seen.update(
                    tuple(sorted(order[r] for r in rows))
                    for order in column_permutations
                )
                n = nrows + ncols
                cm = np.zeros((n, n), dtype=int)
                cm[:nrows, nrows:] = (np.array(rows)[:, None] >> bits) & 1
                source, target = tuple(range(nrows)), tuple(range(nrows, n))
                for direction in Direction.both():
                    mechanism, purview = direction.order(source, target)
                    test = connectivity.irreducibility_test(cm, direction, mechanism)
                    expected = _allows_phi(cm, direction, mechanism, purview)
                    assert test(purview) is expected


def test_random_submatrices_and_mutations():
    rng = np.random.default_rng(80231)
    for n in range(1, 21):
        for density in (0, 0.1, 0.5, 0.9, 1):
            cm = rng.random((n, n)) < density
            for direction in Direction.both() * 8:
                mechanism = tuple(rng.permutation(n)[: rng.integers(n + 1)])
                purview = tuple(rng.permutation(n)[: rng.integers(n + 1)])
                test = connectivity.irreducibility_test(cm, direction, mechanism)
                assert test(purview) == _allows_phi(cm, direction, mechanism, purview)
            # A change of the matrix in place is noticed.
            for linked in (False, True):
                cm[0, 0] = linked
                test = connectivity.irreducibility_test(cm, Direction.CAUSE, (0,))
                assert test((0,)) == linked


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


@pytest.mark.parametrize("fn", [connectivity.is_strong, connectivity.is_weak])
@pytest.mark.parametrize(
    "cm",
    [
        np.ones((2, 3), dtype=int),
        np.ones((3, 2), dtype=int),
        np.ones((1, 5), dtype=int),
        np.ones(4, dtype=int),
        np.ones((2, 2, 2), dtype=int),
    ],
)
def test_connected_rejects_non_square_cm(fn, cm):
    with pytest.raises(ValueError, match="2-D square array"):
        fn(cm)


@pytest.mark.parametrize("fn", [connectivity.is_strong, connectivity.is_weak])
def test_connected_rejects_non_square_cm_with_subset(fn):
    with pytest.raises(ValueError, match="2-D square array"):
        fn(np.ones((2, 5), dtype=int), (0, 1))


@pytest.mark.parametrize("fn", [connectivity.is_strong, connectivity.is_weak])
@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_connected_rejects_non_finite_cm(fn, bad_val):
    cm = np.array([[bad_val, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        fn(cm)

    # Non-finite entry outside the selected subset and complex NaN/Inf are also rejected.
    full = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, bad_val]])
    with pytest.raises(ValueError, match="finite"):
        fn(full, (0, 1))

    complex_cm = np.array([[complex(bad_val, 0.0), 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        fn(complex_cm)
