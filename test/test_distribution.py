import numpy as np

from pyphi import distribution
from pyphi.utils import powerset


def test_normalize():
    x = np.array([2, 4, 2])
    assert np.array_equal(distribution.normalize(x), np.array([0.25, 0.5, 0.25]))
    x = np.array([[0, 4], [2, 2]])
    assert np.array_equal(distribution.normalize(x), np.array([[0, 0.5], [0.25, 0.25]]))
    x = np.array([0, 0])
    assert np.array_equal(distribution.normalize(x), np.array([0, 0]))


def test_uniform_distribution():
    import pytest

    assert np.array_equal(
        distribution.uniform_distribution(3), (np.ones(8) / 8).reshape([2] * 3)
    )
    assert np.array_equal(distribution.uniform_distribution(0), np.array(1.0))
    with pytest.raises(ValueError, match="non-negative"):
        distribution.uniform_distribution(-1)


def test_purview_max_entropy_distribution():
    max_ent = distribution.max_entropy_distribution((0, 1, 2), (0, 1))
    assert max_ent.shape == (2, 2, 1)
    assert np.array_equal(max_ent, (np.ones(4) / 4).reshape((2, 2, 1)))
    assert max_ent[0][1][0] == 0.25


def test_marginal_zero():
    # fmt: off
    repertoire = np.array([
        [[0., 0.],
         [0., 0.5]],
        [[0., 0.],
         [0., 0.5]],
    ])
    # fmt: on
    assert distribution.marginal_zero(repertoire, 0) == 0.5
    assert distribution.marginal_zero(repertoire, 1) == 0
    assert distribution.marginal_zero(repertoire, 2) == 0


def test_marginal():
    # fmt: off
    repertoire = np.array([
        [[0., 0.],
         [0., 0.5]],
        [[0., 0.],
         [0., 0.5]],
    ])
    # fmt: on
    assert np.array_equal(
        distribution.marginal(repertoire, 0), np.array([[[0.5]], [[0.5]]])
    )
    assert np.array_equal(distribution.marginal(repertoire, 1), np.array([[[0], [1]]]))
    assert np.array_equal(distribution.marginal(repertoire, 2), np.array([[[0, 1]]]))


def test_purview_size(s):
    mechanisms = powerset(s.node_indices)
    purviews = powerset(s.node_indices)

    for mechanism, purview in zip(mechanisms, purviews, strict=False):
        repertoire = s.cause_repertoire(mechanism, purview)
        assert distribution.purview_size(repertoire) == len(purview)


def test_purview(s):
    mechanisms = powerset(s.node_indices)
    purviews = powerset(s.node_indices)

    for mechanism, purview in zip(mechanisms, purviews, strict=False):
        repertoire = s.cause_repertoire(mechanism, purview)
        assert distribution.purview(repertoire) == purview

    assert distribution.purview(None) is None


def test_purview_includes_kary_nodes():
    """purview() identifies purview nodes by their non-unitary axes, so a k-ary
    purview node (alphabet size > 2) is included, not just binary ones.

    Node 0 is 4-ary and node 2 is binary in the purview; node 1 is outside it
    (unitary axis).
    """
    shape = distribution.repertoire_shape((0, 1, 2), (0, 2), alphabet_sizes=(4, 2, 2))
    assert shape == [4, 1, 2]

    repertoire = np.zeros(shape)
    assert distribution.purview(repertoire) == (0, 2)
    assert distribution.purview_size(repertoire) == 2


def test_repertoire_shape():
    assert distribution.repertoire_shape((0, 1, 2), ()) == [1, 1, 1]
    assert distribution.repertoire_shape((0, 1, 2), (1, 2)) == [1, 2, 2]
    assert distribution.repertoire_shape((0, 1, 2), (0, 2)) == [2, 1, 2]


def test_flatten():
    # fmt: off
    repertoire = np.array([
        [[0.1, 0.0]],
        [[0.2, 0.7]],
    ])
    # fmt: on

    assert np.array_equal(distribution.flatten(repertoire), [0.1, 0.2, 0.0, 0.7])
    assert np.array_equal(
        distribution.flatten(repertoire, big_endian=True), [0.1, 0.0, 0.2, 0.7]
    )
    assert distribution.flatten(None) is None


def test_unflatten():
    repertoire = np.array(
        [
            [[0.1, 0.0]],
            [[0.2, 0.7]],
        ]
    )
    flat_repertoire = np.array([0.1, 0.2, 0.0, 0.7])
    assert distribution.unflatten(flat_repertoire, (0, 1), 2).shape == (2, 2)
    assert np.array_equal(
        distribution.unflatten(flat_repertoire, (0, 2), 3),
        repertoire,
    )
    assert distribution.unflatten(flat_repertoire, (2, 5), 8).shape == (
        1,
        1,
        2,
        1,
        1,
        2,
        1,
        1,
    )


def test_unflatten_kary_roundtrip():
    alphabet_sizes = (3, 2, 4)
    purview = (0, 2)
    shape = distribution.repertoire_shape(
        range(3), purview, alphabet_sizes=alphabet_sizes
    )
    rep = np.arange(12, dtype=float).reshape(shape)
    rep /= rep.sum()
    for big_endian in (False, True):
        flat = distribution.flatten(rep, big_endian=big_endian)
        restored = distribution.unflatten(
            flat,
            purview,
            3,
            big_endian=big_endian,
            alphabet_sizes=alphabet_sizes,
        )
        assert restored.shape == tuple(shape)
        assert np.array_equal(restored, rep)
