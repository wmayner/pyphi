"""Positions computed from which units are in the purviews and the mechanisms."""

import numpy as np
import pytest

from pyphi.visualize import HypergraphGeometry
from pyphi.visualize import project_ces
from pyphi.visualize.render.common import spread_coincident
from pyphi.visualize.render.embedding import _mice_distance
from pyphi.visualize.render.embedding import _mice_vectors
from pyphi.visualize.render.embedding import embedding_positions
from pyphi.visualize.render.embedding import mds_embed
from pyphi.visualize.render.embedding import pca_embed
from test.visualize.structures import chosen_structure
from test.visualize.structures import example_structure
from test.visualize.structures import random_structure


def distances(points):
    return np.linalg.norm(points[:, None] - points[None, :], axis=-1)


@pytest.mark.parametrize("weights", [(1, 0.5, 0.5), (2, 3, 4), (1, 0, 0), (0, 1, 0)])
@pytest.mark.parametrize("seed", range(4))
def test_distances_between_causes_and_effects(seed, weights):
    projection = project_ces(random_structure(seed))
    of_purview, of_mechanism, of_direction = weights
    ends = [
        (set(e.purview), set(projection.nodes[e.distinction_id].mechanism), e.direction)
        for e in projection.endpoints
    ]
    jaccard = [
        [
            of_purview * (1 - len(p & q) / len(p | q))
            + of_mechanism * (1 - len(m & n) / len(m | n))
            + of_direction * (c != d)
            for q, n, d in ends
        ]
        for p, m, c in ends
    ]
    assert _mice_distance(projection, *weights) == pytest.approx(np.array(jaccard))
    # Each unit in only one of two sets, and a different direction, are one step apart.
    euclidean = [
        [
            of_purview**2 * len(p ^ q)
            + of_mechanism**2 * len(m ^ n)
            + (2 * of_direction) ** 2 * (c != d)
            for q, n, d in ends
        ]
        for p, m, c in ends
    ]
    found = distances(_mice_vectors(projection, *weights)) ** 2
    assert found == pytest.approx(np.array(euclidean))


def test_principal_components_are_those_of_the_covariance():
    vectors = np.random.default_rng(3).normal(size=(12, 6))
    found = pca_embed(vectors)
    centered = vectors - vectors.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    assert np.abs(found) == pytest.approx(np.abs(centered @ axes[:, :-4:-1]))
    # A component could also point the other way. The choice doesn't depend on the order
    # of the units.
    assert pca_embed(vectors[:, ::-1]) == pytest.approx(found)


def test_scaling_reproduces_distances_in_space():
    points = np.random.default_rng(3).normal(size=(12, 3))
    assert distances(mds_embed(distances(points))) == pytest.approx(distances(points))


@pytest.mark.parametrize("n", [1, 2, 5])
def test_a_direction_without_differences_is_filled_evenly(n):
    for found in (pca_embed(np.ones((n, 4))), mds_embed(np.zeros((n, n)))):
        steps = np.diff(found, axis=0)
        assert steps == pytest.approx(np.full((n - 1, 3), 1 / max(1, n - 1)))


@pytest.mark.parametrize("method", ["mds", "pca"])
@pytest.mark.parametrize("planar", [False, True])
def test_positions_fill_the_space_and_mechanisms_are_midway(method, planar):
    projection = project_ces(example_structure("iit4_2023_fig1a"))
    geometry = HypergraphGeometry(
        embedding_method=method, embed_planar=planar, max_radius=2
    )
    ends, mechanisms = embedding_positions(projection, geometry)
    points = np.array([ends[i] for i in range(len(ends))])
    assert (points[:, 2] == 0).all() == planar
    assert np.abs(points).max() == pytest.approx(2, abs=0.05)
    assert np.array([mechanisms[i] for i in range(len(mechanisms))]) == pytest.approx(
        (points[::2] + points[1::2]) / 2
    )


def test_causes_with_the_same_units_do_not_hide_each_other():
    ces = chosen_structure([((i,), 0.5, {0: 1}, {0: 1}) for i in range(3)])
    # Only the purviews count, and all of them are the same.
    geometry = HypergraphGeometry(embed_mechanism_weight=0, embed_direction_weight=0)
    ends, _ = embedding_positions(project_ces(ces), geometry)
    assert len(np.unique(ends, axis=0)) == 6


def test_points_at_the_same_place_are_moved_apart_sideways():
    points = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [1.0, 1.0, 0.2]])
    found = spread_coincident(points, radius=0.1)
    assert np.linalg.norm(found[:2], axis=1) == pytest.approx(np.hypot(0.1, [0.5, 0.5]))
    assert not np.allclose(found[0], found[1])
    assert np.array_equal(found[2], points[2])
