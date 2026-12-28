"""Positions of causes and effects in the ``"embedding"`` layout of the hypergraph view.

Causes and effects that consist of similar units are near each other, whatever their
size. The same structure always gives the same positions.
"""

from __future__ import annotations

import math

import numpy as np

from pyphi.visualize.render.common import spread_coincident

Point = tuple[float, float, float]

# Feature-vector block weights (PCA) and distance-blend weights (MDS). Purview
# dominates because the relation faces are about purview congruence.
_PURVIEW_WEIGHT = 1.0
_MECHANISM_WEIGHT = 0.5
_DIRECTION_WEIGHT = 0.5


def _units(projection) -> list[int]:
    return sorted(
        {
            u
            for n in projection.nodes
            for u in (*n.mechanism, *n.cause_purview, *n.effect_purview)
        }
    )


def _mice_vectors(
    projection,
    purview_weight: float = _PURVIEW_WEIGHT,
    mechanism_weight: float = _MECHANISM_WEIGHT,
    direction_weight: float = _DIRECTION_WEIGHT,
) -> np.ndarray:
    """Return a vector for each cause and effect, one per row, for :func:`pca_embed`.

    A vector says which units are in the purview, which are in the mechanism, and whether
    it is a cause or an effect. Each of these parts is multiplied by its weight. The rows
    are in the order of the ids.
    """
    units = _units(projection)
    column = {u: k for k, u in enumerate(units)}
    width = len(units)
    nodes_by_id = {n.id: n for n in projection.nodes}
    vectors = np.zeros((len(projection.endpoints), 2 * width + 1))
    for e in projection.endpoints:
        for u in e.purview:
            vectors[e.id, column[u]] = purview_weight
        for u in nodes_by_id[e.distinction_id].mechanism:
            vectors[e.id, width + column[u]] = mechanism_weight
        vectors[e.id, 2 * width] = (
            direction_weight if e.direction == "effect" else -direction_weight
        )
    return vectors


def _pairwise_jaccard(indicator: np.ndarray) -> np.ndarray:
    """Return the Jaccard distance between each pair of rows of a matrix of 0s and 1s."""
    inter = indicator @ indicator.T
    sizes = indicator.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    dist = np.zeros_like(union)
    nonempty = union > 0
    dist[nonempty] = 1.0 - inter[nonempty] / union[nonempty]
    return dist


def _mice_distance(
    projection,
    purview_weight: float = _PURVIEW_WEIGHT,
    mechanism_weight: float = _MECHANISM_WEIGHT,
    direction_weight: float = _DIRECTION_WEIGHT,
) -> np.ndarray:
    """Return the distance between each pair of causes and effects.

    This is a weighted sum of the Jaccard distance between their purviews, that between
    their mechanisms, and 1 if one is a cause and the other an effect.
    """
    eps = projection.endpoints
    nodes_by_id = {n.id: n for n in projection.nodes}
    n = len(eps)
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    unit_set = {
        u
        for n_ in projection.nodes
        for u in (*n_.mechanism, *n_.cause_purview, *n_.effect_purview)
    }
    for e in eps:
        unit_set.update(e.purview)
    units = sorted(unit_set)
    column = {u: k for k, u in enumerate(units)}
    width = len(units)
    p_mat = np.zeros((n, width), dtype=float)
    m_mat = np.zeros((n, width), dtype=float)
    is_effect = np.zeros(n, dtype=bool)
    for idx, e in enumerate(eps):
        for u in e.purview:
            p_mat[idx, column[u]] = 1.0
        for u in nodes_by_id[e.distinction_id].mechanism:
            m_mat[idx, column[u]] = 1.0
        is_effect[idx] = e.direction == "effect"
    dist = np.zeros((n, n), dtype=float)
    if purview_weight:
        dist += purview_weight * _pairwise_jaccard(p_mat)
    if mechanism_weight:
        dist += mechanism_weight * _pairwise_jaccard(m_mat)
    if direction_weight:
        dist += direction_weight * (is_effect[:, None] != is_effect[None, :])
    np.fill_diagonal(dist, 0.0)
    return dist


def _fallback_axis(n: int) -> np.ndarray:
    return np.linspace(-0.5, 0.5, n) if n > 1 else np.zeros(1)


def _sign_fix(component: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """Return ``component``, negated if the largest of its ``loadings`` is negative.

    The sign of a component is arbitrary. This makes it the same every time.
    """
    if loadings[np.argmax(np.abs(loadings))] < 0:
        return -component
    return component


def pca_embed(vectors: np.ndarray, n_components: int = 3) -> np.ndarray:
    """Return positions from a principal component analysis.

    Parameters
    ----------
    vectors : numpy.ndarray
        One vector per item, as rows.
    n_components : int, optional
        The number of coordinates. Default 3.

    Returns
    -------
    numpy.ndarray
        One row of coordinates per item. A coordinate in which the vectors do not differ
        is replaced by evenly spaced values, in the order of the items.
    """
    n = len(vectors)
    centered = vectors - vectors.mean(axis=0)
    u_mat, s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = np.zeros((n, n_components))
    for c in range(n_components):
        if c < len(s) and s[c] > 1e-9:
            coords[:, c] = _sign_fix(u_mat[:, c] * s[c], vt[c])
        else:
            coords[:, c] = _fallback_axis(n)
    return coords


def mds_embed(distance: np.ndarray, n_components: int = 3) -> np.ndarray:
    """Return positions from classical multidimensional scaling.

    Distances between the positions approximate the distances given.

    Parameters
    ----------
    distance : numpy.ndarray
        The distance between each pair of items, as a square array.
    n_components : int, optional
        The number of coordinates. Default 3.

    Returns
    -------
    numpy.ndarray
        One row of coordinates per item. A coordinate that the distances do not determine
        is replaced by evenly spaced values, in the order of the items.
    """
    n = len(distance)
    d2 = np.asarray(distance, dtype=float) ** 2
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ d2 @ centering
    vals, vecs = np.linalg.eigh(gram)  # ascending
    order = np.argsort(vals)[::-1]  # descending
    coords = np.zeros((n, n_components))
    for c in range(n_components):
        idx = int(order[c]) if c < len(order) else None
        if idx is not None and vals[idx] > 1e-9:
            coords[:, c] = _sign_fix(vecs[:, idx] * math.sqrt(vals[idx]), vecs[:, idx])
        else:
            coords[:, c] = _fallback_axis(n)
    return coords


def _normalize_cloud(coords: np.ndarray, max_radius: float) -> np.ndarray:
    """Center the points and scale them so that no coordinate exceeds ``max_radius``."""
    centered = coords - coords.mean(axis=0)
    scale = float(np.max(np.abs(centered)))
    if scale < 1e-12:
        return centered
    return centered / scale * max_radius


def embedding_positions(
    projection, geometry
) -> tuple[dict[int, Point], dict[int, Point]]:
    """Return the positions of causes and effects, and of mechanisms.

    Parameters
    ----------
    projection : CESProjection
        The structure.
    geometry : HypergraphGeometry
        Its ``embedding_method``, ``embed_purview_weight``, ``embed_mechanism_weight``,
        ``embed_direction_weight``, ``embed_planar`` and ``max_radius`` are used.

    Returns
    -------
    tuple of dict
        The position of each cause and effect, by ``EndpointNode.id``, and of each
        mechanism, by ``DistinctionNode.id``. A mechanism is midway between its cause and
        its effect.
    """
    method = geometry.embedding_method
    weights = (
        geometry.embed_purview_weight,
        geometry.embed_mechanism_weight,
        geometry.embed_direction_weight,
    )
    n_components = 2 if geometry.embed_planar else 3
    if method == "pca":
        coords = pca_embed(_mice_vectors(projection, *weights), n_components)
    elif method == "mds":
        coords = mds_embed(_mice_distance(projection, *weights), n_components)
    else:
        raise ValueError(
            f"unknown embedding_method {method!r}; expected one of 'mds', 'pca'"
        )
    if n_components == 2:
        coords = np.hstack([coords, np.zeros((len(coords), 1))])
    coords = _normalize_cloud(coords, geometry.max_radius)
    coords = spread_coincident(coords, geometry.max_radius * 0.02)
    endpoint_pos: dict[int, Point] = {
        e.id: (float(coords[e.id, 0]), float(coords[e.id, 1]), float(coords[e.id, 2]))
        for e in projection.endpoints
    }
    mechanism_pos: dict[int, Point] = {}
    for node in projection.nodes:
        cx, cy, cz = endpoint_pos[2 * node.id]
        ex, ey, ez = endpoint_pos[2 * node.id + 1]
        mechanism_pos[node.id] = ((cx + ex) / 2, (cy + ey) / 2, (cz + ez) / 2)
    return endpoint_pos, mechanism_pos
