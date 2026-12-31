"""Positions of the elements of the hypergraph view."""

from __future__ import annotations

import math
from collections import Counter
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from pyphi.visualize.projection import CESProjection
from pyphi.visualize.render.common import check_choice
from pyphi.visualize.render.common import spread_coincident
from pyphi.visualize.render.embedding import _DIRECTION_WEIGHT
from pyphi.visualize.render.embedding import _MECHANISM_WEIGHT
from pyphi.visualize.render.embedding import _PURVIEW_WEIGHT
from pyphi.visualize.render.embedding import embedding_positions

Rings = dict[int, list[tuple[int, ...]]]

ENDPOINT_PLACEMENTS = ("mechanism_anchored", "polygon")
EMBEDDING_METHODS = ("mds", "pca")
LAYOUTS = ("barycentric", "sorted", "embedding")

_N_ANGULAR_SWEEPS = 4


@dataclass(frozen=True)
class HypergraphGeometry:
    """Distances between the elements of the hypergraph view.

    Give this to :func:`~pyphi.visualize.plot_ces` as ``geometry``. Every setting has a
    default, so specify only the fields to override:

    >>> geometry = HypergraphGeometry(z_spacing=0.8)

    The figure is scaled to fit its frame, so only the proportions between the distances
    matter.

    Parameters
    ----------
    max_radius : float, optional
        Purviews with the same number of units are placed on a circle, and so are
        mechanisms. This is the radius of the circle for the largest number of units.
        Circles for fewer units are smaller in proportion. A purview or mechanism that is
        the only one of its size is at the center. With ``layout="embedding"``, this is
        the largest distance from the center along any axis. Default 1.
    z_spacing : float, optional
        Difference in height between one size and the next. With 0, everything is in one
        plane. Default 0.4.
    direction_offset : float, optional
        How far causes are moved to one side and effects to the other, so that a cause
        and an effect with the same purview are apart. Default 0.3.
    purview_jitter : float, optional
        How far causes with the same purview, or effects with the same purview, are moved
        apart. Default 0.1.
    endpoint_placement : {"mechanism_anchored", "polygon"}, optional
        Where they are moved: each toward its own mechanism (the default), or evenly
        around their common position.
    embedding_method : {"mds", "pca"}, optional
        How ``layout="embedding"`` finds the positions of causes and effects: by
        multidimensional scaling of the differences between them (the default), or by
        principal component analysis of the units that they contain.
    embed_purview_weight, embed_mechanism_weight : float, optional
        How much a difference in purview and a difference in mechanism count in that
        layout. Defaults 1 and 0.5.
    embed_direction_weight : float, optional
        How much the difference between a cause and an effect counts there. Default 0.5.
    embed_planar : bool, optional
        Whether that layout has two dimensions instead of three. Default False.

    Raises
    ------
    ValueError
        If ``endpoint_placement`` or ``embedding_method`` is not one of the values above.
    """

    max_radius: float = 1.0
    z_spacing: float = 0.4
    direction_offset: float = 0.3
    purview_jitter: float = 0.1
    endpoint_placement: str = "mechanism_anchored"
    embedding_method: str = "mds"
    embed_purview_weight: float = _PURVIEW_WEIGHT
    embed_mechanism_weight: float = _MECHANISM_WEIGHT
    embed_direction_weight: float = _DIRECTION_WEIGHT
    embed_planar: bool = False

    def __post_init__(self) -> None:
        check_choice("endpoint_placement", self.endpoint_placement, ENDPOINT_PLACEMENTS)
        check_choice("embedding_method", self.embedding_method, EMBEDDING_METHODS)


def _rings(subsets: Iterable[tuple[int, ...]]) -> Rings:
    """Group the subsets by size, each group in sorted order and without duplicates."""
    by_size: Rings = defaultdict(list)
    for s in sorted(set(subsets)):
        by_size[len(s)].append(s)
    return dict(by_size)


def _ring_angles(rings: Rings) -> dict[tuple[int, ...], float]:
    """Return the angle of each subset that is not the only one of its size."""
    return {
        subset: 2 * math.pi * k / len(members)
        for members in rings.values()
        if len(members) > 1
        for k, subset in enumerate(members)
    }


def _positions_from_rings(
    rings: Rings, geometry: HypergraphGeometry
) -> dict[tuple[int, ...], np.ndarray]:
    """Place the subsets of each size on a circle, in the order given.

    The radius is proportional to the size, up to ``max_radius`` for the largest. A
    subset that is the only one of its size is at the center. Each size is higher than
    the one before it by ``z_spacing``.
    """
    angles = _ring_angles(rings)
    positions = {}
    for level, size in enumerate(sorted(rings)):
        for subset in rings[size]:
            angle = angles.get(subset, 0.0)
            radius = geometry.max_radius * size / max(rings) if subset in angles else 0
            positions[subset] = np.array(
                [
                    radius * math.cos(angle),
                    radius * math.sin(angle),
                    level * geometry.z_spacing,
                ]
            )
    return positions


def _circular_mean(weighted_angles: Iterable[tuple[float, float]]) -> float | None:
    """Return the mean direction of (angle, weight) pairs, or None if they cancel out."""
    x = y = 0.0
    for angle, weight in weighted_angles:
        x += weight * math.cos(angle)
        y += weight * math.sin(angle)
    return math.atan2(y, x) % (2 * math.pi) if math.hypot(x, y) >= 1e-12 else None


def _connected_purviews(
    projection: CESProjection,
) -> dict[tuple[int, ...], Counter[tuple[int, ...]]]:
    """Return how strongly each purview is connected to others by lines in the figure.

    Two purviews are connected if they are in the same relation face or belong to the
    same distinction. The number of such faces and distinctions is the weight.
    """
    connected: dict[tuple[int, ...], Counter[tuple[int, ...]]] = defaultdict(Counter)
    groups = [face.endpoints for face in projection.faces]
    groups += [(2 * node.id, 2 * node.id + 1) for node in projection.nodes]
    for group in groups:
        for a, b in permutations([projection.endpoints[i].purview for i in group], 2):
            if a != b:
                connected[a][b] += 1
    return connected


def _reorder_rings(
    rings: Rings, connected: dict[tuple[int, ...], Counter[tuple[int, ...]]]
) -> Rings:
    """Reorder the subsets on each circle so that connected ones have similar angles.

    In each of several rounds, a subset is given the mean angle of those it is connected
    to. The subsets of each circle are then spread evenly, in the order of these angles.
    This makes the lines shorter, but does not minimize the number of crossings. The
    layout is deterministic.
    """
    rings = dict(sorted(rings.items()))
    angles = _ring_angles(rings)
    for _ in range(_N_ANGULAR_SWEEPS):
        for size, members in rings.items():
            if len(members) == 1:
                continue
            for s in sorted(members):
                mean = _circular_mean(
                    (angles[t], weight)
                    for t, weight in connected[s].items()
                    if t in angles
                )
                if mean is not None:
                    angles[s] = mean
            rings[size] = sorted(members, key=lambda s: (angles[s], s))
            angles |= _ring_angles({size: rings[size]})
    return rings


def _endpoint_positions(
    projection: CESProjection,
    geometry: HypergraphGeometry,
    purview_at: dict[tuple[int, ...], np.ndarray],
    mechanism_at: np.ndarray,
) -> np.ndarray:
    """Return the position of each cause and effect, close to that of its purview.

    Causes are moved toward −x and effects toward +x by ``direction_offset``. Causes with
    the same purview, and effects with the same purview, are then moved by
    ``purview_jitter`` in different directions, according to ``endpoint_placement``. If
    two are still in the same place, they are moved apart by half as much. Height does
    not change.
    """
    groups: dict[tuple[tuple[int, ...], str], list[int]] = defaultdict(list)
    for e in projection.endpoints:
        groups[e.purview, e.direction].append(e.id)
    positions = np.zeros((len(projection.endpoints), 3))
    for (purview, direction), ids in groups.items():
        center = purview_at[purview].copy()
        center[0] += geometry.direction_offset * (1 if direction == "effect" else -1)
        positions[ids] = center
        if len(ids) == 1:
            continue
        if geometry.endpoint_placement == "polygon":
            angles = 2 * np.pi * np.arange(len(ids)) / len(ids)
            toward = np.column_stack([np.cos(angles), np.sin(angles)])
        else:
            distinctions = [projection.endpoints[i].distinction_id for i in ids]
            toward = (mechanism_at[distinctions] - center)[:, :2]
            distance = np.linalg.norm(toward, axis=1, keepdims=True)
            # A mechanism right above or below gives no direction.
            toward = toward / np.where(distance > 1e-12, distance, np.inf)
        positions[ids, :2] += geometry.purview_jitter * toward
    return spread_coincident(positions, geometry.purview_jitter / 2)


def positions_3d(
    projection: CESProjection,
    geometry: HypergraphGeometry,
    layout: str = "barycentric",
) -> tuple[np.ndarray, np.ndarray]:
    """Return the positions of causes and effects, and of mechanisms, in a given layout.

    Each row has the three coordinates of the cause or effect with that
    ``EndpointNode.id``, or of the mechanism with that ``DistinctionNode.id``.
    ``"sorted"`` orders each circle by unit index. ``"barycentric"`` orders purviews so
    that connected ones have similar angles, and mechanisms by the mean angle of their
    purviews.
    """
    if layout == "embedding":
        return embedding_positions(projection, geometry)
    purview_rings = _rings(e.purview for e in projection.endpoints)
    mechanism_rings = _rings(n.mechanism for n in projection.nodes)
    if layout == "barycentric":
        purview_rings = _reorder_rings(purview_rings, _connected_purviews(projection))
        purview_angles = _ring_angles(purview_rings)
        targets: dict[tuple[int, ...], float] = {}
        for node in projection.nodes:
            mean = _circular_mean(
                (purview_angles[purview], 1.0)
                for purview in (node.cause_purview, node.effect_purview)
                if purview in purview_angles
            )
            if mean is not None:
                targets[node.mechanism] = mean
        mechanism_rings = {
            size: sorted(members, key=lambda s: (targets.get(s, 0.0), s))
            for size, members in mechanism_rings.items()
        }
    places = _positions_from_rings(mechanism_rings, geometry)
    mechanism_at = np.array([places[n.mechanism] for n in projection.nodes])
    purview_at = _positions_from_rings(purview_rings, geometry)
    return (
        _endpoint_positions(projection, geometry, purview_at, mechanism_at),
        mechanism_at,
    )
