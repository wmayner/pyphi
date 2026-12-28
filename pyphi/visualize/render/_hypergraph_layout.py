"""Positions of the elements of the hypergraph view."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from pyphi.visualize.projection import CESProjection
from pyphi.visualize.render.common import check_choice
from pyphi.visualize.render.embedding import _DIRECTION_WEIGHT
from pyphi.visualize.render.embedding import _MECHANISM_WEIGHT
from pyphi.visualize.render.embedding import _PURVIEW_WEIGHT

Point = tuple[float, float, float]
Rings = dict[int, list[tuple[int, ...]]]

ENDPOINT_PLACEMENTS = ("mechanism_anchored", "polygon")
EMBEDDING_METHODS = ("mds", "pca")
LAYOUTS = ("barycentric", "sorted", "embedding")

_ELEMENTS = (
    "purviews",
    "mechanisms",
    "cause_effect_links",
    "mechanism_purview_links",
    "two_faces",
    "three_faces",
    "higher_faces",
)


@dataclass(frozen=True)
class HypergraphGeometry:
    """Distances between the elements of the hypergraph view.

    Give this to :func:`~pyphi.visualize.plot_ces` as ``geometry``. Every setting has a
    default, so give only those to change:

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


def check_star_min_degree(star_min_degree: Any) -> None:
    """Raise an error unless ``star_min_degree`` is 2, 3, 4 or None.

    Parameters
    ----------
    star_min_degree : Any
        The value to check, meant for :func:`~pyphi.visualize.plot_ces`.

    Raises
    ------
    ValueError
        If it is anything else.
    """
    if star_min_degree is not None and star_min_degree not in (2, 3, 4):
        raise ValueError(
            f"star_min_degree must be 2, 3, or 4 (got {star_min_degree!r}); "
            "the geometric forms only cover degree-2 lines and degree-3 meshes"
        )


# Endpoints sharing a purview are nudged toward their mechanism; vectors shorter
# than this (mechanism coincident with the shell point in xy) carry no direction
# and fall to the polygon tie-break, as do any that land on the same quantized
# angle (collinear mechanisms).
_ANCHOR_EPS = 1e-12
_ANCHOR_ANGLE_GRID = 1e-6
_N_ANGULAR_SWEEPS = 4


def _polygon_points(n: int, radius: float, z: float) -> list[Point]:
    """Return ``n`` points evenly spaced on a circle of ``radius`` at height ``z``."""
    return [
        (
            radius * math.cos(2 * math.pi * k / n),
            radius * math.sin(2 * math.pi * k / n),
            z,
        )
        for k in range(n)
    ]


def _rings(subsets: Iterable[tuple[int, ...]]) -> Rings:
    """Group the subsets by size, each group in sorted order and without duplicates."""
    by_size: Rings = defaultdict(list)
    for s in sorted(set(subsets)):
        by_size[len(s)].append(s)
    return dict(by_size)


def _positions_from_rings(
    rings: Rings, geometry: HypergraphGeometry
) -> dict[tuple[int, ...], Point]:
    """Place the subsets of each size on a circle, in the order given.

    The radius is proportional to the size, up to ``max_radius`` for the largest. A
    subset that is the only one of its size is at the center. Each size is higher than
    the one before it by ``z_spacing``.
    """
    sizes = sorted(rings)
    k_max = max(sizes)
    positions: dict[tuple[int, ...], Point] = {}
    for shell_index, k in enumerate(sizes):
        members = rings[k]
        radius = geometry.max_radius * k / k_max
        z = geometry.z_spacing * shell_index
        points = (
            [(0.0, 0.0, z)]
            if len(members) == 1
            else _polygon_points(len(members), radius, z)
        )
        positions.update(zip(members, points, strict=True))
    return positions


def _shell_positions(
    subsets: Iterable[tuple[int, ...]], geometry: HypergraphGeometry
) -> dict[tuple[int, ...], Point]:
    """Place the subsets of each size on a circle, in sorted order."""
    return _positions_from_rings(_rings(subsets), geometry)


def _ring_angles(rings: Rings) -> dict[tuple[int, ...], float]:
    """Return the angle of each subset that is not the only one of its size."""
    angles: dict[tuple[int, ...], float] = {}
    for members in rings.values():
        if len(members) > 1:
            for k, s in enumerate(members):
                angles[s] = 2 * math.pi * k / len(members)
    return angles


def _circular_mean(weighted_angles: list[tuple[float, float]]) -> float | None:
    """Return the mean direction of (angle, weight) pairs, or None if they cancel out."""
    x = sum(w * math.cos(a) for a, w in weighted_angles)
    y = sum(w * math.sin(a) for a, w in weighted_angles)
    if math.hypot(x, y) < 1e-12:
        return None
    return math.atan2(y, x) % (2 * math.pi)


def _subset_graph(
    projection: CESProjection,
) -> dict[tuple[int, ...], dict[tuple[int, ...], float]]:
    """Return how strongly each pair of purviews is connected by lines in the figure.

    Two purviews are connected if they are in the same relation face or belong to the
    same distinction. The faces and distinctions that connect them add to the weight.
    """
    graph: dict[tuple[int, ...], dict[tuple[int, ...], float]] = defaultdict(
        lambda: defaultdict(float)
    )

    def add(a: tuple[int, ...], b: tuple[int, ...]) -> None:
        if a != b:
            graph[a][b] += 1.0
            graph[b][a] += 1.0

    for face in projection.faces:
        for i, j in combinations(face.endpoints, 2):
            add(projection.endpoints[i].purview, projection.endpoints[j].purview)
    for node in projection.nodes:
        add(
            projection.endpoints[2 * node.id].purview,
            projection.endpoints[2 * node.id + 1].purview,
        )
    return graph


def _reorder_rings(
    rings: Rings,
    graph: dict[tuple[int, ...], dict[tuple[int, ...], float]],
) -> Rings:
    """Reorder the subsets on each circle so that connected ones have similar angles.

    In each of several rounds, a subset is given the mean angle of those it is connected
    to. The subsets of each circle are then spread evenly, in the order of these angles.
    This makes the lines shorter, but does not minimize the number of crossings. The
    result does not depend on chance.
    """
    rings = {size: list(members) for size, members in rings.items()}
    angles = _ring_angles(rings)
    for _ in range(_N_ANGULAR_SWEEPS):
        for size in sorted(rings):
            members = rings[size]
            if len(members) < 2:
                continue
            targets: dict[tuple[int, ...], float] = {}
            for s in sorted(members):
                weighted = [
                    (angles[t], w) for t, w in graph.get(s, {}).items() if t in angles
                ]
                mean = _circular_mean(weighted) if weighted else None
                targets[s] = angles[s] if mean is None else mean
                angles[s] = targets[s]
            members = sorted(members, key=lambda s: (targets[s], s))
            rings[size] = members
            for k, s in enumerate(members):
                angles[s] = 2 * math.pi * k / len(members)
    return rings


def _anchored_offsets(ids, base_xy, mechanism_pos, projection, jitter):
    """Return how far to move causes or effects that share a position, in x and y.

    Each is moved by ``jitter`` toward the mechanism of its distinction. Those whose
    mechanism is at the same x and y, or in the same direction as that of another, are
    spread evenly around the common position instead. No two therefore end in the same
    place.
    """
    bx, by = base_xy
    direction: dict[int, float | None] = {}
    for eid in ids:
        mx, my, _ = mechanism_pos[projection.endpoints[eid].distinction_id]
        dx, dy = mx - bx, my - by
        norm = math.hypot(dx, dy)
        direction[eid] = math.atan2(dy, dx) if norm > _ANCHOR_EPS else None
    # Group by quantized angle; a unique angle keeps its mechanism direction,
    # while ties (and the directionless degenerate ones) are spread evenly.
    by_angle: dict[float | None, list[int]] = defaultdict(list)
    for eid in sorted(ids):
        angle = direction[eid]
        key = None if angle is None else round(angle / _ANCHOR_ANGLE_GRID)
        by_angle[key].append(eid)
    offsets: dict[int, tuple[float, float]] = {}
    for key, group in by_angle.items():
        angle = direction[group[0]] if key is not None else None
        if angle is not None and len(group) == 1:
            offsets[group[0]] = (jitter * math.cos(angle), jitter * math.sin(angle))
        else:
            for point, eid in zip(
                _polygon_points(len(group), jitter, 0.0), group, strict=True
            ):
                offsets[eid] = (point[0], point[1])
    return offsets


def _endpoint_positions(
    projection: CESProjection,
    geometry: HypergraphGeometry,
    base: dict[tuple[int, ...], Point] | None = None,
    mechanism_pos: dict[int, Point] | None = None,
) -> dict[int, Point]:
    """Return the position of each cause and effect, close to that of its purview.

    Causes are moved toward −x and effects toward +x by ``direction_offset``. Those that
    still share a position are moved apart by ``purview_jitter``, as
    ``endpoint_placement`` says. Their height does not change.
    """
    check_choice("endpoint_placement", geometry.endpoint_placement, ENDPOINT_PLACEMENTS)
    if base is None:
        base = _shell_positions((e.purview for e in projection.endpoints), geometry)
    if mechanism_pos is None and geometry.endpoint_placement == "mechanism_anchored":
        mechanism_pos = _mechanism_positions(projection, geometry)
    groups: dict[tuple[tuple[int, ...], str], list[int]] = defaultdict(list)
    for e in projection.endpoints:
        groups[(e.purview, e.direction)].append(e.id)
    positions: dict[int, Point] = {}
    for (purview, direction), ids in groups.items():
        bx, by, bz = base[purview]
        bx += (
            geometry.direction_offset
            if direction == "effect"
            else -geometry.direction_offset
        )
        jitter = geometry.purview_jitter if len(ids) > 1 else 0.0
        if geometry.endpoint_placement == "mechanism_anchored" and jitter:
            offsets = _anchored_offsets(ids, (bx, by), mechanism_pos, projection, jitter)
            for eid in ids:
                ox, oy = offsets[eid]
                positions[eid] = (bx + ox, by + oy, bz)
        else:
            polygon = _polygon_points(len(ids), jitter, 0.0)
            for eid, (ox, oy, _) in zip(sorted(ids), polygon, strict=True):
                positions[eid] = (bx + ox, by + oy, bz)
    return positions


def _mechanism_positions(
    projection: CESProjection,
    geometry: HypergraphGeometry,
    base: dict[tuple[int, ...], Point] | None = None,
) -> dict[int, Point]:
    """Return the position of each mechanism, on the circle for its size."""
    if base is None:
        base = _shell_positions((n.mechanism for n in projection.nodes), geometry)
    return {n.id: base[n.mechanism] for n in projection.nodes}


def _positions_3d(
    projection: CESProjection,
    geometry: HypergraphGeometry,
    layout: str = "barycentric",
) -> tuple[dict[int, Point], dict[int, Point]]:
    """Return the positions of causes and effects, and of mechanisms, in a given layout.

    ``"sorted"`` orders each circle by unit index. ``"barycentric"`` orders purviews so
    that connected ones have similar angles, and mechanisms by the mean angle of their
    purviews.
    """
    check_choice("layout", layout, LAYOUTS)
    if layout == "embedding":
        from pyphi.visualize.render.embedding import embedding_positions

        return embedding_positions(projection, geometry)
    purview_rings = _rings(e.purview for e in projection.endpoints)
    mechanism_rings = _rings(n.mechanism for n in projection.nodes)
    if layout == "barycentric":
        purview_rings = _reorder_rings(purview_rings, _subset_graph(projection))
        purview_angles = _ring_angles(purview_rings)
        targets: dict[tuple[int, ...], float] = {}
        for node in projection.nodes:
            weighted = [
                (purview_angles[projection.endpoints[eid].purview], 1.0)
                for eid in (2 * node.id, 2 * node.id + 1)
                if projection.endpoints[eid].purview in purview_angles
            ]
            mean = _circular_mean(weighted) if weighted else None
            if mean is not None:
                targets[node.mechanism] = mean
        mechanism_rings = {
            size: sorted(members, key=lambda s: (targets.get(s, 0.0), s))
            for size, members in mechanism_rings.items()
        }
    mechanism_pos = _mechanism_positions(
        projection, geometry, base=_positions_from_rings(mechanism_rings, geometry)
    )
    endpoint_pos = _endpoint_positions(
        projection,
        geometry,
        base=_positions_from_rings(purview_rings, geometry),
        mechanism_pos=mechanism_pos,
    )
    return endpoint_pos, mechanism_pos
