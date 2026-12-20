"""Pure 3-D layout and geometry for the hypergraph view (no plotting imports)."""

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
    """Plot-space layout knobs for the hypergraph view.

    ``z_spacing`` stacks the size shells vertically, so height encodes
    subset size; set it to 0 for a flat (planar) arrangement. The
    ``embed_*_weight`` fields weight the purview, mechanism, and direction
    blocks of the global-embedding layout; purview dominates by default.
    ``embed_planar`` flattens that layout to two dimensions (``z = 0``),
    mirroring the planar scatter view.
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
    """Raise unless ``star_min_degree`` is 2, 3, 4 or None (the default)."""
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
    """``n`` points evenly spaced on a circle of ``radius`` at height ``z``."""
    return [
        (
            radius * math.cos(2 * math.pi * k / n),
            radius * math.sin(2 * math.pi * k / n),
            z,
        )
        for k in range(n)
    ]


def _rings(subsets: Iterable[tuple[int, ...]]) -> Rings:
    """Group unique subsets into size rings, members in sorted order."""
    by_size: Rings = defaultdict(list)
    for s in sorted(set(subsets)):
        by_size[len(s)].append(s)
    return dict(by_size)


def _positions_from_rings(
    rings: Rings, geometry: HypergraphGeometry
) -> dict[tuple[int, ...], Point]:
    """Place each subset on the shell for its size, in ring order.

    Subsets of size k share a circular shell whose radius grows linearly
    with k up to ``max_radius``; within a shell, subsets sit on a regular
    polygon in the given ring order, and a shell with a single subset sits
    on the central axis. Shells stack in z by ``z_spacing``.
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
    """Place each unique subset on the shell for its size, sorted order."""
    return _positions_from_rings(_rings(subsets), geometry)


def _ring_angles(rings: Rings) -> dict[tuple[int, ...], float]:
    """Polygon angle of each subset on a multi-member ring."""
    angles: dict[tuple[int, ...], float] = {}
    for members in rings.values():
        if len(members) > 1:
            for k, s in enumerate(members):
                angles[s] = 2 * math.pi * k / len(members)
    return angles


def _circular_mean(weighted_angles: list[tuple[float, float]]) -> float | None:
    """Mean direction of (angle, weight) pairs; None if they cancel."""
    x = sum(w * math.cos(a) for a, w in weighted_angles)
    y = sum(w * math.sin(a) for a, w in weighted_angles)
    if math.hypot(x, y) < 1e-12:
        return None
    return math.atan2(y, x) % (2 * math.pi)


def _subset_graph(
    projection: CESProjection,
) -> dict[tuple[int, ...], dict[tuple[int, ...], float]]:
    """Weights between purview subsets connected by drawn elements.

    Relation faces and cause-effect links are the edges actually drawn
    between endpoints; each contributes weight between the (distinct)
    purview subsets of its endpoints.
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
    """Reorder each ring to put connected subsets at nearby angles.

    Repeated anchored sweeps: each member's target angle is the circular
    mean of its graph neighbors' current angles (updated sequentially in
    sorted order for determinism), then the ring is re-spread evenly in
    target order. A heuristic that shortens drawn edges; it does not minimize
    crossings.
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
    """xy offsets that nudge each endpoint toward its mechanism.

    Each endpoint moves ``jitter`` from the shell point in the direction of its
    distinction's mechanism. Endpoints whose mechanism direction is degenerate
    (mechanism coincident with the shell point in xy) or collinear with another
    member's (same quantized angle) carry no usable direction; those residual
    subgroups fall back to the even polygon spread, so the result is always
    collision-free and deterministic.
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
    """Position each endpoint near its purview's shell point.

    Cause endpoints shift -x and effect endpoints +x by ``direction_offset``.
    Endpoints sharing a purview and direction are separated by
    ``endpoint_placement``: ``"mechanism_anchored"`` nudges each toward its
    distinction's mechanism (so the dot sits on its mechanism-purview link),
    while ``"polygon"`` spreads them on a small regular polygon of radius
    ``purview_jitter``. Both keep the shell point's z.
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
    """Position each distinction's mechanism on its size shell."""
    if base is None:
        base = _shell_positions((n.mechanism for n in projection.nodes), geometry)
    return {n.id: base[n.mechanism] for n in projection.nodes}


def _positions_3d(
    projection: CESProjection,
    geometry: HypergraphGeometry,
    layout: str = "barycentric",
) -> tuple[dict[int, Point], dict[int, Point]]:
    """Endpoint and mechanism positions under the chosen layout.

    ``layout="sorted"`` orders each shell ring lexicographically.
    ``layout="barycentric"`` reorders purview rings so subsets connected
    by drawn elements sit at nearby angles, then orders each mechanism
    ring by the mean angle of its distinction's purviews.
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
