"""The scatter view: which distinctions consist of similar units."""

import math
from dataclasses import replace

import numpy as np
import pytest

from pyphi.visualize import Theme
from pyphi.visualize import plot_ces
from pyphi.visualize import project_ces
from pyphi.visualize.render.scatter import render_scatter
from test.relations.oracle import Oracle
from test.visualize.structures import chosen_structure
from test.visualize.structures import example_structure
from test.visualize.structures import pair_sums_by_definition
from test.visualize.structures import random_structure

GROUPS = {
    # Whether the units of the purviews include, and are included in, those of another
    # distinction.
    (True, False): "contain another's",
    (False, True): "contained in another's",
    (True, True): "both",
    (False, False): "no inclusion",
}


def read(fig):
    """Return the group, the symbol and the position of each name.

    The legend says which color a group has.
    """
    points, *legend = fig.data
    assert all(entry.showlegend and entry.x == (None,) for entry in legend)
    groups = {entry.marker.color: entry.name for entry in legend}
    assert len(groups) == len(legend)
    marker = points.marker
    return {
        name: (groups[color], symbol, position)
        for name, color, symbol, *position in zip(
            points.text, marker.color, marker.symbol, points.x, points.y, strict=True
        )
    }


@pytest.mark.parametrize("name", ["iit4_2023_fig1a", "xor", "grid3", *range(12)])
def test_groups_and_symbols_are_those_of_the_definition(name):
    make = random_structure if isinstance(name, int) else example_structure
    ces = make(name)
    sums = pair_sums_by_definition(ces)
    np.fill_diagonal(sums, 0)
    units = [{*d.cause.purview, *d.effect.purview} for d in ces.distinctions]
    expected = {
        node.label: (
            GROUPS[any(v < u for v in units), any(u < v for v in units)],
            "circle" if related else "diamond-open",
        )
        for node, u, related in zip(
            project_ces(ces).nodes, units, sums.any(axis=1), strict=True
        )
    }
    for limit in (None, 0):
        fig = plot_ces(ces, view="scatter", max_relations=limit)
        assert {
            n: (group, sign) for n, (group, sign, _) in read(fig).items()
        } == expected
        # The figure explains only what occurs in it.
        groups, signs = map(set, zip(*expected.values(), strict=True))
        assert {trace.name for trace in fig.data[1:]} == groups
        explained = "◇ not related to another." in fig.layout.title.text
        assert explained == ("diamond-open" in signs)


def test_every_group_can_occur():
    purviews = [{0: 1, 1: 1}, {0: 1, 1: 1, 2: 1}, {0: 1}, {3: 1}]
    ces = chosen_structure([((i,), 0.6, p, p) for i, p in enumerate(purviews)])
    found = {
        name: item[:2] for name, item in read(plot_ces(ces, view="scatter")).items()
    }
    assert found == {
        "n0": ("both", "circle"),
        "n1": ("contain another's", "circle"),
        "n2": ("contained in another's", "circle"),
        "n3": ("no inclusion", "diamond-open"),
    }


def test_positions_are_principal_components_of_the_units():
    ces = example_structure("iit4_2023_fig1a")
    fig = plot_ces(ces, view="scatter")
    found = read(fig)
    shown = np.array([found[n.label][2] for n in project_ces(ces).nodes])
    units = np.array(
        [
            [unit in part for part in parts for unit in range(3)]
            for parts in (
                (d.mechanism, d.cause.purview, d.effect.purview)
                for d in ces.distinctions
            )
        ],
        dtype=float,
    )
    units -= units.mean(axis=0)
    # Eigenvectors of the covariance, from the smallest eigenvalue to the largest.
    _, vectors = np.linalg.eigh(units.T @ units)
    components = units @ vectors[:, [-1, -2]]
    assert np.abs(shown) == pytest.approx(np.abs(components), abs=1e-9)
    # Distances can be compared in all directions.
    assert fig.layout.yaxis.scaleanchor == "x"


def test_distinctions_at_the_same_position_are_moved_apart():
    # The first two components of two of its distinctions are equal.
    ces = example_structure("grid3")
    positions = [np.array(p) for *_, p in read(plot_ces(ces, view="scatter")).values()]
    width = max(np.ptp(positions, axis=0))
    distances = [math.dist(a, b) for i, a in enumerate(positions) for b in positions[:i]]
    assert min(distances) > 0.01 * width


def test_sizes_and_colors_show_quantities():
    ces = example_structure("iit4_2023_fig1a")
    names = [node.label for node in project_ces(ces).nodes]
    phi = [float(phi) for phi in ces.distinctions.phis]
    sums = [float(total) for total in Oracle(ces.distinctions).sum_phi_by_distinction()]
    (points,) = plot_ces(ces, view="scatter", color_by="phi").data
    marker = points.marker
    assert dict(zip(points.text, marker.color, strict=True)) == pytest.approx(
        dict(zip(names, phi, strict=True))
    )
    assert (marker.cmin, marker.cmax, marker.opacity) == (0, max(phi), 1)
    assert marker.colorbar.title.text == "φ<sub>d</sub>"
    low, high = Theme().node_size_range
    sizes = [low + (high - low) * value / max(sums) for value in sums]
    assert dict(zip(points.text, marker.size, strict=True)) == pytest.approx(
        dict(zip(names, sizes, strict=True))
    )
    # Small markers are drawn over large ones.
    assert list(marker.size) == sorted(marker.size, reverse=True)


def test_a_sum_too_large_for_a_number_has_the_largest_marker():
    projection = project_ces(example_structure("xor"))
    first, *others = projection.nodes
    nodes = (replace(first, sum_phi_relations=math.inf), *others)
    points = render_scatter(replace(projection, nodes=nodes), Theme()).data[0]
    sizes = dict(zip(points.text, points.marker.size, strict=True))
    largest = Theme().node_size_range[1]
    assert sizes.pop(first.label) == largest > max(sizes.values())
