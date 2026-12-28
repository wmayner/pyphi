"""The lattice view: which distinctions include which others.

Most tests read the picture back: the positions of the names, and the pairs of names that
are connected by a line.
"""

import math
from dataclasses import replace
from itertools import combinations

import plotly.graph_objects as go
import pytest

import pyphi
from pyphi.labels import UnitLabels
from pyphi.visualize import Theme
from pyphi.visualize import plot_ces
from pyphi.visualize import project_ces
from pyphi.visualize.render.lattice import render_lattice
from test.relations.oracle import Oracle
from test.visualize.structures import chosen_structure
from test.visualize.structures import example_structure
from test.visualize.structures import random_structure

SIZES = Theme().node_size_range


def read(fig):
    """Return the position of each name, and the pairs of names joined by a line."""
    lines, markers = fig.data
    points = list(zip(markers.x, markers.y, strict=True))
    names = dict(zip(points, markers.text, strict=True))
    # Each distinction has a name and a place of its own.
    assert len(names) == len(set(markers.text)) == len(points)
    ends = list(zip(lines.x, lines.y, strict=True))
    assert all(gap == (None, None) for gap in ends[2::3])
    pairs = [(names[a], names[b]) for a, b in zip(ends[::3], ends[1::3], strict=True)]
    assert len(set(pairs)) == len(pairs)
    return {name: point for point, name in names.items()}, set(pairs)


def inclusions(ces, order):
    """Return the pairs of distinctions in which the first directly includes the second,
    the highest number of steps from each down to one that includes none, and the number
    of units of each."""
    units = [
        set(d.mechanism)
        if order == "mechanism"
        else {*d.cause.purview, *d.effect.purview}
        for d in ces.distinctions
    ]
    n = range(len(units))
    below = {(a, b) for a in n for b in n if units[b] < units[a]}
    direct = {
        (a, b)
        for a, b in below
        if not any((a, c) in below and (c, b) in below for c in n)
    }

    def steps(a):
        return max((1 + steps(b) for c, b in direct if c == a), default=0)

    return direct, [steps(a) for a in n], [len(u) for u in units]


@pytest.mark.parametrize("layout", ["barycentric", "sorted"])
@pytest.mark.parametrize("order", ["mechanism", "purview_union"])
@pytest.mark.parametrize("name", ["iit4_2023_fig1a", "xor", "grid3", *range(8)])
def test_lines_and_heights_show_inclusion(name, order, layout):
    make = random_structure if isinstance(name, int) else example_structure
    ces = make(name)
    names = [node.label for node in project_ces(ces).nodes]
    direct, steps, sizes = inclusions(ces, order)
    for rank, heights in (("chain", steps), ("size", sizes)):
        fig = plot_ces(ces, order=order, layout=layout, rank=rank)
        positions, pairs = read(fig)
        assert pairs == {(names[a], names[b]) for a, b in direct}
        assert {name: y for name, (_, y) in positions.items()} == dict(
            zip(names, heights, strict=True)
        )
        # Only heights that occur are marked.
        assert list(fig.layout.yaxis.tickvals) == sorted(set(heights))


def test_the_text_says_what_the_lines_and_the_height_show():
    ces = example_structure("iit4_2023_fig1a")
    text = {
        ("mechanism", "chain"): ("a mechanism to those", "level of inclusion"),
        ("mechanism", "size"): ("a mechanism to those", "units in the mechanism"),
        ("purview_union", "chain"): ("purviews to those", "level of inclusion"),
        ("purview_union", "size"): ("purviews to those", "units in the purviews"),
    }
    for (order, rank), (lines, height) in text.items():
        layout = plot_ces(ces, order=order, rank=rank).layout
        assert layout.title.text.startswith("6 distinctions, 45 relations<br>")
        # The purviews of this structure don't include each other.
        assert (lines in layout.title.text) == bool(inclusions(ces, order)[0])
        assert layout.yaxis.title.text == height


def test_connected_distinctions_are_near_each_other():
    # Mechanism (0, 3) includes (3,), and (1, 2) includes (2,): in the order of their
    # units, the two lines cross.
    mechanisms = ((2,), (3,), (0, 3), (1, 2))
    ces = chosen_structure([(m, 0.5, {0: 1}, {0: 1}) for m in mechanisms])

    def crossings(layout):
        positions, pairs = read(plot_ces(ces, layout=layout))
        across = [(positions[a][0], positions[b][0]) for a, b in pairs]
        return sum((a - c) * (b - d) < 0 for (a, b), (c, d) in combinations(across, 2))

    assert crossings("sorted") == 1
    assert crossings("barycentric") == 0


def test_the_sorted_layout_follows_the_order_of_the_units():
    # In state (0, 1, 1), only A is OFF, and still comes first.
    positions, _ = read(plot_ces(example_structure("iit4_2023_fig1a"), layout="sorted"))
    from_left = sorted(positions, key=lambda name: positions[name])
    assert [name for name in from_left if len(name) == 1] == ["a", "B"]
    assert [name for name in from_left if len(name) == 2] == ["aB", "aC", "BC"]


def test_sizes_and_colors_start_at_zero():
    ces = example_structure("iit4_2023_fig1a")
    phi = [float(phi) for phi in ces.distinctions.phis]
    sums = [float(total) for total in Oracle(ces.distinctions).sum_phi_by_distinction()]
    low, high = SIZES
    for size_by, sizes, color_by, colors, title in (
        ("sum_phi_relations", sums, "phi", phi, "φ<sub>d</sub>"),
        ("phi", phi, "sum_phi_relations", sums, "Σφ<sub>r</sub>"),
    ):
        marker = plot_ces(ces, size_by=size_by, color_by=color_by).data[1].marker
        assert list(marker.size) == pytest.approx(
            [low + (high - low) * value / max(sizes) for value in sizes]
        )
        assert list(marker.color) == pytest.approx(colors)
        assert (marker.cmin, marker.cmax) == (0, pytest.approx(max(colors)))
        assert marker.colorbar.title.text == title
        # Otherwise Plotly makes markers of different sizes paler than the color bar.
        assert marker.opacity == 1
    fig = plot_ces(ces, size_by=None)
    assert set(fig.data[1].marker.size) == {sum(SIZES) / 2}
    assert "Size" not in fig.layout.title.text


def test_a_sum_too_large_for_a_number_has_the_largest_marker():
    projection = project_ces(example_structure("iit4_2023_fig1a"))
    first, *others = projection.nodes
    nodes = (replace(first, sum_phi_relations=math.inf), *others)
    fig = render_lattice(replace(projection, nodes=nodes), Theme())
    largest, *sizes = fig.data[1].marker.size
    assert largest == SIZES[1]
    assert max(sizes) == pytest.approx(SIZES[1] - 0.1 * (SIZES[1] - SIZES[0]))


@pytest.mark.parametrize("n_names", [1, 3, 8])
def test_long_names_fit_into_the_figure(n_names):
    names = tuple(f"left temporal area {i}" for i in range(8))
    labels = UnitLabels(names, tuple(range(8)))
    ces = chosen_structure([((i,), 0.5, {0: 1}, {0: 1}) for i in range(n_names)])
    fig = plot_ces(ces, unit_labels=labels)
    low, high = fig.layout.xaxis.range
    # The default figure is 700 pixels wide, and the color bar takes about 100 of them.
    pixels = (700 - 60 - 40 - 100) / (high - low)
    for x, name in zip(fig.data[1].x, fig.data[1].text, strict=True):
        room = pixels * min(x - low, high - x)
        assert room + 40 > len(name) * 6 / 2


def test_a_given_figure_keeps_the_range_of_its_axes():
    ces = example_structure("iit4_2023_fig1a")
    given = go.Figure().update_xaxes(range=[-20, 20])
    assert plot_ces(ces, fig=given) is given
    assert given.layout.xaxis.range == (-20, 20)
    assert len(given.data) == 2


def test_pointing_at_a_distinction_shows_its_causes_and_effects():
    ces = example_structure("iit4_2023_fig1a")
    with pyphi.config.override(label_separator="|"):
        shown = plot_ces(ces).data[1].hovertext
    whole = ces.distinctions[-1]
    sums = Oracle(ces.distinctions).sum_phi_by_distinction()
    # Units are in upper case if they are ON: those of the mechanism in its state, and
    # those of the purviews in the state that it specifies.
    for side in (whole.cause, whole.effect):
        assert [(u.index, u.state) for u in side.purview_units] == [(0, 1), (1, 0)]
    assert shown[-1].split("<br>") == [
        "<b>a|B|C</b>",
        "state of mechanism: (0, 1, 1)",
        f"φ<sub>d</sub> = {whole.phi:.4g}",
        f"cause: A|b (φ = {whole.cause.phi:.4g})",
        f"effect: A|b (φ = {whole.effect.phi:.4g})",
        f"Σφ<sub>r</sub> = {float(sums[-1]):.4g}",
    ]
