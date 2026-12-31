"""The matrix view: how strongly each pair of distinctions is related."""

import pytest

import pyphi
from pyphi import examples
from pyphi.visualize import plot_ces
from test.conftest import IIT_4_CONFIG
from test.visualize.structures import chosen_structure
from test.visualize.structures import example_structure
from test.visualize.structures import pair_sums_by_definition


def cells(fig):
    """Return the value drawn for each pair of names."""
    (heatmap,) = fig.data
    return {
        (row, column): value
        for row, values in zip(heatmap.y, heatmap.z, strict=True)
        for column, value in zip(heatmap.x, values, strict=True)
    }


@pytest.mark.parametrize("limit", [None, 0, 1, 10])
@pytest.mark.parametrize("relations", ["ANALYTICAL", "CONCRETE"])
def test_each_cell_covers_every_relation_of_the_pair(relations, limit):
    ces = example_structure("iit4_2023_fig1a", relations)
    fig = plot_ces(ces, view="matrix", max_relations=limit)
    # Small mechanisms come first, and those of one size are in the order of their units,
    # whatever their state.
    names = ("a", "B", "aB", "aC", "BC", "aBC")
    assert fig.data[0].x == fig.data[0].y == names
    # The distinctions of this structure are in the same order.
    sums = pair_sums_by_definition(ces)
    expected = {
        (a, b): sums[i, j] for i, a in enumerate(names) for j, b in enumerate(names)
    }
    assert cells(fig) == pytest.approx(expected, rel=1e-12)
    assert fig.layout.title.text.startswith("6 distinctions, 45 relations<br>")


def test_colors_start_at_zero():
    ces = example_structure("iit4_2023_fig1a")
    (heatmap,) = plot_ces(ces, view="matrix").data
    assert (heatmap.zmin, heatmap.zmax) == (0, heatmap.z.max())
    # Without relations, all cells have the color of 0.
    alone = chosen_structure([((0,), 0.5, {0: 1}, {1: 1}), ((1,), 0.5, {2: 1}, {3: 1})])
    (heatmap,) = plot_ces(alone, view="matrix").data
    assert not heatmap.z.any()
    assert (heatmap.zmin, heatmap.zmax) == (0, 1)


def test_long_names_of_columns_are_turned_away_from_the_color_bar():
    substrate = examples.iit4_2023_fig1a_substrate()
    names = ("prefrontal cortex", "inferior parietal lobule", "thalamus")
    long = pyphi.Substrate(substrate.tpm, substrate.cm, unit_labels=names)
    angles = []
    for network in (long, substrate):
        with IIT_4_CONFIG:
            ces = pyphi.System(network, (0, 1, 1)).ces()
        angles.append(plot_ces(ces, view="matrix").layout.xaxis.tickangle)
    assert angles == [-45, None]


def test_distinctions_with_the_same_name_have_their_own_cells():
    xor = examples.xor_substrate()
    substrate = pyphi.Substrate(xor.tpm, xor.cm, unit_labels=("AB", "A", "BA"))
    with IIT_4_CONFIG:
        ces = pyphi.System(substrate, (0, 0, 0)).ces()
    # Without a separator, the units AB and A are written like the units A and BA.
    with pyphi.config.override(label_separator=""):
        fig = plot_ces(ces, view="matrix")
    assert fig.data[0].x == ("aba", "abba", "aba (2)", "ababa")
    assert len(cells(fig)) == 16
