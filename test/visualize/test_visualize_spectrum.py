"""The spectrum view: Σφ_r of the relations of each degree."""

import pytest

from pyphi.visualize import plot_ces
from test.relations.oracle import Oracle
from test.relations.oracle import mechanisms
from test.visualize.structures import chosen_structure
from test.visualize.structures import example_structure


@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("relations", ["ANALYTICAL", "CONCRETE"])
def test_each_bar_covers_every_relation_of_the_degree(relations, limit):
    ces = example_structure("iit4_2023_fig1a", relations)
    fig = plot_ces(ces, view="spectrum", max_relations=limit)
    (bars,) = fig.data
    oracle = Oracle(ces.distinctions)
    degrees = sorted({len(members) for members in oracle.relations})
    assert list(bars.x) == degrees == [1, 2, 3, 4, 5]
    sums = [float(oracle.sum_phi_of_degree(degree)) for degree in degrees]
    assert list(bars.y) == pytest.approx(sums, rel=1e-12)
    numbers = [oracle.num_relations_of_degree(degree) for degree in degrees]
    names = [f"{n} relation{'s' if n > 1 else ''}" for n in numbers]
    assert list(bars.text) == list(bars.customdata) == names
    assert fig.layout.title.text == "6 distinctions, 45 relations"


def test_many_bars_have_their_numbers_only_when_pointed_at():
    # Ten distinctions with the same purviews: a relation for each set of them.
    ces = chosen_structure([(m, 0.5, {0: 1}, {0: 1}) for m in mechanisms(10)])
    fig = plot_ces(ces, view="spectrum")
    (bars,) = fig.data
    assert bars.text is None
    assert bars.customdata[4] == "252 relations"
    assert list(bars.x) == list(range(1, 11))


def test_a_structure_without_relations_says_so():
    ces = chosen_structure([((0,), 0.5, {0: 1}, {1: 1})])
    fig = plot_ces(ces, view="spectrum")
    assert fig.layout.annotations[0].text == "No relations"
    assert fig.layout.title.text == "1 distinction"
