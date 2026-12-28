"""The figures of results show the values of the results.

Each test reads a figure as its viewer does and compares it with the result: which value
is at which place, under which name.
"""

from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import examples
from pyphi.sweeps import SweepResult
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG

pytest.importorskip("plotly")


def marks(fig):
    """The value of each mark of a figure, by the names of its series and position.

    Bars of one series at the same position are drawn end to end, so what the figure
    shows there is their sum.
    """
    shown = defaultdict(float)
    for trace in fig.data:
        if trace.type == "heatmap":
            for name, row in zip(trace.y, np.asarray(trace.z), strict=True):
                for position, value in zip(trace.x, row, strict=True):
                    if not np.isnan(value):
                        shown[name, position] = value
        else:
            for position, value in zip(trace.x, trace.y, strict=True):
                if trace.type == "bar":
                    shown[trace.name, position] += value
                else:
                    shown[trace.name, position] = value
    return dict(shown)


# ---- sweeps ----


def sweep_table(
    substrates=("a", "b"), subsets=((0, 1), (0, 1, 2)), states=((1, 0), (0, 1))
):
    """A sweep whose rows all have different values of φₛ."""
    df = pd.DataFrame(
        [
            {"substrate": a, "formalism": "IIT_4_0_2023", "subset": b, "state": c}
            for a in substrates
            for b in subsets
            for c in states
        ]
    )
    df["phi"] = 1.5 ** np.arange(len(df))
    df["system_phi_symbol"] = "φₛ"
    return SweepResult(df=df, results=[None] * len(df), skipped=[])


@pytest.mark.parametrize("x", [None, "substrate", "formalism", "subset", "state"])
@pytest.mark.parametrize("color", [None, "substrate", "subset", "state"])
def test_every_row_of_a_sweep_is_one_mark(x, color):
    sweep = sweep_table()
    expected = {
        frozenset({a, ",".join(map(str, b)), "".join(map(str, c))}): phi
        for a, b, c, phi in zip(
            *(sweep.df[column] for column in ("substrate", "subset", "state", "phi")),
            strict=True,
        )
    }
    shown = {
        frozenset(" | ".join(names).split(" | ")) - {"IIT_4_0_2023"}: value
        for names, value in marks(sweep.plot(x=x, color=color)).items()
    }
    assert shown == pytest.approx(expected)


@pytest.mark.parametrize("x", [None, "substrate", "state"])
def test_heatmap_of_a_sweep(x):
    sweep = sweep_table(subsets=[(0, 1)], substrates=("b", "a", "c"))
    fig = sweep.plot(x=x)
    assert [trace.type for trace in fig.data] == ["heatmap"]
    names = [
        (row.substrate, "".join(map(str, row.state))) for row in sweep.df.itertuples()
    ]
    if x == "substrate":
        names = [pair[::-1] for pair in names]
    assert marks(fig) == pytest.approx(dict(zip(names, sweep.df["phi"], strict=True)))


def test_a_state_given_several_times_is_drawn_once():
    substrate = examples.iit4_2023_fig1a_substrate()
    states = [(1, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0)]
    with IIT_4_CONFIG:
        sweep = pyphi.sweep(substrate, states=states, subsets=("A", "B"))
    phi = dict(zip(["100", "100", "010", "100"], sweep.df["phi"], strict=True))
    assert {x: y for (_, x), y in marks(sweep.plot()).items()} == pytest.approx(phi)


def test_sweep_over_a_parameter_has_a_numeric_axis():
    values = (0.5, 0.1, 2.0)
    sweep = sweep_table(substrates=values, subsets=[(0, 1)])
    fig = sweep.plot(color="state")
    assert fig.layout.xaxis.type != "category"
    for trace, state in zip(fig.data, [(1, 0), (0, 1)], strict=True):
        rows = sweep.df[sweep.df["state"] == state].sort_values("substrate")
        assert trace.mode == "lines+markers"
        assert list(trace.x) == sorted(values) == list(rows["substrate"])
        assert list(trace.y) == list(rows["phi"])
    # The parameter is the horizontal axis of the heatmap too.
    (heatmap,) = sweep.plot().data
    assert list(heatmap.x) == sorted(values)
    # Substrates given as a list are numbered. The numbers are names, not values.
    fig = sweep_table(substrates=(0, 1, 2), subsets=[(0, 1)], states=[(1, 0)]).plot()
    assert fig.layout.xaxis.type == "category"
    assert [trace.type for trace in fig.data] == ["bar"]


def test_sweep_with_a_result_on_the_horizontal_axis_has_a_point_for_each_row():
    sweep = sweep_table()
    sweep.df["big_phi"] = [3.0] * len(sweep.df)
    fig = sweep.plot(x="big_phi", color="substrate")
    assert {trace.mode for trace in fig.data} == {"markers"}
    points = [y for trace in fig.data for y in trace.y]
    assert sorted(points) == list(sweep.df["phi"])
    assert "a | 0,1 | 10" in fig.data[0].hovertext


def test_sweep_names_units_and_the_quantity_as_the_cards_do():
    substrate = examples.iit4_2023_fig1a_substrate()
    states = [(1, 0, 0), (0, 1, 0)]
    subsets = [("A", "B"), ("A", "B", "C")]
    with IIT_4_CONFIG:
        sweep = pyphi.sweep(substrate, states=states, subsets=subsets)
        both = pyphi.sweep(
            substrate, states=states, formalisms=["IIT_3_0", "IIT_4_0_2023"]
        )
    with IIT_3_CONFIG:
        three = pyphi.sweep(substrate, states=states)
    fig = sweep.plot(color="subset")
    assert [trace.name for trace in fig.data] == ["AB", "ABC"]
    assert fig.layout.yaxis.title.text == "φ<sub>s</sub>"
    assert three.plot().layout.yaxis.title.text == "Φ"
    assert both.plot().data[0].colorbar.title.text == "φ<sub>s</sub> or Φ"


def test_sweep_says_how_many_combinations_are_unreachable():
    states = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    with IIT_4_CONFIG:
        sweep = pyphi.sweep(
            examples.basic_substrate(), states=states, on_unreachable="skip"
        )
    fig = sweep.plot()
    assert len(sweep.df) == len(fig.data[0].x) == 2
    assert fig.layout.title.text == "Sweep: φ<sub>s</sub> (1 unreachable, not shown)"


def test_sweep_without_results_or_with_a_wrong_column():
    sweep = sweep_table()
    empty = SweepResult(df=sweep.df.iloc[:0], results=[], skipped=[])
    (note,) = empty.plot().layout.annotations
    assert note.text == "The sweep has no results"
    for option in ("x", "y", "color"):
        with pytest.raises(ValueError, match="unknown column 'bogus'"):
            sweep.plot(**{option: "bogus"})
    with pytest.raises(ValueError, match="state are numbers"):
        sweep.plot(y="state")


# ---- trajectories ----

STATES = [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 0, 0)]


@pytest.fixture(scope="module")
def trajectory():
    """Six time steps of a named substrate. Two of the five states are unreachable."""
    basic = examples.basic_substrate()
    substrate = pyphi.Substrate(basic.tpm, basic.cm, unit_labels=("Ret", "V1", "MT"))
    with IIT_4_CONFIG:
        return pyphi.analyze_trajectory(substrate, STATES, on_unreachable="skip")


def test_trajectory_shows_values_and_unreachable_steps(trajectory):
    fig = trajectory.plot(y=["phi", "normalized_phi"])
    values, normalized, unreachable = fig.data[:3]
    for trace, column in ((values, "phi"), (normalized, "normalized_phi")):
        assert list(trace.x) == list(range(6))
        np.testing.assert_array_equal(trace.y, trajectory.df[column].astype(float))
    assert values.name == "φ<sub>s</sub>"
    assert unreachable.name == "unreachable"
    assert [STATES[t] for t in unreachable.x] == list(trajectory.skipped)
    assert (
        fig.layout.title.text
        == "Trajectory: 6 time steps, 5 distinct states (2 unreachable)"
    )


def test_trajectory_shows_the_state_of_each_unit(trajectory):
    raster = trajectory.plot().data[-1]
    np.testing.assert_array_equal(np.asarray(raster.z).T, STATES)
    assert raster.y == ("Ret", "V1", "MT")
    assert trajectory.plot().layout.yaxis2.autorange == "reversed"
    assert trajectory.plot(unit_labels="ABC").data[-1].y == ("A", "B", "C")
    assert "heatmap" not in {t.type for t in trajectory.plot(show_states=False).data}


def drawn_color(heatmap, value):
    """The color of a value. A heatmap without limits takes them from its data."""
    z = np.asarray(heatmap.z)
    low = z.min() if heatmap.zmin is None else heatmap.zmin
    high = z.max() if heatmap.zmax is None else heatmap.zmax
    position = (value - low) / (high - low) if high > low else 0.5
    return [color for start, color in heatmap.colorscale if start <= position][-1]


def test_a_state_has_the_same_color_in_every_trajectory():
    substrate = examples.iit4_2023_fig1a_substrate()
    with IIT_4_CONFIG:
        off, on, both = (
            pyphi.analyze_trajectory(substrate, states).plot().data[-1]
            for states in ([(0, 0, 0)] * 2, [(1, 1, 1)] * 2, [(0, 0, 0), (1, 1, 1)])
        )
    assert drawn_color(off, 0) == drawn_color(both, 0)
    assert drawn_color(on, 1) == drawn_color(both, 1)
    assert drawn_color(both, 0) != drawn_color(both, 1)


def test_the_system_value_of_iit_3_is_called_big_phi_in_a_trajectory():
    with IIT_3_CONFIG:
        analysis = pyphi.analyze_trajectory(
            examples.iit4_2023_fig1a_substrate(), [(1, 0, 0), (0, 1, 1)]
        )
    assert analysis.plot().layout.yaxis.title.text == "Φ"


def test_a_plot_with_two_panels_refuses_an_existing_figure(trajectory):
    go = pytest.importorskip("plotly.graph_objects")
    with pytest.raises(ValueError, match="2 panels"):
        trajectory.plot(fig=go.Figure())
    fig = go.Figure()
    assert trajectory.plot(fig=fig, show_states=False) is fig
