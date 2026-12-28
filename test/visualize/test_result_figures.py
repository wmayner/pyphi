"""The figures of results show the values of the results.

Each test reads a figure as its viewer does and compares it with the result: which value
is at which place, under which name.
"""

import dataclasses
import inspect
import math
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import examples
from pyphi import visualize
from pyphi.inference import CoverageReport
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro.search import EvaluationRecord
from pyphi.matching import Differentiation
from pyphi.matching import MatchingAnalysis
from pyphi.matching import Perception
from pyphi.substrate_generator import ising
from pyphi.sweeps import SweepResult
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.matching._structures import hierarchy_substrate
from test.matching._structures import triggered_perceptions
from test.matching._structures import with_concrete_relations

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


def test_trajectory_of_some_units_shows_the_states_of_all():
    substrate = examples.iit4_2023_fig1a_substrate()
    states = [(0, 1, 1), (0, 0, 0)]
    with IIT_4_CONFIG:
        trajectory = pyphi.analyze_trajectory(substrate, states, subset=("A", "B"))
    raster = trajectory.plot().data[-1]
    assert raster.y == ("A", "B", "C")
    np.testing.assert_array_equal(np.asarray(raster.z).T, states)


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


# ---- a parameter of the substrate ----

WEIGHTS = np.array([[-0.2, 0.7, 0.2], [0.7, -0.2, 0.0], [0.0, -0.8, 0.2]])
UNITS = [ising.probability] * 3


@pytest.fixture(scope="module")
def section():
    axis = pyphi.weight_axes(UNITS, WEIGHTS, [(0, 1)], temperature=0.25)
    with IIT_4_CONFIG:
        return pyphi.landscape_section(axis, (1, 0, 0), np.linspace(0.2, 1.0, 7))


def test_landscape_shows_the_table(section):
    # Two points tie, and the state is unreachable at a third.
    df = section.df.assign(effectively_tied=section.df["theta"].isin([0.2, 1.0]))
    section = dataclasses.replace(section, df=df, skipped=[1.1])
    fig = section.plot(y=["phi", "signed_phi"], show_margins=True)
    shown = {trace.name: trace for trace in fig.data}
    names = {
        "φ<sub>s</sub>": "phi",
        "signed φ<sub>s</sub>": "signed_phi",
        "partition margin": "partition_margin",
        "cause-state margin": "cause_state_margin",
        "effect-state margin": "effect_state_margin",
    }
    assert set(shown) == {*names, "effectively tied", "unreachable"}
    for name, column in names.items():
        np.testing.assert_array_equal(shown[name].x, df["theta"])
        np.testing.assert_array_equal(shown[name].y, df[column].astype(float))
        assert shown[name].yaxis == ("y2" if "margin" in name else "y")
    assert len({shown[name].line.color for name in names}) == len(names)
    # Where the two margins are equal, the cause shows through the effect.
    assert (shown["effect-state margin"].line.dash, fig.data[-1].name) == (
        "dash",
        "effect-state margin",
    )
    assert shown["effect-state margin"].marker.symbol == "circle-open"
    ties = df[df["effectively_tied"]]
    assert list(shown["effectively tied"].x) == list(ties["theta"])
    assert list(shown["effectively tied"].y) == list(ties["phi"])
    assert list(shown["unreachable"].x) == [1.1]
    # A line where the regime changes, in both panels.
    middles = [sum(pair) / 2 for pair in section.boundaries]
    assert len(middles) > 0
    assert {shape.x0 for shape in fig.layout.shapes} == set(middles)
    assert not section.plot(show_boundaries=False).layout.shapes


def test_landscape_without_margins_has_one_panel():
    axis = pyphi.weight_axes(UNITS, WEIGHTS, [(0, 1)], temperature=0.25)
    with IIT_3_CONFIG:  # which has no such margins
        section = pyphi.landscape_section(axis, (1, 0, 0), np.linspace(0.2, 1.0, 3))
    assert section.plot(show_margins=True).to_json() == section.plot().to_json()


def test_landscape_of_iit_3_shows_big_phi():
    axis = pyphi.weight_axes(UNITS, WEIGHTS, [(0, 1)], temperature=0.25)
    with IIT_3_CONFIG:
        fig = pyphi.landscape_section(axis, (1, 0, 0), [0.2, 0.6]).plot()
    assert fig.layout.yaxis.title.text == fig.data[0].name == "Φ"


def test_landscape_without_points_or_with_a_wrong_column(section):
    empty = dataclasses.replace(section, df=section.df.iloc[:0], sias=[], skipped=[0.5])
    (note,) = empty.plot().layout.annotations
    assert note.text == "The state is unreachable at every θ"
    with pytest.raises(ValueError, match="unknown column 'bogus'"):
        section.plot(y="bogus")
    with pytest.raises(ValueError, match="at least one column"):
        section.plot(y=[])


@pytest.mark.parametrize("goal", ["maximize", "minimize"])
def test_optimization_shows_every_candidate_and_the_best(goal):
    axes = pyphi.weight_axes(UNITS, WEIGHTS, [(0, 1)], temperature=0.25)
    with IIT_4_CONFIG:
        result = pyphi.optimize(
            axes, (1, 0, 0), [(0.1, 1.2)], seed=7, popsize=3, maxiter=2, goal=goal
        )
    df = result.trajectory.copy()
    # As if one candidate had made the state unreachable.
    df.loc[2, ["objective", "reachable"]] = [np.nan, False]
    fig = dataclasses.replace(result, trajectory=df).plot()
    shown = {trace.name: trace for trace in fig.data}
    known = df[df["reachable"].astype(bool)]
    assert list(shown["candidates"].x) == list(known["eval"])
    assert list(shown["candidates"].y) == list(known["objective"])
    best = (
        known["objective"].cummax()
        if goal == "maximize"
        else known["objective"].cummin()
    )
    assert list(shown["best so far"].y) == list(best)
    assert list(shown["best"].y) == [best.iloc[-1]]
    assert known.set_index("eval")["objective"][shown["best"].x[0]] == best.iloc[-1]
    assert list(shown["unreachable"].x) == [2]
    assert set(shown) - {t.name for t in result.plot(show_population=False).data} == {
        "candidates",
        "unreachable",
    }


def test_optimization_names_the_quantity():
    axes = pyphi.weight_axes(UNITS, WEIGHTS, [(0, 1)], temperature=0.25)

    def optimize(quantity):
        with IIT_4_CONFIG:
            return pyphi.optimize(
                axes,
                (1, 0, 0),
                [(0.1, 1.2)],
                quantity=quantity,
                seed=7,
                popsize=3,
                maxiter=1,
            )

    result = optimize("normalized_phi")
    assert result.plot().layout.yaxis.title.text == "normalized φ<sub>s</sub>"
    # Plotly would take "<callable>" for an HTML tag and drop it.
    function = optimize(lambda sia: float(sia.phi))
    assert function.plot().layout.yaxis.title.text == "objective"
    empty = dataclasses.replace(result, trajectory=result.trajectory.iloc[:0])
    assert empty.plot().layout.annotations


# ---- estimates from data ----


@pytest.fixture(scope="module")
def estimate():
    """A substrate with named units, estimated from a recording."""
    substrate = examples.iit4_2023_fig1a_substrate()
    recording = substrate.simulate((1, 0, 0), timesteps=60, seed=11)
    return pyphi.estimate_substrate(
        recording, regime="observational", unit_labels=("Ret", "V1", "MT")
    )


@pytest.fixture(scope="module")
def posterior(estimate):
    with IIT_4_CONFIG:
        return pyphi.phi_posterior(estimate, (1, 0, 0), n_samples=40, seed=5)


def lines_at(fig):
    """The positions of the vertical lines in a figure, by their names."""
    return {
        trace.name: [x for x in dict.fromkeys(trace.x) if x is not None]
        for trace in fig.data
        if trace.type == "scatter"
    }


def test_posterior_shows_the_distribution_of_phi(posterior):
    # φₛ is 0 in some draws, and undefined in three.
    samples = posterior.samples.copy()
    samples[:3] = np.nan
    posterior = dataclasses.replace(posterior, samples=samples)
    fig = posterior.plot(threshold=0.05)
    reachable = samples[3:]
    positive = reachable[reachable > 1e-9]
    assert 0 < len(positive) < len(reachable)

    zero, histogram, complexes = (t for t in fig.data if t.type == "bar")
    assert list(zero.x) == [0]
    assert zero.y[0] == pytest.approx(np.mean(reachable == 0))
    assert zero.y[0] + sum(histogram.y) == pytest.approx(1)
    for center, height in zip(histogram.x, histogram.y, strict=True):
        half = histogram.width / 0.92 / 2
        inside = (center - half <= reachable) & (reachable < center + half)
        assert height == pytest.approx(np.mean(inside & (reachable > 0)))

    low, median, high = np.quantile(positive, [0.05, 0.5, 0.95])
    above = np.mean(reachable > 0.05)
    assert lines_at(fig) == {
        f"median of φ<sub>s</sub> > 0: {median:.3g}": [median],
        f"5% and 95%: {low:.3g}, {high:.3g}": [low, high],
        f"threshold 0.05 ({above:.1%} above)": [0.05],
    }
    assert fig.layout.title.text == (
        "φ<sub>s</sub> in 40 draws (3 unreachable, not shown)"
    )
    # The complexes are named, the most frequent first.
    expected = posterior.complex_identity_above(0.05)
    labels = np.array(["Ret", "V1", "MT"])
    assert dict(zip(complexes.y, complexes.x, strict=True)) == {
        ",".join(labels[list(units)]) or "none": fraction
        for units, fraction in expected.items()
    }
    assert list(complexes.x) == sorted(complexes.x, reverse=True)
    assert complexes.text == complexes.y


def test_posterior_combines_the_rarest_complexes(posterior):
    sets = [(i, j) for i in range(7) for j in range(i)]
    many = dataclasses.replace(
        posterior,
        samples=np.ones(42),
        complex_samples=tuple(sets + sets[:10] + sets[:11]),
        complex_phi_samples=np.ones(42),
        state=(0,) * 7,
        unit_labels=tuple("ABCDEFG"),
    )
    complexes = many.plot().data[-1]
    assert len(complexes.x) == 16
    assert complexes.y[0] == "BA"
    assert complexes.y[-1] == "6 others"
    assert sum(complexes.x) == pytest.approx(1)


def test_posterior_without_reachable_draws_still_shows_the_complexes(posterior):
    unreachable = dataclasses.replace(posterior, samples=np.full(40, np.nan))
    fig = unreachable.plot(threshold=0.05)
    assert [trace.orientation for trace in fig.data] == ["h"]
    (note,) = unreachable.plot(show_complexes=False).layout.annotations
    assert note.text == "The state is unreachable in every draw"


@pytest.mark.parametrize("phi", [0.0, 0.03])
def test_posterior_of_one_draw_fits_the_axis(posterior, phi):
    one = dataclasses.replace(posterior, samples=np.array([phi]))
    fig = one.plot(show_complexes=False)
    (bar,) = (trace for trace in fig.data if trace.type == "bar")
    left, right = fig.layout.xaxis.range
    assert left < bar.x[0] - bar.width / 2 <= bar.x[0] + bar.width / 2 < right
    assert bar.width > 0.01 * (right - left)


def test_posterior_of_iit_3_shows_big_phi(estimate):
    with IIT_3_CONFIG:
        fig = pyphi.phi_posterior(estimate, (1, 0, 0), n_samples=3, seed=5).plot()
    assert fig.layout.xaxis.title.text == "Φ"
    assert fig.layout.title.text == "Φ in 3 draws"


@pytest.mark.parametrize(
    ("threshold", "error"), [(-0.1, ValueError), (np.nan, ValueError), ([1], TypeError)]
)
def test_posterior_refuses_a_threshold_without_meaning(posterior, threshold, error):
    with pytest.raises(error, match="threshold"):
        posterior.plot(threshold=threshold)


@pytest.mark.parametrize("n_units", [3, 7])
def test_coverage_marks_the_states_that_were_never_observed(n_units):
    counts = np.arange(2**n_units) % 5
    fig = CoverageReport(counts=counts, n_units=n_units).plot()
    transitions, never = fig.data
    assert transitions.type == ("bar" if n_units == 3 else "scatter")
    assert list(transitions.y) == list(counts)
    # The first unit is the first digit, and changes fastest.
    assert list(transitions.x[:3]) == [
        "0" * n_units,
        "1".ljust(n_units, "0"),
        ("01".ljust(n_units, "0")),
    ]
    assert never.name == "never observed"
    assert list(never.x) == [
        state for state, n in zip(transitions.x, counts, strict=True) if n == 0
    ]
    assert fig.layout.xaxis.type == "category"


def test_coverage_of_all_states_has_no_marks():
    fig = CoverageReport(counts=np.ones(4, dtype=int), n_units=2).plot()
    assert len(fig.data) == 1
    title = "Coverage: 4 of 4 states observed, 4 transitions"
    assert fig.layout.title.text == title


def test_edge_probability_goes_from_row_to_column(estimate):
    options = {"n_samples": 10, "seed": 1, "threshold": 0.2}
    fig = estimate.plot(kind="edge_probability", **options)
    (heatmap,) = fig.data
    np.testing.assert_array_equal(heatmap.z, estimate.edge_probability(**options))
    assert heatmap.x == heatmap.y == ("Ret", "V1", "MT")
    assert (heatmap.zmin, heatmap.zmax) == (0, 1)
    assert fig.layout.yaxis.title.text == "source unit"
    assert fig.layout.xaxis.title.text == "target unit"
    with pytest.raises(ValueError, match="unknown kind"):
        estimate.plot(kind="bogus")
    # A matrix of truth values is one of probabilities too.
    (heatmap,) = visualize.plot_edge_probability([[False, True], [True, False]]).data
    assert np.asarray(heatmap.z).dtype.kind == "f"
    with pytest.raises(ValueError, match="square"):
        visualize.plot_edge_probability([[0.5, 0.5]])
    with pytest.raises(ValueError, match="must match matrix size"):
        visualize.plot_edge_probability(np.eye(2), unit_labels="ABC")


# ---- complexes across grains ----

NAMED = pyphi.Substrate(
    examples.iit4_2023_fig1a_substrate().tpm, unit_labels=("Ret", "V1", "MT")
)


@pytest.fixture(scope="module")
def grains():
    with IIT_4_CONFIG:
        return pyphi.analyze(NAMED, (1, 0, 0), grains=True)


def systems_in(fig):
    """The rows of a figure of complexes: the label, the kind and the value of each."""
    names = fig.layout.yaxis.ticktext
    return [
        (names[y], trace.name, x)
        for trace in fig.data
        for x, y in zip(trace.x, trace.y, strict=True)
    ]


def test_complexes_show_every_candidate(grains):
    fig = grains.plot()
    rows = systems_in(fig)
    assert fig.layout.title.text == "2 complexes among 17 candidate systems"
    values = {
        kind: sorted(x for _, name, x in rows if name == kind)
        for kind in ("complex", "not a complex")
    }
    found = sorted(complex_.phi for complex_ in grains.complexes)
    others = sorted(r.phi for r in grains.records if r.phi not in found)
    assert values == {"complex": found, "not a complex": others}
    # Systems of the same units with another mapping are other systems.
    assert len({name for name, *_ in rows}) == len(rows) == len(grains.records)
    assert [name for name, kind, _ in rows if kind == "complex"] == [
        "Ret,V1 (0110)",
        "MT",
    ]
    best_rival = max((r for r in rows if r[1] == "not a complex"), key=lambda r: r[2])
    assert best_rival[0] == "Ret,V1 (0001)"
    assert "Ret | V1 | MT" in {name for name, *_ in rows}


def test_complexes_say_how_many_candidates_are_left_out(grains):
    fig = grains.plot(max_candidates=5)
    assert len(systems_in(fig)) == 5
    title = "2 complexes among 17 candidate systems (12 not shown)"
    assert fig.layout.title.text == title
    # The highest values are shown, and all complexes, however many there are.
    (rest,) = (trace.x for trace in fig.data if trace.name == "not a complex")
    phis = sorted((r.phi for r in grains.records), reverse=True)
    assert list(rest) == [phi for phi in phis if phi not in set(fig.data[0].x)][:3]
    for options in ({"max_candidates": 1}, {"show_candidates": False}):
        kinds = [kind for _, kind, _ in systems_in(grains.plot(**options))]
        assert kinds == ["complex", "complex"]


def test_complexes_mark_ties_and_an_empty_search(grains):
    best, *others = grains.complexes
    tied = tuple(
        record.system
        for record in grains.records
        if record.system.macro_units == best.macro_units
    )
    result = dataclasses.replace(grains, complexes=tuple(others), ties=(tied,))
    rows = systems_in(result.plot())
    assert [row for row in rows if row[1] == "tied"] == [
        ("Ret,V1 (0110)", "tied", best.phi)
    ]
    empty = dataclasses.replace(grains, complexes=(), records=())
    assert empty.plot().layout.annotations[0].text == "No complexes were found"


def test_complexes_describe_units_of_several_levels_and_steps(grains):
    inner = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    outer = MacroUnit((inner, 2), 1, (0, 1, 1, 1))
    slow = MacroUnit((0,), 2, (0, 0, 1, 1), background_apportionment=(1,))
    records = tuple(
        EvaluationRecord(MacroSystem.from_micro(NAMED, units, [(1, 0, 0)] * 2), 0.5)
        for units in ((outer,), (slow, MacroUnit((2,), 2, (0, 1, 0, 1))))
    )
    result = dataclasses.replace(grains, complexes=(), records=records)
    fig = result.plot()
    full = (
        "[Ret,V1 (0001) + MT] (0111)",
        "Ret (0011, 2 steps, background V1) | MT (0101, 2 steps)",
    )
    assert fig.data[0].hovertext == full
    # A long label is shortened on the axis.
    assert fig.layout.yaxis.ticktext == (full[0], full[1][:39] + "…")


# ---- differences ----


@pytest.fixture(scope="module")
def analyses():
    with IIT_4_CONFIG:
        return {
            "first": pyphi.analyze(NAMED, (1, 0, 0)),
            "other state": pyphi.analyze(NAMED, (0, 0, 0)),
            "opposite state": pyphi.analyze(NAMED, (0, 1, 1)),
            "cut": pyphi.analyze(NAMED.lesion([("V1", "Ret")]), (1, 0, 0)),
        }


def bars_in(fig):
    """The label, series, length and text of each row of bars, from the top."""
    labels = fig.layout.yaxis.ticktext
    bars = sorted(
        (y, trace.name, x, text)
        for trace in fig.data
        for y, x, text in zip(trace.y, trace.x, trace.text or trace.x, strict=True)
    )
    return [(labels[y] if labels else y, *bar) for y, *bar in bars]


def name_of(units):
    return ",".join(NAMED.unit_labels[i] for i in units)


def differences(a, b):
    """The change in each value from ``a`` to ``b``, a missing one counting as 0."""
    changes = {name: b.get(name, 0) - a.get(name, 0) for name in a | b}
    return {name: change for name, change in changes.items() if abs(change) > 1e-9}


@pytest.mark.parametrize(
    ("before", "after", "kind"),
    [
        ("first", "other state", "lost"),
        ("other state", "first", "gained"),
        ("first", "cut", "changed"),
    ],
)
def test_diff_shows_the_change_in_each_distinction(analyses, before, after, kind):
    a, b = analyses[before], analyses[after]
    diff = a.diff(b)
    fig = diff.plot()
    bars = bars_in(fig)
    phis = ({name_of(d.mechanism): float(d.phi) for d in x.distinctions} for x in (a, b))
    assert {label: x for label, _, x, _ in bars} == pytest.approx(differences(*phis))
    assert {series for _, series, *_ in bars} == {kind}
    sizes = [abs(x) for _, _, x, _ in bars]
    assert sizes == sorted(sizes, reverse=True)
    # The numbers of relations and their sum are above the plot. With the sum, the bars
    # add up to the difference in Φ.
    counts, sums = zip(
        *((x.relations.num_relations(), x.relations.sum_phi()) for x in (a, b)),
        strict=True,
    )
    total = sum(x for _, _, x, _ in bars) + sums[1] - sums[0]
    assert total == pytest.approx(diff.delta_big_phi)
    assert f"{counts[0]} → {counts[1]} relations" in fig.layout.title.text
    assert f"{sums[0]:.3g} → {sums[1]:.3g}" in fig.layout.title.text


def test_diff_names_changes_that_leave_phi_the_same(analyses):
    bars = bars_in(analyses["first"].diff(analyses["opposite state"]).plot())
    assert len(bars) == len(analyses["first"].distinctions)
    assert {bar[1:] for bar in bars} == {("changed", 0, "same φ")}


def test_diff_shows_the_largest_changes_of_relations():
    with IIT_4_CONFIG, pyphi.config.override(relation_computation="CONCRETE"):
        a, b = (pyphi.analyze(NAMED, state).ces for state in [(1, 0, 0), (0, 0, 0)])
    fig = a.diff(b).plot(max_changes=8)
    kept = {d.mechanism for d in b.distinctions}
    lost = [
        (name_of(d.mechanism), -d.phi) for d in a.distinctions if d.mechanism not in kept
    ]
    for relation in a.relations:
        if not relation.mechanisms <= kept:
            names = [name_of(units) for units in sorted(relation.mechanisms)]
            label = " | ".join(names)
            label = f"self-relation of {label}" if len(names) == 1 else label
            lost.append((label, -relation.phi))
    bars = bars_in(fig)
    assert len(bars) == 8
    assert {(label, x) for label, _, x, _ in bars} <= set(lost)
    assert [x for _, _, x, _ in bars] == sorted(x for _, x in lost)[:8]
    assert f"{len(lost) - 8} smaller changes not shown" in fig.layout.title.text


def test_diff_of_causal_links_shows_alpha():
    a, b = (
        pyphi.actual.account(
            pyphi.actual.Transition(NAMED, *states, (0, 1, 2), (0, 1, 2))
        )
        for states in [((1, 0, 0), (0, 1, 1)), ((0, 1, 1), (1, 1, 1))]
    )
    fig = a.diff(b).plot()
    alphas = (
        {
            f"{str(link.direction).lower()} of {name_of(link.mechanism)}: "
            f"{name_of(link.purview)}": link.alpha
            for link in account
        }
        for account in (a, b)
    )
    shown = {label: x for label, _, x, _ in bars_in(fig)}
    assert shown == pytest.approx(differences(*alphas))
    assert fig.layout.xaxis.title.text == "change in α"


def test_diff_without_parts_shows_the_total(analyses):
    a, b = analyses["first"].sia, analyses["other state"].sia
    ((label, _, x, _),) = bars_in(a.diff(b).plot())
    assert (label, x) == ("φ<sub>s</sub>", b.phi - a.phi)
    assert a.diff(a).plot().layout.annotations[0].text == "No φ changed"


# ---- matching ----


@pytest.fixture(scope="module")
def perceptions():
    """Structures that share distinctions, with bounds on D_p that differ."""
    return triggered_perceptions(*hierarchy_substrate(15), fixed_background=True)


@pytest.fixture(scope="module")
def analysis(perceptions):
    world = dict(zip(perceptions, (0.6, 0.1, 0.1, 0.2), strict=True))
    return MatchingAnalysis(perceptions=perceptions, world_distribution=world)


def means_in(fig):
    """The heights of the two bars of a plot of matching, by their names."""
    names = fig.layout.xaxis.ticktext
    bars = [trace for trace in fig.data if trace.type == "bar"]
    return {names[trace.x[0]]: trace.y[0] for trace in bars}


def test_matching_shows_each_trial_and_the_means(analysis):
    result = analysis.matching(seed=7, n_trials=6, k=3, subsequence_max=True)
    fig = result.plot()
    means = means_in(fig)
    assert means["world"] - means["noise"] == pytest.approx(result.value)
    trials = {
        trace.name: dict(zip(trace.customdata, trace.y, strict=True))
        for trace in fig.data
        if trace.name.endswith("one trial")
    }
    assert trials == {
        "world, one trial": dict(enumerate(result.world_by_trial, 1)),
        "noise, one trial": dict(enumerate(result.noise_by_trial, 1)),
    }
    lengths, chosen = (trace for trace in fig.data if trace.xaxis == "x2")
    assert dict(zip(lengths.x, lengths.y, strict=True)) == result.gap_by_length
    assert (chosen.x[0], chosen.y[0]) == (result.window_length, result.value)
    title = fig.layout.title.text
    assert f"standard error {result.standard_error:.3g}" in title
    assert f"windows of {result.window_length} stimuli in sequences of 3" in title


def test_exact_matching_shows_the_expected_values(analysis):
    result = analysis.exact_matching(k=3, subsequence_max=False)
    fig = result.plot()
    assert means_in(fig) == {
        "world": result.world_differentiation,
        "noise": result.noise_differentiation,
    }
    assert f"M = {result.value:.3g}".replace("-", "−") in fig.layout.title.text


@pytest.mark.parametrize("limit", [25, 3])
def test_perception_shows_how_far_each_distinction_was_triggered(perceptions, limit):
    perception = perceptions[0, 1]
    fig = perception.plot(max_distinctions=limit)
    phi, perceived = fig.data
    shown = {
        label: (phi.x[i], phi.text[i], perceived.x[i])
        for i, label in enumerate(fig.layout.yaxis.ticktext)
    }
    expected = {}
    for distinction in perception.ces.distinctions:
        t = perception.triggering_coefficients[distinction.mechanism].value
        name = distinction.mechanism_label
        expected[name] = (distinction.phi, f"t = {t:.3g}", t * distinction.phi)
    strongest = sorted(expected, key=lambda name: -expected[name][2])[:limit]
    assert list(shown) == strongest
    for name in strongest:
        assert shown[name] == pytest.approx(expected[name])
    assert f"P = {perception.richness:.3g}" in fig.layout.title.text
    assert ("2 distinctions not shown" in fig.layout.title.text) == (limit == 3)


def test_differentiation_shows_each_structure_even_if_a_stimulus_is_repeated(
    perceptions,
):
    stimuli = [(0, 0), (1, 0), (0, 0)]
    structures = Differentiation(tuple(perceptions[x] for x in stimuli))
    fig = structures.plot()
    bars = fig.data[0]
    assert len(set(bars.x)) == len(stimuli)
    assert list(bars.y) == [perceptions[x].richness for x in stimuli]
    assert list(fig.layout.xaxis.ticktext) == ["00", "10", "00"]
    np.testing.assert_allclose(fig.data[1].y, structures.perceptual_differentiation)
    assert f"D = {structures.differentiation:.3g}" in fig.layout.title.text


def test_differentiation_shows_bounds_as_a_band(perceptions):
    structures = Differentiation(tuple(perceptions.values()))
    low, high = structures.perceptual_differentiation_bounds
    assert high - low > 0.01
    _, band = structures.plot().data
    assert band.fill == "toself"
    assert (min(band.y), max(band.y)) == (low, high)


def test_differentiation_counts_only_the_relations_of_the_structures(perceptions):
    structure = with_concrete_relations(perceptions[0, 1])
    ces = structure.ces
    pairs = type(ces.relations)(r for r in ces.relations if len(r) <= 2)
    smaller = dataclasses.replace(
        structure, ces=type(ces)(ces.sia, ces.distinctions, pairs)
    )
    assert isinstance(smaller, Perception)
    total = math.fsum(ces.distinctions.phis) + math.fsum(r.phi for r in pairs)
    fig = Differentiation((smaller,)).plot()
    assert f"D = {total:.3g}" in fig.layout.title.text


def test_differentiation_of_no_structures():
    fig = Differentiation(()).plot()
    assert not fig.data
    assert fig.layout.annotations[0].text == "There are no structures"


# ---- options that all plots have in common ----


PLOTS = [
    getattr(module, name)
    for module in (visualize, visualize.ising)
    for name in sorted(vars(module))
    if name.startswith(("plot_", "highlight_"))
]
TWO_ARGUMENTS = (visualize.highlight_phi_fold, visualize.plot_repertoires)


@pytest.mark.parametrize("plot", PLOTS, ids=lambda plot: plot.__name__)
def test_every_plot_takes_its_options_by_name(plot):
    parameters = inspect.signature(plot).parameters
    by_position = [
        name for name, p in parameters.items() if p.kind is p.POSITIONAL_OR_KEYWORD
    ]
    assert len(by_position) <= (2 if plot in TWO_ARGUMENTS else 1)
    if plot is visualize.plot_system:
        # It passes its options on.
        parameters = inspect.signature(visualize.plot_graph).parameters
    assert parameters["theme"].default is None
    (figure,) = parameters.keys() & {"fig", "ax"}
    assert parameters[figure].default is None


def test_the_complexes_of_a_substrate_have_no_figure():
    complexes = examples.basic_substrate().complexes((1, 0, 0))
    with pytest.raises(TypeError, match=r"pyphi\.macro\.complexes.*to_pandas\(\)"):
        visualize.plot_complexes(complexes)


def test_a_theme_colors_the_background_and_the_text_of_every_figure(
    trajectory, section, estimate, posterior, grains, analyses, analysis, perceptions
):
    axes = pyphi.weight_axes(UNITS, WEIGHTS, [(0, 1)], temperature=0.25)
    with IIT_4_CONFIG:
        optimization = pyphi.optimize(
            axes, (1, 0, 0), [(0.1, 1.2)], seed=7, popsize=2, maxiter=1
        )
    results = {
        "plot_sweep": sweep_table(),
        "plot_trajectory": trajectory,
        "plot_landscape": section,
        "plot_optimization": optimization,
        "plot_phi_posterior": posterior,
        "plot_coverage": estimate.coverage,
        "plot_edge_probability": np.eye(3),
        "plot_complexes": grains,
        "plot_diff": analyses["first"].diff(analyses["cut"]),
        "plot_matching": analysis.exact_matching(k=2),
        "plot_perception": perceptions[0, 1],
        "plot_differentiation": Differentiation(tuple(perceptions.values())),
    }
    theme = visualize.Theme(background="#111111", text_color="#eeeeee")
    for name, result in results.items():
        layout = getattr(visualize, name)(result, theme=theme).layout
        assert layout.paper_bgcolor == layout.plot_bgcolor == "#111111", name
        assert layout.font.color == "#eeeeee", name
