"""The Matplotlib plots: networks, transition probabilities, distributions, dynamics.

Most tests read the data back from the picture and compare it with an independent
calculation.
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.legend import Legend
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text

import pyphi
from pyphi import examples
from pyphi import utils
from pyphi import visualize
from pyphi.direction import Direction
from pyphi.substrate_generator.utils import binary2spin
from pyphi.visualize import ising
from pyphi.visualize.connectivity import MAX_TPM_STATES
from pyphi.visualize.connectivity import state_by_state


@pytest.fixture(autouse=True)
def _close_figures():
    plt.close("all")
    yield
    plt.close("all")


def names(axis):
    """Return the text at each tick of an axis."""
    return [label.get_text() for label in axis.get_ticklabels()]


def heights(bars):
    return [bar.get_height() for bar in bars]


def random_substrate(alphabet, seed, **kwargs):
    """A substrate whose unit ``i`` has ``alphabet[i]`` states, with random
    conditional probabilities."""
    rng = np.random.default_rng(seed)
    marginals = []
    for size in alphabet:
        marginal = rng.uniform(size=(*alphabet, size))
        marginals.append(marginal / marginal.sum(axis=-1, keepdims=True))
    return pyphi.Substrate(
        marginals=marginals,
        state_space=tuple(tuple(range(size)) for size in alphabet),
        **kwargs,
    )


# --- new figures and given axes --------------------------------------------

CALLS = {
    "plot_system": lambda **k: visualize.plot_system(examples.xor_system(), **k),
    "plot_graph": lambda **k: visualize.plot_graph(np.eye(3)[::-1], **k),
    "plot_tpm": lambda **k: visualize.plot_tpm(np.eye(4), **k),
    "plot_dynamics": lambda **k: visualize.plot_dynamics([[0, 1], [1, 0]], **k),
    "plot_distribution": lambda **k: visualize.plot_distribution([0.5, 0.5], **k),
    "ising.plot": lambda **k: ising.plot(np.ones((2, 2)), temperature=1, field=0, **k),
    "ising.plot_sigmoid": lambda **k: ising.plot_sigmoid([-1.0, 1.0], **k),
}


@pytest.mark.parametrize("draw", CALLS.values(), ids=CALLS)
def test_a_plot_does_not_draw_over_another_one(draw):
    before, _ = plt.subplots()
    figure, axes = draw()
    assert figure is not before
    assert axes.figure is figure
    again, _ = draw()
    assert again is not figure
    assert not before.axes[0].has_data()


@pytest.mark.parametrize("draw", CALLS.values(), ids=CALLS)
def test_a_plot_goes_into_the_axes_it_is_given(draw):
    figure, (left, right) = plt.subplots(1, 2)
    assert draw(ax=right) == (figure, right)
    assert plt.get_fignums() == [figure.number]
    assert not left.has_data()


@pytest.mark.parametrize("draw", CALLS.values(), ids=CALLS)
def test_figsize_and_the_colors_of_a_theme_reach_the_figure(draw):
    # Colors of a theme are written as in CSS.
    theme = visualize.Theme(
        background="rgba(255, 0, 51, 0.5)",
        text_color="#ffff00",
        cause_color="rgb(0,0,0)",
    )
    figure, axes = draw(figsize=(4, 3), theme=theme)
    assert tuple(figure.get_size_inches()) == (4, 3)
    assert figure.get_facecolor() == axes.get_facecolor() == (1, 0, 0.2, 0.5)
    # The names on nodes have a color that can be read on the node, and a legend has a
    # background of its own.
    legends = figure.findobj(Legend)
    others = {*axes.texts, *(text for box in legends for text in box.findobj(Text))}
    written = [t for t in figure.findobj(Text) if t.get_text() and t not in others]
    colors = {to_rgb(text.get_color()) for text in written}
    colors |= {to_rgb(a.get_edgecolor()) for a in figure.findobj(FancyArrowPatch)}
    assert colors == {(1, 1, 0)}


@pytest.mark.parametrize("name", ["plot_tpm", "plot_dynamics"])
@pytest.mark.parametrize(
    ("colorscale", "colormap"),
    [
        ("Plasma", "plasma"),
        ("Blues", "Blues"),
        ("ylgnbu", "YlGnBu"),
        ("Spectral_r", "Spectral_r"),
        ("Portland_r", "turbo_r"),
    ],
)
def test_the_color_scale_of_a_theme_reaches_the_figure(name, colorscale, colormap):
    _, axes = CALLS[name](theme=visualize.Theme(colorscale=colorscale))
    assert axes.get_images()[0].cmap.name == colormap


@pytest.mark.parametrize("name", ["plot_tpm", "plot_dynamics"])
def test_a_color_scale_that_only_plotly_has_is_refused(name):
    with pytest.raises(ValueError, match="Matplotlib has no color scale 'Electric'"):
        CALLS[name](theme=visualize.Theme(colorscale="Electric"))


def test_a_theme_can_name_fonts_that_are_not_installed(caplog):
    fonts = "No Such Font, 'DejaVu Serif', monospace"
    for theme in (visualize.Theme(font_family=fonts), visualize.Theme()):
        figure, axes = visualize.plot_distribution([0.5, 0.5], title="x", theme=theme)
        figure.canvas.draw()
        # The message "findfont: Font family 'Helvetica' not found" is a log record.
        assert not caplog.records
        assert axes.title.get_fontfamily()[-1] in ("monospace", "sans-serif")
        if theme.font_family == fonts:
            assert axes.title.get_fontfamily() == ["DejaVu Serif", "monospace"]


# --- networks ---------------------------------------------------------------


def positions(axes):
    """Return the position of each named node of a drawn network."""
    return {text.get_text(): text.get_position() for text in axes.texts}


def arrows(axes):
    """Return the pairs of nodes that are connected by an arrow."""
    where = positions(axes)

    def name(point):
        return min(where, key=lambda node: np.hypot(*np.subtract(where[node], point)))

    return {tuple(map(name, patch._posA_posB)) for patch in axes.patches}


def test_arrows_are_the_connections_that_matter():
    # A copies B and B copies C. The connectivity matrix also has the connection from
    # A to C, on which no probability depends.
    following = [(b, c, 0) for a, b, c in utils.all_states(3)]
    cm = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    substrate = pyphi.Substrate(
        np.array(following, dtype=float), cm=cm, unit_labels=("A", "B", "C")
    )
    expected = {("B", "A"), ("C", "B")}
    for drawn in (substrate, pyphi.System(substrate, (0, 0, 0))):
        _, axes = visualize.plot_system(drawn)
        assert arrows(axes) == expected


def test_connections_that_are_cut_are_not_drawn():
    system = examples.xor_system()
    partition = system.sia().partition
    _, axes = visualize.plot_system(system.apply_partition(partition))
    cut = partition.apply_cut(system.substrate.cm)
    labels = system.unit_labels
    expected = {(labels[i], labels[j]) for i, j in zip(*np.nonzero(cut), strict=True)}
    assert arrows(axes) == expected != arrows(visualize.plot_system(system)[1])


def test_units_are_on_a_circle_clockwise_from_the_left():
    state = np.random.get_state()[1].copy()
    _, axes = visualize.plot_graph(np.ones((4, 4)))
    expected = {"0": (-1, 0), "1": (0, 1), "2": (1, 0), "3": (0, -1)}
    where = positions(axes)
    assert set(where) == set(expected)
    for node, point in expected.items():
        np.testing.assert_allclose(where[node], point, atol=1e-9)
    # The caller's random numbers stay as they were.
    np.testing.assert_array_equal(np.random.get_state()[1], state)


def test_a_network_can_have_positions_of_its_own():
    where = {"A": (0, 0), "B": (3, 1), "C": (5, -2)}
    _, axes = visualize.plot_system(examples.xor_substrate(), pos=where)
    assert positions(axes) == where


@pytest.mark.parametrize("n_units", [1, 2])
def test_self_connections_of_small_networks_can_be_seen(n_units):
    figure, axes = visualize.plot_graph(np.ones((n_units, n_units)))
    figure.canvas.draw()
    loops = [p for p in axes.patches if np.allclose(*p._posA_posB)]
    assert len(loops) == n_units
    for loop in loops:
        box = loop.get_window_extent()
        # Larger than the circle of the node, and inside the frame.
        assert box.height > np.sqrt(700) * figure.dpi / 72
        assert axes.bbox.y0 <= box.y0 < box.y1 <= axes.bbox.y1


def test_colors_show_which_units_belong_to_the_system_and_their_states():
    substrate = random_substrate((3, 3, 2, 2), seed=1, unit_labels=("A", "B", "C", "D"))
    _, axes = visualize.plot_system(pyphi.System(substrate, (2, 0, 1, 0), subset=(0, 1)))
    nodes = axes.collections[0].get_facecolor()[:, :3]
    expected = ["steelblue", "lightblue", "darkgrey", "lightgrey"]
    np.testing.assert_allclose(nodes, [to_rgb(color) for color in expected])
    # A state between the lowest and the highest has a color between theirs.
    _, axes = visualize.plot_system(pyphi.System(substrate, (1, 0, 1, 0), subset=(0, 1)))
    middle = axes.collections[0].get_facecolor()[0, :3]
    ends = [to_rgb("lightblue"), to_rgb("steelblue")]
    np.testing.assert_allclose(middle, np.mean(ends, axis=0))


def test_what_is_not_a_network_is_refused():
    with pytest.raises(TypeError, match="a System or a Substrate, not a int"):
        visualize.plot_system(3)
    for wrong in (np.zeros((2, 3)), np.zeros(4), object()):
        with pytest.raises(TypeError, match="square connectivity matrix"):
            visualize.plot_graph(wrong)
    assert not plt.get_fignums()


# --- distributions ----------------------------------------------------------


def test_bars_are_the_probabilities_in_little_endian_order():
    rng = np.random.default_rng(0)
    # Axes of length 1 are units outside the purview.
    first, second = rng.dirichlet(np.ones(6), size=2).reshape(2, 3, 1, 2)
    _, axes = visualize.plot_distribution(
        first, second, unit_labels=("Ret", "V1", "MT"), series_labels=("data", "model")
    )
    states = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]
    for bars, expected in zip(axes.containers, (first, second), strict=True):
        assert heights(bars) == [expected[a, 0, b] for a, b in states]
    assert names(axes.xaxis) == ["00", "10", "20", "01", "11", "21"]
    assert axes.get_xlabel() == "state of Ret,MT"
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["data", "model"]


def test_units_are_not_named_unless_their_labels_are_given():
    repertoire = np.full((1, 2, 2), 1 / 4)
    _, axes = visualize.plot_distribution(repertoire)
    assert axes.get_xlabel() == "state"
    assert [text.get_text() for text in axes.texts] == []
    _, axes = visualize.plot_distribution(repertoire, unit_labels="ABC")
    assert axes.get_xlabel() == "state of BC"


def test_the_labels_of_a_system_are_enough_for_its_repertoires():
    system = pyphi.System(examples.basic_substrate(), (1, 0, 0), subset=("A", "C"))
    repertoire = system.effect_repertoire(("A",), ("C",))
    _, axes = visualize.plot_distribution(repertoire, unit_labels=system.unit_labels)
    assert axes.get_xlabel() == "state of C"
    # The system's own probabilities have an axis only for each of its units.
    _, axes = visualize.plot_distribution(
        np.full((2, 2), 1 / 4), unit_labels=system.unit_labels
    )
    assert axes.get_xlabel() == "state of AC"
    outside = np.full((1, 2, 1), 1 / 2)
    with pytest.raises(ValueError, match="2 labels for 3 units"):
        visualize.plot_distribution(outside, unit_labels=system.unit_labels)


def test_a_flat_array_is_over_binary_units_or_numbered_states():
    _, axes = visualize.plot_distribution(np.full(8, 1 / 8), unit_labels="ABC")
    assert names(axes.xaxis) == ["000", "100", "010", "110", "001", "101", "011", "111"]
    assert axes.get_xlabel() == "state of ABC"
    _, axes = visualize.plot_distribution(np.full(9, 1 / 9))
    assert names(axes.xaxis) == list("012345678")


def test_a_single_label_means_one_unit_with_all_the_states():
    _, axes = visualize.plot_distribution([0.1, 0.2, 0.3, 0.4], unit_labels=("A",))
    assert names(axes.xaxis) == ["0", "1", "2", "3"]
    assert axes.get_xlabel() == "state of A"


def test_the_repertoires_of_a_unit_with_four_states():
    substrate = random_substrate((4,), seed=2026)
    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        system = pyphi.System(substrate, (1,))
        _, (cause, effect) = visualize.plot_repertoires(system, system.sia())
    for axes in (cause, effect):
        assert names(axes.xaxis) == ["0", "1", "2", "3"]


def test_many_states_are_drawn_as_a_line():
    values = np.random.default_rng(0).dirichlet(np.ones(128))
    _, axes = visualize.plot_distribution(values)
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), values)
    # Not every state has a name, but each name is at its state.
    states = ["".join(map(str, state)) for state in utils.all_states(7)]
    shown = dict(zip(axes.get_xticks(), names(axes.xaxis), strict=True))
    assert 10 < len(shown) < 128
    assert all(states[int(position)] == name for position, name in shown.items())


def test_the_legend_is_only_for_named_or_several_distributions():
    d = [0.5, 0.25, 0.125, 0.125]
    _, axes = visualize.plot_distribution(d)
    assert axes.get_legend() is None
    _, axes = visualize.plot_distribution(d, series_labels=["observed"])
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["observed"]
    _, axes = visualize.plot_distribution(d, d)
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["0", "1"]


@pytest.mark.parametrize(
    ("arrays", "options", "message"),
    [
        ([[0.5, 0.6]], {}, "does not sum to 1"),
        ([[0.5, 0.5], [0.5, 0.25, 0.25]], {}, r"different shapes: \(2,\), \(3,\)"),
        ([[0.5, 0.5]] * 2, {"series_labels": ["model"]}, "1 names for 2 distributions"),
        ([[0.5, 0.5]], {"states": ["OFF"]}, "1 labels for 2 states"),
        ([[0.5, 0.5]], {"unit_labels": ["A", "B"]}, "2 labels for 1 units"),
    ],
)
def test_data_and_labels_that_do_not_match_are_refused(arrays, options, message):
    with pytest.raises(ValueError, match=message):
        visualize.plot_distribution(*arrays, **options)
    assert not plt.get_fignums()


def test_a_distribution_is_needed():
    with pytest.raises(TypeError, match="at least one distribution"):
        visualize.plot_distribution()
    # A likelihood does not sum to 1.
    _, axes = visualize.plot_distribution([0.5, 0.6], validate=False)
    assert heights(axes.containers[0]) == [0.5, 0.6]


# --- repertoires ------------------------------------------------------------


@pytest.fixture(scope="module")
def named_sia():
    """A system of two of three units, with labels of several letters, and its SIA."""
    substrate = random_substrate((2, 3, 2), seed=4, unit_labels=("Ret", "V1", "MT"))
    system = pyphi.System(substrate, (0, 2, 1), subset=(1, 2))
    with pyphi.config.override(**pyphi.iit4_2023, parallel=False):
        return system, system.sia()


def test_repertoires_are_shown_before_and_after_the_partition(named_sia):
    system, sia = named_sia
    _, axes = visualize.plot_repertoires(system, sia)
    partitioned = system.apply_partition(sia.partition)
    titles = [("Cause", "cause state of V1,MT"), ("Effect", "effect state of V1,MT")]
    y_titles = ["Pr(current state | cause state)", "Pr(effect state | current state)"]
    for panel, direction, title, y_title in zip(
        axes, Direction.both(), titles, y_titles, strict=True
    ):
        assert (panel.get_title(), panel.get_xlabel()) == title
        assert panel.get_ylabel() == y_title
        assert names(panel.xaxis) == ["00", "10", "20", "01", "11", "21"]
        legend = panel.get_legend()
        shown_names = [text.get_text() for text in legend.get_texts()]
        assert shown_names == ["unpartitioned", "partitioned"]
        colors = [key.get_facecolor() for key in legend.legend_handles]
        assert colors == [bars[0].get_facecolor() for bars in panel.containers]
        for bars, shown in zip(panel.containers, (system, partitioned), strict=True):
            repertoire = shown.forward_repertoire(direction, (1, 2), (1, 2))
            np.testing.assert_allclose(heights(bars), np.ravel(repertoire, order="F"))
    assert heights(axes[0].containers[0]) != heights(axes[0].containers[1])


def test_repertoires_use_the_settings_of_the_analysis(named_sia):
    system, sia = named_sia
    expected = [
        heights(bars)
        for panel in visualize.plot_repertoires(system, sia)[1]
        for bars in panel.containers
    ]
    with pyphi.config.override(**pyphi.iit3, parallel=False):
        before = pyphi.config.snapshot()
        for axes in (
            visualize.plot_repertoires(system, sia)[1],
            system.plot(sia=sia)[1],
        ):
            shown = [heights(bars) for panel in axes for bars in panel.containers]
            assert shown == expected
        assert pyphi.config.snapshot() == before
    conditioned = replace(system, background_conditioning="CONDITION_CURRENT_STATE")
    with pytest.raises(ValueError, match="background_conditioning"):
        visualize.plot_repertoires(conditioned, sia)


def test_repertoires_of_iit_3_are_refused():
    older = examples.xor_system()
    with pyphi.config.override(**pyphi.iit3, parallel=False):
        analysis = older.sia()
    with (
        pyphi.config.override(**pyphi.iit4_2023),
        pytest.raises(NotImplementedError, match=r"forward repertoires of IIT 4\.0"),
    ):
        visualize.plot_repertoires(older, analysis)
    assert not plt.get_fignums()


def test_repertoires_can_have_axes_and_titles_of_the_caller(named_sia):
    system, sia = named_sia
    figure, pair = plt.subplots(1, 2)
    result, axes = visualize.plot_repertoires(
        system, sia, ax=pair, title="Ret in state 0", y_label="probability"
    )
    assert result is figure
    assert list(axes) == list(pair)
    assert {panel.get_title() for panel in pair} == {"Ret in state 0"}
    assert {panel.get_ylabel() for panel in pair} == {"probability"}


def test_repertoires_have_the_colors_of_a_theme(named_sia):
    theme = visualize.Theme(background="#111111", cause_color="rgb(0, 51, 255)")
    figure, axes = visualize.plot_repertoires(*named_sia, theme=theme)
    assert to_rgb(figure.get_facecolor()) == to_rgb("#111111")
    shown = [[to_rgb(bars[0].get_facecolor()) for bars in p.containers] for p in axes]
    neutral = to_rgb(theme.neutral_color)
    assert shown == [[(0, 0.2, 1), neutral], [to_rgb(theme.effect_color), neutral]]


def test_repertoires_of_an_analysis():
    with pyphi.config.override(**pyphi.iit4_2023, parallel=False):
        analysis = pyphi.analyze(examples.xor_substrate(), (0, 0, 0))
    _, (cause, effect) = visualize.plot_repertoires(analysis.system, analysis)
    # The probabilities of the current state do not form a distribution over causes.
    assert sum(heights(cause.containers[0])) == pytest.approx(2)
    assert sum(heights(effect.containers[0])) == pytest.approx(1)
    with pytest.raises(ValueError, match="not this system's state"):
        visualize.plot_repertoires(examples.basic_system(), analysis)


# --- Ising units ------------------------------------------------------------


def test_each_state_is_marked_on_the_curve_of_an_ising_unit():
    weights = np.array([[0.0, 1.0, -0.5], [1.0, 0.0, 0.5], [0.3, 0.2, 0.0]])
    _, axes = ising.plot(weights, temperature=0.7, field=0.2, spin=1)

    def probability(x):
        return 1 / (1 + np.exp(-(np.asarray(x) - 0.2) / 0.7))

    curve = axes.lines[-1]
    np.testing.assert_allclose(curve.get_ydata(), probability(curve.get_xdata()))
    marks = axes.collections[0].get_offsets()
    np.testing.assert_allclose(marks[:, 1], probability(marks[:, 0]))
    # The state of B does not matter to B, so there are two states at each point.
    shown = {}
    for text in axes.texts:
        for state in text.get_text().split("\n"):
            shown[state] = text.xy[0]
    expected = {
        "".join(map(str, state)): binary2spin(state) @ weights[:, 1]
        for state in utils.all_states(3)
    }
    assert shown == pytest.approx(expected)


def test_the_states_of_an_ising_unit_have_the_text_color_of_a_theme():
    weights = np.ones((2, 2))
    _, axes = ising.plot(weights, temperature=1, field=0)
    assert {text.get_color() for text in axes.texts} == {plt.rcParams["text.color"]}
    theme = visualize.Theme(background="#111111", text_color="rgb(255, 255, 0)")
    _, axes = ising.plot(weights, temperature=1, field=0, theme=theme)
    assert {to_rgb(text.get_color()) for text in axes.texts} == {(1, 1, 0)}


def test_the_curve_of_an_ising_unit():
    _, axes = ising.plot_sigmoid([-1, 2, 5], temperature=2, field=2)
    curve = axes.lines[-1]
    np.testing.assert_allclose(
        curve.get_ydata(), [1 / (1 + np.exp(1.5)), 0.5, 0.8175745]
    )


# --- dynamics ---------------------------------------------------------------


def test_dynamics_show_the_state_of_each_unit_over_time():
    data = np.array([[0, 1, 0], [1, 0, 2]])
    _, axes = visualize.plot_dynamics(data, unit_labels=["A", "B", "C"], title="run 1")
    image = axes.get_images()[0]
    np.testing.assert_array_equal(image.get_array(), data.T)
    assert names(axes.yaxis) == ["A", "B", "C"]
    assert (axes.get_xlabel(), axes.get_ylabel()) == ("time step", "unit")
    assert all(step == int(step) for step in axes.get_xticks())
    assert axes.get_title() == "run 1"
    # Each state has a color of its own.
    assert image.get_clim() == (-0.5, 2.5)
    assert len({tuple(image.cmap(image.norm(state))) for state in (0, 1, 2)}) == 3


def test_binary_states_have_the_colors_at_the_ends_of_the_scale():
    for data in ([[0, 1], [1, 0]], np.zeros((3, 2), dtype=int)):
        _, axes = visualize.plot_dynamics(data)
        image = axes.get_images()[0]
        scale = plt.get_cmap(plt.rcParams["image.cmap"])
        assert np.allclose(image.cmap(image.norm(0)), scale(0.0))
        assert np.allclose(image.cmap(image.norm(1)), scale(1.0))


def test_the_number_of_states_fixes_the_colors_of_dynamics():
    _, axes = visualize.plot_dynamics([[0, 1], [1, 0]], num_states=4)
    assert axes.get_images()[0].get_clim() == (-0.5, 3.5)
    with pytest.raises(ValueError, match="holds the state 2, but num_states is 2"):
        visualize.plot_dynamics([[0, 2]], num_states=2)
    with pytest.raises(ValueError, match="non-negative"):
        visualize.plot_dynamics([[0, -1]])


def test_dynamics_drawn_again_into_the_same_axes_keep_one_color_bar():
    figure, axes = plt.subplots()
    visualize.plot_dynamics([[0, 1], [1, 0]], ax=axes)
    assert len(figure.axes) == 2
    visualize.plot_dynamics([[0, 2], [1, 0]], ax=axes)
    assert len(figure.axes) == 2
    assert names(figure.axes[1].yaxis) == ["0", "1", "2"]


# --- transition probabilities -----------------------------------------------


def entrywise_product(substrate):
    """Return the state-by-state matrix, computed entry by entry.

    Each entry is the product over units of the unit's next-state probability, read
    from the joint conditional array.
    """
    factored = substrate.factored_tpm
    sizes = factored.alphabet_sizes
    states = list(utils.all_states(sizes))
    joint = factored.to_joint()
    matrix = np.zeros((len(states), len(states)))
    for i, current in enumerate(states):
        for j, following in enumerate(states):
            matrix[i, j] = np.prod(
                [joint[current][unit, following[unit]] for unit in range(len(sizes))]
            )
    return matrix


@pytest.mark.parametrize(
    "alphabet", [(2,), (2, 2), (2, 2, 2), (3, 3), (3, 2), (2, 3, 4), (4, 2, 3, 2)]
)
def test_state_by_state_matches_the_entrywise_product(alphabet):
    substrate = random_substrate(alphabet, seed=2026)
    found = state_by_state(substrate)
    num_states = int(np.prod(alphabet))
    assert found.shape == (num_states, num_states)
    np.testing.assert_allclose(found, entrywise_product(substrate), atol=1e-14)
    np.testing.assert_allclose(found.sum(axis=1), 1.0)
    # The TPM object gives the same matrix as the substrate that holds it.
    assert np.array_equal(state_by_state(substrate.factored_tpm), found)


def test_state_by_state_of_a_deterministic_example_is_little_endian():
    """Rows and columns are in the order of ``utils.all_states``: the first unit
    varies fastest."""
    matrix = state_by_state(examples.basic_substrate())
    states = list(utils.all_states(3))
    row = matrix[states.index((1, 0, 0))]
    assert sorted(row) == [0.0] * 7 + [1.0]
    # OR, COPY, XOR of the basic example: (1, 0, 0) is followed by (0, 0, 1).
    assert states[int(row.argmax())] == (0, 0, 1)


def test_a_tpm_is_drawn_with_the_states_of_its_substrate():
    substrate = examples.basic_substrate()
    states = ["000", "100", "010", "110", "001", "101", "011", "111"]
    for argument in (substrate, substrate.factored_tpm):
        figure, axes = visualize.plot_tpm(argument)
        image = axes.get_images()[0]
        np.testing.assert_array_equal(image.get_array(), state_by_state(substrate))
        assert names(axes.xaxis) == names(axes.yaxis) == states
        titles = (axes.get_xlabel(), axes.get_ylabel(), figure.axes[1].get_ylabel())
        assert titles == ("next state", "current state", "probability")
    _, axes = substrate.plot(xticks_top=False)
    assert names(axes.xaxis) == states
    assert axes.xaxis.get_label_position() == "bottom"


def test_a_state_is_written_with_the_names_of_the_states_of_the_units():
    marginals = random_substrate((3, 2), seed=1).factored_tpm.factors
    space = (("low", "mid", "high"), (0, 1))
    substrate = pyphi.Substrate(marginals=marginals, state_space=space)
    _, axes = visualize.plot_tpm(substrate)
    expected = ["low,0", "mid,0", "high,0", "low,1", "mid,1", "high,1"]
    assert names(axes.xaxis) == names(axes.yaxis) == expected


def test_the_states_of_an_array_are_binary_or_numbered():
    _, axes = visualize.plot_tpm(np.eye(4))
    assert names(axes.xaxis) == names(axes.yaxis) == ["00", "10", "01", "11"]
    # One unit with four states, and not two units with two.
    _, axes = visualize.plot_tpm(random_substrate((4,), seed=1))
    assert names(axes.xaxis) == ["0", "1", "2", "3"]
    _, axes = visualize.plot_tpm(np.full((3, 3), 1 / 3))
    assert names(axes.xaxis) == names(axes.yaxis) == ["0", "1", "2"]
    _, axes = visualize.plot_tpm(np.full((3, 3), 1 / 3), states=["L", "M", "H"])
    assert names(axes.xaxis) == names(axes.yaxis) == ["L", "M", "H"]
    # A 16 × 4 array is not a state-by-state TPM.
    _, axes = visualize.plot_tpm(np.full((16, 4), 0.25))
    assert names(axes.xaxis) == [str(i) for i in range(4)]
    assert names(axes.yaxis) == [str(i) for i in range(16)]
    with pytest.raises(ValueError, match="3 labels for a matrix of shape"):
        visualize.plot_tpm(np.eye(4), states=["L", "M", "H"])


def test_a_state_space_too_large_to_draw_is_refused():
    """Thirteen binary units are 8,192 states and 67 million cells; the refusal comes
    before the matrix is built."""
    n = 13
    # Every unit has no inputs and is ON with probability one half.
    marginals = [np.full((*((1,) * n), 2), 0.5) for _ in range(n)]
    substrate = pyphi.Substrate(marginals=marginals, cm=np.zeros((n, n), dtype=int))
    assert 2**n > MAX_TPM_STATES
    for function in (visualize.plot_tpm, state_by_state):
        with pytest.raises(ValueError, match=r"8,192 states.*max_states=None"):
            function(substrate)
    with pytest.raises(ValueError, match="more than the 4 states"):
        state_by_state(random_substrate((2, 2, 2), seed=0), max_states=4)
    small = random_substrate((2, 2), seed=0)
    assert state_by_state(small, max_states=4).shape == (4, 4)
    # A bare array is held to the same limit.
    with pytest.raises(ValueError, match="5,000 states"):
        visualize.plot_tpm(np.zeros((5000, 2)))
    assert not plt.get_fignums()


def test_what_is_not_a_tpm_is_refused():
    with pytest.raises(TypeError, match=r"not a System; pass system\.substrate"):
        visualize.plot_tpm(examples.basic_system())
    with pytest.raises(TypeError, match="does not hold numbers"):
        visualize.plot_tpm(np.array([["a", "b"], ["c", "d"]], dtype=object))
    with pytest.raises(ValueError, match=r"2-D array, but got one of shape \(2, 2, 2\)"):
        visualize.plot_tpm(np.zeros((2, 2, 2)))
    assert not plt.get_fignums()
