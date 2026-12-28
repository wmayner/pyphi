"""Tests for the auxiliary visualize modules (matplotlib-based)."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb

import pyphi
from pyphi import examples
from pyphi import utils
from pyphi import visualize
from pyphi.direction import Direction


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


@pytest.fixture(scope="module")
def xor_system():
    from pyphi import examples

    return examples.xor_system()


def test_plot_dynamics_returns_figure_without_showing():
    from pyphi.visualize.dynamics import plot_dynamics

    data = np.array([[0, 1, 0], [1, 0, 1]])  # (timesteps=2, units=3)
    fig, ax = plot_dynamics(data, unit_labels=["A", "B", "C"], title="t")
    assert isinstance(ax, matplotlib.axes.Axes)
    # Time runs horizontally: image is (units, timesteps).
    image = ax.get_images()[0].get_array()
    assert image is not None
    assert image.shape == (3, 2)
    assert np.array_equal(image, data.T)
    assert ax.get_title() == "t"
    assert [t.get_text() for t in ax.get_yticklabels()] == ["A", "B", "C"]
    plt.close(fig)


def test_system_graph_exact(xor_system):
    from pyphi.visualize.connectivity import _system_graph

    g, colors = _system_graph(xor_system)
    assert sorted(g.nodes) == ["A", "B", "C"]
    # xor connectivity: all off-diagonal edges.
    assert len(g.edges) == 6
    assert ("A", "A") not in g.edges
    # All units are in the system, state (0, 0, 0).
    assert colors == ["lightblue"] * 3


def test_plot_system_draws_and_returns_figure_and_axes(xor_system):
    from pyphi.visualize.connectivity import plot_system

    fig, ax = plt.subplots()
    assert plot_system(xor_system, ax=ax) == (fig, ax)
    labels = sorted(t.get_text() for t in ax.texts)
    assert labels == ["A", "B", "C"]
    plt.close(fig)


def test_matplotlib_helpers_return_figure_and_axes():
    import networkx as nx

    from pyphi.visualize import ising
    from pyphi.visualize import plot_graph

    results = [
        plot_graph(nx.DiGraph([(0, 1)]), ax=plt.figure().gca()),
        ising.plot(np.array([[0.0, 1.0], [1.0, 0.0]]), temperature=1.0, field=0.0),
        ising.plot_sigmoid(np.linspace(-1, 1, 5), ax=plt.figure().gca()),
    ]
    for fig, ax in results:
        assert isinstance(fig, matplotlib.figure.Figure)
        assert ax.figure is fig
        plt.close(fig)


def test_plot_tpm_exported_and_labeled():
    from pyphi.visualize import plot_tpm

    tpm = np.eye(4)
    fig, ax = plot_tpm(tpm)
    image = ax.get_images()[0].get_array()
    assert image is not None
    assert np.array_equal(image, tpm)
    # 2-bit state labels on both axes (little-endian: first unit varies
    # fastest, per pyphi.utils.all_states).
    assert [t.get_text() for t in ax.get_xticklabels()] == ["00", "10", "01", "11"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["00", "10", "01", "11"]
    plt.close(fig)


def test_ising_state_energies_exact():
    from pyphi.visualize.ising import _state_energies

    w = np.array([[0.0, 1.0], [1.0, 0.0]])
    data = _state_energies(w, temperature=1.0, field=0.0)
    assert list(data["state"]) == ["00", "10", "01", "11"]
    assert list(data["energy"]) == [-1.0, -1.0, 1.0, 1.0]
    on = pytest.approx(0.731059, abs=1e-5)
    off = pytest.approx(0.268941, abs=1e-5)
    assert list(data["probability"]) == [off, off, on, on]


def test_ising_plot_smoke():
    from pyphi.visualize.ising import plot

    w = np.array([[0.0, 1.0], [1.0, 0.0]])
    fig, ax = plot(w, temperature=1.0, field=0.0)
    assert ax.figure is fig
    plt.close(fig)


def _k3_system():
    """A two-unit ternary system in state (2, 0) — both units in the system."""
    import pyphi

    rng = np.random.default_rng(2026)

    def marginal():
        m = rng.uniform(size=(3, 3, 3))
        return m / m.sum(axis=-1, keepdims=True)

    substrate = pyphi.Substrate(
        marginals=[marginal(), marginal()], state_space=(0, 1, 2)
    )
    return pyphi.System(substrate, state=(2, 0))


def test_system_graph_kary_colors():
    from matplotlib.colors import to_rgb

    from pyphi.visualize.connectivity import _system_graph

    _g, colors = _system_graph(_k3_system())
    assert len(colors) == 2
    # In-system units interpolate lightblue -> darkblue by state intensity:
    # state 2 of 3 is the dark end, state 0 the light end.
    assert np.allclose(colors[0], to_rgb("darkblue"))
    assert np.allclose(colors[1], to_rgb("lightblue"))


def test_plot_system_kary_draws():
    from pyphi.visualize.connectivity import plot_system

    fig, ax = plt.subplots()
    plot_system(_k3_system(), ax=ax)
    assert len(ax.texts) == 2
    plt.close(fig)


def test_plot_tpm_kary_integer_labels():
    from pyphi.visualize import plot_tpm

    tpm = np.full((3, 3), 1 / 3)
    fig, ax = plot_tpm(tpm)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "1", "2"]
    plt.close(fig)


def test_plot_tpm_nonsquare_uses_integer_labels():
    from pyphi.visualize import plot_tpm

    # A 16x4 array is not a state-by-state TPM; bit-string labels would be
    # wrong on both axes, so integer state indices are used.
    tpm = np.full((16, 4), 0.25)
    fig, ax = plot_tpm(tpm)
    assert [t.get_text() for t in ax.get_xticklabels()] == [str(i) for i in range(4)]
    assert [t.get_text() for t in ax.get_yticklabels()] == [str(i) for i in range(16)]
    plt.close(fig)


def test_plot_tpm_explicit_states():
    from pyphi.visualize import plot_tpm

    tpm = np.full((3, 3), 1 / 3)
    fig, ax = plot_tpm(tpm, states=["L", "M", "H"])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["L", "M", "H"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["L", "M", "H"]
    plt.close(fig)


# --- plot_dynamics: one color per state -----------------------------------


def test_plot_dynamics_gives_every_state_of_a_kary_unit_its_own_color():
    """A fixed 0-to-1 color range draws the states 1 and 2 of a ternary
    unit in the same color."""
    from pyphi.visualize.dynamics import plot_dynamics

    data = np.array([[0, 1, 2], [2, 2, 0]])
    fig, ax = plot_dynamics(data)
    image = ax.get_images()[0]
    assert image.get_clim() == (-0.5, 2.5)
    assert image.cmap.N == 3
    colors = {state: tuple(image.cmap(image.norm(state))) for state in (0, 1, 2)}
    assert len(set(colors.values())) == 3
    plt.close(fig)


def test_plot_dynamics_binary_colors_are_the_ends_of_the_colormap():
    from pyphi.visualize.dynamics import plot_dynamics

    fig, ax = plot_dynamics(np.array([[0, 1], [1, 0]]))
    image = ax.get_images()[0]
    base = plt.get_cmap(plt.rcParams["image.cmap"])
    assert np.allclose(image.cmap(image.norm(0)), base(0.0))
    assert np.allclose(image.cmap(image.norm(1)), base(1.0))
    # An all-zero trajectory keeps the two-state scale.
    fig2, ax2 = plot_dynamics(np.zeros((3, 2), dtype=int))
    assert ax2.get_images()[0].get_clim() == (-0.5, 1.5)
    plt.close(fig)
    plt.close(fig2)


def test_plot_dynamics_num_states_fixes_the_scale():
    from pyphi.visualize.dynamics import plot_dynamics

    fig, ax = plot_dynamics(np.array([[0, 1], [1, 0]]), num_states=4)
    assert ax.get_images()[0].get_clim() == (-0.5, 3.5)
    plt.close(fig)
    with pytest.raises(ValueError, match="holds the state 2, but num_states is 2"):
        plot_dynamics(np.array([[0, 2]]), num_states=2)
    with pytest.raises(ValueError, match="non-negative"):
        plot_dynamics(np.array([[0, -1]]))
    plt.close("all")


def test_plot_dynamics_redrawing_into_axes_keeps_one_colorbar():
    """A second call into the same axes replaces the first colorbar."""
    from pyphi.visualize.dynamics import plot_dynamics

    fig, ax = plt.subplots()
    plot_dynamics(np.array([[0, 1], [1, 0]]), ax=ax)
    assert len(fig.axes) == 2
    returned = plot_dynamics(np.array([[0, 2], [1, 0]]), ax=ax)
    assert returned == (fig, ax)
    assert len(fig.axes) == 2
    assert [t.get_text() for t in fig.axes[1].get_yticklabels()] == ["0", "1", "2"]
    plt.close(fig)


# --- state_by_state and plot_tpm on substrates ----------------------------


def _reference_state_by_state(substrate):
    """The matrix entry by entry: the product over units of each unit's
    next-state probability, read from the joint conditional array."""
    from pyphi import utils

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
    from pyphi.visualize.connectivity import state_by_state

    substrate = random_substrate(alphabet, seed=2026)
    found = state_by_state(substrate)
    num_states = int(np.prod(alphabet))
    assert found.shape == (num_states, num_states)
    np.testing.assert_allclose(found, _reference_state_by_state(substrate), atol=1e-14)
    np.testing.assert_allclose(found.sum(axis=1), 1.0)
    # The TPM object gives the same matrix as the substrate that holds it.
    assert np.array_equal(state_by_state(substrate.factored_tpm), found)


def test_state_by_state_of_a_deterministic_example_is_little_endian():
    """Row and column order is that of ``utils.all_states``: the first unit
    varies fastest."""
    from pyphi import examples
    from pyphi import utils
    from pyphi.visualize.connectivity import state_by_state

    substrate = examples.basic_substrate()
    matrix = state_by_state(substrate)
    states = list(utils.all_states(3))
    system_state = (1, 0, 0)
    row = matrix[states.index(system_state)]
    assert sorted(row) == [0.0] * 7 + [1.0]
    # OR, COPY, XOR of the basic example: (1, 0, 0) is followed by (0, 0, 1).
    assert states[int(row.argmax())] == (0, 0, 1)


def test_plot_tpm_draws_a_substrate_with_its_own_state_labels():
    from pyphi import examples
    from pyphi.visualize import plot_tpm
    from pyphi.visualize.connectivity import state_by_state

    substrate = examples.basic_substrate()
    for argument in (substrate, substrate.factored_tpm):
        fig, ax = plot_tpm(argument)
        image = ax.get_images()[0].get_array()
        assert np.array_equal(image, state_by_state(substrate))
        expected = ["000", "100", "010", "110", "001", "101", "011", "111"]
        assert [t.get_text() for t in ax.get_xticklabels()] == expected
        assert [t.get_text() for t in ax.get_yticklabels()] == expected
        plt.close(fig)


def test_plot_tpm_labels_a_mixed_alphabet_substrate_by_state():
    """Nine states of two ternary units are not labeled as integer indices
    or as bit strings: each label gives the two units' states."""
    from pyphi.visualize import plot_tpm

    fig, ax = plot_tpm(random_substrate((3, 3), seed=1))
    expected = ["00", "10", "20", "01", "11", "21", "02", "12", "22"]
    assert [t.get_text() for t in ax.get_xticklabels()] == expected
    plt.close(fig)
    # A bare 4 × 4 array is read as two binary units. A substrate of one
    # four-state unit is labeled with that unit's four states.
    fig, ax = plot_tpm(random_substrate((4,), seed=1))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2", "3"]
    plt.close(fig)
    fig, ax = plot_tpm(random_substrate((3, 2), seed=1))
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "00",
        "10",
        "20",
        "01",
        "11",
        "21",
    ]
    plt.close(fig)


def test_plot_tpm_refuses_a_state_space_too_large_to_draw():
    """Thirteen binary units are 8,192 states and 67 million cells; the
    refusal comes before the matrix is built."""
    import pyphi
    from pyphi.visualize import plot_tpm
    from pyphi.visualize.connectivity import MAX_TPM_STATES
    from pyphi.visualize.connectivity import state_by_state

    n = 13
    # Every unit has no inputs and is ON with probability one half.
    marginals = [np.full((*((1,) * n), 2), 0.5) for _ in range(n)]
    substrate = pyphi.Substrate(marginals=marginals, cm=np.zeros((n, n), dtype=int))
    assert 2**n > MAX_TPM_STATES
    for function in (plot_tpm, state_by_state):
        with pytest.raises(ValueError, match="8,192 states") as excinfo:
            function(substrate)
        assert "max_states=None" in str(excinfo.value)
    with pytest.raises(ValueError, match="more than the 4 states"):
        state_by_state(random_substrate((2, 2, 2), seed=0), max_states=4)
    assert state_by_state(random_substrate((2, 2), seed=0), max_states=4).shape == (
        4,
        4,
    )
    # A bare array is held to the same limit.
    with pytest.raises(ValueError, match="5,000 states"):
        plot_tpm(np.zeros((5000, 2)))
    assert not plt.get_fignums()


def test_plot_tpm_explains_what_it_cannot_draw():
    from pyphi import examples
    from pyphi.visualize import plot_tpm

    with pytest.raises(TypeError, match=r"not a System; pass system\.substrate"):
        plot_tpm(examples.basic_system())
    with pytest.raises(TypeError, match="does not hold numbers"):
        plot_tpm(np.array([["a", "b"], ["c", "d"]], dtype=object))
    with pytest.raises(ValueError, match=r"2-D array, but got one of shape \(2, 2, 2\)"):
        plot_tpm(np.zeros((2, 2, 2)))
    assert not plt.get_fignums()


# --- plot_system and plot_graph -------------------------------------------


def test_plot_system_draws_a_substrate():
    from pyphi import examples
    from pyphi.visualize.connectivity import plot_system

    substrate = examples.basic_substrate()
    fig, ax = plt.subplots()
    assert plot_system(substrate, ax=ax) == (fig, ax)
    assert sorted(t.get_text() for t in ax.texts) == ["A", "B", "C"]
    plt.close(fig)
    with pytest.raises(TypeError, match="a System or a Substrate, not a int"):
        plot_system(3)


def test_plot_graph_reads_a_connectivity_matrix():
    from pyphi.visualize import plot_graph

    cm = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    fig, ax = plt.subplots()
    assert plot_graph(cm, ax=ax) == (fig, ax)
    assert sorted(t.get_text() for t in ax.texts) == ["0", "1", "2"]
    plt.close(fig)
    for wrong in (np.zeros((2, 3)), np.zeros(4), object()):
        with pytest.raises(TypeError, match="square connectivity matrix"):
            plot_graph(wrong)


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


def test_a_flat_array_is_over_binary_units_or_numbered_states():
    _, axes = visualize.plot_distribution(np.full(8, 1 / 8), unit_labels="ABC")
    assert names(axes.xaxis) == ["000", "100", "010", "110", "001", "101", "011", "111"]
    assert axes.get_xlabel() == "state of ABC"
    _, axes = visualize.plot_distribution(np.full(9, 1 / 9))
    assert names(axes.xaxis) == list("012345678")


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
