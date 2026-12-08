"""Tests for the auxiliary visualize modules (matplotlib-based)."""

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pytest


@pytest.fixture(scope="module")
def xor_system():
    from pyphi import examples

    return examples.xor_system()


def test_plot_dynamics_returns_figure_without_showing():
    from pyphi.visualize.dynamics import plot_dynamics

    data = np.array([[0, 1, 0], [1, 0, 1]])  # (timesteps=2, units=3)
    fig, ax = plot_dynamics(data, node_labels=["A", "B", "C"], title="t")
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


def test_distribution_frame_exact():
    from pyphi.visualize.distribution import _distribution_frame

    d = np.array([0.5, 0.25, 0.125, 0.125])
    frame, default_label = _distribution_frame([d])
    assert list(frame["state"]) == ["00", "10", "01", "11"]
    assert list(frame["probability"]) == [0.5, 0.25, 0.125, 0.125]
    assert set(frame["hue"]) == {"0"}
    assert default_label == "AB"


def test_distribution_frame_multiple_with_labels():
    from pyphi.visualize.distribution import _distribution_frame

    d = np.array([0.5, 0.5])
    frame, _ = _distribution_frame([d, d], labels=["x", "y"])
    assert len(frame) == 4
    assert list(frame["hue"]) == ["x", "x", "y", "y"]


def test_distribution_frame_validates():
    from pyphi.visualize.distribution import _distribution_frame

    with pytest.raises(ValueError, match="sum to 1"):
        _distribution_frame([np.array([0.5, 0.6])])
    # Disabled validation lets unnormalized data through.
    frame, _ = _distribution_frame([np.array([0.5, 0.6])], validate=False)
    assert len(frame) == 2


def test_distribution_frame_large_uses_integer_states():
    from pyphi.visualize.distribution import _distribution_frame

    d = np.full(128, 1 / 128)
    frame, default_label = _distribution_frame([d])
    assert default_label is None
    assert list(frame["state"])[:3] == [0, 1, 2]


def test_plot_distribution_bars():
    from pyphi.visualize import plot_distribution

    fig, ax = plot_distribution(np.array([0.5, 0.25, 0.125, 0.125]))
    assert sum(len(c) for c in ax.containers) == 4
    plt.close(fig)


@pytest.fixture(scope="module")
def xor_sia(xor_system):
    return xor_system.sia()


def test_repertoire_comparison_values(xor_system, xor_sia):
    from pyphi.direction import Direction
    from pyphi.visualize.distribution import _repertoire_comparison

    reps = _repertoire_comparison(xor_system, xor_sia)
    assert set(reps) == {Direction.CAUSE, Direction.EFFECT}
    for by_label in reps.values():
        assert set(by_label) == {"unpartitioned", "partitioned"}
        for r in by_label.values():
            assert r.shape == (2, 2, 2)
    # Partitioning changes the repertoires.
    cause = reps[Direction.CAUSE]
    assert not np.allclose(cause["unpartitioned"], cause["partitioned"])
    # Forward repertoires are unnormalized.
    assert cause["unpartitioned"].sum() == pytest.approx(2.0)


def test_plot_repertoires_smoke(xor_system, xor_sia):
    from pyphi.visualize.distribution import plot_repertoires

    fig, axes = plot_repertoires(xor_system, xor_sia)
    assert len(axes) == 2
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


def _random_substrate(alphabet, seed):
    """A substrate whose unit ``i`` has ``alphabet[i]`` states, with random
    conditional probabilities."""
    import pyphi

    rng = np.random.default_rng(seed)
    marginals = []
    for size in alphabet:
        marginal = rng.uniform(size=(*alphabet, size))
        marginals.append(marginal / marginal.sum(axis=-1, keepdims=True))
    return pyphi.Substrate(
        marginals=marginals,
        state_space=tuple(tuple(range(size)) for size in alphabet),
    )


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

    substrate = _random_substrate(alphabet, seed=2026)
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

    fig, ax = plot_tpm(_random_substrate((3, 3), seed=1))
    expected = ["00", "10", "20", "01", "11", "21", "02", "12", "22"]
    assert [t.get_text() for t in ax.get_xticklabels()] == expected
    plt.close(fig)
    # A bare 4 × 4 array is read as two binary units. A substrate of one
    # four-state unit is labeled with that unit's four states.
    fig, ax = plot_tpm(_random_substrate((4,), seed=1))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2", "3"]
    plt.close(fig)
    fig, ax = plot_tpm(_random_substrate((3, 2), seed=1))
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
        state_by_state(_random_substrate((2, 2, 2), seed=0), max_states=4)
    assert state_by_state(_random_substrate((2, 2), seed=0), max_states=4).shape == (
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


# --- plot_distribution and plot_repertoires -------------------------------


def test_plot_distribution_needs_a_distribution():
    from pyphi.visualize import plot_distribution

    with pytest.raises(TypeError, match="at least one distribution"):
        plot_distribution()
    assert not plt.get_fignums()


def test_distribution_frame_reads_kary_states_off_a_repertoire():
    """A repertoire with one axis per unit carries its alphabet: nine states
    of two ternary units are not labeled as integers."""
    from pyphi.visualize.distribution import _distribution_frame

    repertoire = np.full((3, 3), 1 / 9)
    frame, default_label = _distribution_frame([repertoire])
    assert list(frame["state"]) == ["00", "10", "20", "01", "11", "21", "02", "12", "22"]
    assert default_label == "AB"
    # Axes of length 1 are units outside the purview.
    frame, default_label = _distribution_frame([np.full((3, 1, 2), 1 / 6)])
    assert list(frame["state"]) == ["00", "10", "20", "01", "11", "21"]
    assert default_label == "AB"
    # A flat vector of the same length carries no alphabet.
    frame, default_label = _distribution_frame([np.full(9, 1 / 9)])
    assert list(frame["state"]) == list(range(9))
    assert default_label is None


def test_plot_distribution_legend_only_for_named_or_several_series():
    from pyphi.visualize import plot_distribution

    d = np.array([0.5, 0.25, 0.125, 0.125])
    fig, ax = plot_distribution(d)
    assert ax.get_legend() is None
    plt.close(fig)
    fig, ax = plot_distribution(d, labels=["observed"])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["observed"]
    plt.close(fig)
    fig, ax = plot_distribution(d, d)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0", "1"]
    plt.close(fig)


def test_plot_repertoires_labels_each_panel_with_its_own_quantity(xor_system, xor_sia):
    """The cause panel shows a likelihood over cause states (its bars sum to
    2 here), so it is not labeled as a distribution over them."""
    from pyphi.visualize.distribution import plot_repertoires

    fig, (cause, effect) = plot_repertoires(xor_system, xor_sia)
    assert cause.get_ylabel() == "Pr(current state | cause state)"
    assert effect.get_ylabel() == "Pr(effect state | current state)"
    assert cause.get_ylabel() != effect.get_ylabel()
    unpartitioned = cause.containers[0]
    assert sum(bar.get_height() for bar in unpartitioned) == pytest.approx(2.0)
    assert sum(bar.get_height() for bar in effect.containers[0]) == pytest.approx(1.0)
    plt.close(fig)
    fig, (cause, _) = plot_repertoires(xor_system, xor_sia, y_label="likelihood")
    assert cause.get_ylabel() == "likelihood"
    plt.close(fig)


def test_plot_repertoires_accepts_an_analysis():
    import pyphi
    from pyphi import examples
    from pyphi.visualize.distribution import plot_repertoires

    system = examples.xor_system()
    with pyphi.config.override(progress_bars=False):
        analysis = pyphi.analyze(examples.xor_substrate(), (0, 0, 0))
    fig, axes = plot_repertoires(system, analysis)
    assert len(axes) == 2
    plt.close(fig)


def test_plot_repertoires_explains_an_iit3_configuration(xor_system, xor_sia):
    """IIT 3.0 has no forward repertoires to compare; the refusal names the
    setting and creates no figure."""
    from pyphi.visualize.distribution import plot_repertoires
    from test.conftest import IIT_3_CONFIG

    with IIT_3_CONFIG, pytest.raises(NotImplementedError) as excinfo:
        plot_repertoires(xor_system, xor_sia)
    message = str(excinfo.value)
    assert "forward repertoires of IIT 4.0" in message
    assert "mechanism_phi_measure = " in message
    assert not plt.get_fignums()
