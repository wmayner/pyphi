"""Tests for lazy visualization dependencies, numerical edge cases, Theme
unification, projection optimizations, and PyPhi 2.0 result renderers."""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.visualize import DEFAULT_THEME
from pyphi.visualize import Theme
from test.conftest import IIT_4_CONFIG

# ---------------------------------------------------------------------------
# 1. Lazy optional-dependency isolation (verified in fresh subprocesses)
# ---------------------------------------------------------------------------


def _run_with_blocked(
    blocked: tuple[str, ...], body: str
) -> subprocess.CompletedProcess:
    """Execute ``body`` in a fresh Python process where importing any package
    in ``blocked`` raises ModuleNotFoundError."""
    script = f"""
import importlib.abc
import sys

BLOCKED = {set(blocked)!r}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ModuleNotFoundError(f"blocked optional dep: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
{body}
"""
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )


def test_pure_visualize_primitives_need_no_plotting_packages():
    """Importing pyphi.visualize, Theme, HypergraphGeometry, project_ces, and
    state_by_state must succeed with ZERO plotting backends installed."""
    proc = _run_with_blocked(
        ("matplotlib", "plotly", "seaborn", "networkx"),
        """
import pyphi
from pyphi import examples, visualize
from pyphi.visualize import DEFAULT_THEME, HypergraphGeometry, Theme, project_ces, state_by_state
from pyphi.visualize.render._hypergraph_layout import _positions_3d

sub = examples.basic_substrate()
mat = state_by_state(sub)
assert mat.shape == (8, 8)
ces = examples.xor_system().ces()
proj = project_ces(ces)
assert len(proj.nodes) == 4
epos, mpos = _positions_3d(proj, HypergraphGeometry(), layout="embedding")
assert len(epos) == 8 and len(mpos) == 4
""",
    )
    assert proc.returncode == 0, proc.stderr


def test_plotly_views_need_only_plotly():
    """Plotly views (plot_ces and workflow plots) work when matplotlib,
    seaborn, and networkx are absent."""
    pytest.importorskip("plotly")
    proc = _run_with_blocked(
        ("matplotlib", "seaborn", "networkx"),
        """
import pyphi
from pyphi import examples
from pyphi.visualize import plot_ces, plot_sweep

ces = examples.xor_system().ces()
for view in ("lattice", "hypergraph", "scatter", "matrix", "spectrum"):
    fig = plot_ces(ces, view=view)
    assert hasattr(fig, "write_html")
sweep_res = pyphi.sweep(examples.basic_substrate(), states=[(1, 0, 0), (0, 0, 1)])
assert hasattr(plot_sweep(sweep_res), "write_html")
""",
    )
    assert proc.returncode == 0, proc.stderr


def test_matplotlib_tpm_and_dynamics_need_only_matplotlib():
    """plot_tpm and plot_dynamics work when plotly, seaborn, and networkx are
    absent."""
    proc = _run_with_blocked(
        ("plotly", "seaborn", "networkx"),
        """
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg", force=True)
import numpy as np
from pyphi import examples
from pyphi.visualize import plot_dynamics, plot_tpm

fig1, ax1 = plot_tpm(examples.basic_substrate())
fig2, ax2 = plot_dynamics(np.array([[0, 1], [1, 0]]))
assert fig1 is ax1.figure and fig2 is ax2.figure
""",
    )
    assert proc.returncode == 0, proc.stderr


def test_missing_backend_raises_missing_optional_dependencies_error():
    """Calling a Plotly renderer without plotly raises MissingOptionalDependenciesError
    mentioning pyphi[visualize] and plotly."""
    proc = _run_with_blocked(
        ("plotly",),
        """
from pyphi import examples
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.visualize import plot_ces

ces = examples.xor_system().ces()
try:
    plot_ces(ces, view="lattice")
except MissingOptionalDependenciesError as err:
    msg = str(err)
    assert "pyphi[visualize]" in msg
    assert "plotly" in msg
else:
    raise AssertionError("expected MissingOptionalDependenciesError")
""",
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Numerical edge cases: rescale & saturated inf analytical totals
# ---------------------------------------------------------------------------


def test_rescale_handles_empty_inf_and_nan_without_producing_nan():
    from pyphi.visualize.render.common import rescale

    assert rescale([], 10.0, 36.0) == []
    assert rescale([5.0, 5.0], 10.0, 36.0) == [23.0, 23.0]

    # Saturated +inf alongside finite values: strictly monotonic, zero NaNs.
    out = rescale([0.0, 5.0, 10.0, math.inf], 10.0, 36.0)
    assert all(math.isfinite(x) for x in out)
    assert out[0] == pytest.approx(10.0)
    assert out[0] < out[1] < out[2] < out[3]
    assert out[3] == pytest.approx(36.0)

    # -inf, finite, +inf, nan.
    mixed = rescale([-math.inf, 1.0, 2.0, math.inf, math.nan], 10.0, 30.0)
    assert all(math.isfinite(x) for x in mixed)
    assert mixed[0] == pytest.approx(10.0)
    assert mixed[3] == pytest.approx(30.0)
    assert mixed[4] == pytest.approx(20.0)
    assert mixed[0] < mixed[1] < mixed[2] < mixed[3]

    # Only non-finite values.
    only_inf = rescale([-math.inf, math.nan, math.inf], 4.0, 20.0)
    assert only_inf == [4.0, 12.0, 20.0]


def test_saturated_inf_sum_phi_relations_renders_cleanly_in_all_views():
    """Simulates large-N AnalyticalRelations overflow where sum_phi_relations
    saturates to +inf on some distinctions."""
    pytest.importorskip("plotly")
    from pyphi.visualize.projection import project_ces
    from pyphi.visualize.render.hypergraph import render_hypergraph
    from pyphi.visualize.render.lattice import render_lattice
    from pyphi.visualize.render.scatter import render_scatter

    proj = project_ces(examples.xor_system().ces())
    saturated_nodes = tuple(
        dataclasses.replace(n, sum_phi_relations=math.inf) if i == 0 else n
        for i, n in enumerate(proj.nodes)
    )
    saturated_faces = tuple(
        dataclasses.replace(f, phi=math.inf) if i == 0 else f
        for i, f in enumerate(proj.faces)
    )
    saturated = dataclasses.replace(proj, nodes=saturated_nodes, faces=saturated_faces)

    lat_fig = render_lattice(saturated, DEFAULT_THEME)
    lat_sizes = list(lat_fig.data[1].marker.size)
    assert all(math.isfinite(s) for s in lat_sizes)
    assert lat_sizes[0] == pytest.approx(DEFAULT_THEME.node_size_range[1])

    scat_fig = render_scatter(saturated, DEFAULT_THEME)
    scat_sizes = list(scat_fig.data[0].marker.size)
    assert all(math.isfinite(s) for s in scat_sizes)
    assert scat_sizes[0] == pytest.approx(DEFAULT_THEME.node_size_range[1])

    hyp_fig = render_hypergraph(saturated, DEFAULT_THEME)
    hub = next(t for t in hyp_fig.data if getattr(t, "mode", None) == "markers")
    assert all(math.isfinite(s) for s in hub.marker.size)


# ---------------------------------------------------------------------------
# 3. Projection algorithm equivalence + k-ary / scoped CES / label_separator
# ---------------------------------------------------------------------------


def test_inclusion_order_matches_naive_across_random_posets_and_empty():
    from pyphi.visualize.projection import InclusionOrder
    from pyphi.visualize.projection import _inclusion_order

    assert _inclusion_order(()) == InclusionOrder(covers=(), rank=(), size=())

    def naive(unit_sets):
        n = len(unit_sets)
        below = [set() for _ in range(n)]
        for a in range(n):
            for b in range(n):
                if a != b and unit_sets[b] < unit_sets[a]:
                    below[a].add(b)
        covers = tuple(
            tuple(
                sorted(
                    b
                    for b in below[a]
                    if not any(b in below[c] for c in below[a] if c != b)
                )
            )
            for a in range(n)
        )
        memo = {}

        def longest(a):
            if a not in memo:
                memo[a] = 1 + max(longest(b) for b in below[a]) if below[a] else 0
            return memo[a]

        return InclusionOrder(
            covers=covers,
            rank=tuple(longest(a) for a in range(n)),
            size=tuple(len(s) for s in unit_sets),
        )

    rng = np.random.default_rng(123)
    for _ in range(20):
        n_units = int(rng.integers(3, 10))
        n_sets = int(rng.integers(1, 35))
        sets = tuple(
            frozenset(int(u) for u in range(n_units) if rng.random() < 0.45)
            for _ in range(n_sets)
        )
        assert _inclusion_order(sets) == naive(sets)


def test_label_separator_propagates_to_lattice_scatter_and_hypergraph_hover():
    pytest.importorskip("plotly")
    from pyphi.visualize import plot_ces

    ces = examples.xor_system().ces()
    with pyphi.config.override(label_separator=","):
        lat = plot_ces(ces, view="lattice").data[1]
        scat = plot_ces(ces, view="scatter").data[0]
        assert any("mechanism A,B" in h for h in lat.hovertext)
        assert any("mechanism A,B" in h for h in scat.hovertext)
        hyp = plot_ces(ces, view="hypergraph")
        hub = next(t for t in hyp.data if getattr(t, "mode", None) == "markers")
        # Multi-unit overlaps use the separator in hypergraph face hover.
        assert any("overlap:" in h for h in hub.hovertext)


def test_scoped_and_kary_ces_render_all_five_views():
    pytest.importorskip("plotly")
    from pyphi.visualize import plot_ces

    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        sub = examples.iit4_2023_fig1a_substrate()
        scoped = pyphi.analyze(sub, (1, 0, 0), scope=pyphi.CESScope.up_to_order(2))
        for view in ("lattice", "hypergraph", "scatter", "matrix", "spectrum"):
            fig = scoped.plot(view=view)
            assert fig is not None

        # 2-unit ternary system with positive distinctions (copy + mod-3 sum).
        m0 = np.full((3, 3, 3), 0.05)
        m1 = np.full((3, 3, 3), 0.05)
        for s0 in range(3):
            for s1 in range(3):
                m0[s0, s1, s1] = 0.9
                m1[s0, s1, (s0 + s1) % 3] = 0.9
        k3 = pyphi.Substrate(marginals=[m0, m1], state_space=(0, 1, 2))
        k3_ces = pyphi.System(k3, (1, 2)).ces()
        assert len(k3_ces.distinctions) > 0
        for view in ("lattice", "hypergraph", "scatter", "matrix", "spectrum"):
            fig = plot_ces(k3_ces, view=view)
            assert fig is not None


# ---------------------------------------------------------------------------
# 4. Matplotlib modernization, Theme support, OO purity, Substrate.plot
# ---------------------------------------------------------------------------


def test_matplotlib_theme_applies_consistently_across_helpers():
    from pyphi.visualize import ising
    from pyphi.visualize import plot_distribution
    from pyphi.visualize import plot_dynamics
    from pyphi.visualize import plot_graph
    from pyphi.visualize import plot_repertoires
    from pyphi.visualize import plot_system
    from pyphi.visualize import plot_tpm

    dark = dataclasses.replace(DEFAULT_THEME, background="#111111", colorscale="Plasma")
    sys_xor = examples.xor_system()
    sia_xor = sys_xor.sia()

    fig, ax = plot_tpm(examples.basic_substrate(), theme=dark)
    assert ax.get_images()[0].cmap.name == "plasma"
    assert fig.patch.get_facecolor()[:3] == pytest.approx((17 / 255,) * 3)
    plt.close(fig)

    fig, ax = plot_dynamics(np.array([[0, 1], [1, 0]]), theme=dark)
    assert ax.get_images()[0].cmap.name == "plasma"
    assert fig.patch.get_facecolor()[:3] == pytest.approx((17 / 255,) * 3)
    plt.close(fig)

    fig, ax = plot_system(sys_xor, ax=plt.subplots()[1], theme=dark)
    assert fig.patch.get_facecolor()[:3] == pytest.approx((17 / 255,) * 3)
    plt.close(fig)

    fig, ax = plot_graph(np.array([[0, 1], [1, 0]]), ax=plt.subplots()[1], theme=dark)
    assert fig.patch.get_facecolor()[:3] == pytest.approx((17 / 255,) * 3)
    plt.close(fig)

    fig, ax = plot_distribution(np.array([0.25, 0.75]), theme=dark)
    assert fig.patch.get_facecolor()[:3] == pytest.approx((17 / 255,) * 3)
    plt.close(fig)

    fig, (cause_ax, effect_ax) = plot_repertoires(sys_xor, sia_xor, theme=dark)
    assert fig.patch.get_facecolor()[:3] == pytest.approx((17 / 255,) * 3)
    assert cause_ax.title.get_color() == dark.cause_color
    assert effect_ax.title.get_color() == dark.effect_color
    plt.close(fig)

    fig, ax = ising.plot(
        np.array([[0.0, 1.0], [1.0, 0.0]]), temperature=1.0, field=0.0, theme=dark
    )
    assert fig.patch.get_facecolor()[:3] == pytest.approx((17 / 255,) * 3)
    plt.close(fig)


def test_plot_distribution_and_plot_tpm_respect_explicit_ax_without_gcf_leak():
    from pyphi.visualize import plot_distribution
    from pyphi.visualize import plot_tpm

    fig_target, ax_target = plt.subplots()
    fig_other, _ = plt.subplots()  # now plt.gcf() is fig_other!
    assert plt.gcf() is fig_other

    ret_fig, ret_ax = plot_distribution(np.array([0.5, 0.5]), ax=ax_target)
    assert ret_fig is fig_target and ret_ax is ax_target

    fig_tpm_target, ax_tpm_target = plt.subplots()
    fig_tpm_other, _ = plt.subplots()
    assert plt.gcf() is fig_tpm_other
    ret_fig2, ret_ax2 = plot_tpm(np.eye(2), ax=ax_tpm_target)
    assert ret_fig2 is fig_tpm_target and ret_ax2 is ax_tpm_target
    plt.close("all")


def test_substrate_plot_vectorized_matches_state_by_state():
    from pyphi.visualize import state_by_state

    rng = np.random.default_rng(7)
    marginals = [
        (m := rng.uniform(size=(3, 2, k))) / m.sum(axis=-1, keepdims=True)
        for k in (3, 2)
    ]
    sub = pyphi.Substrate(marginals=marginals, state_space=(("a", "b", "c"), (0, 1)))
    fig, ax = sub.plot()
    img = ax.get_images()[0].get_array()
    np.testing.assert_allclose(img, state_by_state(sub), atol=1e-14)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. PyPhi 2.0 result renderers and .plot() hooks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def workflow_results():
    """Shared lightweight 2.0 workflow results on a 3-unit substrate."""
    from pyphi.substrate_generator import ising

    weights = np.array([[-0.2, 0.7, 0.2], [0.7, -0.2, 0.0], [0.0, -0.8, 0.2]])
    state = (1, 0, 0)
    with IIT_4_CONFIG, pyphi.config.override(parallel=False, progress_bars=False):
        sub = examples.iit4_2023_fig1a_substrate()
        axis_1d = pyphi.weight_axis(
            [ising.probability] * 3, weights, (0, 1), temperature=0.25
        )
        section = pyphi.landscape_section(axis_1d, state, np.linspace(0.2, 1.0, 7))
        opt = pyphi.optimize(
            pyphi.weight_axes(
                [ising.probability] * 3, weights, [(0, 1)], temperature=0.25
            ),
            state,
            [(0.1, 1.2)],
            seed=7,
            popsize=3,
            maxiter=2,
        )
        traj = sub.simulate(state, timesteps=80, seed=11)
        sub_post = pyphi.estimate_substrate(traj, regime="observational")
        phi_post = pyphi.phi_posterior(sub_post, state, n_samples=10, seed=5)
        sweep_1d = pyphi.sweep(sub, states=[(1, 0, 0), (0, 1, 0), (0, 0, 1)])
        sweep_2d = pyphi.sweep(
            sub, states=[(1, 0, 0), (0, 1, 0)], subsets=[(0, 1), (0, 1, 2)]
        )
        sweep_3d = pyphi.sweep(
            {"a": sub, "b": examples.basic_substrate()},
            states=[(1, 0, 0), (0, 0, 1)],
            subsets=[(0, 1), (0, 1, 2)],
        )
        traj_analysis = pyphi.analyze_trajectory(sub, traj[:15], compute="sia")
        complexes_res = pyphi.analyze(sub, state, grains=True)
        a = pyphi.analyze(sub, (1, 0, 0))
        b = pyphi.analyze(sub, (0, 1, 1))
        diff = a.diff(b)
        same_diff = a.diff(a)
    return {
        "section": section,
        "opt": opt,
        "sub_post": sub_post,
        "phi_post": phi_post,
        "sweep_1d": sweep_1d,
        "sweep_2d": sweep_2d,
        "sweep_3d": sweep_3d,
        "traj": traj_analysis,
        "complexes": complexes_res,
        "diff": diff,
        "same_diff": same_diff,
    }


def test_landscape_plot_and_margins(workflow_results):
    go = pytest.importorskip("plotly.graph_objects")
    section = workflow_results["section"]

    fig = section.plot()
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1

    fig_multi = section.plot(y=("phi", "signed_phi"), show_margins=True)
    assert isinstance(fig_multi, go.Figure)
    assert len(fig_multi.data) >= 2

    with pytest.raises(ValueError, match="unknown column"):
        section.plot(y="nonexistent")

    # Empty section renders cleanly with annotation.
    empty = dataclasses.replace(section, df=section.df.iloc[:0], sias=[], skipped=[0.5])
    fig_empty = empty.plot()
    assert isinstance(fig_empty, go.Figure)
    assert fig_empty.layout.annotations


def test_optimization_plot(workflow_results):
    go = pytest.importorskip("plotly.graph_objects")
    opt = workflow_results["opt"]

    fig = opt.plot()
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2  # evaluations + best so far + best star

    fig_compact = opt.plot(show_population=False)
    assert isinstance(fig_compact, go.Figure)
    assert len(fig_compact.data) == 2

    empty = dataclasses.replace(opt, trajectory=opt.trajectory.iloc[:0])
    assert isinstance(empty.plot(), go.Figure)


def test_probability_heatmap_encodes_binary_edges_as_numbers():
    from pyphi.visualize.render.workflows import plot_edge_probability

    fig = plot_edge_probability([[False, True], [True, False]])
    values = np.asarray(fig.data[0].z)
    assert values.dtype.kind == "f"
    np.testing.assert_array_equal(values, [[0, 1], [1, 0]])


def test_phi_posterior_coverage_and_substrate_posterior_plots(workflow_results):
    go = pytest.importorskip("plotly.graph_objects")
    sub_post = workflow_results["sub_post"]
    phi_post = workflow_results["phi_post"]

    fig_cov = sub_post.coverage.plot()
    assert isinstance(fig_cov, go.Figure)
    assert isinstance(fig_cov.data[0], go.Bar)

    fig_sub_cov = sub_post.plot(kind="coverage")
    assert isinstance(fig_sub_cov, go.Figure)

    fig_edge = sub_post.plot(
        kind="edge_probability", n_samples=10, seed=1, threshold=0.2
    )
    assert isinstance(fig_edge, go.Figure)
    assert isinstance(fig_edge.data[0], go.Heatmap)

    with pytest.raises(ValueError, match="unknown kind"):
        sub_post.plot(kind="bogus")

    fig_post = phi_post.plot(threshold=0.05)
    assert isinstance(fig_post, go.Figure)
    assert len(fig_post.data) >= 1

    # Single-panel without complexes.
    fig_single = phi_post.plot(show_complexes=False)
    assert isinstance(fig_single, go.Figure)

    with pytest.raises(ValueError, match="threshold"):
        phi_post.plot(threshold=-0.1)

    # All-unreachable posterior renders cleanly.
    all_nan = dataclasses.replace(
        phi_post,
        samples=np.full_like(phi_post.samples, np.nan),
        complex_samples=(),
        screened=True,
    )
    fig_nan = all_nan.plot()
    assert isinstance(fig_nan, go.Figure)
    assert fig_nan.layout.annotations

    # Large coverage (> 64 states) uses line plot branch.
    from pyphi.estimate import CoverageReport

    large_cov = CoverageReport(counts=np.arange(128, dtype=np.int64), n_units=7)
    fig_large = large_cov.plot()
    assert isinstance(fig_large.data[0], go.Scatter)


def test_sweep_plot_1d_2d_3d_and_empty(workflow_results):
    go = pytest.importorskip("plotly.graph_objects")

    fig1 = workflow_results["sweep_1d"].plot()
    assert isinstance(fig1, go.Figure)
    assert isinstance(fig1.data[0], go.Bar)

    fig2 = workflow_results["sweep_2d"].plot()
    assert isinstance(fig2, go.Figure)
    assert isinstance(fig2.data[0], go.Heatmap)

    fig3 = workflow_results["sweep_3d"].plot()
    assert isinstance(fig3, go.Figure)
    assert len(fig3.data) == 2  # grouped by substrate

    with pytest.raises(ValueError, match="unknown column"):
        workflow_results["sweep_1d"].plot(y="bogus")

    empty = dataclasses.replace(
        workflow_results["sweep_1d"],
        df=workflow_results["sweep_1d"].df.iloc[:0],
        results=[],
    )
    fig_empty = empty.plot()
    assert isinstance(fig_empty, go.Figure)
    assert fig_empty.layout.annotations


def test_trajectory_plot(workflow_results):
    go = pytest.importorskip("plotly.graph_objects")
    traj = workflow_results["traj"]

    fig = traj.plot()
    assert isinstance(fig, go.Figure)
    assert any(isinstance(t, go.Heatmap) for t in fig.data)

    fig_no_states = traj.plot(show_states=False)
    assert isinstance(fig_no_states, go.Figure)
    assert not any(isinstance(t, go.Heatmap) for t in fig_no_states.data)


def test_complexes_diff_and_matching_plots(workflow_results):
    go = pytest.importorskip("plotly.graph_objects")
    from pyphi.matching.matching import MatchingResult

    fig_c = workflow_results["complexes"].plot()
    assert isinstance(fig_c, go.Figure)
    assert len(fig_c.data) >= 1

    fig_c_only = workflow_results["complexes"].plot(show_candidates=False)
    assert isinstance(fig_c_only, go.Figure)

    fig_diff = workflow_results["diff"].plot()
    assert isinstance(fig_diff, go.Figure)
    assert isinstance(fig_diff.data[0], go.Bar)

    fig_same = workflow_results["same_diff"].plot()
    assert isinstance(fig_same, go.Figure)

    match_res = MatchingResult(
        value=0.35,
        seed=1,
        n_trials=4,
        k=5,
        world_differentiation=(1.2, 1.4, 1.3, 1.5),
        noise_differentiation=(0.9, 1.0, 1.0, 1.1),
        window_length=3,
        gap_by_length={2: 0.2, 3: 0.35, 4: 0.28, 5: 0.22},
    )
    fig_m = match_res.plot()
    assert isinstance(fig_m, go.Figure)
    assert len(fig_m.data) == 4  # world, noise, gap curve, winning star

    match_no_win = dataclasses.replace(match_res, window_length=None, gap_by_length=None)
    fig_m2 = match_no_win.plot()
    assert isinstance(fig_m2, go.Figure)
    assert len(fig_m2.data) == 2

    # Custom theme propagates paper_bgcolor cleanly.
    custom = dataclasses.replace(Theme(), background="#fafafa")
    assert match_res.plot(theme=custom).layout.paper_bgcolor == "#fafafa"
