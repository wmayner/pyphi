"""Visualization projection, renderer, and workflow-plot benchmarks.

Covers ``project_ces``, ``_inclusion_order``, ``pair_sum_phi``,
``_mice_distance``, all five CES renderers (lattice, hypergraph, matrix,
scatter, spectrum), ``state_by_state``, and the 2.0 workflow/summary result
renderers.
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np

import pyphi
from pyphi import config
from pyphi import examples
from pyphi import iit4_2026
from pyphi.substrate_generator import ising
from pyphi.utils import powerset
from pyphi.visualize import DEFAULT_THEME
from pyphi.visualize import plot_complexes
from pyphi.visualize import plot_coverage
from pyphi.visualize import plot_diff
from pyphi.visualize import plot_landscape
from pyphi.visualize import plot_optimization
from pyphi.visualize import plot_phi_posterior
from pyphi.visualize import plot_sweep
from pyphi.visualize import plot_trajectory
from pyphi.visualize import project_ces
from pyphi.visualize import state_by_state
from pyphi.visualize.projection import _inclusion_order
from pyphi.visualize.render.embedding import _mice_distance
from pyphi.visualize.render.hypergraph import render_hypergraph
from pyphi.visualize.render.lattice import render_lattice
from pyphi.visualize.render.matrix import render_matrix
from pyphi.visualize.render.scatter import render_scatter
from pyphi.visualize.render.spectrum import render_relation_spectrum

_FIG1A_WEIGHTS = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)
_FIG1A_STATE = (1, 0, 0)


class ProjectionAndLayoutMath:
    """Pure projection, Hasse reduction, and embedding distance kernels."""

    def setup(self) -> None:
        self.context = ExitStack()
        self.context.enter_context(
            config.override(
                **iit4_2026,
                parallel=False,
                progress_bars=False,
                disk_cache_results=False,
            )
        )
        self.ces_analytical = examples.iit4_2023_fig7_system().ces()
        self.projection = project_ces(self.ces_analytical)
        self.poset_255 = tuple(frozenset(s) for s in powerset(range(8), nonempty=True))

    def teardown(self) -> None:
        self.context.close()

    def time_project_ces_fig7(self) -> None:
        project_ces(self.ces_analytical)

    def time_pair_sum_phi_fig7(self) -> None:
        proj = project_ces(self.ces_analytical)
        _ = proj.pair_sum_phi

    def time_inclusion_order_255(self) -> None:
        _inclusion_order(self.poset_255)

    def time_mice_distance_fig7(self) -> None:
        _mice_distance(self.projection)


class CESRenderers:
    """All five Plotly CES views on an analytical structure."""

    def setup(self) -> None:
        self.context = ExitStack()
        self.context.enter_context(
            config.override(
                **iit4_2026,
                parallel=False,
                progress_bars=False,
                disk_cache_results=False,
            )
        )
        ces = examples.iit4_2023_fig1a_system().ces()
        self.projection = project_ces(ces)
        # Materialize lazy fields so renderer benchmarks isolate rendering cost.
        _ = (
            self.projection.edges,
            self.projection.faces,
            self.projection.pair_sum_phi,
            self.projection.related,
            self.projection.degree_spectrum,
        )

    def teardown(self) -> None:
        self.context.close()

    def time_render_lattice(self) -> None:
        render_lattice(self.projection, DEFAULT_THEME)

    def time_render_hypergraph_barycentric(self) -> None:
        render_hypergraph(self.projection, DEFAULT_THEME, layout="barycentric")

    def time_render_hypergraph_embedding(self) -> None:
        render_hypergraph(self.projection, DEFAULT_THEME, layout="embedding")

    def time_render_matrix(self) -> None:
        render_matrix(self.projection, DEFAULT_THEME)

    def time_render_scatter(self) -> None:
        render_scatter(self.projection, DEFAULT_THEME)

    def time_render_spectrum(self) -> None:
        render_relation_spectrum(self.projection, DEFAULT_THEME)


class StaticMatrixAndWorkflowRenderers:
    """State-by-state TPM construction and 2.0 result renderers."""

    def setup(self) -> None:
        self.context = ExitStack()
        self.context.enter_context(
            config.override(
                **iit4_2026,
                parallel=False,
                progress_bars=False,
                disk_cache_results=False,
            )
        )
        rng = np.random.default_rng(7)
        self.binary_8u = pyphi.Substrate(
            marginals=[np.full((*((1,) * 8), 2), 0.5) for _ in range(8)],
            cm=np.zeros((8, 8), dtype=int),
        )
        self.ternary_4u = pyphi.Substrate(
            marginals=[
                (m := rng.uniform(size=(3, 3, 3, 3, 3))) / m.sum(axis=-1, keepdims=True)
                for _ in range(4)
            ],
            state_space=(0, 1, 2),
        )
        sub = examples.iit4_2023_fig1a_substrate()
        axis = pyphi.weight_axes(
            [ising.probability] * 3, _FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
        )
        self.section = pyphi.landscape_section(
            axis, _FIG1A_STATE, np.linspace(0.2, 1.0, 9)
        )
        self.opt = pyphi.optimize(
            pyphi.weight_axes(
                [ising.probability] * 3,
                _FIG1A_WEIGHTS,
                [(0, 1)],
                temperature=0.25,
            ),
            _FIG1A_STATE,
            [(0.1, 1.2)],
            seed=3,
            popsize=3,
            maxiter=2,
        )
        traj = sub.simulate(_FIG1A_STATE, timesteps=120, seed=1)
        self.posterior = pyphi.estimate_substrate(traj, regime="observational")
        self.phi_post = pyphi.phi_posterior(
            self.posterior, _FIG1A_STATE, n_samples=12, seed=5
        )
        self.sweep_2d = pyphi.sweep(
            sub, states=[(1, 0, 0), (0, 1, 0)], subsets=[(0, 1), (0, 1, 2)]
        )
        self.traj_analysis = pyphi.analyze_trajectory(sub, traj[:40], compute="sia")
        self.complexes_res = pyphi.analyze(sub, _FIG1A_STATE, grains=True)
        a = pyphi.analyze(sub, (1, 0, 0))
        b = pyphi.analyze(sub, (0, 1, 1))
        self.diff_res = a.diff(b)

    def teardown(self) -> None:
        self.context.close()

    def time_state_by_state_binary_8u(self) -> None:
        state_by_state(self.binary_8u)

    def time_state_by_state_ternary_4u(self) -> None:
        state_by_state(self.ternary_4u)

    def time_plot_landscape(self) -> None:
        plot_landscape(self.section, show_margins=True)

    def time_plot_optimization(self) -> None:
        plot_optimization(self.opt)

    def time_plot_phi_posterior(self) -> None:
        plot_phi_posterior(self.phi_post)

    def time_plot_coverage(self) -> None:
        plot_coverage(self.posterior.coverage)

    def time_plot_sweep_heatmap(self) -> None:
        plot_sweep(self.sweep_2d)

    def time_plot_trajectory(self) -> None:
        plot_trajectory(self.traj_analysis)

    def time_plot_complexes(self) -> None:
        plot_complexes(self.complexes_res)

    def time_plot_diff(self) -> None:
        plot_diff(self.diff_res)
