"""Research and experimental workflow driver benchmarks.

Covers ``sweep``, ``analyze_trajectory``, ``landscape_section``, ``perturb``,
``optimize``, ``estimate_substrate``, ``SubstratePosterior.edge_probability``,
``phi_posterior``, and ``dynamics`` (``simulate``, ``mean_dynamics``, ``settle``).
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np

import pyphi
from pyphi import config
from pyphi import dynamics
from pyphi import examples
from pyphi import iit4_2026
from pyphi.substrate_generator import ising

_FIG1A_WEIGHTS = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)
_FIG1A_STATE = (1, 0, 0)


class SweepAndTrajectory:
    """Batch sweep and deduplicated trajectory analysis."""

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
        self.substrate = examples.iit4_2023_fig1a_substrate()
        self.trajectory = self.substrate.simulate(_FIG1A_STATE, timesteps=500, seed=42)

    def teardown(self) -> None:
        self.context.close()

    def time_sweep_all_states_sia(self) -> None:
        pyphi.sweep(self.substrate, states="all", compute="sia")

    def time_sweep_all_subsets_sia(self) -> None:
        pyphi.sweep(
            self.substrate,
            states=[_FIG1A_STATE],
            subsets="all",
            compute="sia",
        )

    def time_analyze_trajectory_500_steps(self) -> None:
        pyphi.analyze_trajectory(self.substrate, self.trajectory, compute="sia")


class LandscapeAndOptimization:
    """1-D parameter sections, central-difference perturbations, and DE search."""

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
        self.axis_1d = pyphi.weight_axes(
            [ising.probability] * 3, _FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
        )
        self.axis_2d = pyphi.weight_axes(
            [ising.probability] * 3,
            _FIG1A_WEIGHTS,
            [(0, 1), (1, 0)],
            temperature=0.25,
        )
        self.grid = np.linspace(0.2, 1.0, 9)

    def teardown(self) -> None:
        self.context.close()

    def time_landscape_section_9pts(self) -> None:
        pyphi.landscape_section(self.axis_1d, _FIG1A_STATE, self.grid)

    def time_perturb(self) -> None:
        pyphi.perturb(self.axis_1d, _FIG1A_STATE, 0.7)

    def time_optimize_2d(self) -> None:
        pyphi.optimize(
            self.axis_2d,
            _FIG1A_STATE,
            [(0.1, 1.3), (0.1, 1.3)],
            seed=7,
            popsize=3,
            maxiter=2,
        )


class EstimationAndPosteriors:
    """Transition-count estimation, edge probabilities, and φₛ posteriors."""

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
        self.substrate = examples.iit4_2023_fig1a_substrate()
        self.trajectory = np.asarray(
            self.substrate.simulate(_FIG1A_STATE, timesteps=2000, seed=11)
        )
        self.posterior = pyphi.estimate_substrate(
            self.trajectory, regime="observational"
        )

    def teardown(self) -> None:
        self.context.close()

    def time_estimate_substrate_2000(self) -> None:
        pyphi.estimate_substrate(self.trajectory, regime="observational")

    def time_edge_probability_binary_500(self) -> None:
        self.posterior.edge_probability(n_samples=500, seed=3, threshold=0.2)

    def time_phi_posterior(self) -> None:
        pyphi.phi_posterior(self.posterior, _FIG1A_STATE, n_samples=8, seed=5)

    def time_phi_posterior_without_complexes(self) -> None:
        pyphi.phi_posterior(
            self.posterior,
            _FIG1A_STATE,
            n_samples=8,
            seed=5,
            find_complexes=False,
        )


class DynamicsSimulation:
    """State-trajectory simulation, deterministic settling, and mean dynamics."""

    def setup(self) -> None:
        self.context = ExitStack()
        self.context.enter_context(config.override(parallel=False, progress_bars=False))
        self.substrate = examples.iit4_2023_fig1a_substrate()
        self.sbn = np.asarray(self.substrate.tpm)
        self.explicit = self.substrate.joint_tpm()
        self.deterministic = examples.basic_substrate()

    def teardown(self) -> None:
        self.context.close()

    def time_simulate_factored_5000(self) -> None:
        dynamics.simulate(self.substrate, _FIG1A_STATE, timesteps=5000, seed=0)

    def time_simulate_sbn_5000(self) -> None:
        dynamics.simulate(self.sbn, _FIG1A_STATE, timesteps=5000, seed=0)

    def time_simulate_explicit_5000(self) -> None:
        dynamics.simulate(self.explicit, _FIG1A_STATE, timesteps=5000, seed=0)

    def time_mean_dynamics_factored(self) -> None:
        dynamics.mean_dynamics(self.substrate, repetitions=40, timesteps=50, seed=0)

    def time_settle_factored(self) -> None:
        dynamics.settle(self.deterministic, (0, 0, 0))
