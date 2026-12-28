# visualize/__init__.py
"""Plots of cause-effect structures, substrates and other PyPhi results.

- :func:`~pyphi.visualize.plot_ces` plots the distinctions and relations of a
  cause-effect structure, and :func:`~pyphi.visualize.highlight_phi_fold` one Φ-fold
  within it.
- :func:`~pyphi.visualize.plot_system`, :func:`~pyphi.visualize.plot_graph` and
  :func:`~pyphi.visualize.plot_tpm` plot the connections between units and their
  transition probabilities.
- :func:`~pyphi.visualize.plot_repertoires` and
  :func:`~pyphi.visualize.plot_distribution` plot probabilities of states, and
  :func:`~pyphi.visualize.plot_dynamics` a sequence of states.
- :func:`~pyphi.visualize.plot_complexes`, :func:`~pyphi.visualize.plot_diff`,
  :func:`~pyphi.visualize.plot_sweep`, :func:`~pyphi.visualize.plot_trajectory`,
  :func:`~pyphi.visualize.plot_landscape` and :func:`~pyphi.visualize.plot_optimization`
  plot the results of the functions with similar names.
- :func:`~pyphi.visualize.plot_phi_posterior`, :func:`~pyphi.visualize.plot_coverage` and
  :func:`~pyphi.visualize.plot_edge_probability` plot estimates from data
  (:mod:`pyphi.inference`).
- :func:`~pyphi.visualize.plot_matching`, :func:`~pyphi.visualize.plot_perception` and
  :func:`~pyphi.visualize.plot_differentiation` plot the results of
  :mod:`pyphi.matching`.
- :mod:`pyphi.visualize.ising` plots the response of Ising units.

The plots of connections, transition probabilities, states and Ising units use
Matplotlib, and return a figure and its axes. All others are interactive Plotly figures:
call ``fig.show()``, or ``fig.write_html(path)`` to save one. A
:class:`~pyphi.visualize.Theme` changes the colors, sizes and fonts.

The packages needed come with the ``visualize`` extra. Without them, the functions raise
:class:`~pyphi.exceptions.MissingOptionalDependenciesError`.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

from pyphi.visualize.ces import _VIEWS as _VIEWS
from pyphi.visualize.ces import highlight_phi_fold
from pyphi.visualize.ces import plot_ces
from pyphi.visualize.connectivity import plot_graph
from pyphi.visualize.connectivity import plot_system
from pyphi.visualize.connectivity import plot_tpm
from pyphi.visualize.connectivity import state_by_state
from pyphi.visualize.distribution import plot_distribution
from pyphi.visualize.distribution import plot_repertoires
from pyphi.visualize.dynamics import plot_dynamics
from pyphi.visualize.projection import project_ces
from pyphi.visualize.render._hypergraph_layout import HypergraphGeometry
from pyphi.visualize.results import plot_complexes
from pyphi.visualize.results import plot_coverage
from pyphi.visualize.results import plot_diff
from pyphi.visualize.results import plot_differentiation
from pyphi.visualize.results import plot_edge_probability
from pyphi.visualize.results import plot_landscape
from pyphi.visualize.results import plot_matching
from pyphi.visualize.results import plot_optimization
from pyphi.visualize.results import plot_perception
from pyphi.visualize.results import plot_phi_posterior
from pyphi.visualize.results import plot_sweep
from pyphi.visualize.results import plot_trajectory
from pyphi.visualize.theme import DEFAULT_THEME
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    from pyphi.visualize import ising

__all__ = [
    "DEFAULT_THEME",
    "HypergraphGeometry",
    "Theme",
    "highlight_phi_fold",
    "ising",
    "plot_ces",
    "plot_complexes",
    "plot_coverage",
    "plot_diff",
    "plot_differentiation",
    "plot_distribution",
    "plot_dynamics",
    "plot_edge_probability",
    "plot_graph",
    "plot_landscape",
    "plot_matching",
    "plot_optimization",
    "plot_perception",
    "plot_phi_posterior",
    "plot_repertoires",
    "plot_sweep",
    "plot_system",
    "plot_tpm",
    "plot_trajectory",
    "project_ces",
    "state_by_state",
]


def __getattr__(name: str) -> ModuleType:
    # ``ising`` loads SciPy, which takes longer than everything else here together.
    if name == "ising":
        return importlib.import_module("pyphi.visualize.ising")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
