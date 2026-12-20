# pyright: strict
"""Lazy optional-dependency loaders for :mod:`pyphi.visualize`.

Each backend checks only the libraries its own code path uses, so pure
projection helpers (:func:`~pyphi.visualize.project_ces`,
:class:`~pyphi.visualize.Theme`, :class:`~pyphi.visualize.HypergraphGeometry`,
:func:`~pyphi.visualize.connectivity.state_by_state`) require no plotting
packages, Plotly views require only ``plotly``, and Matplotlib views require
only ``matplotlib`` (plus ``networkx`` or ``seaborn`` where explicitly used).
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from pyphi.exceptions import MissingOptionalDependenciesError


def _require_module(module_name: str, package: str | None = None) -> ModuleType:
    """Import ``module_name`` or raise :class:`MissingOptionalDependenciesError`."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        pkg = package or module_name.split(".", 1)[0]
        base = MissingOptionalDependenciesError.MSG.format(dependencies="visualize")
        raise MissingOptionalDependenciesError(
            f"{base} (missing optional package {pkg!r})"
        ) from exc


def require_plotly() -> Any:
    """Import and return ``plotly.graph_objects``."""
    return _require_module("plotly.graph_objects", package="plotly")


def require_plotly_subplots() -> Any:
    """Import and return ``plotly.subplots``."""
    return _require_module("plotly.subplots", package="plotly")


def require_matplotlib() -> Any:
    """Import and return ``matplotlib.pyplot``."""
    return _require_module("matplotlib.pyplot", package="matplotlib")


def require_matplotlib_colors() -> Any:
    """Import and return ``matplotlib.colors``."""
    return _require_module("matplotlib.colors", package="matplotlib")


def require_networkx() -> Any:
    """Import and return ``networkx``."""
    return _require_module("networkx")


def require_seaborn() -> Any:
    """Import and return ``seaborn``."""
    return _require_module("seaborn")
