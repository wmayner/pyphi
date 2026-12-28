"""The packages for plots and graphs, which are imported when they are first used.

Each name in this module can be used like the package that it stands for, so PyPhi can
be imported without them, and a plot needs only those that it uses: Plotly for the
interactive figures, and Matplotlib, in some cases with NetworkX or seaborn, for the
others. Using a package that is not installed raises
:class:`~pyphi.exceptions.MissingOptionalDependenciesError`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING
from typing import Any

from pyphi.exceptions import MissingOptionalDependenciesError


class _OptionalModule:
    """Takes the place of a module, which is imported when an attribute is used."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attribute: str) -> Any:
        if attribute.startswith("__"):
            # Tools such as doctest ask for special names. They don't need the package.
            raise AttributeError(attribute)
        try:
            module = importlib.import_module(self._name)
        except ModuleNotFoundError as error:
            package = self._name.split(".")[0]
            # A package that is installed can lack one of its own requirements.
            if (error.name or "").split(".")[0] != package:
                raise
            advice = MissingOptionalDependenciesError.MSG.format(
                dependencies="visualize"
            )
            raise MissingOptionalDependenciesError(
                f"{advice} (missing optional package {package!r})"
            ) from error
        return getattr(module, attribute)


if TYPE_CHECKING:
    import matplotlib.colors as matplotlib_colors
    import matplotlib.pyplot as plt
    import networkx as nx
    import plotly.colors as plotly_colors
    import plotly.graph_objects as go
    import plotly.subplots as plotly_subplots
    import seaborn as sns
    from matplotlib import font_manager
else:
    go = _OptionalModule("plotly.graph_objects")
    plotly_colors = _OptionalModule("plotly.colors")
    plotly_subplots = _OptionalModule("plotly.subplots")
    plt = _OptionalModule("matplotlib.pyplot")
    matplotlib_colors = _OptionalModule("matplotlib.colors")
    font_manager = _OptionalModule("matplotlib.font_manager")
    nx = _OptionalModule("networkx")
    sns = _OptionalModule("seaborn")
