"""Which packages each group of plots needs. Each test runs in a new process."""

import subprocess
import sys


def run_without(packages, code):
    """Run some code where importing any of ``packages`` fails, and check that it ends
    without an error."""
    prepare = f"""
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {packages!r}:
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, Blocker())
"""
    result = subprocess.run(
        [sys.executable, "-c", prepare + code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_preparing_a_figure_needs_no_plotting_package():
    run_without(
        ("matplotlib", "plotly", "seaborn", "networkx"),
        """
from pyphi import examples
from pyphi.visualize import HypergraphGeometry, project_ces, state_by_state
from pyphi.visualize.render._hypergraph_layout import positions_3d

assert state_by_state(examples.basic_substrate()).shape == (8, 8)
projection = project_ces(examples.xor_system().ces())
ends, mechanisms = positions_3d(projection, HypergraphGeometry(), layout="embedding")
assert len(ends) == 8 and len(mechanisms) == 4
""",
    )


def test_structures_and_results_need_only_plotly():
    run_without(
        ("matplotlib", "seaborn", "networkx"),
        """
import pyphi
from pyphi import examples, visualize

ces = examples.xor_system().ces()
for view in ("lattice", "hypergraph", "scatter", "matrix", "spectrum"):
    assert visualize.plot_ces(ces, view=view).data
sweep = pyphi.sweep(examples.basic_substrate(), states=[(1, 0, 0), (0, 0, 1)])
assert sweep.plot().data
""",
    )


def test_probabilities_and_dynamics_need_only_matplotlib():
    run_without(
        ("plotly", "seaborn", "networkx"),
        """
import matplotlib
matplotlib.use("Agg")
import numpy as np
from pyphi import examples
from pyphi.visualize import plot_dynamics, plot_tpm

plot_tpm(examples.basic_substrate())
plot_dynamics(np.array([[0, 1], [1, 0]]))
""",
    )


def test_the_error_says_what_to_install():
    run_without(
        ("plotly",),
        """
from pyphi import examples
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.visualize import plot_ces

ces = examples.xor_system().ces()
try:
    plot_ces(ces)
except MissingOptionalDependenciesError as error:
    assert "pyphi[visualize]" in str(error)
    assert "plotly" in str(error)
else:
    raise AssertionError("plot_ces works without plotly")
""",
    )
