"""Which optional packages plots and graphs need, and what happens without them."""

import subprocess
import sys

import pytest

from pyphi._optional import _OptionalModule
from pyphi.exceptions import MissingOptionalDependenciesError


def run_without(packages, code):
    """Run some code in a new process where importing any of ``packages`` fails, and
    check that it ends without an error."""
    prepare = f"""
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {packages!r}:
            raise ModuleNotFoundError(f"No module named {{fullname!r}}", name=fullname)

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
        ("plotly", "networkx"),
        """
from pyphi import examples
from pyphi.exceptions import MissingOptionalDependenciesError

system = examples.xor_system()
for package, use in {
    "plotly": system.ces().plot,
    "networkx": system.substrate.to_networkx,
}.items():
    try:
        use()
    except MissingOptionalDependenciesError as error:
        assert "pyphi[visualize]" in str(error)
        assert package in str(error)
    else:
        raise AssertionError(f"{use} works without {package}")
""",
    )


def test_modules_can_be_inspected_without_the_packages():
    run_without(
        ("matplotlib", "plotly", "seaborn", "networkx"),
        """
from doctest import DocTestFinder
from pyphi import graph
from pyphi.visualize import connectivity, distribution, results

for module in (graph, connectivity, distribution, results):
    assert DocTestFinder().find(module)
""",
    )


def test_what_an_installed_package_lacks_is_not_hidden(tmp_path, monkeypatch):
    (tmp_path / "installed_package.py").write_text("import its_requirement")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ModuleNotFoundError, match="'its_requirement'") as caught:
        _ = _OptionalModule("installed_package").attribute
    assert not isinstance(caught.value, MissingOptionalDependenciesError)
