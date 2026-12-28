"""Which names ``import pyphi`` provides, and what it doesn't load."""

import importlib
import inspect
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

import pyphi
from pyphi import examples
from pyphi import models


def test_all_lists_the_public_names():
    names = set(pyphi.__all__)
    assert len(names) == len(pyphi.__all__)
    assert all(getattr(pyphi, name) is not None for name in names)
    assert names >= {
        "Analysis",
        "AnalysisEstimate",
        "LandscapeSection",
        "OptimizationResult",
        "Perturbation",
        "Substrate",
        "SweepResult",
        "System",
        "analyze",
        "estimate_analysis",
        "optimize",
        "sweep",
    }
    # A star import must not replace a module of the standard library, such as
    # ``warnings`` or ``types``.
    assert not names & set(sys.stdlib_module_names)
    # Nor may it need an optional package.
    assert not names & {"visualize", "mcp"}
    assert not names & {
        "cache",
        "combinatorics",
        "constants",
        "data_structures",
        "deferred",
        "log",
        "node",
        "protocols",
        "registry",
        "serializable",
        "utils",
    }


def test_all_of_the_submodules():
    assert "Transition" in pyphi.actual.__all__
    assert not [name for name in models.__all__ if name.startswith("_")]
    assert "distinction_phi_normalizations" not in models.__all__
    assert models.distinction_phi_normalizations is not None


def test_a_star_import_of_the_examples_gives_only_examples():
    namespace: dict = {}
    exec("from pyphi.examples import *", namespace)
    bound = set(namespace) - {"__builtins__"}
    assert bound == set(examples.__all__)
    assert not {"np", "config", "functools", "string", "System"} & bound
    assert "iit4_2023_fig1a_substrate" in bound


def test_dir_lists_the_public_names_only():
    names = {name for name in dir(pyphi) if not name.startswith("__")}
    lazy = {"examples", "macro", "dynamics", "visualize", "substrate_generator", "sweep"}
    assert lazy <= names
    assert not names & {"Any", "TYPE_CHECKING", "importlib", "os", "sys", "utils"}
    assert "__version__" in dir(pyphi)
    assert all(hasattr(pyphi, name) for name in dir(pyphi))


def test_dir_lists_the_modules_of_the_api_reference():
    page = (Path(__file__).parents[1] / "docs/reference/api.md").read_text("utf-8")
    listed = set(re.findall(r"^   pyphi\.(\w+)$", page, re.MULTILINE))
    assert listed - set(dir(pyphi)) == set()
    modules = {name for name in dir(pyphi) if inspect.ismodule(getattr(pyphi, name))}
    assert modules - listed == set()


@pytest.mark.parametrize(
    ("module", "function", "cls"),
    [
        ("analysis", "analyze", "Analysis"),
        ("sweeps", "sweep", "SweepResult"),
        ("optimization", "optimize", "OptimizationResult"),
    ],
)
def test_functions_and_their_modules_have_different_names(module, function, cls):
    mod = importlib.import_module(f"pyphi.{module}")
    assert isinstance(mod, types.ModuleType)
    assert getattr(mod, function) is getattr(pyphi, function)
    assert getattr(mod, cls) is getattr(pyphi, cls)


def run(code, folder):
    """Run code in a new interpreter, in a folder without a configuration file."""
    subprocess.run([sys.executable, "-c", code], cwd=folder, check=True, timeout=60)


def test_heavy_and_optional_packages_load_on_first_use(tmp_path):
    """PyPhi and its worker processes start quickly, also without these packages."""
    code = """
import sys
import numpy as np
import pyphi

tpm = np.array([[0.1, 0.9], [0.9, 0.1], [0.9, 0.1], [0.1, 0.9]])
pyphi.System(pyphi.Substrate(tpm), (0, 0)).sia()
loaded = set(sys.modules) & {
    "matplotlib", "msgspec", "networkx", "pandas", "plotly", "pyarrow", "scipy",
    "seaborn", "xarray", "pyphi.examples", "pyphi.macro", "pyphi.matching",
    "pyphi.visualize",
}
assert not loaded, loaded
"""
    run(code, tmp_path)


def test_partitions_can_be_imported_first(tmp_path):
    """The modules of partitions and of models need each other."""
    run("from pyphi.partition import system_partitions", tmp_path)
