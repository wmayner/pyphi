"""Threads that start to use PyPhi at the same time."""

import subprocess
import sys
from types import ModuleType

import pandas as pd
import pytest

import pyphi
from pyphi import macro
from pyphi.parallel import _resources

FIRST_COMPUTATIONS = """
import threading

import numpy as np
import pyphi

TPM = np.array([[0.1, 0.2], [0.8, 0.3], [0.4, 0.9], [0.7, 0.6]])
STATE = (1, 0)


def analyze(preset):
    with pyphi.config.override(**preset):
        pyphi.analyze(pyphi.Substrate(TPM), STATE)


def account():
    substrate, units = pyphi.Substrate(TPM), (0, 1)
    pyphi.actual.account(pyphi.actual.Transition(substrate, STATE, STATE, units, units))


jobs = [
    lambda: analyze(pyphi.iit3),
    lambda: analyze(pyphi.iit4_2023),
    lambda: analyze(pyphi.iit4_2026),
    account,
    lambda: pyphi.Substrate(TPM).complexes(STATE),
    lambda: pyphi.System(pyphi.Substrate(TPM), STATE).sia(),
    lambda: pyphi.estimate_analysis(pyphi.Substrate(TPM), STATE),
    lambda: pyphi.macro.complexes(pyphi.Substrate(TPM), STATE),
    lambda: pyphi.serialize.dumps(pyphi.Direction.CAUSE),
    lambda: pyphi.examples.basic_system().ces(),
    lambda: pyphi.measures.distribution.kld([0.5, 0.5], [0.1, 0.9]),
]
start = threading.Barrier(len(jobs))


def run(job):
    start.wait()
    job()


for job in jobs:
    threading.Thread(target=run, args=[job]).start()
"""

LOAD_DURING_AN_IMPORT = """
import threading
import time
from importlib.machinery import SourceFileLoader

import pyphi

load = pyphi.load  # imports the loader before the threads start
started = threading.Event()


def create_module(self, spec):
    if spec.name == "pyphi.macro":
        started.set()
        time.sleep(0.5)


def load_a_unit():
    started.wait()
    load("unit.json")


SourceFileLoader.create_module = create_module
threading.Thread(target=load_a_unit).start()
pyphi.macro.MacroUnit
"""

TABLES_IN_TWO_THREADS = """
import threading

import pyphi


def in_a_thread(function, *args):
    thread = threading.Thread(target=function, args=args)
    thread.start()
    thread.join()


in_a_thread(lambda: pyphi.sweep)  # imports pandas, which imports pyarrow
in_a_thread(pyphi.load, "table.json")
"""


def run(script, folder):
    """Run a script in a new process. No thread may end with an error."""
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    # Python writes the error of a thread to stderr, and can still exit normally.
    assert "Error" not in result.stderr, result.stderr[-3000:]
    assert result.returncode == 0


def test_the_first_computations_can_run_in_threads(tmp_path):
    """No thread finds a module that another one is still importing."""
    run(FIRST_COMPUTATIONS, tmp_path)


def test_a_result_can_be_loaded_while_its_package_is_imported(tmp_path):
    """The thread that loads it waits for the one that imports the package."""
    pyphi.save(macro.MacroUnit((0, 1), 1, (0, 0, 0, 1)), tmp_path / "unit.json")
    run(LOAD_DURING_AN_IMPORT, tmp_path)


def test_a_table_can_be_loaded_after_the_first_thread_with_tables_has_ended(tmp_path):
    """Some versions of pyarrow need the thread that has imported them."""
    pytest.importorskip("pyarrow")
    pyphi.save(pd.DataFrame({"phi": [0.5]}), tmp_path / "table.json")
    run(TABLES_IN_TWO_THREADS, tmp_path)


@pytest.mark.parametrize("package", ["pandas", "distributed"])
def test_an_analysis_can_run_while_a_package_is_imported(package, monkeypatch):
    """Until the import ends, the package is in ``sys.modules`` without its contents."""
    monkeypatch.setitem(sys.modules, package, ModuleType(package))
    _resources.memory_limit.cache_clear()
    tpm = [[0.1, 0.2], [0.8, 0.3], [0.4, 0.9], [0.7, 0.6]]
    pyphi.analyze(pyphi.Substrate(tpm), (1, 0))  # raises no error
