"""Threads that start to use PyPhi at the same time."""

import subprocess
import sys

SCRIPT = """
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


def test_the_first_computations_can_run_in_threads(tmp_path):
    """No thread finds a module that another one is still importing."""
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", SCRIPT],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    # Python writes the error of a thread to stderr, and exits normally.
    assert "Error" not in result.stderr, result.stderr[-3000:]
