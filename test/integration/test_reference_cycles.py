"""Substrates, systems and results are freed as soon as nothing uses them.

Python frees objects that refer to each other in a circle only when its garbage collector
runs. Until then, all their arrays stay in memory, which adds up when many systems are
analyzed.
"""

import gc

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import analyze
from pyphi import config
from pyphi.conf import presets

OPTIONS = {"parallel": False, "progress_bars": False}
STATE = (0, 0, 0)


def _substrate():
    """Return a substrate without ties, because tied results refer to each other."""
    return Substrate(np.random.default_rng(0).uniform(0.05, 0.95, (2**3, 3)))


CASES = {
    "substrate": ("iit4_2026", lambda: _substrate().cm),
    "system": ("iit4_2026", lambda: System(_substrate(), STATE).cause_marginal),
    "sia": ("iit4_2026", lambda: System(_substrate(), STATE).sia()),
    "analysis": ("iit4_2026", lambda: analyze(_substrate(), STATE).explain()),
    "complexes": ("iit4_2026", lambda: _substrate().complexes(STATE)),
    "iit3": ("iit3", lambda: System(_substrate(), STATE).sia()),
}


@pytest.mark.parametrize("name", CASES)
def test_nothing_is_left_for_the_garbage_collector(name):
    preset, compute = CASES[name]
    with config.override(**getattr(presets, preset), **OPTIONS):
        compute()  # what this keeps for the next call isn't garbage
        gc.collect()
        gc.disable()
        try:
            compute()
            gc.set_debug(gc.DEBUG_SAVEALL)
            gc.collect()
            left = [
                type(obj).__name__
                for obj in gc.garbage
                if type(obj).__module__.startswith("pyphi")
            ]
        finally:
            gc.set_debug(0)
            gc.garbage.clear()
            gc.enable()
    assert not left
