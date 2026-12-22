"""Transition and TrajectoryAnalysis must survive pickle and deepcopy."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import pyphi
from pyphi.data_structures.frozen_map import FrozenMap


def _substrate():
    tpm = np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ],
        dtype=float,
    )
    tpm = 0.95 * tpm + 0.05 * (1.0 - tpm)
    return pyphi.Substrate(tpm, unit_labels=("A", "B", "M"))


def test_transition_pickles_after_system_is_cached():
    sub = _substrate()
    tr = pyphi.Transition(sub, (1, 1, 1), (1, 1, 1), (0, 1, 2), (0, 1, 2))
    pickle.dumps(tr)  # before .system is accessed
    _ = pyphi.actual.account(tr)
    assert isinstance(tr.system, FrozenMap)
    restored = pickle.loads(pickle.dumps(tr))
    assert dict(restored.system).keys() == dict(tr.system).keys()
    assert restored == tr
    assert copy.deepcopy(tr) == tr
    with pytest.raises(TypeError):
        tr.system[next(iter(tr.system))] = None


def test_trajectory_analysis_pickles_and_deepcopies():
    sub = _substrate()
    ta = pyphi.analyze_trajectory(sub, [(0, 0, 0), (1, 1, 1)], progress=False)
    assert isinstance(ta.unique_results, FrozenMap)
    assert pickle.loads(pickle.dumps(ta)) == ta
    assert copy.deepcopy(ta) == ta


def test_trajectory_analysis_serialize_round_trip_is_picklable():
    pytest.importorskip("pyarrow")
    from pyphi import serialize

    sub = _substrate()
    ta = pyphi.analyze_trajectory(sub, [(0, 0, 0), (1, 1, 1)], progress=False)
    restored = serialize.loads(serialize.dumps(ta))
    assert isinstance(restored.unique_results, FrozenMap)
    assert pickle.loads(pickle.dumps(restored)) == ta
