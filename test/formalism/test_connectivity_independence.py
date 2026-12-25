"""PyPhi selects the same tied system state with the true connectivity matrix
as without one."""

import itertools

import numpy as np
import pytest

import pyphi
from pyphi.conf import config
from pyphi.conf import presets


@pytest.mark.parametrize("formalism", ["IIT_4_0_2026", "IIT_4_0_2023"])
@pytest.mark.parametrize(
    "update, cm, state",
    [
        (
            lambda a, b, c: (b & c, b | c, a),
            [[0, 0, 1], [1, 1, 0], [1, 1, 0]],
            (0, 1, 0),
        ),
        (
            lambda a, b, c: (b & c, b | c, a),
            [[0, 0, 1], [1, 1, 0], [1, 1, 0]],
            (0, 1, 1),
        ),
        (
            lambda a, b, c: (b & c, a | c, b),
            [[0, 1, 0], [1, 0, 1], [1, 1, 0]],
            (0, 1, 0),
        ),
    ],
)
def test_true_matrix_does_not_change_the_tied_state(formalism, update, cm, state):
    states = itertools.product((0, 1), repeat=3)
    tpm = np.array([update(a, b, c) for c, b, a in states])
    with config.override(**presets.by_name[formalism]):
        declared, omitted = (
            pyphi.analyze(pyphi.Substrate(tpm, cm=matrix), state)
            for matrix in (cm, None)
        )
    assert declared.phi == omitted.phi == 0
    causes = [analysis.sia.system_state.cause for analysis in (declared, omitted)]
    assert len(causes[0].ties) > 1
    assert causes[0].state == causes[1].state
    assert float(declared.big_phi) == pytest.approx(float(omitted.big_phi))
