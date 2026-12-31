"""A substrate stores its TPM as one factor for each unit."""

from __future__ import annotations

import numpy as np
import pytest

from pyphi.core.tpm.factored import FactoredTPM
from pyphi.substrate import Substrate


def test_substrate_stores_factored_tpm() -> None:
    joint = np.array([[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]])
    s = Substrate(tpm=joint)
    assert isinstance(s.tpm, FactoredTPM)
    assert s.tpm.n_units == 2


def test_the_joint_tpm_is_a_read_only_array() -> None:
    tables = [[0.2, 0.8], [[0.1, 0.6, 0.3], [0.5, 0.5, 0.0]]]
    s = Substrate.from_factors(tables, parents=[(), (0,)])
    joint = s.joint_tpm()
    # One axis per unit for the current state, then the unit and its next state.
    assert type(joint) is np.ndarray
    assert joint.shape == (2, 3, 2, 3)
    assert joint[1, 2].tolist() == [[0.2, 0.8, 0.0], [0.5, 0.5, 0.0]]
    with pytest.raises(ValueError, match="read-only"):
        joint[0, 0, 0, 0] = 0


def test_substrate_marginals_keyword() -> None:
    f0 = np.full((2, 2, 2), 0.5)
    f1 = np.full((2, 2, 2), 0.5)
    s = Substrate(marginals=[f0, f1])
    assert s.tpm.n_units == 2


def test_substrate_mutually_exclusive_tpm_marginals() -> None:
    joint = np.zeros((2, 2, 2))
    f0 = np.full((2, 2, 2), 0.5)
    with pytest.raises(ValueError, match=r"tpm.*marginals.*not both"):
        Substrate(tpm=joint, marginals=[f0])  # type: ignore[call-arg]


def test_substrate_accepts_factored_via_tpm_keyword() -> None:
    """FactoredTPM instances are accepted directly via ``tpm=``."""
    f0 = np.full((2, 2, 2), 0.5)
    f1 = np.full((2, 2, 2), 0.5)
    factored = FactoredTPM(factors=[f0, f1], state_space=((0, 1), (0, 1)))
    s = Substrate(tpm=factored)
    assert np.array_equal(s.tpm.to_joint(), factored.to_joint())


def test_wrong_shaped_joint_tpm_names_accepted_forms():
    import numpy as np
    import pytest

    from pyphi import Substrate

    # A 2-D array with a wrong row count gets the specific shape error.
    with pytest.raises(ValueError, match="expected 2\\*\\*2 = 4 rows"):
        Substrate(np.random.default_rng(0).random((3, 2)))
    # A shape with no state-by-unit or joint reading names the accepted forms.
    with pytest.raises(ValueError, match="accepted"):
        Substrate(np.random.default_rng(0).random((3, 2, 4)))
