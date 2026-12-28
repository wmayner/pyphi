"""cause_marginal and effect_marginal dispatch on TPM Protocol."""

from __future__ import annotations

import numpy as np

from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.joint import JointTPM
from pyphi.core.tpm.marginalization import CauseMarginals
from pyphi.core.tpm.marginalization import cause_marginal
from pyphi.core.tpm.marginalization import effect_marginal


def test_cause_marginal_factored_dispatch_matches_joint() -> None:
    rng = np.random.default_rng(2026)
    joint_arr = rng.uniform(size=(2, 2, 2, 3))
    factored = FactoredTPM.from_joint(joint_arr, state_space=((0, 1), (0, 1), (0, 1)))
    joint = JointTPM(factored.to_joint())
    state = (0, 1, 0)
    unit_indices = (0, 1, 2)

    via_joint = cause_marginal(joint, state, unit_indices)
    via_factored = cause_marginal(factored, state, unit_indices)
    assert isinstance(via_joint, CauseMarginals)
    assert isinstance(via_factored, CauseMarginals)
    for i in unit_indices:
        np.testing.assert_allclose(
            via_factored.factor(i), via_joint.factor(i), atol=1e-10
        )


def test_effect_marginal_factored_dispatch_matches_joint() -> None:
    rng = np.random.default_rng(99)
    joint_arr = rng.uniform(size=(2, 2, 2, 3))
    factored = FactoredTPM.from_joint(joint_arr, state_space=((0, 1), (0, 1), (0, 1)))
    joint = JointTPM(factored.to_joint())
    background = {0: 1}

    via_joint = effect_marginal(joint, background)
    via_factored = effect_marginal(factored, background)
    assert isinstance(via_factored, FactoredTPM)
    # Extract P(on) slices from the factored result and compare to the SBN
    # joint result which stores P(node_i=1 | s_t) in the last axis.
    joint_sbn = via_joint.to_array()[..., 1]  # shape: (1, 2, 2, 3)
    for i in range(factored.n_units):
        p_on_factored = via_factored.factor(i)[..., 1]  # shape: (1, 2, 2)
        np.testing.assert_allclose(
            p_on_factored,
            joint_sbn[..., i],
            atol=1e-10,
            err_msg=f"factor {i} P(on) mismatch",
        )


def test_effect_marginal_kary_factored_returns_factored_tpm() -> None:
    """effect_marginal on a k>2 FactoredTPM returns a FactoredTPM."""
    f0 = np.full((3, 3, 3), 1.0 / 3.0)
    f1 = np.full((3, 3, 3), 1.0 / 3.0)
    factored = FactoredTPM(factors=[f0, f1], state_space=((0, 1, 2), (0, 1, 2)))
    result = effect_marginal(factored, background={0: 0})
    assert isinstance(result, FactoredTPM)


def test_cause_marginal_returns_cause_marginals_for_jointtpm_input() -> None:
    """cause_marginal returns a CauseMarginals for JointTPM input."""
    rng = np.random.default_rng(2026)
    joint_arr = rng.uniform(size=(2, 2, 2, 3))
    joint = JointTPM(FactoredTPM.from_joint(joint_arr).to_joint())
    result = cause_marginal(joint, state=(0, 1, 0), unit_indices=(0, 1, 2))
    assert isinstance(result, CauseMarginals)


def test_cause_marginal_returns_cause_marginals_for_factored_input() -> None:
    """cause_marginal returns a CauseMarginals for FactoredTPM input."""
    rng = np.random.default_rng(2026)
    joint_arr = rng.uniform(size=(2, 2, 2, 3))
    factored = FactoredTPM.from_joint(joint_arr, state_space=((0, 1), (0, 1), (0, 1)))
    result = cause_marginal(factored, state=(0, 1, 0), unit_indices=(0, 1, 2))
    assert isinstance(result, CauseMarginals)
