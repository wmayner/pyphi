"""Stored factors of a ``FactoredTPM`` are probabilities in ``[0, 1]``.

Validation accepts an entry that lies outside ``[0, 1]`` by no more than the
probability tolerance, which is how rounding in the caller's arithmetic shows
up (``1 - p`` for a ``p`` one unit in the last place above 1 is negative).
Such an entry must not be stored: a measure that takes the logarithm of a
probability ratio returns ``nan`` or ``inf`` on negative mass.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.factored import probability_tolerance
from pyphi.exceptions import InvalidTPM
from test.conftest import IIT_4_CONFIG

ROUNDOFF = 3e-16


def _factors(roundoff: float) -> list[np.ndarray]:
    f0 = np.array(
        [[[1.0 + roundoff, -roundoff], [0.25, 0.75]], [[0.5, 0.5], [0.0, 1.0]]]
    )
    f1 = np.array([[[0.5, 0.5], [0.25, 0.75]], [[0.5, 0.5], [0.1, 0.9]]])
    return [f0, f1]


def test_roundoff_outside_unit_interval_is_stored_on_the_boundary() -> None:
    assert probability_tolerance() > ROUNDOFF
    tpm = FactoredTPM(factors=_factors(ROUNDOFF))
    stored = tpm.factor(0)
    assert stored.min() >= 0.0
    assert stored.max() <= 1.0
    np.testing.assert_array_equal(stored[0, 0], [1.0, 0.0])
    np.testing.assert_allclose(stored.sum(axis=-1), 1.0, rtol=0, atol=1e-15)
    assert not stored.flags.writeable


def test_rows_without_roundoff_are_stored_unchanged() -> None:
    dirty = _factors(ROUNDOFF)
    tpm = FactoredTPM(factors=dirty)
    # Only the row that had an entry outside [0, 1] is touched.
    np.testing.assert_array_equal(tpm.factor(0)[0, 1], dirty[0][0, 1])
    np.testing.assert_array_equal(tpm.factor(0)[1], dirty[0][1])
    np.testing.assert_array_equal(tpm.factor(1), dirty[1])


def test_valid_factors_are_stored_bit_for_bit() -> None:
    rng = np.random.default_rng(11)
    factors = []
    for _ in range(3):
        factor = rng.random((2, 2, 2, 2))
        factors.append(factor / factor.sum(axis=-1, keepdims=True))
    tpm = FactoredTPM(factors=factors)
    for index, factor in enumerate(factors):
        np.testing.assert_array_equal(tpm.factor(index), factor)


def test_repaired_tpm_equals_the_clean_tpm() -> None:
    assert FactoredTPM(factors=_factors(ROUNDOFF)) == FactoredTPM(factors=_factors(0.0))


def test_entry_beyond_the_tolerance_is_still_rejected() -> None:
    with pytest.raises(InvalidTPM):
        FactoredTPM(factors=_factors(10 * probability_tolerance()))


def test_multivalued_factor_with_roundoff_is_repaired() -> None:
    # Unit 0 has three states and unit 1 two, so factor 0 has shape (3, 2, 3).
    f0 = np.array(
        [
            [[0.5, 0.5 + ROUNDOFF, -ROUNDOFF], [0.2, 0.3, 0.5]],
            [[1.0, 0.0, 0.0], [0.1, 0.1, 0.8]],
            [[0.3, 0.3, 0.4], [0.0, 0.5, 0.5]],
        ]
    )
    f1 = np.full((3, 2, 2), 0.5)
    tpm = FactoredTPM(factors=[f0, f1])
    assert tpm.alphabet_sizes == (3, 2)
    stored = tpm.factor(0)
    assert stored.min() >= 0.0
    assert stored[0, 0, 2] == 0.0
    np.testing.assert_allclose(stored.sum(axis=-1), 1.0, rtol=0, atol=1e-15)


def test_phi_is_finite_and_unchanged_by_roundoff_in_the_tpm() -> None:
    # Negative mass in a stored factor would reach the logarithm of a
    # probability ratio; with the repair the analysis is that of the clean
    # substrate.
    with IIT_4_CONFIG:
        clean = System(Substrate(marginals=_factors(0.0)), (0, 0)).sia()
        dirty = System(Substrate(marginals=_factors(ROUNDOFF)), (0, 0)).sia()
    assert math.isfinite(float(dirty.phi))
    assert float(dirty.phi) == pytest.approx(float(clean.phi), abs=1e-13)
