"""Observed products and their ratios across the binary64 range."""

from decimal import Decimal
from decimal import localcontext
from math import log2
from sys import float_info

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import actual
from pyphi import config
from pyphi import exceptions
from pyphi import serialize
from pyphi.core import repertoire_algebra as ra
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.formalism.actual_causation import compute
from test.conftest import IIT_4_CONFIG

U = (0, 1)
OFF = (0, 0)
ON = (1, 1)
LEAST = float.fromhex("0x1p-1074")


@pytest.fixture(autouse=True)
def ac_2019():
    with (
        IIT_4_CONFIG,
        config.override(
            {
                "actual_causation.version": "AC_2019",
                "actual_causation.alpha_measure": "PMI",
                "actual_causation.mechanism_partition_scheme": "JOINT_PARTITION_ALL",
                "actual_causation.partitioned_repertoire_scheme": "PRODUCT",
                "precision": 13,
                "parallel": False,
            }
        ),
        np.errstate(under="raise"),
    ):
        yield


def _rare(p, other=0.0):
    # At 00, the two independent receivers both turn on with probability p.
    return Substrate([[p, p], [0.0, 0.0], [0.0, 0.0], [other, other]])


@pytest.mark.parametrize("p", [1e-100, 3e-162, 1e-170, LEAST])
def test_rescaling_positive_factors_preserves_the_effect_and_partition(p):
    t = actual.Transition(_rare(p), OFF, ON, U, U)
    # Intact p², unconstrained p²/16 and maximizing partition p²/4.
    assert t.effect_ratio(U, U) == 4
    assert t.cause_ratio(U, U) == 2
    assert t.find_mip(Direction.EFFECT, U, U, allow_neg=True).alpha == 2
    link = t.find_actual_effect(U)
    assert link.alpha == 2
    assert link.purview == U
    assert link.ria.probability > 0
    assert link.ria.partitioned_probability > 0
    # The two products are independently rounded. Compare the quotient
    # at binary64 precision even when the caller uses 60 decimal digits.
    ratio = link.ria.probability / link.ria.partitioned_probability
    assert float(ratio) == pytest.approx(4, abs=1e-15)


def test_exact_zeros_and_positive_underflow_are_distinct():
    with pytest.raises(exceptions.TransitionUnreachableError):
        actual.Transition(_rare(0.0), OFF, ON, U, U)
    t = actual.Transition(_rare(1e-200), OFF, ON, U, U)
    with pytest.raises(FloatingPointError, match="positive"):
        t.probability(Direction.EFFECT, U, U)
    with pytest.raises(FloatingPointError, match="positive"):
        t.partitioned_probability(
            Direction.EFFECT, t.find_actual_effect(U).ria.partition
        )
    # Zero is still a valid probability for a partitioned observation.
    impossible = actual.Transition(_rare(0.0), OFF, ON, U, U, partition=t.partition)
    for d in Direction.both():
        assert impossible.probability(d, U, U) == 0


@pytest.mark.parametrize("noise", [False, True])
def test_positive_means_smaller_than_the_least_float(noise):
    t = actual.Transition(_rare(LEAST), OFF, ON, (0,), (1,), noise_background=noise)
    # Each omitted binary input divides the target likelihood by two.
    assert t.effect_ratio((0,), (1,)) == 1
    assert t.find_actual_effect((0,)).alpha == 1


@pytest.mark.parametrize("p", [3e-162, 1e-170])
def test_normalization_can_hide_underflow_in_a_cause_likelihood(p):
    q = 1e-50
    t = actual.Transition(_rare(p, other=q), OFF, ON, U, U)
    # p² is subnormal or zero in binary64, but p² / (p² + q²) is normal.
    expected = (p / q) ** 2 / (1 + (p / q) ** 2)
    assert t.cause_repertoire(U, U)[OFF] == pytest.approx(expected, rel=1e-14, abs=0)
    assert t.probability(Direction.CAUSE, U, U) == pytest.approx(
        expected, rel=1e-14, abs=0
    )
    assert t.cause_ratio(U, U) == pytest.approx(log2(expected) + 2, abs=1e-12)


@pytest.mark.parametrize("p", [LEAST, 7 * LEAST])
def test_cause_normalization_recovers_a_likelihood_lost_in_a_noisy_input(p):
    q = 1e-200
    t = actual.Transition(_rare(p, other=q), OFF, ON, (0,), (0,), noise_background=True)
    # Averaging over unit 1 gives p/2 and q/2. The common divisor cancels.
    expected = pytest.approx(p / (p + q), rel=1e-14, abs=0)
    repertoire = t.cause_repertoire((0,), (0,))
    assert t.state_probability(Direction.CAUSE, repertoire, (0,)) == expected
    assert t.probability(Direction.CAUSE, (0,), (0,)) == expected


def test_successive_noisy_means_can_hide_a_normal_posterior():
    # Averaging first over unit 1, then 2, then 3 rounds each half of the
    # least subnormal to an even multiple. In binary64 the last mean is zero,
    # although the unrounded likelihood is 9/8 of the least subnormal.
    factor = np.zeros((2,) * 5)
    factor[0, ..., 1] = np.array([[[0, 0], [1, 2]], [[1, 1], [1, 3]]]) * LEAST
    factor[1, ..., 1] = float_info.epsilon
    factor[..., 0] = 1 - factor[..., 1]
    tpm = FactoredTPM.from_factors(
        [factor, np.eye(2), np.eye(2), np.eye(2)],
        [(0, 1, 2, 3), (1,), (2,), (3,)],
    )
    t = actual.Transition(
        Substrate(tpm), (0, 0, 0, 0), (1, 0, 0, 0), (0,), (0,), noise_background=True
    )
    expected = float_info.min * 9 / 8
    assert t.cause_repertoire((0,), (0,)).flat[0] == expected
    assert t.probability(Direction.CAUSE, (0,), (0,)) == expected


@pytest.mark.parametrize("p,q", [(1e-159, 1e-7), (1e-170, 1e-50)])
@pytest.mark.parametrize("n", [6, 8, 9])
def test_large_sparse_repertoire_recovers_one_rare_cause_cell(p, q, n):
    # Exercise both scans, including the 256-cell boundary. Each assignment
    # to the remaining units has the same likelihood. Alongside genuine zeros,
    # p² is positive but subnormal or rounded away.
    units = tuple(range(n))
    others = n - 2
    factor = np.zeros((2, 2, 2))
    factor[0, 0, 1] = p
    factor[1, 1, 1] = q
    factor[..., 0] = 1 - factor[..., 1]
    tpm = FactoredTPM.from_factors(
        [factor, factor, *([np.eye(2)] * others)], [U, U, *((i,) for i in units[2:])]
    )
    t = actual.Transition(Substrate(tpm), (0,) * n, ON + (0,) * others, units, units)
    expected = pytest.approx((p / q) ** 2 / 2**others, rel=1e-14, abs=0)
    assert t.cause_repertoire(U, units).flat[0] == expected
    assert t.probability(Direction.CAUSE, U, units) == expected
    # The compact bundle includes the unnormalized product as well.
    with np.errstate(under="ignore"):
        _, compact, _ = ra.compact_cause_repertoire_bundle(
            t.cause_system._underlying_system, U, units
        )
    assert compact.flat[0] == expected


def test_normalized_cause_likelihood_keeps_the_observed_tail():
    p = 1e-200
    t = actual.Transition(_rare(p, other=1.0), OFF, ON, U, U)
    # Posterior p²/(1+p²) against an unconstrained probability of 1/4.
    expected = 2 * log2(p) + 2
    with pytest.raises(FloatingPointError, match="positive"):
        t.probability(Direction.CAUSE, U, U)
    assert t.cause_ratio(U, U) == pytest.approx(expected, abs=1e-12)
    signed = t.find_mip(Direction.CAUSE, U, U, allow_neg=True)
    assert signed.alpha == pytest.approx(expected, abs=1e-12)
    assert t.find_mip(Direction.CAUSE, U, U).alpha == 0


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_tiny_link_probabilities_remain_positive_on_reload(fmt):
    t = actual.Transition(_rare(1e-200), OFF, ON, U, U)
    link = t.find_actual_effect(U)
    restored = serialize.loads(serialize.dumps(link, format=fmt), format=fmt)
    assert 0 < restored.ria.probability == link.ria.probability
    assert 0 < restored.ria.partitioned_probability == link.ria.partitioned_probability
    assert (
        compute.probability_distance(
            restored.ria.probability, restored.ria.partitioned_probability
        )
        == restored.alpha
    )


@pytest.mark.parametrize("signed", [False, True])
def test_weighted_ratio_uses_the_intact_weight_before_rounding(signed):
    q = Decimal("1e-400")
    with localcontext() as ctx:
        ctx.prec = 3  # callers' decimal settings cannot alter scores
        assert compute.probability_distance(
            0.5, q, measure="WPMI", signed=signed
        ) == pytest.approx(0.5 * (400 * log2(10) - 1), abs=1e-12)
        assert compute.probability_distance(q, 0.5, measure="WPMI", signed=signed) == 0
        assert compute.probability_distance(q, 0.0, measure="WPMI", signed=signed) == (
            np.inf if signed else 0
        )
        assert compute.probability_distance(0.0, q, measure="PMI", signed=signed) == (
            -np.inf if signed else 0
        )
    with config.override({"actual_causation.alpha_measure": "WPMI"}):
        t = actual.Transition(_rare(1e-200), OFF, ON, U, U)
        assert t.find_mip(Direction.EFFECT, U, U, allow_neg=signed).alpha == 0
        assert t.effect_ratio(U, U) == 4


def test_custom_schemes_keep_their_own_distribution_and_zero_semantics(monkeypatch):
    t = actual.Transition(_rare(0.5), OFF, ON, U, U)
    calls = []

    def custom(system, direction, partition):
        calls.append((system, direction, partition))
        return np.array([[0.5, 0.25], [0.25, 0.0]])

    monkeypatch.setitem(compute.partitioned_repertoire_schemes.store, "PRODUCT", custom)
    assert t.find_mip(Direction.EFFECT, U, U).alpha == 0
    assert t.find_mip(Direction.EFFECT, U, U, allow_neg=True).alpha == np.inf
    assert calls and all(
        s is t.effect_system and d is Direction.EFFECT for s, d, _ in calls
    )
    with pytest.raises(FloatingPointError, match="custom"):
        compute.probability_distance(
            Decimal("1e-400"), 0.1, alpha_measure=lambda p, q: p - q
        )
