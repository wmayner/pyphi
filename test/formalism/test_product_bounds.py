"""Verify exact rate and support certificates for crowded partition searches."""

from __future__ import annotations

import math
import warnings
from decimal import Decimal
from decimal import localcontext
from fractions import Fraction

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import iit4_2023
from pyphi import iit4_2026
from pyphi.direction import Direction
from pyphi.formalism import queries
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _mask_mip as masks
from pyphi.formalism.iit4 import _mechanism_mip as mip
from pyphi.formalism.iit4 import _product_bounds as pb
from pyphi.formalism.iit4 import _separable_mip
from pyphi.warnings import MechanismFallbackWarning
from test.conftest import IIT_4_CONFIG


def _factors_from_off(off: np.ndarray) -> np.ndarray:
    """Compute binary averaged factor tables from per-target OFF rows."""
    t, size = off.shape
    f = off.copy()
    for j in range(size.bit_length() - 1):
        halves = f.reshape(t, -1, 2, 1 << j)
        halves[:, :, 1, :] = (halves[:, :, 0, :] + halves[:, :, 1, :]) * 0.5
    return f[:, ::-1].copy()


def _equal_rate_off(s: int, t: int, rate: float = 0.75) -> np.ndarray:
    degree = np.bitwise_count(np.arange(1 << s))[None, :]
    return np.tile(0.875 * rate**degree, (t, 1))


def _near_tied_off(s: int, t: int) -> np.ndarray:
    x = np.arange(1 << s)
    bits = (x[None, :] >> np.arange(s)[:, None]) & 1
    degree = bits.sum(axis=0, keepdims=True)
    strong = ((np.arange(t)[:, None] + np.arange(s)) % 2 == 0).astype(int) @ bits
    return 0.875 * (0.75 - 2.0**-45) ** strong * 0.75 ** (degree - strong)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize(("m", "z"), [(2, 4), (3, 3), (4, 2), (4, 4)])
def test_centered_search_keeps_the_two_best_exact_scores(direction, m, z, monkeypatch):
    """Force the retry and compare with every legal partition at 70 digits."""
    cause = direction == Direction.CAUSE
    s, t = (z, m) if cause else (m, z)
    table = mip.joint_partition_table(m, z)
    ref = table.purview_of if cause else table.mechanism_of
    original = masks._collect

    def overflow_once(costs, cause, pad):
        monkeypatch.setattr(masks, "_collect", original)
        raise _separable_mip.TooManyPartitions

    rng = np.random.default_rng(1234 + 100 * m + 10 * z + int(cause))
    for _ in range(6):
        jitter = 1 + rng.uniform(-1e-13, 1e-13, (t, 1 << s))
        f = _factors_from_off(_equal_rate_off(s, t) * jitter)
        p = math.prod(f[:, -1].tolist())
        values = _kernels.MechanismFactors(f, p, p, None)
        monkeypatch.setattr(masks, "_collect", overflow_once)
        [(shared, _, prefix)] = masks.batches(
            values, direction, 1e-13, False, None, prefix_only=False
        )
        assert not prefix
        with localcontext() as ctx:
            ctx.prec = 70
            losses = [
                [(Decimal(float(row[-1])) / Decimal(float(q))).ln() for q in row]
                for row in f
            ]

            def score(row, losses=losses):
                k = sum(s - int(mask).bit_count() for mask in row)
                return sum(x[mask] for mask, x in zip(row, losses, strict=True)) / k

            assert sorted(map(score, shared))[:2] == sorted(map(score, ref))[:2]


def test_only_weak_links_can_attain_the_least_normalized_loss():
    """Bound every cut from its four factors, independently of the search."""
    s, t = 11, 4
    # Reconstruct the exact OFF cells the public substrate receives.
    for i, row in enumerate(1 - (1 - _near_tied_off(s, t))):
        strong = sum(1 << j for j in range(s) if (i + j) % 2 == 0)
        cells = list(map(Fraction, row.tolist()))
        for cut in range(1 << s):
            # Uniform average over the assignments of the severed inputs.
            sub = cut
            total = cells[0]
            while sub:
                total += cells[sub]
                sub = (sub - 1) & cut
            avg = total / (1 << cut.bit_count())
            upper = cells[0] * Fraction(7, 8) ** cut.bit_count()
            assert avg <= upper
            assert (avg == upper) == (cut & strong == 0)
    # Preserving the strong inputs forces the two parity groups. Joining
    # them would restore all links, which is not a partition.


@pytest.mark.parametrize("law_name", ["equal_rate", "near_tied"])
@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("stop", [True, False])
def test_public_equal_rate_and_near_tied_certify_without_fallback(
    law_name, direction, stop, monkeypatch
):
    """The complete cut wins only when the per-link losses genuinely tie."""
    n, t = 11, 4
    off = _equal_rate_off(n, t) if law_name == "equal_rate" else _near_tied_off(n, t)
    table = np.full((1 << n, n), 0.5)
    table[:, :t] = 1.0 - off.T
    sub = Substrate(table)
    pair = (
        (tuple(range(t)), tuple(range(n)))
        if direction == Direction.CAUSE
        else (
            tuple(range(n)),
            tuple(range(t)),
        )
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Product-bounds screen should certify without scalar fallback")

    monkeypatch.setattr(queries, "_find_mip_single_state", forbidden)

    for preset in (iit4_2026, iit4_2023):
        with (
            config.override(
                **preset,
                parallel=False,
                progress_bars=False,
                precision=13,
                shortcircuit_sia=stop,
                mip_search="EXACT",
            ),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", MechanismFallbackWarning)
            system = System(sub, (0,) * n)
            result = system.find_mip(direction, *pair)

        assert len(result.partition_ties) == 1
        assert len(result.state_ties) == 1
        if law_name == "equal_rate":
            assert result.partition.num_connections_cut() == n * t
            assert result.partition_margin == 0.0
        else:
            assert result.partition.num_connections_cut() == 22
            assert all((i + j) % 2 for i, j in result.partition.removed_edges())
            assert 0 < result.partition_margin < 1e-13
        assert result.specified_state.state == (0,) * len(pair[1])
        with _kernels.disabled():
            direct = queries.evaluate_partition(
                system, direction, *pair, result.partition, state=result.specified_state
            )
        assert result.phi == direct.phi
        assert result.normalized_phi == direct.normalized_phi


@pytest.mark.parametrize(
    ("strategy", "should_certify"),
    [
        (["NORMALIZED_PHI", "NEGATIVE_PHI"], True),
        (["NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"], True),
        (["NORMALIZED_PHI"], False),
        (["NORMALIZED_PHI", "PHI"], False),
        (["NORMALIZED_PHI", "PARTITION_LEX"], False),
        (["NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI"], False),
    ],
)
def test_tie_strategy_guard_restricts_complete_cut_certificate(strategy, should_certify):
    """Only strategies beginning with (NORMALIZED_PHI, NEGATIVE_PHI) may certify."""
    n, t = 11, 4
    off = _equal_rate_off(n, t)
    f = _factors_from_off(off)
    p = math.prod(f[:, -1].tolist())
    values = _kernels.MechanismFactors(f, p, p, None)

    with IIT_4_CONFIG, config.override(precision=13, mip_tie_resolution=strategy):
        if should_certify:
            found = mip._searched(values, Direction.EFFECT, n, t, False)
            assert found is not None
            shared, _, _, complete, _, _ = found
            assert complete is True
            assert len(shared) == 2
            assert tuple(shared[0].tolist()) == (0,) * t
        else:
            with pytest.raises(_separable_mip.TooManyPartitions):
                mip._searched(values, Direction.EFFECT, n, t, False)


def test_centering_requires_positive_losses_and_preserves_exact_rate_ties():
    counts = np.array([[49, 56, 56, 64]] * 4, dtype=object)
    assert not np.any(pb.centered_costs(counts))
    counts[0, 0] -= 1
    assert np.any(pb.centered_costs(counts))
    for cell in (0, 1, 64, 65):
        counts[0, 0] = cell
        assert pb.centered_costs(counts) is None


def test_centered_costs_certifies_decimal_jitter_within_relative_tolerance():
    """Sub-REL_TIE_TOL binary64 jitter still certifies as uniform-rate tied."""
    rng = np.random.default_rng(2026)
    s, t = 6, 4
    jitter = 1.0 + rng.uniform(-2e-16, 2e-16, (t, 1 << s))
    f_tied = _factors_from_off(_equal_rate_off(s, t, rate=0.7) * jitter)
    values_tied = _kernels.MechanismFactors(
        f_tied, math.prod(f_tied[:, -1].tolist()), 0.5, None
    )
    assert not np.any(pb.centered_costs(pb.factor_counts(values_tied)))

    # A 1e-13 perturbation exceeds REL_TIE_TOL and must not collapse to zero.
    f_sep = _factors_from_off(_equal_rate_off(s, t, rate=0.7))
    f_sep[0, 1] *= 1.0 + 1e-13
    values_sep = _kernels.MechanismFactors(
        f_sep, math.prod(f_sep[:, -1].tolist()), 0.5, None
    )
    centered = pb.centered_costs(pb.factor_counts(values_sep))
    assert centered is not None and np.any(centered)


def test_below_cutoff_pruning_for_equal_rates(monkeypatch):
    s, t = 11, 4
    f = _factors_from_off(_equal_rate_off(s, t))
    p = math.prod(f[:, -1].tolist())
    values = _kernels.MechanismFactors(f, p, p, None)
    monkeypatch.setattr(masks, "_MAX_VISITS", 1)
    with pytest.raises(_separable_mip.BelowCutoff):
        list(
            masks.batches(
                values,
                Direction.EFFECT,
                1e-13,
                False,
                cutoff_ratio=p * math.log2(8 / 7) + 1e-6,
                prefix_only=False,
            )
        )


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_find_mice_uses_product_bounds_on_equal_rate_purview(direction, monkeypatch):
    """Purview search over an 11x4 equal-rate candidate stays warning-free."""
    n, t = 11, 4
    off = _equal_rate_off(n, t)
    table = np.full((1 << n, n), 0.5)
    table[:, :t] = 1.0 - off.T
    sub = Substrate(table)
    pair = (
        (tuple(range(t)), tuple(range(n)))
        if direction == Direction.CAUSE
        else (
            tuple(range(n)),
            tuple(range(t)),
        )
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Scalar fallback should not run for equal-rate purview")

    monkeypatch.setattr(queries, "_find_mip_single_state", forbidden)
    with (
        IIT_4_CONFIG,
        config.override(
            parallel=False, progress_bars=False, precision=13, mip_search="EXACT"
        ),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        system = System(sub, (0,) * n)
        mice = system.find_mice(direction, pair[0], purviews=[pair[1]])
    assert mice.partition.num_connections_cut() == n * t
    assert mice.ria.partition_margin == 0.0
    assert len(mice.partition_ties) == 1


def test_rounded_support_must_agree_with_integer_means():
    f = np.array([[0.625, 0.875, 0.625, 0.875], [0.625, 0.625, 0.875, 0.875]])
    values = _kernels.MechanismFactors(f, 0.5, 0.875**2, None)
    counts = pb.factor_counts(values)
    args = (values, Direction.EFFECT, (0, 1), (0, 1), ("NORMALIZED_PHI",))
    assert pb.certify_zero_tie_family(*args, shortcircuit=True, counts=counts)
    counts[0, 1] -= 1
    assert pb.certify_zero_tie_family(*args, shortcircuit=True, counts=counts) is None
