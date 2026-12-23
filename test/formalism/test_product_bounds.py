"""Verification of binary64 product-interval complete-cut certification."""

from __future__ import annotations

import math
import warnings
from fractions import Fraction
from itertools import product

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
def test_certified_small_tables_match_full_tabulation(direction, m, z):
    """Every certified small table must agree with exhaustive tabulation."""
    cause = direction == Direction.CAUSE
    s, t = (z, m) if cause else (m, z)
    table = mip.joint_partition_table(m, z)
    ref = table.purview_of if cause else table.mechanism_of
    rng = np.random.default_rng(1234 + 100 * m + 10 * z + int(cause))

    laws: list[np.ndarray] = [
        _equal_rate_off(s, t, 0.75),
        _equal_rate_off(s, t, 0.5),
        _near_tied_off(s, t),
    ]
    for _ in range(12):
        # Slightly perturbed equal-rate laws near the certification boundary.
        jitter = 1.0 + rng.uniform(-1e-13, 1e-13, (t, 1 << s))
        laws.append(np.clip(_equal_rate_off(s, t, 0.75) * jitter, 0.05, 0.95))

    certified_count = 0
    for off in laws:
        f = _factors_from_off(off)
        p = math.prod(f[:, -1].tolist())
        pi = p / math.fsum(np.prod(off, axis=0)) if cause else p
        values = _kernels.MechanismFactors(f, pi, p, None)
        for precision in (6, 13, 16):
            cert = pb.certify_complete_cut(values, direction, precision)
            if cert is None:
                continue
            certified_count += 1
            with IIT_4_CONFIG, config.override(precision=precision):
                for stop in (False, True):
                    reference = mip._tabulated(values, direction, m, z, stop)
                    assert reference is not None
                    shared, phi, _, complete, _, inv = reference
                    assert complete is True
                    ties, norm = mip._select(
                        values, shared, phi, lambda _: b"", inv_max_phi=inv
                    )
                    assert tuple(ties.tolist()) == (0,)
                    assert tuple(shared[0].tolist()) == cert.complete
                    # Non-complete cuts must all lie inside the certified intervals.
                    assert float(phi[1:].min()) >= cert.raw_lower
                    assert float(phi[1:].max()) <= cert.raw_upper
                    assert float(norm[1:].min()) >= cert.lower_normalized
                    # Full table confirms zero partition margin.
                    assert float(norm[1:].min()) <= float(norm[0])
                    assert cert.rival_normalized <= cert.normalized
                    assert tuple(cert.rival) in {tuple(r) for r in ref[1:].tolist()}

    assert certified_count >= 12


@pytest.mark.parametrize("law_name", ["equal_rate", "near_tied"])
@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("stop", [True, False])
def test_public_equal_rate_and_near_tied_certify_without_fallback(
    law_name, direction, stop, monkeypatch
):
    """11x4 equal-rate and near-tied pairs resolve with 0 warnings and margin 0."""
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
        assert result.partition.num_connections_cut() == n * t
        assert result.specified_state.state == (0,) * len(pair[1])
        assert result.partition_margin == 0.0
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


def test_domain_and_budget_guards_decline_cleanly():
    """Out-of-domain inputs, zero cuts, and tight interval caps return None."""
    s, t = 11, 4
    off = _equal_rate_off(s, t)
    f = _factors_from_off(off)
    p = math.prod(f[:, -1].tolist())
    valid = _kernels.MechanismFactors(f, p, p, None)
    assert pb.certify_complete_cut(valid, Direction.EFFECT, 13) is not None

    # Interval sample budget exceeded.
    assert pb.certify_complete_cut(valid, Direction.EFFECT, 13, limit=1) is None

    # Non-binary source sizes.
    mixed = _kernels.MechanismFactors(f, p, p, (3,) * s)
    assert pb.certify_complete_cut(mixed, Direction.EFFECT, 13) is None

    # Subnormal / below-2^-400 factor product.
    tiny = f.copy()
    tiny[:, :] = 2.0**-120
    tiny_v = _kernels.MechanismFactors(tiny, 2.0**-200, 2.0**-200, None)
    assert pb.certify_complete_cut(tiny_v, Direction.EFFECT, 13) is None

    # Flat constant table has zero raw score on the complete cut.
    flat = np.full((t, 1 << s), 0.75)
    flat_v = _kernels.MechanismFactors(flat, 0.75**t, 0.75**t, None)
    assert pb.certify_complete_cut(flat_v, Direction.EFFECT, 13) is None

    # Probability or selectivity out of range.
    bad_p = _kernels.MechanismFactors(f, p, 1.5, None)
    assert pb.certify_complete_cut(bad_p, Direction.EFFECT, 13) is None
    bad_pi = _kernels.MechanismFactors(f, 2.0**-500, p, None)
    assert pb.certify_complete_cut(bad_pi, Direction.EFFECT, 13) is None


def test_below_cutoff_pruning_after_complete_cut_certificate(monkeypatch):
    """Certified complete-cut rival still honors purview cutoff pruning."""
    s, t = 11, 4
    off = _equal_rate_off(s, t)
    f = _factors_from_off(off)
    p = math.prod(f[:, -1].tolist())
    values = _kernels.MechanismFactors(f, p, p, None)
    cert = pb.certify_complete_cut(values, Direction.EFFECT, 13)
    assert cert is not None

    # Force _collect to overflow and pass a cutoff strictly above cert.rival_normalized
    # while trials skip the initial check by raising BelowCutoff from the cert path.
    monkeypatch.setattr(masks, "_MAX_VISITS", 1)
    with (
        IIT_4_CONFIG,
        config.override(precision=13),
        pytest.raises(_separable_mip.BelowCutoff),
    ):
        # cutoff_ratio above cert.rival_normalized triggers BelowCutoff.
        list(
            masks.batches(
                values,
                Direction.EFFECT,
                1e-13,
                False,
                cutoff_ratio=cert.rival_normalized + 1e-6,
                prefix_only=False,
                precision=13,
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


def test_complete_cut_checks_interior_scalar_values(monkeypatch):
    # Exercise an interior discrepancy even when the vector values and
    # both scalar endpoints are unambiguous.
    q = 0.75
    middle = int(np.float64(q).view(np.uint64))
    lower = int(np.float64(0.5).view(np.uint64))
    intervals = ((0, 0), (middle - 1, middle + 1), (lower, lower))
    assert pb._verify_intervals(1.0, 1.0, intervals, 1, 2, 0.1) is not None
    original = pb._scalar_log2_ratio

    def perturbed(p, y):
        return 0.0 if y == q else original(p, y)

    monkeypatch.setattr(pb, "_scalar_log2_ratio", perturbed)
    assert pb._verify_intervals(1.0, 1.0, intervals, 1, 2, 0.1) is None


def test_exterior_products_retain_maximum_cut_count_per_value():
    # Include repeated values and equal products formed from different rows.
    f = np.array(
        [[0.2, 0.5, 0.2, 0.5], [0.625, 0.625, 0.875, 0.875], [0.2, 0.2, 0.5, 0.5]]
    )
    products = pb._exterior_products(f)
    assert products is not None
    numerators, scale = products
    expected = {}
    for choices in product(range(4), repeat=3):
        values = [row[mask] for row, mask in zip(f, choices, strict=True)]
        if np.array_equal(values, f[:, -1]):
            continue
        q = math.prod(Fraction.from_float(float(x)) for x in values)
        count = sum(2 - mask.bit_count() for mask in choices)
        expected[q] = max(count, expected.get(q, 0))
    assert {Fraction(n, scale): count for n, count in numerators.items()} == expected


@pytest.mark.parametrize(
    "limit", ["_MAX_EXTERIOR_PRODUCTS", "_MAX_EXTERIOR_TRANSITIONS"]
)
def test_exterior_budget_declines_without_truncation(limit, monkeypatch):
    f = np.array([[0.625, 0.875, 0.625, 0.875], [0.625, 0.625, 0.875, 0.875]])
    values = _kernels.MechanismFactors(f, 0.5, 0.875**2, None)
    assert pb._exterior_is_separated(values, 2, 1e-13)
    monkeypatch.setattr(pb, limit, 1)
    assert not pb._exterior_is_separated(values, 2, 1e-13)


def test_exterior_checks_values_below_the_upper_endpoint(monkeypatch):
    f = np.array([[0.625, 0.875, 0.625, 0.875], [0.625, 0.625, 0.875, 0.875]])
    values = _kernels.MechanismFactors(f, 0.5, 0.875**2, None)
    original = pb._scalar_log2_ratio
    assert pb._exterior_is_separated(values, 2, 1e-13)
    monkeypatch.setattr(
        pb, "_scalar_log2_ratio", lambda p, q: 0.0 if q == 0.625**2 else original(p, q)
    )
    assert not pb._exterior_is_separated(values, 2, 1e-13)
