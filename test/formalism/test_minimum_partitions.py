"""Minimum partitions that rounding could get wrong, in every search.

φ over some of these partitions differs by less than a float can show, is zero, or is the
same although the probabilities are stored differently.
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import partial
from itertools import permutations
from itertools import product

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import iit4_2023
from pyphi import iit4_2026
from pyphi.formalism import _queries
from pyphi.formalism.iit4 import _system_mip
from pyphi.formalism.iit4 import _tables
from pyphi.partition import mechanism_partitions
from pyphi.partition import system_partitions
from test.conftest import IIT_4_CONFIG
from test.formalism.search_results import divided


def _weak_cycle():
    """φ over each of the 22 partitions of this system is positive, and one is least."""
    tpm = np.empty((8, 3))
    for state, unit in product(range(8), range(3)):
        i, k = (unit - 1) % 3, (unit + 1) % 3
        delta = (4, 12, 12)[i] * 2.0**-43
        tpm[state, unit] = 0.25
        if state & (1 << i):
            tpm[state, unit] = 0.75 if state & (1 << k) else 0.25 + delta
    return tpm


def _cases():
    u = 2.0**-43
    yield pytest.param(
        np.array([[1 / 8, 0.5], [1 / 8, 0.5 + 3 * u], [1 / 8, 0.5 + u], [7 / 8, 7 / 8]]),
        0.0,
        (1,),
        id="literal-zero",
    )
    a, b, e = 0.25, 0.875, 3 * 2.0**-44
    yield pytest.param(
        np.array(
            [
                [a, a, a],
                [a + e, a, a],
                [a, a, a + 4 * e],
                [a + e, a, b],
                [a + 4 * e, a, a],
                [a + 5 * e, b, a],
                [b, a, a + 4 * e],
                [b + e, b, b],
            ]
        ),
        0.0,
        (0,),
        id="zero-before-positive",
    )
    a, b, v = 0.25, 0.75, 2.0**-44
    yield pytest.param(
        np.array([[a, b], [a, b - 5 * v], [b, b], [a - 3 * v, a]]),
        9.225868330984342e-14,
        (0, 1),
        id="unequal-positive",
    )
    yield pytest.param(
        _weak_cycle(), 8.683170193881154e-14, (0, 1, 2), id="positive-cycle"
    )


@pytest.mark.parametrize("direction", Direction.both())
@pytest.mark.parametrize("seed", range(3))
def test_minimum_without_normalization(seed, direction):
    """If φ isn't normalized, the minimum partition is the one with the least φ."""
    units = (0, 1, 2)
    table = np.random.default_rng(seed).integers(0, 2, (8, 3))
    with config.override(iit4_2023, distinction_phi_normalization="NONE"):
        system = System(Substrate(table), tuple(table[seed].tolist()))
        mip = system.find_mip(direction, units, units)
        least = min(
            _queries.evaluate_partition(
                system, direction, units, units, partition, state=mip.specified_state
            ).phi
            for partition in mechanism_partitions(units, units)
        )
    assert mip.phi == pytest.approx(least, rel=1e-12)
    assert mip.normalized_phi == mip.phi


@pytest.mark.parametrize("table,expected,complex_units", list(_cases()))
@pytest.mark.parametrize("preset", [iit4_2023, iit4_2026])
@pytest.mark.parametrize("stop", [True, False])
def test_eligibility_survives_early_stop_and_relabeling(
    table, expected, complex_units, preset, stop
):
    n = table.shape[1]
    with config.override(
        preset,
        shortcircuit_partitions=stop,
        parallel=False,
        progress_bars=False,
    ):
        for order in permutations(range(n)):
            rows = [
                sum(((row >> i) & 1) << u for i, u in enumerate(order))
                for row in range(1 << n)
            ]
            substrate = Substrate(table[rows][:, order])
            now = (0,) * n
            result = System(substrate, now).sia()
            assert result.phi == pytest.approx(expected, rel=1e-13, abs=0)
            assert bool(result) is bool(expected)
            assert [
                tuple(sorted(order[i] for i in c.unit_indices))
                for c in substrate.complexes(now)
            ] == [complex_units]
            if expected or not stop:
                assert 0 < result.partition_margin < 1e-13
            if expected:
                gap = pytest.approx(result.partition_margin, rel=1e-11, abs=0)
                assert result.runner_up.gap == gap
            else:
                assert result.runner_up is None


@pytest.mark.parametrize("precision", [6, 13, 17])
def test_cycle_minimum_agrees_across_searches(monkeypatch, precision):
    with (
        IIT_4_CONFIG,
        config.override(precision=precision, parallel=False, progress_bars=False),
    ):
        sub = Substrate(_weak_cycle())
        now = (0, 0, 0)
        system = System(sub, now)
        cuts = list(system_partitions(system.unit_indices, system.unit_labels))
        assert len(cuts) == 22
        table = system.sia()
        with _tables.disabled():
            scalar = System(sub, now).sia()
            in_ranges = divided(partial(_queries.sia, system), "system", 0, 7, 14)
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 2)
        searched = System(sub, now).sia()
        for result in (table, scalar, searched, in_ranges):
            assert result.partition == cuts[2]
            # Posterior P(000 | 000) times log2 of the intact/noised ratio.
            posterior = Fraction(3710851743744, 18691697672171)
            delta = Fraction(4, 2**43)
            expected = -float(posterior) * np.log1p(-float(delta * 2 / 3)) / np.log(2)
            assert result.phi == pytest.approx(expected, rel=1e-14, abs=0)
            # Several partitions tie as the next.
            distance = pytest.approx(8.6831701938851e-14, rel=1e-11, abs=0)
            assert result.partition_margin == distance
            assert result.runner_up.gap == distance


def test_a_difference_that_storage_can_explain():
    """A partition makes no difference if only the storage of probabilities makes one.

    Noising A and C averages all eight ON cells of B. The intact case fixes A=1 and C=0.
    Both averages are 1/2 on paper.
    """
    with IIT_4_CONFIG, config.override(precision=6, parallel=False, progress_bars=False):
        system = System(examples.grid3_substrate(), (1, 0, 0))
        cells = system.substrate.tpm.compact_factor(1)[..., 1]
        intact = sum(map(Fraction, cells[1, :, 0].tolist())) / 2
        noised = sum(map(Fraction, cells.ravel().tolist())) / 8
        assert float(noised) == float(intact) == 0.5
        assert intact - noised == Fraction(7, 1 << 60)
        m, z = (0, 2), (1, 2)
        cuts = list(mechanism_partitions(m, z, system.unit_labels))
        direction = Direction.EFFECT
        r = system.find_mip(direction, m, z)

        def evaluate(cut):
            return system.evaluate_partition(
                direction, m, z, cut, state=r.specified_state
            )

        losses = list(map(evaluate, cuts))
        assert min(x.phi for x in losses if x) > 1e-3
        first = next(i for i, x in enumerate(losses) if not x)
        assert r.partition == cuts[first]
        assert r.signed_phi == losses[first].signed_phi == 0
        with _tables.disabled():
            query = partial(_queries.find_mip, system, direction, m, z)
            in_ranges = divided(query, "mechanism", 0, len(cuts) // 2)
        assert in_ranges.partition == r.partition
        assert in_ranges.signed_phi == 0


@pytest.mark.parametrize("q", [0.3, 0.1, 0.2, 1.0 / 3.0])
@pytest.mark.parametrize("preset", [iit4_2023, iit4_2026])
@pytest.mark.parametrize("precision", [6, 13, 17])
def test_decimal_copy_pair_ties_across_searches_and_presets(
    monkeypatch, q, preset, precision
):
    """Decimal 2-unit copy ties all cuts equally at (1, 0) and (0, 0)."""
    p = 1.0 - q
    # Little-endian rows for a symmetric two-unit noisy copy (A <- B, B <- A).
    tpm = np.array([[q, q], [q, p], [p, q], [p, p]])
    with config.override(
        preset,
        precision=precision,
        parallel=False,
        progress_bars=False,
    ):
        ref_00 = System(Substrate(tpm), (0, 0)).sia()
        assert ref_00.partition.num_connections_cut() == 2
        assert ref_00.partition_margin == 0.0
        assert ref_00.runner_up is None

        for order in ((0, 1), (1, 0)):
            rows = [
                sum(((row >> i) & 1) << u for i, u in enumerate(order))
                for row in range(4)
            ]
            sub = Substrate(tpm[rows][:, order])
            state = tuple((1, 0)[i] for i in order)
            system = System(sub, state)

            tabulated = system.sia()
            with _tables.disabled():
                scalar = System(sub, state).sia()
                in_ranges = divided(partial(_queries.sia, system), "system", 0, 3)
            monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
            searched = System(sub, state).sia()
            monkeypatch.undo()

            for result in (tabulated, scalar, searched, in_ranges):
                assert result.partition.num_connections_cut() == 2
                assert result.phi == pytest.approx(ref_00.phi, rel=1e-14, abs=0)
                assert result.partition_margin == 0.0
                assert result.runner_up is None


def test_non_complement_decimal_ratio_tie(monkeypatch):
    """Equal mathematical ratios (0.1/0.9 vs 0.06/0.54) tie without 1 - p."""
    # Both units have intact/noised likelihood ratio 9/5 at state (1, 1);
    # binary64 representation gives a ~1.14e-17 relative gap between units.
    tpm = np.array(
        [
            [0.1, 0.06],
            [0.1, 0.54],
            [0.9, 0.06],
            [0.9, 0.54],
        ]
    )
    expected_phi = 0.9 * 0.54 * math.log2((9.0 / 5.0) ** 2)
    with config.override(
        iit4_2023,
        parallel=False,
        progress_bars=False,
    ):
        for order in ((0, 1), (1, 0)):
            rows = [
                sum(((row >> i) & 1) << u for i, u in enumerate(order))
                for row in range(4)
            ]
            sub = Substrate(tpm[rows][:, order])
            system = System(sub, (1, 1))

            tabulated = system.sia()
            with _tables.disabled():
                scalar = System(sub, (1, 1)).sia()
                in_ranges = divided(partial(_queries.sia, system), "system", 0, 3)
            monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
            searched = System(sub, (1, 1)).sia()
            monkeypatch.undo()

            for result in (tabulated, scalar, searched, in_ranges):
                assert result.partition.num_connections_cut() == 2
                assert result.phi == pytest.approx(expected_phi, rel=1e-14, abs=0)
                assert result.partition_margin == 0.0
                assert result.runner_up is None


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_decimal_mechanism_partition_tie_across_paths(direction):
    """Decimal 0.3/0.7 mechanism ties complete cut in every search."""
    if direction == Direction.CAUSE:
        # At (1, 0), u0=1 uses 0.7 directly and u1=0 uses 1 - 0.3; the two
        # 2-link cuts differ from the 4-link complete cut by ~2.4e-17.
        q, p = 0.3, 0.7
        tpm = np.array([[q, p], [p, q], [q, p], [q, p]])
        state = (1, 0)
    else:
        # Equal-rate decimal effect table where u0=1 uses vals directly and
        # u1=0 uses 1 - vals (~6.9e-18 gap across cuts).
        r = 0.7
        vals = np.array([0.8 * r**2, 0.8 * r, 0.8 * r, 0.8])
        tpm = np.column_stack([vals, 1.0 - vals])
        state = (1, 1)
    with config.override(
        iit4_2026,
        parallel=False,
        progress_bars=False,
    ):
        system = System(Substrate(tpm), state)
        m, z = (0, 1), (0, 1)
        tabulated = system.find_mip(direction, m, z)
        with _tables.disabled():
            scalar = System(Substrate(tpm), state).find_mip(direction, m, z)
            query = partial(_queries.find_mip, system, direction, m, z)
            in_ranges = divided(query, "mechanism", 0, 5)

        for result in (tabulated, scalar, in_ranges):
            assert result.partition.num_connections_cut() == 4
            assert result.partition == tabulated.partition
            assert result.phi == pytest.approx(tabulated.phi, rel=1e-14, abs=0)
            assert result.partition_margin == 0.0


@pytest.mark.parametrize("coupling", [1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("preset", [iit4_2023, iit4_2026])
def test_weak_decimal_copy_ties_across_coupling_scales(coupling, preset):
    """Partitions of a symmetric system tie also if its connections are very weak."""
    c = coupling * 1.07
    tpm = np.array(
        [
            [0.5 - c, 0.5 - c],
            [0.5 - c, 0.5 + c],
            [0.5 + c, 0.5 - c],
            [0.5 + c, 0.5 + c],
        ]
    )
    cm = np.array([[0, 1], [1, 0]])
    with config.override(preset, parallel=False, progress_bars=False):
        phis = []
        for kw in ({}, {"cm": cm}):
            sub = Substrate(tpm, **kw)
            for st in ((0, 0), (1, 0), (0, 1), (1, 1)):
                sia = System(sub, st).sia()
                assert sia.partition.num_connections_cut() == 2
                assert sia.partition_margin == 0.0
                assert sia.runner_up is None
                phis.append(float(sia.phi))
        # 0.5 - c and 0.5 + c are rounded, so φ differs slightly between the states.
        assert max(phis) == pytest.approx(min(phis), rel=1e-8, abs=0)


def test_decimal_mechanism_ties_preserve_big_phi_and_cm_invariance():
    """Φ is the same with rounded probabilities, and with or without the connections."""
    from pyphi import analyze

    cases = [
        # Two units, noise 0.3, state (1, 0).
        (
            np.array([[0.3, 0.7], [0.7, 0.3], [0.3, 0.7], [0.3, 0.7]]),
            (1, 0),
        ),
        # Three units, noise 0.05, state (0, 1, 0).
        (
            np.array(
                [
                    [0.95, 0.95, 0.05],
                    [0.05, 0.05, 0.05],
                    [0.05, 0.05, 0.95],
                    [0.95, 0.95, 0.95],
                    [0.05, 0.95, 0.95],
                    [0.95, 0.95, 0.05],
                    [0.05, 0.95, 0.05],
                    [0.05, 0.05, 0.05],
                ]
            ),
            (0, 1, 0),
        ),
        # Three units, noise 0.05, state (1, 0, 1).
        (
            np.array(
                [
                    [0.05, 0.05, 0.05],
                    [0.95, 0.95, 0.95],
                    [0.05, 0.05, 0.05],
                    [0.05, 0.95, 0.95],
                    [0.05, 0.95, 0.05],
                    [0.05, 0.95, 0.95],
                    [0.95, 0.05, 0.95],
                    [0.95, 0.95, 0.05],
                ]
            ),
            (1, 0, 1),
        ),
    ]
    with config.override(iit4_2026, parallel=False, progress_bars=False):
        for p, state in cases:
            rounded = np.round(p * 2**20) / 2**20
            got = analyze(Substrate(p), state)
            ref = analyze(Substrate(rounded), state)
            assert float(got.phi) == pytest.approx(float(ref.phi), rel=1e-4, abs=0)
            assert float(got.big_phi) == pytest.approx(
                float(ref.big_phi), rel=1e-4, abs=0
            )

        # A part of a deterministic network of 4 units.
        rng = np.random.default_rng(793)
        n = int(rng.integers(3, 5))
        states = np.array(list(product((0, 1), repeat=n)))[:, ::-1]
        p_on = np.zeros((1 << n, n))
        cm = np.zeros((n, n), dtype=int)
        for i in range(n):
            k = int(rng.integers(1, min(n, 3) + 1))
            ps = np.sort(rng.choice(n, size=k, replace=False))
            table = rng.integers(0, 2, size=(2,) * k).astype(float)
            p_on[:, i] = table[tuple(states[:, ps].T)]
            for axis, parent in enumerate(ps):
                cm[parent, i] = int(np.ptp(table, axis=axis).max() > 0)
        state = tuple(int(x) for x in states[rng.integers(0, 1 << n)])
        size = int(rng.integers(1, n))
        subset = tuple(int(x) for x in np.sort(rng.choice(n, size=size, replace=False)))
        with_cm = analyze(Substrate(p_on, cm=cm), state, subset=subset)
        without_cm = analyze(Substrate(p_on), state, subset=subset)
        assert float(with_cm.big_phi) == pytest.approx(
            float(without_cm.big_phi), rel=1e-12, abs=0
        )


def test_symmetric_parity_four_units_all_states_and_relabeled():
    """Symmetric 4-unit parity (noise 0.2) gives identical φₛ in all 16 states."""
    q = 0.2
    tpm = np.zeros((16, 4))
    for i in range(16):
        s = tuple((i >> b) & 1 for b in range(4))
        for j in range(4):
            tpm[i, j] = (1.0 - q) if (sum(s) - s[j]) % 2 == 1 else q
    cm = np.ones((4, 4), dtype=int) - np.eye(4, dtype=int)
    with config.override(iit4_2026, parallel=False, progress_bars=False):
        sub = Substrate(tpm, cm=cm)
        phis = []
        for i in range(16):
            st = tuple((i >> b) & 1 for b in range(4))
            sia = System(sub, st).sia()
            assert sia.partition.num_connections_cut() == 12
            assert sia.partition_margin == 0.0
            phis.append(float(sia.phi))
        assert max(phis) == pytest.approx(min(phis), rel=1e-13, abs=0)
        # Reordered units in an asymmetric state must agree identically.
        order = (2, 0, 3, 1)
        rows = [
            sum(((row >> i) & 1) << u for i, u in enumerate(order)) for row in range(16)
        ]
        reordered = Substrate(tpm[rows][:, order])
        sia_perm = System(reordered, (0, 1, 0, 0)).sia()
        assert sia_perm.partition.num_connections_cut() == 12
        assert float(sia_perm.phi) == pytest.approx(phis[0], rel=1e-13, abs=0)


def test_negative_signed_phi_keeps_sia_on_asymmetric_systems(monkeypatch):
    """Near-zero exact refinement preserves φₛ and maximal_complex on asymmetric systems."""
    from pyphi.formalism.iit4._phi_terms import PartitionPhi

    substrate = examples.iit4_2023_fig1a_substrate()
    with config.override(iit4_2023, progress_bars=False):
        sia = System(substrate, (1, 0, 0)).sia()
    assert float(sia.phi) == pytest.approx(0.1338731008798765, abs=1e-12)
    assert float(sia.normalized_phi) == pytest.approx(0.0669365504399382, abs=1e-12)

    rng = np.random.default_rng(2)
    tpm = rng.uniform(0.1, 0.9, size=(16, 4))
    asymmetric = Substrate(tpm)
    state = (0, 0, 1, 1)
    with config.override(iit4_2023, parallel=False, progress_bars=False):
        sia = System(asymmetric, state).sia()
        assert float(sia.phi) == pytest.approx(0.0249924494137713, abs=1e-12)
        assert float(sia.normalized_phi) == pytest.approx(0.0083308164712571, abs=1e-12)

        patched_all = asymmetric.all_sias(state)
        patched_mc = asymmetric.maximal_complex(state)

        original_by_direction = PartitionPhi.by_direction

        def force_exact(self, rows, *, exact):
            return original_by_direction(self, rows, exact=True)

        monkeypatch.setattr(PartitionPhi, "by_direction", force_exact)
        exact_all = asymmetric.all_sias(state)
        exact_mc = asymmetric.maximal_complex(state)

    neg_count = 0
    for got, ref in zip(patched_all, exact_all, strict=True):
        if got.signed_phi is not None and got.signed_phi < 0:
            neg_count += 1
        assert float(got.phi) == pytest.approx(float(ref.phi), abs=1e-12)
        assert float(got.normalized_phi) == pytest.approx(
            float(ref.normalized_phi), abs=1e-12
        )
        assert got.partition == ref.partition
        assert got.reasons == ref.reasons
    assert neg_count > 0
    assert patched_mc.unit_indices == exact_mc.unit_indices
    assert float(patched_mc.phi) == pytest.approx(float(exact_mc.phi), abs=1e-12)


def test_negative_signed_phi_skips_exact_refinement_far_from_zero(monkeypatch):
    """Far-from-zero negative signed φ must not trigger exact Fraction evaluation."""
    from pyphi.formalism.iit4._phi_terms import PhiTerms

    rng = np.random.default_rng(2)
    asymmetric = Substrate(rng.uniform(0.1, 0.9, size=(16, 4)))
    state = (0, 0, 1, 1)

    calls = 0
    original = PhiTerms.exact_phi

    def counted(self, rows):
        nonlocal calls
        calls += 1
        return original(self, rows)

    with config.override(iit4_2023, parallel=False, progress_bars=False):
        target = None
        for sia in asymmetric.all_sias(state):
            if (
                len(sia.unit_indices) >= 2
                and sia.signed_phi is not None
                and sia.signed_phi < -1e-3
                and sia.cause is not None
                and sia.effect is not None
                and abs(sia.cause.signed_phi) > 1e-3
                and abs(sia.effect.signed_phi) > 1e-3
            ):
                target = sia.unit_indices
                break
        assert target is not None

        monkeypatch.setattr(PhiTerms, "exact_phi", counted)
        sia = System(asymmetric, state, subset=target).sia()

    assert float(sia.phi) == 0.0
    assert sia.signed_phi is not None and sia.signed_phi < -1e-3
    assert calls == 0


def test_negative_signed_phi_refines_near_zero_other_direction():
    """When one direction is far below zero, a near-zero other direction is still refined."""
    from pyphi.formalism._ranking import Criterion
    from pyphi.formalism._ranking import ties as iit4_ties
    from pyphi.formalism.iit4._minimum import MinimumPartition
    from pyphi.formalism.iit4._phi_terms import PartitionPhi
    from pyphi.formalism.iit4._phi_terms import PhiTerms

    class _StubPartitioned:
        def place(self, kept):
            return tuple(kept)

        def partition(self, kept):
            return tuple(kept)

    def unexpected_exact(target, kept):
        raise AssertionError("far-from-zero direction should not invoke exact_ratio")

    def exact_zero(target, kept):
        return 1, 1

    cause = PhiTerms(
        table=np.array([[-0.5, 0.0]]),
        selectivity=1.0,
        rounding=1e-14,
        exact_ratio=unexpected_exact,
    )
    effect = PhiTerms(
        table=np.array([[1e-17, 0.0]]),
        selectivity=1.0,
        rounding=1e-14,
        exact_ratio=exact_zero,
    )
    values = PartitionPhi([cause, effect], weight=np.array([1.0, 0.0]))
    criterion = Criterion(
        rules=("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI"),
        tied=lambda vals, least: iit4_ties(vals, least, values.storage_error),
    )
    minimum = MinimumPartition(_StubPartitioned(), values, np.array([[0]]), criterion)
    assert minimum.signed_phi == pytest.approx(-0.5)
    assert minimum.ties == (((0,), (-0.5, 0.0)),)
