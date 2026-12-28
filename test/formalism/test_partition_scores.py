"""IIT 4.0 partition comparisons at and below the old tolerance."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import permutations
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import iit4_2023
from pyphi import iit4_2026
from pyphi.campaign.merge import merge_sia_strides
from pyphi.campaign.merge import merge_stride_rias
from pyphi.campaign.runner import partition_stride_entries
from pyphi.campaign.runner import sia_stride_entries
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _partition_scores as scores
from pyphi.formalism.iit4 import _system_mip
from pyphi.formalism.iit4 import sia_stride_search
from pyphi.formalism.iit4._partition_scores import Loss
from pyphi.partition import mechanism_partitions
from pyphi.partition import system_partitions
from test.conftest import IIT_4_CONFIG


def _weak_cycle():
    """CE5. All 22 directed cuts have positive losses. Exactly one minimizes."""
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


@pytest.mark.parametrize("table,expected,complex_units", list(_cases()))
@pytest.mark.parametrize("preset", [iit4_2023, iit4_2026])
@pytest.mark.parametrize("stop", [True, False])
def test_eligibility_survives_early_stop_and_relabeling(
    table, expected, complex_units, preset, stop
):
    n = table.shape[1]
    with config.override(
        **preset,
        shortcircuit_sia=stop,
        parallel=False,
        precision=13,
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
                assert result.runner_up.gap == result.partition_margin


@pytest.mark.parametrize("precision", [6, 13, 17])
def test_cycle_minimum_agrees_across_searches_and_strides(monkeypatch, precision):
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
        # The full-candidate route reports a margin too. Subtracting the
        # rounded scores here loses a bit relative to the replayed gap.
        _, pairs = sia_stride_search(system, cuts, return_candidates=True)
        # Coarser precision also admits other specified states.
        raw = next(result for pair, result, _ in pairs if pair == (now, now))
        with _kernels.disabled():
            scalar = System(sub, now).sia()
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 2)
        dp = System(sub, now).sia()
        entries = []
        for j in reversed(range(3)):
            cells = sia_stride_entries(
                system,
                cuts[j::3],
                list(range(j, len(cuts), 3)),
                "DIRECTED_SET_PARTITION",
                (j, 3),
            )
            entries.extend((cell.result, cell.summary) for cell in cells)
        merged = merge_sia_strides(entries, system)
        for result in (table, raw, scalar, dp, merged):
            assert result.partition == cuts[2]
            # Posterior P(000 | 000) times log2 of the intact/noised ratio.
            posterior = Fraction(3710851743744, 18691697672171)
            delta = Fraction(4, 2**43)
            expected = -float(posterior) * np.log1p(-float(delta * 2 / 3)) / np.log(2)
            assert result.phi == pytest.approx(expected, rel=1e-14, abs=0)
            assert result.partition_margin == pytest.approx(
                8.6831701938851e-14, rel=1e-13, abs=0
            )
            assert result.runner_up.gap == result.partition_margin


def test_grid_average_that_rounds_to_intact_is_strictly_smaller():
    # Noising A and C averages all eight ON cells of B. The intact case
    # fixes A=1 and C=0. For both, C's contribution is unchanged.
    with IIT_4_CONFIG, config.override(precision=6, parallel=False, progress_bars=False):
        system = System(examples.grid3_substrate(), (1, 0, 0))
        cells = system.substrate.factored_tpm.compact_factor(1)[..., 1]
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
        witness = next(i for i, x in enumerate(losses) if not x)
        assert any(0 < x.phi < 1e-17 for x in losses[:witness])
        assert r.partition == cuts[witness]
        assert r.signed_phi < 0
        entries = []
        for j in range(2):
            cells = partition_stride_entries(
                system,
                direction,
                m,
                z,
                cuts[j::2],
                list(range(j, len(cuts), 2)),
                "JOINT_PARTITION_ALL",
                (j, 2),
            )
            entries.extend((cell.result, cell.summary) for cell in cells)
        merged = merge_stride_rias(entries, system=system)
        assert merged.partition == r.partition
        assert merged.signed_phi == r.signed_phi


@pytest.mark.parametrize("limit", [3, 512])
def test_shared_means_keep_each_input_assignment_and_output_letter(monkeypatch, limit):
    monkeypatch.setattr(scores, "_MAX_SHARED_MEANS", limit)
    units = (0, 1, 2)
    with IIT_4_CONFIG:
        system = System(Substrate(_weak_cycle()), (1, 0, 1))
        tables = _kernels.factor_tables(system)
        for state, direction in product(product(range(2), repeat=3), Direction.both()):
            law = scores.DirectionLaw(system, direction, units, units, state, None)
            for unit in units:
                raw, inputs, fixed = tables.system_likelihood(
                    unit, direction, dict(enumerate(state))
                )
                for mask in range(8):
                    kept = tuple(i for i in units if mask & (1 << i))
                    cells = [
                        Fraction(float(raw[index]))
                        for index in np.ndindex(raw.shape)
                        if all(
                            index[j] == fixed[j]
                            for j, i in enumerate(inputs)
                            if i in kept
                        )
                    ]
                    assert law.mean(unit, kept) == sum(cells) / len(cells)
        assert 0 < len(tables.exact_means) <= limit


def test_shared_cause_means_across_mechanisms_and_exact_background():
    with IIT_4_CONFIG, config.override(background_conditioning="CAUSAL_MARGINALIZATION"):
        system = System(Substrate(_weak_cycle()), (1, 1, 1), subset=(0, 1))
        tables = _kernels.factor_tables(system)
        for mechanism in ((0, 1), (0,)):
            for state in ((0, 1), (1, 0)):
                law = scores.DirectionLaw(
                    system, Direction.CAUSE, mechanism, (0, 1), state, None
                )
                counts, scale = tables.cause_counts[0]
                assert law.mean(0, (0,)) == Fraction(
                    int(counts[state[0]].sum()), 2 * scale
                )
                assert law.mean(0, (0, 1)) == Fraction(int(counts[state]), scale)


def test_shared_cause_means_keep_unrounded_products():
    with IIT_4_CONFIG:
        system = System(Substrate(_weak_cycle()), (1, 1, 1))
        tables = _kernels.factor_tables(system)
        # Two slices round to zero as floats but their exact means differ.
        tables.cause_tails[0] = (
            np.full((2, 2, 2), 0.5),
            np.arange(-1100, -1092).reshape((2, 2, 2)),
        )
        for mechanism in ((0,), (0, 2)):
            for letter in (0, 1):
                law = scores.DirectionLaw(
                    system, Direction.CAUSE, mechanism, (0,), (letter,), None
                )
                assert law.mean(0, (0,)) == Fraction(15, 1 << (1103 - 4 * letter))


def test_grouped_losses_preserve_order_across_batches_and_partial_windows():
    """Compare subsets, out-of-window rivals and the 4,096-row boundary."""
    with IIT_4_CONFIG:
        system = System(Substrate(_weak_cycle()), (1, 1, 1))
        evaluator = _system_mip._Evaluator(
            system, dict.fromkeys(Direction.both(), (1, 1, 1))
        )
        pattern = _system_mip.partition_table(3).severed
        severed = np.tile(pattern, (200, 1))
        rows = np.arange(1, len(severed) - 1)

        def scalar(i):
            return evaluator.loss(severed[i])

        replay = evaluator.crowded_losses(severed, rows, scalar)
        assert isinstance(replay, scores.GroupedReplay)
        assert len(replay.losses) < len(rows)
        for i in (0, 1, 4096, 4097, len(severed) - 1):
            assert replay(i).compare(scalar(i)) == 0
        assert replay.peer(0) is None
        peer = replay.peer(1)
        assert peer is not None and peer != 1 and scalar(peer).compare(scalar(1)) == 0
        for indices in ([4097, 4096, 1, 2, 3], [7, 2, 1], [1, 0, 4097]):
            candidates = np.array(indices)
            keys = np.zeros(len(candidates))
            for rule in ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI"):
                expected = scores.refine_minimum(candidates, keys, rule, scalar)
                actual = scores.refine_minimum(candidates, keys, rule, replay)
                np.testing.assert_array_equal(actual, expected)


def test_binary_weighted_scores_match_rational_cross_powers():
    delta = Fraction(1, 1 << 80)
    ratios = (Fraction(2, 3), Fraction(1), Fraction(3, 2), 1 - delta, 1 + delta)
    for m, n in ((1, 1), (7, 3), (3, 7), (63, 63)):
        for p, q in product(ratios, repeat=2):
            left = Loss(p, Fraction(2, 3), 1 << m)
            right = Loss(q, Fraction(3, 5), 1 << n)
            a, b = p ** (10 * n), q ** (9 * m)
            assert left.compare(right) == (a > b) - (a < b)


@pytest.mark.parametrize("repeated", [True, False])
def test_binary_loss_groups_match_exact_replay_in_both_directions(repeated):
    """Exercise compact and wide keys, and equal counts with unequal weights."""
    rng = np.random.default_rng(852)
    tpm = rng.integers(1, 256, size=(16, 4)) / 256
    if repeated:
        tpm = np.where(tpm < 0.5, 0.25, 0.75)
    state = (1, 0, 1, 1)
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), state)
        evaluator = _system_mip._Evaluator(
            system,
            {Direction.CAUSE: state, Direction.EFFECT: state if repeated else (0,) * 4},
        )
        rows = _system_mip.partition_table(4).severed
        order = rng.integers(len(rows), size=400)
        severed = np.asfortranarray(rows[order])
        losses, inverse = evaluator.replay.binary_losses(severed)
        for row, index in zip(severed, inverse, strict=True):
            assert losses[index].compare(evaluator.loss(row)) == 0


@pytest.mark.parametrize("exponent", [-1100, -1060, -300, -40, -10, -2, 0, 1, 40, 1100])
def test_values_are_accurate_at_every_probability_ratio(exponent):
    """Compare reported values to bounds on the exact weighted logarithm."""
    rng = np.random.default_rng(exponent + 2000)
    for _ in range(20):
        a, b, scale = (Fraction(float(x)) for x in rng.uniform(0.5, 1, size=3))
        loss = Loss(a / b * Fraction(2) ** exponent, scale, 4)
        low, high = loss.bounds(60)
        assert abs(Fraction(loss.value()) - low) <= Fraction(2) ** -48 * abs(high)


def test_comparisons_agree_with_enclosed_logarithms():
    """Vary the relative gap across the binary64 rounding boundary."""
    rng = np.random.default_rng(3)
    bases = (2, 4, 1 << 20, 3, 6)
    decided = set()
    for exponent in range(-60, 1, 4):
        for base, other in product(bases, repeat=2):
            p, scale = (Fraction(float(x)) for x in rng.uniform(0.1, 1, size=2))
            left = Loss(p if rng.random() < 0.5 else 1 / p, scale, base)
            # Move the selectivity off the one that makes the scores equal.
            equal = Loss(left.ratio, Fraction(1), other).value()
            shift = 1 + Fraction(int(rng.choice((-1, 1)))) * Fraction(2) ** exponent
            right = Loss(left.ratio, Fraction(left.value() / equal) * shift, other)
            order = left.compare(right)
            assert order == left._compare_bounds(right) == -right.compare(left)
            decided.add(order)
    assert decided >= {-1, 1}


def test_lesser_direction_of_two_strongly_preventative_cuts():
    """Close negative losses with unequal selectivities keep their exact order."""
    rng = np.random.default_rng(5)
    chosen = set()
    for _ in range(50):
        a, b, scale = (Fraction(float(x)) for x in rng.uniform(0.5, 1, size=3))
        left = Loss(a / (1 << 40), scale)
        right = Loss(b / (1 << 40), Fraction(1))
        # Cause and effect scores differ by one part in a hundred million.
        matched = left.bounds(40)[0] / right.bounds(40)[0]
        shift = 1 + Fraction(int(rng.choice((-1, 1))), 10**8)
        right = Loss(right.ratio, matched * shift)
        replay = scores.Replay(None, {})
        vars(replay)["laws"] = tuple(
            SimpleNamespace(cause=False, loss=lambda *_, loss=loss, **__: loss)
            for loss in (left, right)
        )
        least = left if left._compare_bounds(right) < 0 else right
        assert replay.edges(frozenset()) is least
        chosen.add(least is left)
    assert chosen == {True, False}


def test_exact_weighted_log_comparison_and_sub_ulp_gap():
    def score(p, base, scale=1):
        return Loss(Fraction(p), Fraction(scale), base)

    assert score(4, 16).compare(score(2, 4)) == 0
    assert score(2, 4).compare(score(3, 9)) == 0
    assert score(5, 10).compare(score(25, 100)) == 0
    assert score(3, 3).compare(score(4, 2, Fraction(1, 2))) == 0
    smaller = score(3, 9)
    larger = score(3 + Fraction(1, 1 << 180), 9)
    assert smaller.value() == larger.value()
    assert larger.compare(smaller) == 1
    assert larger.difference(smaller) == pytest.approx(
        2.0**-180 / (3 * np.log(9)), abs=0, rel=1e-15
    )
    assert score(Fraction(1, 2), 3).key("NORMALIZED_PHI").compare(score(1, 2)) == 0


def test_underflow_cannot_turn_a_proven_positive_loss_into_a_zero():
    # Half the least subnormal rounds to zero before taking a logarithm.
    # The corresponding bit loss is larger by a factor of 1 / ln(2).
    for sign in (1, -1):
        loss = Loss(1 + Fraction(sign, 1 << 1075), Fraction(1))
        assert loss.raw_value() == sign * 2.0**-1074
        smaller = Loss(loss.ratio, Fraction(1, 2))
        with pytest.raises(FloatingPointError, match="rounded to zero"):
            smaller.raw_value()


def test_mixed_bases_and_extreme_ratios():
    """Check cross-powers and sign shortcuts against logarithm bounds."""
    pairs = [
        # Mixed power-of-two and non-power-of-two bases with distinct selectivities.
        (
            Loss(Fraction(889, 709), Fraction(11, 7), 4),
            Loss(Fraction(681, 334), Fraction(3, 5), 9),
        ),
        # Near-unity ratios differing only at 180-bit precision.
        (
            Loss(Fraction((1 << 180) + 5, 1 << 180), Fraction(1, 3), 16),
            Loss(Fraction((1 << 180) + 6, 1 << 180), Fraction(1, 3), 16),
        ),
        # Ratios beyond binary64 range (> 2**1024).
        (
            Loss(Fraction(3 << 1200, 1), Fraction(1, 2), 8),
            Loss(Fraction(5 << 1200, 1), Fraction(1, 2), 16),
        ),
        # Opposite-sign losses.
        (
            Loss(Fraction(5, 4), Fraction(1, 3), 4),
            Loss(Fraction(3, 4), Fraction(2, 3), 9),
        ),
        # Subnormal delta near unity.
        (
            Loss(Fraction((1 << 1000) + 1, 1 << 1000), Fraction(1), 4),
            Loss(Fraction((1 << 1000) + 2, 1 << 1000), Fraction(1), 8),
        ),
    ]
    for left, right in pairs:
        exact = left._compare_bounds(right)
        assert left.compare(right) == exact
        assert right.compare(left) == -exact


@pytest.mark.parametrize("q", [0.3, 0.1, 0.2, 1.0 / 3.0])
@pytest.mark.parametrize("preset", [iit4_2023, iit4_2026])
@pytest.mark.parametrize("precision", [6, 13, 17])
def test_decimal_copy_pair_ties_across_searches_presets_and_strides(
    monkeypatch, q, preset, precision
):
    """Decimal 2-unit copy ties all cuts equally at (1, 0) and (0, 0)."""
    p = 1.0 - q
    # Little-endian rows for a symmetric two-unit noisy copy (A <- B, B <- A).
    tpm = np.array([[q, q], [q, p], [p, q], [p, p]])
    with config.override(
        **preset,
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
            cuts = list(system_partitions(system.unit_indices, system.unit_labels))

            tabulated = system.sia()
            with _kernels.disabled():
                scalar = System(sub, state).sia()
            monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
            dp = System(sub, state).sia()
            monkeypatch.undo()
            entries = []
            for j in range(2):
                cells = sia_stride_entries(
                    system,
                    cuts[j::2],
                    list(range(j, len(cuts), 2)),
                    "DIRECTED_SET_PARTITION",
                    (j, 2),
                )
                entries.extend((cell.result, cell.summary) for cell in cells)
            merged = merge_sia_strides(entries, system)

            for result in (tabulated, scalar, dp, merged):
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
        **iit4_2023,
        precision=13,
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
            cuts = list(system_partitions(system.unit_indices, system.unit_labels))

            tabulated = system.sia()
            with _kernels.disabled():
                scalar = System(sub, (1, 1)).sia()
            monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
            dp = System(sub, (1, 1)).sia()
            monkeypatch.undo()
            entries = []
            for j in range(2):
                cells = sia_stride_entries(
                    system,
                    cuts[j::2],
                    list(range(j, len(cuts), 2)),
                    "DIRECTED_SET_PARTITION",
                    (j, 2),
                )
                entries.extend((cell.result, cell.summary) for cell in cells)
            merged = merge_sia_strides(entries, system)

            for result in (tabulated, scalar, dp, merged):
                assert result.partition.num_connections_cut() == 2
                assert result.phi == pytest.approx(expected_phi, rel=1e-14, abs=0)
                assert result.partition_margin == 0.0
                assert result.runner_up is None


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_decimal_mechanism_partition_tie_across_paths(direction):
    """Decimal 0.3/0.7 mechanism ties complete cut across fast, scalar, and strides."""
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
        **iit4_2026,
        precision=13,
        parallel=False,
        progress_bars=False,
    ):
        system = System(Substrate(tpm), state)
        m, z = (0, 1), (0, 1)
        tabulated = system.find_mip(direction, m, z)
        with _kernels.disabled():
            scalar = System(Substrate(tpm), state).find_mip(direction, m, z)
        cuts = list(mechanism_partitions(m, z, system.unit_labels))
        entries = []
        for j in range(2):
            cells = partition_stride_entries(
                system,
                direction,
                m,
                z,
                cuts[j::2],
                list(range(j, len(cuts), 2)),
                "JOINT_PARTITION_ALL",
                (j, 2),
            )
            entries.extend((cell.result, cell.summary) for cell in cells)
        merged = merge_stride_rias(entries, system=system)

        for result in (tabulated, scalar, merged):
            assert result.partition.num_connections_cut() == 4
            assert result.partition == tabulated.partition
            assert result.phi == pytest.approx(tabulated.phi, rel=1e-14, abs=0)
            assert result.partition_margin == 0.0


def test_loss_ties_minimum_boundaries_and_signs():
    """Exact REL_TIE_TOL boundary, zero separation, opposite signs, and mixed bases."""
    eps = Fraction(1, 10**14)
    tiny = Fraction(1, 10**20)

    # Positive score: exact boundary (1 + 1e-14) ties, beyond does not.
    pos_min = Loss(Fraction(2), Fraction(1), 2)
    pos_at = Loss(Fraction(2), 1 + eps, 2)
    pos_past = Loss(Fraction(2), 1 + eps + tiny, 2)
    assert pos_at.ties_minimum(pos_min) is True
    assert pos_past.ties_minimum(pos_min) is False
    assert pos_min.ties_minimum(pos_at) is True  # smaller than minimum

    # Negative score: (1 - 1e-14) * (-1) ties -1, beyond does not.
    neg_min = Loss(Fraction(1, 2), Fraction(1), 2)
    neg_at = Loss(Fraction(1, 2), 1 - eps, 2)
    neg_past = Loss(Fraction(1, 2), 1 - eps - tiny, 2)
    assert neg_at.ties_minimum(neg_min) is True
    assert neg_past.ties_minimum(neg_min) is False

    # Exact zero never ties any positive or negative score.
    zero = Loss(Fraction(1), Fraction(1), 2)
    tiny_pos = Loss(1 + Fraction(1, 1 << 1000), Fraction(1), 2)
    tiny_neg = Loss(1 - Fraction(1, 1 << 1000), Fraction(1), 2)
    assert zero.ties_minimum(zero) is True
    assert tiny_pos.ties_minimum(zero) is False
    assert zero.ties_minimum(tiny_neg) is False
    assert tiny_neg.ties_minimum(zero) is False

    # Opposite signs never tie.
    assert pos_min.ties_minimum(neg_min) is False
    assert neg_min.ties_minimum(pos_min) is False

    # Mixed bases: log_4(2) == log_9(3) == 1/2.
    m_min = Loss(Fraction(2), Fraction(1), 4)
    m_at = Loss(Fraction(3), 1 + eps, 9)
    m_past = Loss(Fraction(3), 1 + eps + tiny, 9)
    assert m_at.ties_minimum(m_min) is True
    assert m_past.ties_minimum(m_min) is False

    # Selectivity-scaled log-ratio floor (LOG_TIE_TOL = 5e-16, capped at
    # WEAK_REL_CAP = 1e-6 of |min|): at score = 1/100 = 0.01 and selectivity 1,
    # LOG_TIE_TOL * s (5e-16) exceeds REL_TIE_TOL * |score| (1e-16) while
    # staying well below WEAK_REL_CAP * |score| (1e-8).
    log_eps = Fraction(5, 10**16)
    weak_pos = Loss(Fraction(2), Fraction(1), 1 << 100)
    weak_pos_at = Loss(Fraction(2), 1 + 100 * log_eps, 1 << 100)
    weak_pos_past = Loss(Fraction(2), 1 + 100 * (log_eps + tiny), 1 << 100)
    assert weak_pos_at.ties_minimum(weak_pos) is True
    assert weak_pos_past.ties_minimum(weak_pos) is False

    weak_neg = Loss(Fraction(1, 2), Fraction(1), 1 << 100)
    weak_neg_at = Loss(Fraction(1, 2), 1 - 100 * log_eps, 1 << 100)
    weak_neg_past = Loss(Fraction(1, 2), 1 - 100 * (log_eps + tiny), 1 << 100)
    assert weak_neg_at.ties_minimum(weak_neg) is True
    assert weak_neg_past.ties_minimum(weak_neg) is False

    # WEAK_REL_CAP prevents tiny distinct couplings (e.g. 1e-13 vs 1e-13 + 1e-18)
    # from collapsing into a tie even when both sit below LOG_TIE_TOL * s.
    tiny_min = Loss(Fraction(2), Fraction(1, 10**13), 2)
    tiny_distinct = Loss(Fraction(2), Fraction(1, 10**13) * (1 + Fraction(1, 10**5)), 2)
    assert tiny_distinct.ties_minimum(tiny_min) is False

    # Exact zero never ties a positive loss even well inside LOG_TIE_TOL * s.
    assert Loss(1 + Fraction(1, 10**18), Fraction(1), 2).ties_minimum(zero) is False

    # Scalar float_ties_minimum edge cases.
    assert scores.float_ties_minimum(0.0, 0.0) is True
    assert scores.float_ties_minimum(-0.0, 0.0) is True
    assert scores.float_ties_minimum(1e-300, 0.0) is False
    assert scores.float_ties_minimum(1e-18, 0.0, selectivity=1.0) is False
    assert scores.float_ties_minimum(0.0, -1e-300) is False
    assert scores.float_ties_minimum(1e-16, -1e-16) is False
    assert scores.float_ties_minimum(1.0 + 1e-14, 1.0) is True
    assert scores.float_ties_minimum(1.0 + 2e-14, 1.0) is False
    assert scores.float_ties_minimum(-1.0 + 1e-14, -1.0) is True
    assert scores.float_ties_minimum(-1.0 + 2e-14, -1.0) is False
    assert scores.float_ties_minimum(1e-6 + 2e-16, 1e-6, selectivity=0.5) is True
    assert scores.float_ties_minimum(1e-6 + 3e-16, 1e-6, selectivity=0.5) is False
    assert scores.float_ties_minimum(1e-13 + 1e-18, 1e-13, selectivity=0.5) is False
    assert scores.float_ties_minimum(math.inf, math.inf) is True
    assert scores.float_ties_minimum(math.inf, 1.0) is False
    assert scores.float_ties_minimum(math.nan, 1.0) is False


@pytest.mark.parametrize("coupling", [1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("preset", [iit4_2023, iit4_2026])
def test_weak_decimal_copy_ties_across_coupling_scales(coupling, preset):
    """Weak binary64 couplings still tie symmetric cuts via LOG_TIE_TOL * s."""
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
    with config.override(**preset, parallel=False, progress_bars=False):
        phis = []
        for kw in ({}, {"cm": cm}):
            sub = Substrate(tpm, **kw)
            for st in ((0, 0), (1, 0), (0, 1), (1, 1)):
                sia = System(sub, st).sia()
                assert sia.partition.num_connections_cut() == 2
                assert sia.partition_margin == 0.0
                assert sia.runner_up is None
                phis.append(float(sia.phi))
        # The 2-link cut wins in every state (not halved to 1 link); the tiny
        # remaining spread across states reflects float64 rounding of 0.5 ± c.
        assert max(phis) == pytest.approx(min(phis), rel=1e-8, abs=0)


def test_decimal_mechanism_ties_preserve_big_phi_and_cm_invariance():
    """Missed mechanism ties must not distort Φ (too low or too high) or cm parity."""
    from pyphi import analyze

    cases = [
        # Two units, noise 0.3, state (1, 0): both φₛ and Φ changed.
        (
            np.array([[0.3, 0.7], [0.7, 0.3], [0.3, 0.7], [0.3, 0.7]]),
            (1, 0),
        ),
        # Three units, noise 0.05, state (0, 1, 0): Φ was too low (5.1955 vs 6.5332).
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
        # Three units, noise 0.05, state (1, 0, 1): Φ was too high (9.8148 vs 9.6965).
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
    with config.override(**iit4_2026, parallel=False, progress_bars=False):
        for p, state in cases:
            rounded = np.round(p * 2**20) / 2**20
            got = analyze(Substrate(p), state)
            ref = analyze(Substrate(rounded), state)
            assert float(got.phi) == pytest.approx(float(ref.phi), rel=1e-4, abs=0)
            assert float(got.big_phi) == pytest.approx(
                float(ref.big_phi), rel=1e-4, abs=0
            )

        # Deterministic 4-unit subset (seed 793): cm= and full connectivity
        # must yield identical Φ (previously 1.9922 with cm vs 2.3242 without).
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
    with config.override(**iit4_2026, parallel=False, progress_bars=False):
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
