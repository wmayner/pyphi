"""IIT 4.0 partition comparisons at and below the old tolerance."""

from __future__ import annotations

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
