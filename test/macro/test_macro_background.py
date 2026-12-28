"""A receiver can ignore the background only after support is established."""

import numpy as np
import pytest

from pyphi import config
from pyphi import exceptions
from pyphi.conf import presets
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro import tpm as construction
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate


def test_no_input_still_requires_a_common_predecessor(monkeypatch):
    # B and C each copy B. Observing opposite outputs is impossible
    # even though each requested bit is individually reachable.
    sub = Substrate.from_factors(
        [np.array([0.5, 0.5]), np.eye(2), np.eye(2)], parents=[(), (1,), (1,)]
    )

    def unexpected(*args, **kwargs):
        pytest.fail("an independent receiver needs no posterior table")

    monkeypatch.setattr(construction, "_background_weights_cause", unexpected)
    with config.override(**presets.iit4_2026):
        with pytest.raises(exceptions.StateUnreachableBackwardsError):
            macro_tpms(sub, (micro_unit(0),), ((0, 0, 1),))
        cause, effect = macro_tpms(sub, (micro_unit(0),), ((0, 1, 1),))
        for tpm in (cause, effect):
            np.testing.assert_array_equal(tpm.factors[0], 0.5)


@pytest.mark.parametrize("first", [0, 1])
def test_one_receiver_needs_the_shared_posterior(first):
    # A is fair and B copies C. Seeing B=1 fixes past C=1. The present
    # background C=0 is used by the effect direction alone.
    sub = Substrate.from_factors(
        [np.array([0.5, 0.5]), np.eye(2), np.array([[0.75, 0.25], [0.25, 0.75]])],
        parents=[(), (2,), (2,)],
    )
    units = (micro_unit(first), micro_unit(1 - first))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, units, ((1, 1, 0),))
        for tpm in (cause, effect):
            np.testing.assert_array_equal(tpm.factors[first], 0.5)
        np.testing.assert_array_equal(cause.factors[1 - first][..., 1], 1.0)
        np.testing.assert_array_equal(effect.factors[1 - first][..., 1], 0.0)


@pytest.mark.parametrize("n", [12, 36])
def test_unused_background_does_not_change_subnormal_replay(n):
    # The joint law of the AND inputs has only four columns. Its exact
    # result is just above the zero midpoint or exactly at 3.5 ulps.
    d = 2.0**-1074
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        for p, q, expected in ((5 * d, 0.1, d), (7 * d, 0.5, 4 * d)):
            laws = [np.array([1 - x, x]) for x in [p, q] + [0.25] * (n - 2)]
            sub = Substrate.from_factors(laws, parents=[()] * n)
            for tpm in macro_tpms(sub, (gate,), ((0,) * n,)):
                np.testing.assert_array_equal(tpm.factors[0][:, 1], expected)


@pytest.mark.parametrize(
    "probabilities",
    [(10 * 2.0**-1022, 0.7, 1 / 7), (12 * 2.0**-1022, 7 / 13, 3 / 8, 4 / 7, 13 / 18)],
)
def test_and_near_smallest_normal(probabilities):
    # The sequential products reach the smallest normal and its successor,
    # respectively. Both exact products round to the largest subnormal.
    from fractions import Fraction
    from math import prod

    expected = float(prod(map(Fraction, probabilities)))
    assert expected == np.nextafter(2.0**-1022, 0.0)
    n = len(probabilities)
    gate = MacroUnit(tuple(range(n)), 1, (0,) * (2**n - 1) + (1,))
    laws = [np.array([1 - p, p]) for p in probabilities]
    sub = Substrate.from_factors(laws, parents=[()] * n)
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (gate,), (0,) * n):
            np.testing.assert_array_equal(tpm.factor(0)[:, 1], expected)


def test_unused_source_cells_do_not_introduce_roundoff():
    # A three-element cell gives thirds. These sum to one mathematically
    # even if each multiplication by a rounded third loses precision.
    sub = Substrate.from_factors(
        [np.array([0.98, 0.02]), np.array([0.5, 0.5])], parents=[(), ()]
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (gate,), ((0, 0),)):
            np.testing.assert_array_equal(tpm.factors[0][:, 1], 0.01)


def test_sparse_input_union_above_32_dimensions():
    # Only one parent varies. No later background or search tables are
    # needed to check which input axes the compact class table retains.
    n = 36
    sub = Substrate.from_factors(
        [np.eye(2), *([np.array([0.5, 0.5])] * (n - 1))],
        parents=[(0,), *([()] * (n - 1))],
    )
    with config.override(**presets.iit4_2026):
        table = construction._class_transition_from_factors(sub.factored_tpm, (0, 1))
    assert table.shape == (2, *([1] * (n - 1)), 4)


def _block_dense_background(monkeypatch):
    """Reject a full posterior or repeated copies of an unused input."""
    from math import prod

    original = np.broadcast_to

    def checked(array, shape, *args, **kwargs):
        if isinstance(shape, (list, tuple)) and prod(map(int, shape)) > 4096:
            pytest.fail("a compact receiver expanded across unused inputs")
        return original(array, shape, *args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("a compact receiver requested the full posterior")

    monkeypatch.setattr(np, "broadcast_to", checked)
    monkeypatch.setattr(construction, "_background_weights_cause", unexpected)


def test_correlated_background_with_distinct_receivers(monkeypatch):
    # The endpoints of a 60-site parity chain must agree. Noisy copies
    # of them are all OFF, so the two pasts are in ratio 63:1. A
    # second receiver sees only the last endpoint, currently ON.
    n = 63
    xor = np.eye(2)[[[0, 1], [1, 0]]]
    p = np.array([[0.75, 0.25], [0.25, 0.75]])
    q = np.array([[0.875, 0.125], [0.125, 0.875]])
    sub = Substrate.from_factors(
        [p, q, p, *([xor] * (n - 4)), np.array([0.5, 0.5])],
        parents=[(n - 1,), (3,), (n - 1,), *((i + 1, i) for i in range(3, n - 1)), ()],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    copy = micro_unit(2)
    history = ((0,) * (n - 1) + (1,),)
    _block_dense_background(monkeypatch)
    with config.override(**presets.iit4_2026):
        for j in (0, 1):
            units = (gate, copy) if j == 0 else (copy, gate)
            cause, effect = macro_tpms(sub, units, history)
            # AND has probabilities 1/32 and 21/32 on those two pasts.
            for f, g, h in ((cause, 84 / 2048, 66 / 256), (effect, 3 / 32, 3 / 4)):
                np.testing.assert_allclose(f.factor(j)[..., 1], g, rtol=0, atol=1e-16)
                np.testing.assert_allclose(
                    f.factor(1 - j)[..., 1], h, rtol=0, atol=1e-16
                )


@pytest.mark.parametrize("n", [11, 12, 36])
def test_used_background_subnormal_replay(n, monkeypatch):
    # C copies itself. The observed value 0 therefore fixes both the
    # past and present inputs of A. 5 times the stored tenth is just
    # above one half, although the rounded floating product is 0.5.
    d = 2.0**-1074
    a = np.array([[1.0, 5 * d], [1.0, 0.0]])
    other = [np.array([0.25, 0.75])] * (n - 3)
    sub = Substrate.from_factors(
        [a, np.array([0.9, 0.1]), np.eye(2), *other],
        parents=[(2,), (), (2,), *([()] * (n - 3))],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    if n > 12:
        _block_dense_background(monkeypatch)
    with config.override(**presets.iit4_2026):
        history = ((1, 1) + (0,) * (n - 2),)
        system = MacroSystem.from_micro(sub, (gate,), history)
        assert system.state == (1,)
        for tpm in macro_tpms(sub, (gate,), history):
            np.testing.assert_array_equal(tpm.factors[0][:, 1], d)


def test_disconnected_observations_still_need_support(monkeypatch):
    # B and C copy D, a different input from the one A observes.
    # A's relevant component alone gives positive probability.
    n = 36
    sub = Substrate.from_factors(
        [np.eye(2)] * 3 + [np.array([0.5, 0.5])] * (n - 3),
        parents=[(4,), (3,), (3,), *([()] * (n - 3))],
    )
    _block_dense_background(monkeypatch)
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(exceptions.StateUnreachableBackwardsError),
    ):
        macro_tpms(sub, (micro_unit(0),), ((0, 0, 1) + (0,) * (n - 3),))


@pytest.mark.parametrize(
    "gain,ulps,limit", [(-1, 0, 4096), (0, 0, 4096), (1, 1, 4096), (1, 1, 16)]
)
def test_wide_background_midpoint(monkeypatch, gain, ulps, limit):
    # The predecessor input C is retained, the other twelve are summed
    # out. Their two likelihood sums are 2048 + gain/2**52 and 2048.
    # Conditioning on input 0 can give the two slices different divisors.
    # A limit of 16 requires 512 blocks to read this existing table.
    monkeypatch.setattr(construction._dyadic, "_MAX_CELLS", limit)
    n = 13
    d = 2.0**-1074
    gate = np.array([[1.0, d], [1.0, 0.0]])
    weights = np.full((2,) * n, 0.5)
    weights[(0,) * n] += gain / 2.0**52
    sub = Substrate.from_factors(
        [gate, np.stack((weights, 1 - weights), axis=-1)]
        + [np.array([0.5, 0.5])] * (n - 2),
        parents=[(2,), tuple(range(n)), *([()] * (n - 2))],
    )
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (micro_unit(0),), ((0,) * n,))
    np.testing.assert_array_equal(cause.factor(0)[..., 1], ulps * d)
    np.testing.assert_array_equal(effect.factor(0)[..., 1], d)


def test_wide_forward_product_can_use_all_eleven_background_bits():
    # The 8,192-entry class table exceeds the integer budget. Every
    # input matters, but copies pin all eleven bits to zero in both
    # directions. The exact product lies just above half a quantum.
    d = 2.0**-1074
    first = np.empty((2,) * 12)
    first[...] = [1.0, 0.0]
    first[(0,) * 11] = [1.0, 5 * d]
    sub = Substrate.from_factors(
        [first, np.array([0.9, 0.1])] + [np.eye(2)] * 11,
        parents=[tuple(range(2, 13)), (), *((i,) for i in range(2, 13))],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    history = ((1, 1) + (0,) * 11,)
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (gate,), history):
            np.testing.assert_array_equal(tpm.factor(0)[..., 1], d)
        assert MacroSystem.from_micro(sub, (gate,), history).state == (1,)


def test_wide_forward_combine_blocks_at_their_relative_scales():
    # The last of thirteen retained bits selects a 4096-cell block.
    # Observing site 2 OFF gives the blocks probabilities 1/3 and 2/3.
    # Their means for A are d and 7d. The combined mean of 5d times
    # stored 0.1 rounds up to d. Equal block weights would round down.
    d = 2.0**-1074
    parity = np.bitwise_count(np.arange(4096)).reshape((2,) * 12) % 2
    on = np.stack((2 * parity, 6 + 2 * parity), axis=-1) * d
    sub = Substrate.from_factors(
        [
            np.stack((1 - on, on), axis=-1),
            np.array([0.9, 0.1]),
            np.array([[0.5, 0.5], [1.0, 0.0]]),
        ]
        + [np.array([0.5, 0.5])] * 12,
        parents=[tuple(range(2, 15)), (), (14,), *([()] * 12)],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (gate,), ((0,) * 15,))
    np.testing.assert_array_equal(cause.factor(0)[..., 1], d)
    np.testing.assert_array_equal(effect.factor(0)[..., 1], 0.0)


@pytest.mark.parametrize("integers", [False, True])
def test_point_interventions_and_multiplicities(integers):
    # Select a column, switch its labels, average a nontrivial
    # preimage, and skip one unused input. Integer counts can be
    # diagonal without being a point intervention of weight one.
    identity = np.eye(2, dtype=int)
    values = np.arange(16).reshape(2, 2, 2, 2, 1)[:, ::-1, ...]
    mix = np.array([[2, 1], [0, 3]])
    rows = [identity, identity[::-1], mix, identity]
    if integers:
        values = values.astype(object)
        rows = [r.astype(object) for r in rows]
        rows[0] *= 2**90
    else:
        values = values / 16
        rows[2] = mix / 3
    actual = construction._contract_state_weights(values, rows)
    assert actual.shape == (2, 2, 2, 1, 2)
    for i, j, k, _, y in np.ndindex(actual.shape):
        ref = sum(
            values[y, a, b, c, 0] * rows[0][i, a] * rows[1][j, b] * rows[2][k, c]
            for a, b, c in np.ndindex(2, 2, 2)
        )
        assert actual[i, j, k, 0, y] == ref
    actual[...] = 0
    assert values.any()


@pytest.mark.parametrize(
    "base,gain,ulps",
    [
        (0, 1, [1, 0]),
        (0, 0, [0, 0]),
        (0, -1, [0, 1]),
        (1, 1, [2, 1]),
        (1, 0, [2, 2]),
        (1, -1, [1, 2]),
    ],
)
def test_coupled_background_uses_float_work_for_exact_retry(
    monkeypatch, base, gain, ulps
):
    # Every pair of the nine inputs occurs in a likelihood. The
    # first elimination already needs 512 entries. The basic
    # 256-entry budget cannot resolve this instance in 16-cell blocks.
    dy = construction._dyadic
    monkeypatch.setattr(dy, "_MAX_CELLS", 16)
    monkeypatch.setattr(dy, "_SLICE_BITS", 8)
    d = 2.0**-1074
    on = (np.eye(2) + base) * d
    factors = [np.stack((1 - on, on), axis=-1)]
    parents = [(0, 2)]
    for j in range(3):
        off = np.full((2,) * 6, 0.5)
        off[(0,) * 6] = 0.25 + (gain * 2**-52 if j == 0 else 0)
        off[(1,) * 6] = 0.25
        factors.append(np.stack((off, 1 - off), axis=-1))
        parents.append(tuple(i for i in range(9) if i // 3 != (j + 2) % 3))
    sub = Substrate.from_factors(
        factors + [np.array([0.5, 0.5])] * 5, parents=parents + [()] * 5
    )
    state = (1,) + (0,) * 8
    rows = construction._background_factors(sub.factored_tpm, state, (2,))
    assert dy.sum_product(dy.observed_factors(rows), (2,)) is None
    # Complementation pairs all terms except an all-zero slice in
    # the first auxiliary likelihood. Without the perturbation the
    # exact midpoint rounds to the even count, zero or two.
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (micro_unit(0),), state)
    np.testing.assert_array_equal(cause.factor(0)[:, 1], np.array(ulps) * d)
    np.testing.assert_array_equal(effect.factor(0)[:, 1], on[:, 0])


def test_coupled_background_sums_shared_inputs_last(monkeypatch):
    # Four likelihoods, each with four private inputs, share one
    # retained input and two hidden ones. Force a separate contraction
    # per group. Summing over the shared pair first gives a wrong law.
    dy = construction._dyadic
    monkeypatch.setattr(dy, "_MAX_CELLS", 8)
    monkeypatch.setattr(dy, "_SLICE_BITS", 8)
    factors = []
    for i in range(4):
        axes = (0, 1, 2, *range(3 + 4 * i, 7 + 4 * i))
        table = np.full((2,) * 7, 0.5)
        table[(0,) * 7] = 0.25
        factors.append((axes, table))
    assert dy.sum_product(factors, (0,)) is None
    result = dy._posterior_product(factors, (0,))
    assert result is not None
    weights, scale = result
    # Every group sums to 8 except on shared input 000 where
    # it sums to 31/4. Combine the four groups at each shared input.
    assert list(weights * 4**4) == [
        scale * (31**4 + 3 * 32**4),
        scale * 4 * 32**4,
    ]


def test_exterior_blocks_leave_space_for_shared_inputs(monkeypatch):
    # Three retained inputs fill the table. Fix one to free an axis
    # for the common hidden input while the four groups are separated.
    dy = construction._dyadic
    monkeypatch.setattr(dy, "_MAX_CELLS", 8)
    monkeypatch.setattr(dy, "_SLICE_BITS", 8)
    rows = []
    keep = (0, 1, 2)
    for i in range(4):
        axes = (*keep, 3, *range(4 + 4 * i, 8 + 4 * i))
        table = np.full((2,) * 8, 0.5)
        table[(0,) * 8] = 0.25
        rows.append(table.reshape(tuple(2 if j in axes else 1 for j in range(20))))
    assert dy._posterior_product(dy.observed_factors(rows), keep) is None
    blocks = list(dy.weight_blocks(rows, keep))
    assert len(blocks) == 2
    for i, block in enumerate(blocks):
        assert block is not None
        terms, scale = block
        assert [index for index, _ in terms] == list(range(4 * i, 4 * i + 4))
        for index, weight in terms:
            expected = (31 if index == 0 else 32) ** 4 + 32**4
            assert weight * 4**4 == scale * expected


def test_integer_budget_failure_is_not_impossibility(monkeypatch):
    dy = construction._dyadic
    monkeypatch.setattr(dy, "_MAX_CELLS", 1)
    monkeypatch.setattr(dy, "weight_blocks", lambda *_: iter((None,)))
    d = 2.0**-1074
    sub = Substrate.from_factors(
        [np.array([[1.0, d], [1.0, 0.0]]), np.eye(2)],
        parents=[(1,), (1,)],
    )
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(exceptions.IntractableCauseInversionError, match="integer"),
    ):
        MacroSystem.from_micro(sub, (micro_unit(0),), (1, 0))


def test_wide_forward_closed_system():
    # Ten parity-dependent inputs and ten outputs give 2**20 cells.
    # An AND at its ON input has a single preimage with even parity.
    # No background is involved. Rounding the intermediate product
    # to 0.5 quanta would lose this positive transition.
    n = 10
    d = 2.0**-1074
    parity = np.bitwise_count(np.arange(1 << n)).reshape((2,) * n) % 2

    def factor(even, odd):
        on = np.where(parity, odd, even)
        return np.stack((1 - on, on), axis=-1)

    sub = Substrate.from_factors(
        [factor(5 * d, 0.0), factor(0.1, 0.25)] + [factor(1.0, 0.5)] * (n - 2),
        parents=[tuple(range(n))] * n,
    )
    gate = MacroUnit(tuple(range(n)), 1, (0,) * (2**n - 1) + (1,))
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (gate,), ((0, 0) + (1,) * (n - 2),)):
            np.testing.assert_array_equal(tpm.factor(0)[..., 1], [0.0, d])


def test_wide_forward_temporal_source_counts(monkeypatch):
    # Use the wide path on a small example. OFF for the two-step AND
    # at C gives twice as much weight to endpoint 0 as endpoint 1.
    # Current D is OFF. Its possible predecessors have weights 3:1.
    monkeypatch.setattr(construction._dyadic, "fits", lambda *_: False)
    d = 2.0**-1074
    on = np.array([[5, 1], [7, 3]]) * d
    sub = Substrate.from_factors(
        [
            np.stack([1 - on, on], axis=-1),
            np.array([0.9, 0.1]),
            np.array([0.5, 0.5]),
            np.array([[0.75, 0.25], [0.25, 0.75]]),
        ],
        parents=[(2, 3), (), (), (3,)],
    )
    gate = MacroUnit((1, 0), 1, (0, 0, 0, 1))
    source = MacroUnit((2,), 2, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (source, gate), ((0,) * 4,) * 2)
    # For C OFF the cause mean is (4+4+6)/3 and the effect mean
    # is (5+5+7)/3. Multiplication by 0.1 separates the two.
    # For C ON the two means are 6 and 7, both rounding up.
    np.testing.assert_array_equal(cause.factor(1)[..., 1], [[0.0, 0.0], [d, d]])
    np.testing.assert_array_equal(effect.factor(1)[..., 1], d)


@pytest.mark.parametrize("exterior", [False, True])
def test_many_repeated_macro_rows_do_not_disable_replay(monkeypatch, exterior):
    # An AND plus eleven unrelated bits has 8,192 output cells. Only the
    # two distinct values of the AND need integer replay. 5 * stored 0.1
    # is just above 1/2, so the positive product rounds up to d.
    d = 2.0**-1074
    n = 13 + int(exterior)
    first = np.array([[1.0, 5 * d], [1.0, 0.0]]) if exterior else np.array([1.0, 5 * d])
    sub = Substrate.from_factors(
        [first, np.array([0.9, 0.1])]
        + [np.array([0.75, 0.25])] * 11
        + ([np.eye(2)] if exterior else []),
        parents=[(13,) if exterior else (), *([()] * 12)]
        + ([(13,)] if exterior else []),
    )
    units = (MacroUnit((0, 1), 1, (0, 0, 0, 1)), *(micro_unit(i) for i in range(2, 13)))
    history = ((1, 1) + (0,) * (n - 2),)
    sizes = []
    replace = construction._dyadic.replace

    def checked(result, mask, numerator, divisor):
        sizes.append((result.size, numerator.size))
        return replace(result, mask, numerator, divisor)

    monkeypatch.setattr(construction._dyadic, "replace", checked)
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, units, history):
            assert tpm.factor(0).shape == (2,) * 13
            np.testing.assert_array_equal(tpm.factor(0)[..., 1], d)
        assert sizes and set(sizes) == {(2, 2)}
        assert MacroSystem.from_micro(sub, units, history).state == (1,) + (0,) * 11


def test_one_exterior_input_with_large_unused_system(monkeypatch):
    # Every exterior input is used, but the posterior sums over 31
    # system bits. Four unused roots would also overflow a budget based
    # on the full micro states when replaying the two-entry gate.
    n = 32
    d = 2.0**-1074
    sub = Substrate.from_factors(
        [np.array([[1.0, 5 * d], [1.0, 0.0]]), np.array([0.9, 0.1])]
        + [np.array([0.5, 0.5])] * (n - 3)
        + [np.eye(2)],
        parents=[(n - 1,), *([()] * (n - 2)), (n - 1,)],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    blocks = [tuple(range(i, min(i + 8, n - 1))) for i in range(2, n - 1, 8)]
    extra = tuple(
        MacroUnit(block, 1, (0,) * ((1 << len(block)) - 1) + (1,)) for block in blocks
    )
    _block_dense_background(monkeypatch)
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (*extra, gate), ((0,) * n,)):
            np.testing.assert_array_equal(tpm.factor(len(extra))[..., 1], d)


def test_background_that_only_receives_from_the_unit():
    """A pair drives twenty other units and receives nothing from them."""
    n = 22
    p = np.array([[0.75, 0.25], [0.25, 0.75]])
    q = np.array([[0.875, 0.125], [0.125, 0.875]])
    sub = Substrate.from_factors(
        [p, q, *([p] * (n - 2))],
        parents=[(1,), (0,), *((i - 1,) for i in range(2, n))],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (gate,), ((0,) * n,))
    # The AND gate is off in three equally likely states. After them, it is on with
    # probability 1/32, 7/32 and 3/32. It is on in the state 11 alone.
    for tpm in (cause, effect):
        np.testing.assert_allclose(
            tpm.factors[0][:, 1], [11 / 96, 21 / 32], atol=5e-16, rtol=0
        )


def test_distant_inputs_that_observed_xors_make_equal():
    """Nineteen XORs that are off fix both ends of a chain to the same past state."""
    n = 22
    p = np.array([[0.75, 0.25], [0.25, 0.75]])
    q = np.array([[0.875, 0.125], [0.125, 0.875]])
    xor = np.eye(2)[[[0, 1], [1, 0]]]
    sub = Substrate.from_factors(
        [p, q, *([xor] * (n - 3)), np.array([0.5, 0.5])],
        parents=[(n - 1,), (2,), *((i + 1, i) for i in range(2, n - 1)), ()],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (gate,), ((0,) * n,))
    # The past in which all are off is 21 times as likely as the one in which all are
    # on. The AND gate turns on after them with probability 1/32 and 21/32.
    np.testing.assert_allclose(cause.factor(0)[:, 1], 21 / 352, rtol=0, atol=5e-16)
    np.testing.assert_allclose(effect.factor(0)[:, 1], 1 / 32, rtol=0, atol=5e-16)
