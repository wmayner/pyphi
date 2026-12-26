"""Checks of retained masks, search order, ties and the second score."""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import estimate_analysis
from pyphi.direction import Direction
from pyphi.formalism import queries
from pyphi.formalism.iit4 import _block_mip
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _mask_mip as masks
from pyphi.formalism.iit4 import _mechanism_mip as mip
from pyphi.formalism.iit4 import _product_bounds
from pyphi.formalism.iit4 import _separable_mip
from pyphi.partition import all_joint_partitions
from pyphi.warnings import MechanismFallbackWarning
from test.conftest import IIT_4_CONFIG
from test.formalism.test_exact_kernels_parity import mip_summary


def test_mask_budget_includes_the_final_permitted_visit(monkeypatch):
    # The first target has one affordable mask. Both masks of the second
    # fit, for three total visits and two complete assignments.
    costs = np.array([[0.0, 1.0], [0.0, 0.0]])
    monkeypatch.setattr(masks, "_MAX_VISITS", 3)
    assert list(masks._choices(costs, 0.0)) == [(0, 0), (0, 1)]
    monkeypatch.setattr(masks, "_MAX_VISITS", 2)
    with pytest.raises(_separable_mip.TooManyPartitions):
        list(masks._choices(costs, 0.0))


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize(("m", "z"), [(2, 4), (3, 3), (4, 2), (4, 4)])
def test_masks_and_prefix_match_every_partition(direction, m, z):
    cause = direction == Direction.CAUSE
    s, t = (z, m) if cause else (m, z)
    table = mip.joint_partition_table(m, z)
    ref = table.purview_of if cause else table.mechanism_of
    costs = np.zeros((t, 1 << s))
    full = masks._collect(costs, cause, 0.0)
    first = set(masks._prefix(costs, 0.0, cause))
    assert first < full or (first == full and m == 2)
    for prefix, expected in [(True, first), (False, full)]:
        shared, parts, flag = masks._locate(expected, direction, s, prefix)
        assert flag is prefix
        assert parts == tuple(table.partition(i) for i in range(len(parts)))
        np.testing.assert_array_equal(shared, ref[: len(parts)])
    assert len(full) == len(table)
    # Every trial must be a legal cut, even when no relaxed optimum is.
    weights = _kernels.binary_source_weights(s)
    rng = np.random.default_rng(39)
    for _ in range(8):
        terms = rng.uniform(-1, 1, costs.shape)
        trials = masks._trials(terms, weights, direction)
        assert len(trials) >= 2
        assert {tuple(row) for row in trials.tolist()} <= full
        minima = masks._collect(terms, cause, 0.0)
        assert minima == {
            tuple(row)
            for row in ref.tolist()
            if math.fsum(terms[i, a] for i, a in enumerate(row)) <= 0
        }


def _selection(values, result, table, direction):
    shared, phi, parts, complete, _, inv = result
    ties, norm = mip._select(values, shared, phi, lambda _: b"", inv_max_phi=inv)
    who = int(ties[0])
    nearest = _kernels.nearest_rows(norm, who) if complete else ()
    ref = table.purview_of if direction == Direction.CAUSE else table.mechanism_of
    ranks = {tuple(row): i for i, row in enumerate(ref.tolist())}
    order = [ranks[tuple(row)] for row in shared.tolist()]
    assert order == sorted(set(order))
    for i in itertools.chain(ties, nearest):
        assert parts(int(i)) == table.partition(order[i])
    return (
        complete,
        None if complete else order[-1],
        tuple(order[i] for i in ties),
        tuple(order[i] for i in nearest),
        phi[who],
        norm[who],
        tuple(norm[i] for i in nearest),
    )


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("stop", [False, True])
def test_selected_rows_match_full_sweep(direction, stop):
    """Preserve all winners, the stopping point and every nearest row."""
    table = mip.joint_partition_table(4, 4)
    rng = np.random.default_rng(5)
    with IIT_4_CONFIG, config.override(precision=13):
        for i in range(16):
            f = rng.integers(1, 8, (4, 16)).astype(float) / 8
            if i % 2:
                f[:, -1] = 0.875
            # Very small selectivity puts normalized ties near a raw stop.
            pi = 8e-13 if i % 4 == 0 else 0.5
            values = _kernels.MechanismFactors(f, pi, math.prod(f[:, -1]), None)
            result = mip._score_masks(
                values, direction, 4, 4, 1e-13, stop, None, None, prefix_only=False
            )
            reference = mip._tabulated(values, direction, 4, 4, stop)
            assert result is not None and reference is not None
            assert _selection(values, result, table, direction) == _selection(
                values, reference, table, direction
            )


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("n", [11, 16])
def test_four_targets_with_many_sources(n, direction, monkeypatch):
    """The only minimum retains four singleton masks. Four runners lose one."""

    def forbidden(*args, **kwargs):
        pytest.fail("Exhaustive partition search attempted")

    monkeypatch.setattr(_separable_mip, "_set_partitions", forbidden)
    shape = (4, n) if direction == Direction.CAUSE else (n, 4)
    f = np.full((4, 1 << n), 0.5)
    f[np.arange(4), 1 << np.arange(4)] = 0.75
    f[:, -1] = 1
    values = _kernels.MechanismFactors(f, 0.5, 1.0, None)
    with IIT_4_CONFIG, config.override(precision=13):
        assert mip._may_search(direction, *shape)
        result = mip._searched(values, direction, *shape, False)
        assert result is not None
        shared, phi, _, complete, _, inv = result
        assert complete
        ties, norm = mip._select(values, shared, phi, lambda _: b"", inv_max_phi=inv)
        assert len(ties) == 1
        who = int(ties[0])
        nearest = _kernels.nearest_rows(norm, who)
    winner = (1, 2, 4, 8)
    assert tuple(shared[who]) == winner
    assert {tuple(r) for r in shared[nearest].tolist()} == {
        tuple(0 if i == j else mask for i, mask in enumerate(winner)) for j in range(4)
    }
    loss = math.log2(4 / 3)
    assert norm[who] == pytest.approx(0.5 * loss / (n - 1), rel=0, abs=1e-15)
    assert norm[nearest[0]] == pytest.approx(
        0.5 * (3 * loss + 1) / (4 * n - 3), rel=0, abs=1e-15
    )


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_public_winner_and_margin(direction, monkeypatch):
    """Every target keeps its own source. Runners add one unused source."""

    def forbidden(*args, **kwargs):
        pytest.fail("The mask search fell back to the scalar sweep")

    monkeypatch.setattr(queries, "_find_mip_single_state", forbidden)
    n = 11
    x = np.arange(1 << n)[:, None]
    bit = (x >> np.arange(n)) & 1
    tpm = 0.25 + 0.375 * bit + 0.125 * (x == (1 << n) - 1)
    sub = Substrate(tpm)
    state = (1,) * n
    pair = (tuple(range(n)), tuple(range(4)))
    cause = direction == Direction.CAUSE
    if cause:
        pair = pair[::-1]
    with (
        IIT_4_CONFIG,
        config.override(
            parallel=False, progress_bars=False, precision=13, mip_search="EXACT"
        ),
    ):
        estimate_analysis(sub, state, compute="ces")
        with warnings.catch_warnings():
            warnings.simplefilter("error", MechanismFallbackWarning)
            result = System(sub, state).find_mip(direction, *pair)
    assert len(result.partition_ties) == len(result.state_ties) == 1
    assert result.specified_state.state == (1,) * len(pair[1])
    retained = {
        (i, j) for part in result.partition for i in part.mechanism for j in part.purview
    }
    assert retained == {(i, i) for i in range(4)}
    # With the matching source present the extra 1/8 contribution
    # survives only if every released bit is one. For the runner a
    # single target has one fewer bit released.
    p = 0.75**4
    pi = p / math.fsum(math.prod(row[:4]) for row in tpm) if cause else p

    def loss(k):
        return math.log2(0.75 / (0.625 + 0.125 * 2.0**-k))

    k = n - 1
    winner = pi * 4 * loss(k)
    second = pi * (3 * loss(k) + loss(k - 1)) / (4 * k - 1)
    assert result.phi == pytest.approx(winner, rel=0, abs=1e-14)
    assert result.partition_margin == pytest.approx(
        second - winner / (4 * k), rel=0, abs=1e-15
    )


def _second_cut_example(direction, *, near_tie=False):
    """The second partition is the first raw zero."""
    n = 11
    state = (1,) * n
    pair = (tuple(range(n)), tuple(range(4)))
    on = np.full((1 << n, n), 0.5)
    on[:, :4] = 0.25
    on[-1, :4] = 0.75
    if direction == Direction.CAUSE:
        if near_tie:
            # Two further assignments survive even the shorter screen.
            on[-3, :4] = 0.75 - 2.0**-35
        on[:, 0] = 0.75
        pair = pair[::-1]
    else:
        on[-2, :4] = 0.75
    substrate = Substrate(on)
    estimate_analysis(substrate, state, compute="ces")
    return substrate, state, pair


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_public_overflow_restarts_at_first_partition(direction, monkeypatch):
    """A partial mask collection cannot supply a winner or margin."""
    evaluate = queries.evaluate_partition
    seen = []

    def record(cs, d, m, z, partition, **kwargs):
        seen.append(partition)
        assert len(seen) <= 2
        return evaluate(cs, d, m, z, partition, **kwargs)

    monkeypatch.setattr(queries, "evaluate_partition", record)
    with (
        IIT_4_CONFIG,
        config.override(precision=13, parallel=False, shortcircuit_sia=True),
    ):
        substrate, state, pair = _second_cut_example(direction, near_tie=True)

        def run():
            return System(substrate, state).find_mip(direction, *pair)

        with _kernels.disabled():
            reference = run()
        assert len(seen) == 2
        expected = seen.copy()
        seen.clear()
        assert mip_summary(run()) == mip_summary(reference)
        assert not seen

        monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 1)
        monkeypatch.setattr(
            _product_bounds, "certify_zero_tie_family", lambda *_a, **_kw: None
        )
        # The DP can still prove this early stop after the mask budget
        # is exhausted. The scalar path must start over if it too declines.
        assert mip_summary(run()) == mip_summary(reference)
        assert not seen

        def decline(*args, **kwargs):
            raise _separable_mip.TooManyPartitions

        monkeypatch.setattr(mip._lagrangian_mip, "search", decline)
        with pytest.warns(MechanismFallbackWarning, match="joint partitions"):
            result = run()
        assert seen == expected
        assert result.phi == 0 and result.partition_margin is None
        assert mip_summary(result) == mip_summary(reference)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_disabled_shortcircuit_requires_full_search(direction, monkeypatch):
    """Two rows suffice to stop, but the full search needs four or five."""

    class Fallback(Exception):
        pass

    def stop(*args, **kwargs):
        raise Fallback

    monkeypatch.setattr(queries, "_find_mip_single_state", stop)
    monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 2)
    with IIT_4_CONFIG, config.override(precision=13, parallel=False):
        substrate, state, pair = _second_cut_example(direction)
        with config.override(shortcircuit_sia=True):
            result = System(substrate, state).find_mip(direction, *pair)
            assert result.phi == 0 and result.partition_margin is None
        with config.override(shortcircuit_sia=False), pytest.raises(Fallback):
            System(substrate, state).find_mip(direction, *pair)


def test_full_masks_and_early_stop(monkeypatch):
    """An unchanged target can force every other target to detach or join it."""
    n = 11
    f = np.full((4, 1 << n), 0.25)
    f[:, -1] = 0.75
    f[0, 0] = 0.5
    p = 0.75**4
    with IIT_4_CONFIG, config.override(precision=13):
        for stop in (False, True):
            values = _kernels.MechanismFactors(f, 0.5, p, None)
            found = mip._searched(values, Direction.CAUSE, 4, n, stop)
            assert found is not None
            shared, phi, _, complete, _, _ = found
            assert complete
            norm = values.signed_normalized_phi(phi, shared)
            assert tuple(shared[norm.argmin()]) == (0, *((2**n - 1,) * 3))
            assert min(norm) == pytest.approx(0.5 * math.log2(1.5) / n, rel=0, abs=1e-15)

        def forbidden(*args, **kwargs):
            pytest.fail("A stopping row in the prefix suffices")

        monkeypatch.setattr(masks, "_trials", forbidden)
        f[0, 0] = 0.75
        values = _kernels.MechanismFactors(f, 0.5, p, None)
        found = mip._searched(values, Direction.CAUSE, 4, n, True)
        assert found is not None
        shared, phi, _, complete, _, _ = found
        assert not complete and phi[-1] == 0.0
        assert tuple(shared[-1]) == (0, *((2**n - 1,) * 3))


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_shared_blocks_prune_and_keep_all_runners(direction):
    """Two pairs of targets retain the even and odd sources respectively."""
    n = 16
    full = (1 << n) - 1
    even = sum(1 << i for i in range(0, n, 2))
    odd = full ^ even
    row = (even, odd, even, odd)
    released = full ^ np.arange(1 << n)
    factors = np.array(
        [
            (5 / 8) ** np.bitwise_count(released & strong)
            * (7 / 8) ** np.bitwise_count(released & (full ^ strong))
            for strong in row
        ]
    )
    values = _kernels.MechanismFactors(factors, 0.5, 1.0, None)
    shape = (4, n) if direction == Direction.CAUSE else (n, 4)
    # Every severed strong link adds log2(7/5) to the signed loss
    # before selectivity. Both targets in a block must lose it together.
    # The largest denominator for two such links also cuts every weak link.
    best = 0.5 * math.log2(8 / 7)
    upper = best * 4 * n
    with IIT_4_CONFIG, config.override(precision=13):
        with pytest.raises(_separable_mip.BelowCutoff):
            mip._searched(values, direction, *shape, False, phi_cutoff=upper + 1e-4)
        found = mip._searched(values, direction, *shape, False, phi_cutoff=upper)
        assert found is not None
        shared, phi, _, complete, _, _ = found
        assert complete
        norm = values.signed_normalized_phi(phi, shared)
        who = int(norm.argmin())
        nearest = _kernels.nearest_rows(norm, who)
        assert tuple(shared[who]) == row
        assert norm[who] == pytest.approx(best, rel=0, abs=1e-15)
        assert {tuple(a) for a in shared[nearest].tolist()} == {
            tuple(mask & ~(1 << i) for mask in row) for i in range(n)
        }
        assert norm[nearest[0]] == pytest.approx(
            best + math.log2(7 / 5) / (2 * n + 2), rel=0, abs=1e-15
        )


def test_scope_and_budget(monkeypatch):
    n = 11
    f = np.full((4, 1 << n), 0.5)
    values = _kernels.MechanismFactors(f, 0.5, 2**-4, None)

    def search():
        return mip._searched(values, Direction.EFFECT, n, 4, False)

    with IIT_4_CONFIG, config.override(precision=13):
        assert not mip._may_search(Direction.EFFECT, 17, 4)
        assert not mip._may_search(Direction.CAUSE, 17, 11)
        with config.override(mip_tie_resolution=["PHI"]):
            assert not mip._may_search(Direction.EFFECT, n, 4)
        with pytest.raises(_separable_mip.TooManyPartitions):
            search()
        for edge in (0, 1e-310):
            f[3, 1] = edge
            assert search() is None
        f[3, 1] = 0.5
        mixed = _kernels.MechanismFactors(f, 0.5, 2**-4, (3,) * n)
        assert not list(
            masks.batches(mixed, Direction.EFFECT, 1e-13, False, None, prefix_only=False)
        )
        with pytest.raises(_separable_mip.TooManyPartitions):
            mip._searched(mixed, Direction.EFFECT, n, 4, False)
        f[:, -1] = 0.875
        values = _kernels.MechanismFactors(f, 0.5, 0.875**4, None)
        monkeypatch.setattr(masks, "_MAX_VISITS", 1)
        # The search by source block takes over from the mask search.
        assert search() is not None
        monkeypatch.setattr(_block_mip, "MAX_NODES", 1)
        with pytest.raises(_separable_mip.TooManyPartitions):
            list(
                masks.batches(
                    values, Direction.EFFECT, 1e-13, False, None, prefix_only=False
                )
            )
        # The general solver can still finish the pair after both limits.
        assert search() is not None

        def decline(*args, **kwargs):
            raise _separable_mip.TooManyPartitions

        monkeypatch.setattr(mip._lagrangian_mip, "search", decline)
        with pytest.raises(_separable_mip.TooManyPartitions):
            search()


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize(("m", "z"), [(3, 3), (3, 4), (4, 3), (4, 4)])
def test_block_search_matches_every_partition(direction, m, z):
    """Collect exactly the partitions whose total cost is within the ceiling."""
    cause = direction == Direction.CAUSE
    s, t = (z, m) if cause else (m, z)
    table = mip.joint_partition_table(m, z)
    ref = table.purview_of if cause else table.mechanism_of
    rng = np.random.default_rng([161, m, z, int(cause)])
    for quantile in (0, 0.01, 0.2, 1):
        costs = rng.normal(size=(t, 1 << s))
        total = costs[np.arange(t), ref].sum(axis=1)
        ceiling = float(np.quantile(total, quantile)) + 1e-9
        expected = {tuple(row) for row in ref[total <= ceiling].tolist()}
        found, complete = _block_mip.collect(costs, cause, ceiling, len(ref))
        assert complete
        assert found == expected
    costs = rng.normal(size=(t, 1 << s))
    found, complete = _block_mip.collect(costs, cause, np.inf, 5)
    assert not complete
    assert len(found) == 6


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_block_search_finds_every_tie_on_a_ring(direction):
    """Resolve a 12-unit XOR ring without enumerating its partitions.

    Rotations and reflections leave the ring and its state unchanged, so
    they must map each minimum partition to another minimum partition.
    """
    n = 12
    states = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    parity = states ^ np.roll(states, 1, axis=1) ^ np.roll(states, -1, axis=1)
    units = tuple(range(n))

    def image(partition, sign, shift):
        return frozenset(
            tuple(
                tuple(sorted((sign * i + shift) % n for i in side))
                for side in (part.mechanism, part.purview)
            )
            for part in partition
        )

    with IIT_4_CONFIG, warnings.catch_warnings():
        warnings.simplefilter("error", MechanismFallbackWarning)
        system = System(Substrate(np.where(parity, 0.9, 0.1)), (0,) * n)
        result = system.find_mip(direction, units, units)
    assert result.phi > 0
    assert set(result.specified_state.state) == {0}
    ties = {image(tie.partition, 1, 0) for tie in result.partition_ties}
    images = {
        image(result.partition, sign, shift) for sign in (1, -1) for shift in range(n)
    }
    assert len(ties) == len(result.partition_ties) == 6
    assert ties == images


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_near_ties_with_small_positive_products(direction):
    """Retain the runners when a small common scale cancels in the ratio."""
    table = mip.joint_partition_table(3, 4)
    s, t = (4, 3) if direction == Direction.CAUSE else (3, 4)
    rng = np.random.default_rng(791)
    with IIT_4_CONFIG, config.override(precision=13):
        for exponent in (40, 42, 44, 52):
            delta = rng.integers(-2, 3, size=(t, 1 << s)) * 2.0**-exponent
            f = np.ldexp(0.75 + delta, -(1008 // t))
            f[:, -1] = f.max(axis=1)
            f = np.asfortranarray(f[::-1])
            p = math.prod(f[:, -1])
            values = _kernels.MechanismFactors(f, 0.875, p, None)
            for stop in (False, True):
                result = mip._score_masks(
                    values, direction, 3, 4, 1e-13, stop, None, None, prefix_only=False
                )
                reference = mip._tabulated(values, direction, 3, 4, stop)
                assert result is not None and reference is not None
                assert _selection(values, result, table, direction) == _selection(
                    values, reference, table, direction
                )


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_crowded_public_search_defers_without_choosing_a_cut(direction, monkeypatch):
    """Non-dyadic flat factors with stopping off cannot certify exact-zero ties and defer."""
    n = 11
    state = (0,) * n
    tpm = np.full((1 << n, n), 0.3)
    sub = Substrate(tpm)
    pair = (tuple(range(n)), tuple(range(4)))
    if direction == Direction.CAUSE:
        pair = pair[::-1]

    class Deferred(Exception):
        pass

    def scalar(*args, **kwargs):
        assert (kwargs["mechanism"], kwargs["purview"]) == pair
        raise Deferred

    monkeypatch.setattr(queries, "_find_mip_single_state", scalar)
    with (
        IIT_4_CONFIG,
        config.override(
            parallel=False,
            progress_bars=False,
            precision=13,
            mip_search="EXACT",
            shortcircuit_sia=False,
        ),
    ):
        estimate_analysis(sub, state, compute="ces")
        system = System(sub, state)
        # The count is asymmetric in mechanism and purview. Both pairs
        # have eleven sources, with the purview supplying them for causes.
        count = "74,150,619" if direction == Direction.CAUSE else "74,152,651"
        with (
            pytest.warns(MechanismFallbackWarning, match=count),
            pytest.raises(Deferred),
        ):
            system.find_mip(direction, *pair)
        # The warning can stop a run before even the first scalar call.
        with warnings.catch_warnings():
            warnings.simplefilter("error", MechanismFallbackWarning)
            with pytest.raises(MechanismFallbackWarning, match=count):
                system.find_mip(direction, *pair)


@pytest.mark.parametrize("sources", [2, 3, 4, 5])
def test_short_cause_prefix_follows_assignment_order(sources):
    """All one- and two-block purview assignments precede every three-block one."""
    table = mip.joint_partition_table(4, sources)
    # Complete cut, two assignments of the full purview, then six
    # assignments of each unordered bipartition.
    end = 1 + 2 + 6 * ((1 << (sources - 1)) - 1)
    rng = np.random.default_rng(471)
    for costs in (np.zeros((4, 1 << sources)), rng.uniform(-1, 1, (4, 1 << sources))):
        prefix = set(masks._short_cause_prefix(costs, 0.0))
        expected = {
            tuple(row)
            for row in table.purview_of[:end].tolist()
            if math.fsum(costs[i, a] for i, a in enumerate(row)) <= 0
        }
        assert prefix == expected


@pytest.mark.parametrize("sources", [2, 5, 16])
def test_cause_probe_follows_the_joint_sweep(sources):
    """Check the first split, block assignments and order before screening."""
    # Assign each source to the first block, the other block or neither.
    # Assigning all to neither is represented by the initial complete cut.
    end = min(3**sources, masks._CAUSE_PROBE_ROWS)
    sweep = all_joint_partitions(tuple(range(4)), tuple(range(sources)))
    expected = []
    for partition in itertools.islice(sweep, end):
        row = [0] * 4
        for part in partition:
            for target in part.mechanism:
                row[target] = sum(1 << i for i in part.purview)
        expected.append(tuple(row))
    assert list(masks._first_cause_rows(sources, 4)) == expected


@pytest.mark.parametrize("probe", [3, 64])
def test_short_cause_prefix_prefers_a_zero_to_any_earlier_positive(monkeypatch, probe):
    """Only a nonpositive signed score can stop this search."""
    monkeypatch.setattr(masks, "_MAX_PREFIX_PAIRS", 0)
    # A three-row probe ends before the first zero. The next batch must
    # still find the first zero in the original order.
    monkeypatch.setattr(masks, "_CAUSE_PROBE_ROWS", probe)
    table = mip.joint_partition_table(4, 4)
    f = np.where(np.arange(16) & (1 << np.arange(4))[:, None], 0.75, 0.625)
    values = _kernels.MechanismFactors(f, 6e-13, 0.75**4, None)
    with IIT_4_CONFIG, config.override(precision=13, shortcircuit_sia=True):
        d = Direction.CAUSE
        result = mip._score_masks(
            values, d, 4, 4, 1e-13, True, None, None, prefix_only=True
        )
        reference = mip._tabulated(values, d, 4, 4, True)
        assert result is not None and reference is not None
        assert not result[3] and result[1][-1] == 0
        assert tuple(result[0][-1]) == (1, 14, 14, 14)
        selected = _selection(values, result, table, d)
        assert selected == _selection(values, reference, table, d)
        assert selected[4] == 0


@pytest.mark.parametrize("loss", [2.0**-42, 0.25])
def test_short_cause_prefix_requires_a_raw_stop(loss, monkeypatch):
    """An empty prefix or a low normalized score cannot end the search."""
    monkeypatch.setattr(masks, "_MAX_PREFIX_PAIRS", 0)
    f = np.full((4, 16), 0.75 - loss)
    f[:, -1] = 0.75
    values = _kernels.MechanismFactors(f, 0.5, 0.75**4, None)
    with IIT_4_CONFIG, config.override(precision=13):
        assert (
            mip._score_masks(
                values, Direction.CAUSE, 4, 4, 1e-13, True, None, None, prefix_only=True
            )
            is None
        )


@pytest.mark.parametrize("sources", [12, 16])
def test_crowded_cause_stops_in_two_purview_blocks(sources, monkeypatch):
    """Each of four targets only needs to keep its own driver."""

    def forbidden(*args, **kwargs):
        pytest.fail("The first stopping row is in the two-block prefix")

    monkeypatch.setattr(masks, "_trials", forbidden)
    locate = masks._locate

    def check_size(rows, *args):
        # The 16-source example would reconstruct 4,096 partitions per
        # specified state. Only one of the first 64 rows is competitive.
        assert len(rows) == 1
        return locate(rows, *args)

    monkeypatch.setattr(masks, "_locate", check_size)
    keep = np.arange(1 << sources) & (1 << np.arange(4))[:, None]
    f = np.where(keep, 0.875, 0.625)
    values = _kernels.MechanismFactors(f, 0.5, 0.875**4, None)
    with IIT_4_CONFIG, config.override(precision=13):
        result = mip._searched(values, Direction.CAUSE, 4, sources, True)
    assert result is not None
    shared, phi, _, complete, _, _ = result
    assert not complete and phi[-1] == 0
    a, b, c, d = shared[-1]
    assert b == c == d
    assert a & 1 and b & 14 == 14
    assert a ^ b == (1 << sources) - 1


def test_block_budget_counts_assignments_and_restarts(monkeypatch):
    """Decline instead of returning any rows after the shared budget expires."""
    costs = np.zeros((4, 16))
    budget = _block_mip.Budget()
    result, complete = _block_mip.collect(costs, False, 0, 10000, budget=budget)
    assert complete and budget.visited > len(result) > 0
    monkeypatch.setattr(_block_mip, "MAX_NODES", budget.visited)
    with pytest.raises(_separable_mip.TooManyPartitions):
        _block_mip.collect(costs, False, 0, 10000, budget=budget)
    monkeypatch.setattr(_block_mip, "_MAX_OPEN", 1)
    with pytest.raises(_separable_mip.TooManyPartitions):
        _block_mip.collect(costs, False, 0, 10000)
