"""Check Lagrangian partition search and its certificates by exhaustive enumeration."""

from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Direction
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _lagrangian_mip as lag
from pyphi.formalism.iit4 import _mechanism_mip as mip
from pyphi.formalism.iit4 import _separable_mip
from test.conftest import IIT_4_CONFIG
from test.hypothesis_utils import example_budget


def _assignments(sources, targets, cause):
    """Retained masks in the general partition generator's order."""
    if cause:
        table = mip.joint_partition_table(targets, sources)
        return table, table.purview_of
    table = mip.joint_partition_table(sources, targets)
    return table, table.mechanism_of


@st.composite
def _costs(draw, *, losses=False, max_sources=4):
    """Small integer costs separate strict decisions from rounding noise."""
    sources = draw(st.integers(2, max_sources))
    # At most 2,085 assignments, below the solver's ordinary collection cap.
    targets = draw(st.integers(4, 5 if sources < 4 else 4))
    size = targets * ((1 << sources) - 1)
    low = draw(st.sampled_from([-1, 0, 1])) if losses else -4
    cells = draw(st.lists(st.integers(low, 4), min_size=size, max_size=size))
    # Log loss is relative to the intact mask. Reduced costs are relative
    # to the empty mask. Each reference column is identically zero.
    pad = (0, 1) if losses else (1, 0)
    return np.pad(np.array(cells, dtype=float).reshape(targets, -1), ((0, 0), pad))


def _totals(costs, rows):
    return costs[np.arange(len(costs)), rows].sum(axis=1)


def _whole_tree(sources, targets):
    """Allow every branch when comparing small instances with enumeration."""
    # A split fixes a bit in all remaining nonempty masks of one target,
    # preventing further double claims, or removes that bit. This gives
    # at most one leaf per source for each target.
    return patch.object(lag, "_MAX_BNB_NODES", 2 * sources**targets)


@settings(max_examples=example_budget(30), deadline=None)
@given(
    data=st.data(),
    costs=_costs(losses=True),
    cause=st.booleans(),
    mode=st.sampled_from(["complete", "prefix", "branch"]),
)
def test_winners_and_all_nearest_rivals(data, costs, cause, mode):
    """Exhaust the fractional objective, including clamping and early stops."""
    targets, width = costs.shape
    sources = width.bit_length() - 1
    bits = data.draw(st.lists(st.integers(1, 2), min_size=sources, max_size=sources))
    sizes = tuple(1 << b for b in bits) if max(bits) > 1 else None
    table, rows = _assignments(sources, targets, cause)

    # A likelihood of 2**(-1-cost) makes each log loss an integer.
    # Count severed bits directly. Distinct ratios are separated by at
    # least 1/32**2, so division preserves their order and all exact ties.
    capacity = sum(
        weight * ((rows & (1 << i)) == 0).sum(axis=1) for i, weight in enumerate(bits)
    )
    scores = np.maximum(_totals(costs, rows), 0) / capacity
    minimum = scores.min()
    winners = np.flatnonzero(scores == minimum)
    stop = mode == "prefix"
    complete = True
    if stop and minimum == 0:
        winners = winners[:1]
        complete = winners[0] == len(rows) - 1

    direction = Direction.CAUSE if cause else Direction.EFFECT
    factors = _kernels.MechanismFactors(np.exp2(-1 - costs), 0.5, 0.5**targets, sizes)
    # Exhaust the first collection budget. Branch nodes supply their own
    # explicit budgets, so the retry still runs the real backtracker.
    retry = patch.object(
        lag, "_backtrack_exact_rows", partial(lag._backtrack_exact_rows, max_packings=0)
    )
    with (
        IIT_4_CONFIG,
        _whole_tree(sources, targets),
        retry if mode == "branch" else nullcontext(),
    ):
        cutoff = minimum * factors.selectivity
        if minimum > 0:
            with pytest.raises(_separable_mip.BelowCutoff):
                lag.search(factors, direction, 1e-13, stop, cutoff + 1e-8)
        result = lag.search(
            factors, direction, 1e-13, stop, cutoff - 1e-8 if minimum > 0 else None
        )
        assert result is not None
        assert result.complete == complete
        np.testing.assert_array_equal(result.shared, rows[winners])
        assert result.partitions == tuple(table.partition(i) for i in winners)
        if complete and len(winners) == 1:
            scores[winners] = np.inf
            rivals = np.flatnonzero(scores == scores.min())
            assert result.beyond() == tuple(table.partition(i) for i in rivals)
        else:
            assert result.beyond() == ()


@settings(max_examples=example_budget(40), deadline=None)
@given(data=st.data(), delta=_costs(), cause=st.booleans())
def test_cheapest_alternative_on_the_winners_blocks(data, delta, cause):
    """Reassigning targets can leave some blocks unused or violate a cause split."""
    _, rows = _assignments(delta.shape[1].bit_length() - 1, len(delta), cause)
    winner = tuple(rows[data.draw(st.integers(1, len(rows) - 1))].tolist())
    blocks = tuple(sorted(set(winner) - {0}))
    legal = np.isin(rows, (0, *blocks)).all(axis=1) & (rows != winner).any(axis=1)
    alternatives = rows[legal]
    costs = _totals(delta, alternatives)
    rival = lag._best_other_assignment_on_blocks(delta, blocks, winner, cause)
    assert rival is not None
    assert np.any(np.all(alternatives[costs == costs.min()] == rival, axis=1))


@settings(max_examples=example_budget(30), deadline=None)
@given(
    delta=_costs(max_sources=3),
    cause=st.booleans(),
    spare=st.booleans(),
    slack=st.integers(-1, 1),
)
def test_nonempty_packing_certificate(delta, cause, spare, slack):
    """Decide whether adding a block of unused sources can improve a rival."""
    sources = delta.shape[1].bit_length() - 1
    # A block using every remaining source is legal for effects exactly
    # when a source outside this subproblem already belongs to the winner.
    _, rows = _assignments(sources + int(spare), len(delta), cause)
    legal = rows[rows.any(axis=1) & (rows < 1 << sources).all(axis=1)]
    costs = _totals(delta, legal)
    base = slack - float(costs.min())
    with _whole_tree(sources, len(delta)):
        status, _, witness = lag._solve_strict_nonempty_packing(
            delta,
            base,
            sources,
            allow_full_block=spare and not cause,
            cause_r=cause,
            tol=1e-12,
        )
    if slack < 0:
        assert status == "improving"
        assert np.any(np.all(legal[costs + base < 0] == witness, axis=1))
    else:
        assert status in {"certified", "certified_bt"}


@settings(max_examples=example_budget(30), deadline=None)
@given(
    data=st.data(),
    delta=_costs(max_sources=3),
    cause=st.booleans(),
    allow_empty=st.booleans(),
    slack=st.integers(-1, 5),
)
def test_collectors_agree_on_every_assignment(data, delta, cause, allow_empty, slack):
    """Both dynamic programs and the branching fallback must retain every tie."""
    targets, width = delta.shape
    sources = width.bit_length() - 1
    _, rows = _assignments(sources, targets, cause)
    excluded = data.draw(st.integers(0, width - 1))
    forbidden = frozenset({excluded}) if excluded else frozenset()
    if excluded:
        rows = rows[(rows != excluded).all(axis=1)]
    if not allow_empty:
        rows = rows[rows.any(axis=1)]
    costs = _totals(delta, rows)
    budget = float(costs.min()) + slack
    expected = set(map(tuple, rows[costs <= budget].tolist()))

    mu = lag._mu_nodup(delta, forbidden)
    psi, _ = lag._compute_psi(delta, mu, cause, forbidden)
    _, dp = lag._subset_dp(psi, sources)
    options = {"cause": cause, "forbidden": forbidden, "allow_r0": allow_empty}
    source_rows = lag._backtrack_exact_rows(
        delta, mu, psi, dp, 0.0, sources, budget, **options
    )
    assert source_rows == expected

    nu = data.draw(st.lists(st.integers(0, 3), min_size=sources, max_size=sources))
    dual = lag._primal_t_state_at(
        delta, np.array(nu, dtype=float), sources, cause, forbidden
    )
    target_rows = lag._backtrack_primal_t_rows(
        dual, delta, 0.0, sources, budget, **options
    )
    assert target_rows == expected

    with _whole_tree(sources, targets):
        closed, _, _, found = lag._ryan_foster_close(
            delta, 0.0, sources, tol=0.0, collect_budget=budget, **options
        )
    assert closed
    assert found == expected


@settings(max_examples=example_budget(25), deadline=None)
@given(
    delta=_costs(max_sources=3),
    cause=st.booleans(),
    slack=st.integers(-1, 1),
    constrained=st.booleans(),
)
def test_threshold_certificates_and_improving_witnesses(
    delta, cause, slack, constrained
):
    """Place the true minimum just below, on, or just above the threshold."""
    sources = delta.shape[1].bit_length() - 1
    _, rows = _assignments(sources, len(delta), cause)
    costs = _totals(delta, rows)
    base = slack - float(costs.min())
    improving = rows[costs + base < 0]

    if constrained:
        # When the dual has not converged and several rows tie, the
        # solver must either close the gap by branching or defer.
        with (
            patch.object(lag, "_MAX_DUAL_ITERS", 1),
            patch.object(_separable_mip, "MAX_COLLECTED", 1),
        ):
            source = lag._solve_for_lambda(delta, base, sources, cause, tol=1e-12)
    else:
        source = lag._solve_for_lambda(delta, base, sources, cause, tol=1e-12)
        assert source.status != "gap"
    status, lower, upper, row, _ = lag._solve_primal_t(
        delta, base, sources, cause, tol=1e-12
    )
    for decision, witness, lb, ub in (
        (source.status, source.row, source.lb, source.ub),
        (status, row, lower, upper),
    ):
        if decision == "improving":
            assert np.any(np.all(improving == witness, axis=1))
        elif decision == "gap":
            assert lb <= slack <= ub
        else:
            assert decision in {"certified", "certified_bt", "certified_bnb"}
            assert not len(improving)
