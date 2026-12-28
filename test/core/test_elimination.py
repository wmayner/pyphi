"""Sums over many variables, one at a time, in an order that keeps tables small."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pyphi.core import _elimination


def test_elimination_order_tracks_fill_and_partial_product_cost():
    """Protect a purview and one mechanism unit across both fill steps."""
    a, b, c, keep = (("m", i) for i in range(4))
    z = ("z", 0)
    sizes = {a: 2, b: 2, c: 2, keep: 3, z: 3}
    scopes = [(keep, b), (b, c), (z, a), (a, c)]
    eliminate = frozenset((a, b, c, z))

    def plan(limit):
        return _elimination._elimination_order_with_cost(
            scopes, sizes, limit, eliminate=eliminate
        )

    # c has the smallest product. It connects a and b, which now tie.
    # Removing a connects b to z. The final factor spans keep and z.
    assert plan(18) == ([c, a, b], 8 + 12 + 18 + 9)
    assert plan(17) is None

    # With no private variables, the entire cost is the final product.
    keep_all = frozenset()
    assert _elimination._elimination_order_with_cost(
        scopes, sizes, 72, eliminate=keep_all
    ) == (
        [],
        72,
    )
    assert (
        _elimination._elimination_order_with_cost(scopes, sizes, 71, eliminate=keep_all)
        is None
    )


def test_full_contraction_retries_a_mixed_cycle_with_a_smaller_peak():
    """The cheapest first step later needs 36 entries. Another needs 24."""
    a, b, c, d = (("m", i) for i in range(4))
    scopes = [(a, b), (b, c), (c, d), (d, a)]
    sizes = {a: 3, b: 2, c: 3, d: 4}
    plan = _elimination._elimination_order_with_cost
    assert plan(scopes, sizes, 36) == ([b, a, c, d], 18 + 36 + 12 + 4)
    assert plan(scopes, sizes, 24) == ([a, d, c, b], 24 + 24 + 6 + 2)
    assert _elimination.elimination_work_entries(scopes, sizes, 24) == 56
    assert plan(scopes, sizes, 23) is None

    arrays = [
        np.arange(1, sizes[i] * sizes[j] + 1).reshape(sizes[i], sizes[j]) / 16
        for i, j in scopes
    ]
    log_factors = [(np.log(a), scope) for a, scope in zip(arrays, scopes, strict=True)]
    expected = math.log(np.einsum("ab,bc,cd,da->", *arrays))
    actual = _elimination.contract_log_sum_exp(log_factors, sizes, max_entries=24)
    assert actual == pytest.approx(expected, abs=1e-14, rel=0)
    assert _elimination.contract_log_sum_exp(log_factors, sizes, max_entries=23) is None


def test_full_contraction_looks_ahead_on_binary_inputs():
    """Eliminating c first joins three leaves. A leaf adds only two edges."""
    a, b, c, x, y, z = (("m", i) for i in range(6))
    scopes = [(a, b), *itertools.product((a, b, c), (x, y, z))]
    sizes = dict.fromkeys((a, b, c, x, y, z), 2)
    assert _elimination._elimination_order_with_cost(scopes, sizes, 16) == (
        [x, y, a, b, c, z],
        16 + 16 + 16 + 8 + 4 + 2,
    )


def test_increasing_the_entry_limit_preserves_a_feasible_contraction():
    """A larger cap can expose extra first steps that get stuck later."""
    a, b, c, d, e, f = (("m", i) for i in range(6))
    sizes = {a: 2, b: 3, c: 4, d: 4, e: 4, f: 4}
    scopes = [(a, c, d), (d, e), (b, c), (a, f), (b, e, f)]
    plan = _elimination._elimination_order_with_cost
    assert plan(scopes, sizes, 95) is None
    expected = ([f, c, d, e, b, a], 320)
    assert plan(scopes, sizes, 96) == plan(scopes, sizes, 128) == expected


def test_full_contraction_searches_subsets_after_both_greedy_orders_fail():
    # Both local choices start with b and reach 192 entries. Eliminating
    # c and e first keeps the largest product at 144.
    a, b, c, d, e, f = (("m", i) for i in range(6))
    sizes = {a: 4, b: 3, c: 2, d: 3, e: 4, f: 4}
    scopes = [(a, c, e), (a, d, f), (a, d, e), (b, c, e), (b, f)]
    plan = _elimination._elimination_order_with_cost
    assert plan(scopes, sizes, 143) is None
    assert plan(scopes, sizes, 144) == ([c, e, a, b, d, f], 436)
    # With larger alphabets the same choices straddle the default cap.
    scaled = {v: 18 * size for v, size in sizes.items()}
    assert _elimination.elimination_work_entries(scopes, scaled) == 40_524_696


def test_elimination_order_can_shrink_an_oversized_neighborhood():
    """Removing a leaf makes the middle variable fit the entry limit."""
    a, b, c = (("m", i) for i in range(3))
    sizes = {a: 2, b: 2, c: 2}
    assert _elimination._elimination_order_with_cost([(b, c), (a, b)], sizes, 4) == (
        [a, b, c],
        4 + 4 + 2,
    )


def test_contract_log_sum_exp_and_posteriors_match_all_assignments():
    """The sum and the two most probable assignments, with a probability of zero, a
    variable that no factor depends on, and the tie that it causes."""
    rng = np.random.default_rng(123)
    # Mixed-alphabet 4-variable factor graph with one disconnected variable (v=3)
    sizes = {("m", 0): 2, ("m", 1): 3, ("m", 2): 2, ("m", 3): 2}
    f0 = rng.uniform(0.05, 1.0, size=(2, 3))
    f0[0, 1] = 0.0  # zero-probability entry -> -inf in log space
    f1 = rng.uniform(0.05, 1.0, size=(3, 2))
    with np.errstate(divide="ignore"):
        log_factors = [
            (np.log(f0), (("m", 0), ("m", 1))),
            (np.log(f1), (("m", 1), ("m", 2))),
        ]
    # Brute-force over all 2*3*2*2 = 24 assignments
    vals = []
    for s0 in range(2):
        for s1 in range(3):
            for s2 in range(2):
                for s3 in range(2):
                    p = float(f0[s0, s1] * f1[s1, s2])
                    vals.append(
                        (math.log(p) if p > 0.0 else -math.inf, (s0, s1, s2, s3))
                    )
    vals.sort(key=lambda item: item[0], reverse=True)
    expected_lse = math.log(sum(math.exp(v) for v, _ in vals if math.isfinite(v)))

    got_lse = _elimination.contract_log_sum_exp(log_factors, sizes)
    assert got_lse is not None
    assert math.isclose(got_lse, expected_lse, rel_tol=1e-12, abs_tol=1e-12)

    factors = [(f0, (("m", 0), ("m", 1))), (f1, (("m", 1), ("m", 2)))]
    posteriors = _elimination.contract_log_posteriors(factors, sizes)
    assert posteriors is not None
    t1, t2, assign, log_mass = posteriors
    assert math.isclose(log_mass, expected_lse, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(t1 + log_mass, vals[0][0], rel_tol=1e-12, abs_tol=1e-12)
    # No factor depends on variable 3, so its two states tie.
    assert math.isclose(t2, t1, rel_tol=1e-12, abs_tol=1e-12)
    chosen = (assign[("m", 0)], assign[("m", 1)], assign[("m", 2)], assign[("m", 3)])
    chosen_lp = math.log(float(f0[chosen[0], chosen[1]] * f1[chosen[1], chosen[2]]))
    assert math.isclose(chosen_lp, t1 + log_mass, rel_tol=1e-12, abs_tol=1e-12)

    # Without that variable, the second value is that of the true runner-up.
    sizes3 = {("m", 0): 2, ("m", 1): 3, ("m", 2): 2}
    vals3 = sorted(
        (
            math.log(float(f0[s0, s1] * f1[s1, s2]))
            if f0[s0, s1] * f1[s1, s2] > 0
            else -math.inf
            for s0 in range(2)
            for s1 in range(3)
            for s2 in range(2)
        ),
        reverse=True,
    )
    posteriors3 = _elimination.contract_log_posteriors(factors, sizes3)
    assert posteriors3 is not None
    first, second, _, log_mass = posteriors3
    assert math.isclose(first + log_mass, vals3[0], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(second + log_mass, vals3[1], rel_tol=1e-12, abs_tol=1e-12)


def test_prescribed_posterior_takes_logs_only_at_the_requested_state(monkeypatch):
    x, y = (("m", i) for i in range(2))
    weights = np.array([[1, 2, 4], [0, 1, 0]], dtype=float) / 4
    factors = [(weights, (x, y))]
    sizes = {x: 2, y: 3}
    log = np.log

    def scalar_log(value):
        assert np.size(value) == 1
        return log(value)

    monkeypatch.setattr(np, "log", scalar_log)
    for letter in range(3):
        at = {x: np.bool_(True), y: letter}
        result = _elimination.contract_log_posteriors(factors, sizes, at=at)
        assert result is not None
        assert math.exp(result[0]) == pytest.approx(weights[1, letter] / weights.sum())
        assert result[1] == -math.inf
        assert math.exp(result[3]) == pytest.approx(weights.sum())


@pytest.mark.parametrize("next_weight", [7, 8])
def test_binary_top_two_can_share_the_same_last_letter(next_weight):
    # Both leading assignments have y = 0. Keep the runner-up carried
    # through elimination of x, including a tie for first.
    x, y = (("m", i) for i in range(2))
    weights = np.array([[8, 1], [next_weight, 2]], dtype=float) / 8
    result = _elimination.contract_log_posteriors([(weights, (x, y))], {x: 2, y: 2})
    assert result is not None
    first, second, assignment, mass = result
    assert assignment == {x: 0, y: 0}
    assert math.exp(first) == pytest.approx(1 / weights.sum())
    assert math.exp(second) == pytest.approx(next_weight / (8 * weights.sum()))
    assert math.exp(mass) == pytest.approx(weights.sum())


@pytest.mark.parametrize("values", ["few", "many"])
def test_contract_log_posteriors_matches_enumeration_in_random_networks(values):
    """The two largest probabilities, also where several variables share a neighbor.

    With only a few different values, the largest probability is often tied.
    """
    rng = np.random.default_rng(0)
    for _ in range(150):
        variables = [("m", i) for i in range(int(rng.integers(3, 8)))]
        sizes = {v: int(rng.integers(2, 4)) for v in variables}
        factors = []
        for _ in range(int(rng.integers(len(variables) - 1, 2 * len(variables)))):
            picked = rng.choice(
                len(variables), size=int(rng.integers(1, 3)), replace=False
            )
            scope = tuple(variables[i] for i in picked)
            shape = [sizes[v] for v in scope]
            table = (
                rng.random(shape)
                if values == "many"
                else rng.choice([1, 0.5, 0.25], shape)
            )
            factors.append((table, scope))
        ones = [(np.ones(sizes[v]), (v,)) for v in variables]
        operands = [x for a, scope in factors + ones for x in (a, [i for _, i in scope])]
        joint = np.einsum(*operands, range(len(variables)))
        posterior = joint / joint.sum()
        runner_up, largest = np.sort(posterior, axis=None)[-2:]

        result = _elimination.contract_log_posteriors(factors, sizes)
        assert result is not None
        first, second, assignment, log_sum = result
        assert math.exp(first) == pytest.approx(largest, rel=1e-12)
        assert math.exp(second) == pytest.approx(runner_up, rel=1e-12)
        assert math.exp(log_sum) == pytest.approx(joint.sum(), rel=1e-12)
        state = tuple(assignment[v] for v in variables)
        assert posterior[state] == pytest.approx(largest, rel=1e-12)


def test_contract_log_posteriors_mixed_axes_and_free_variable():
    """Match all 24 assignments with reversed axes and a disconnected input."""
    x, y, z, free = (("m", i) for i in range(4))
    sizes = {x: 2, y: 3, z: 2, free: 2}
    a = np.array([[1.0, 0.0], [0.5, 0.125], [0.0, 0.0]])
    b = np.array([[0.5, 0.25, 0.125], [0.25, 0.75, 1.0]])
    factors = [(a, (y, x)), (b, (z, y)), (np.array(0.5), ())]
    joint = np.einsum("yx,zy,f->xyzf", a, b, np.full(2, 0.5))
    posterior = joint / joint.sum()
    assert _elimination.contract_log_posteriors(factors, sizes, max_entries=5) is None
    result = _elimination.contract_log_posteriors(factors, sizes, max_entries=6)
    assert result is not None
    first, second, assign, total = result
    assert math.exp(total) == pytest.approx(joint.sum())
    assert first == second
    assert math.exp(first) == pytest.approx(posterior.max())
    assert posterior[tuple(assign[k] for k in sizes)] == posterior.max()
    for state in np.ndindex(joint.shape):
        at = dict(zip(sizes, state, strict=True))
        result = _elimination.contract_log_posteriors(factors, sizes, at=at)
        assert result is not None
        assert math.exp(result[0]) == pytest.approx(posterior[state])
