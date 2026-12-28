"""Forward repertoires and candidate purviews computed in closed form.

``forward_cause_repertoire`` is a product of one array per mechanism unit,
``unconstrained_forward_effect_repertoire`` sums the mechanism units out one
at a time, and ``potential_purviews`` enumerates the subsets of the system.
Each is compared here with the definition it replaces a slower evaluation of.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import pyphi
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _cause_purviews
from pyphi.formalism.iit4 import _effect_purviews
from pyphi.utils import powerset


def random_substrate(seed, alphabets, density=1.0):
    """A substrate with strictly positive random conditional probabilities."""
    rng = np.random.default_rng(seed)
    n = len(alphabets)
    cm = (rng.random((n, n)) < density).astype(int)
    for i in range(n):
        cm[i, (i + 1) % n] = 1
    factors = []
    for i, k in enumerate(alphabets):
        shape = [alphabets[j] if cm[j, i] else 1 for j in range(n)] + [k]
        table = rng.uniform(0.05, 1.0, size=shape)
        table = table / table.sum(axis=-1, keepdims=True)
        factors.append(np.broadcast_to(table, (*alphabets, k)).copy())
    space = tuple(tuple(range(k)) for k in alphabets)
    return Substrate(marginals=factors, state_space=space, cm=cm)


def _systems():
    binary = random_substrate(11, (2, 2, 2, 2), 0.6)
    mixed = random_substrate(12, (2, 3, 3), 1.0)
    return {
        "basic": System(examples.basic_substrate(), (1, 0, 0)),
        "binary": System(binary, (0, 0, 0, 0)),
        "mixed": System(mixed, (0, 0, 0)),
        "with_background": System(binary, (0, 0, 0, 0), subset=(0, 1, 3)),
    }


@pytest.fixture(params=["basic", "binary", "mixed", "with_background"])
def system(request):
    with config.override(**presets.iit4_2023, progress_bars=False):
        yield _systems()[request.param]


def _pairs(system):
    units = system.unit_indices
    return itertools.product(
        powerset(units, nonempty=True), powerset(units, nonempty=True)
    )


def test_forward_cause_repertoire_is_the_probability_of_each_purview_state(system):
    """Entry by entry it equals the forward cause probability of that state."""
    sizes = system.substrate.factored_tpm.alphabet_sizes
    for mechanism, purview in _pairs(system):
        repertoire = ra.forward_cause_repertoire(system, mechanism, purview).squeeze()
        for state in itertools.product(*(range(sizes[unit]) for unit in purview)):
            expected = ra.forward_cause_probability(system, mechanism, purview, state)
            assert abs(float(repertoire[state]) - float(expected)) <= 1e-15


def test_forward_cause_repertoire_at_one_state_fills_only_that_state(system):
    units = system.unit_indices
    purview = units[:2]
    state = (0,) * len(purview)
    full = ra.forward_cause_repertoire(system, units, purview).squeeze()
    single = ra.forward_cause_repertoire(system, units, purview, state).squeeze()
    assert single[state] == full[state]
    assert np.isnan(single).sum() == single.size - 1


@pytest.mark.parametrize("letter", [int, bool, np.bool_])
def test_forward_arrays_respect_state_overrides_and_unit_order(letter):
    """Each entry is a product of two independent transition probabilities."""
    a = np.array([[0.75, 0.25], [0.125, 0.875]])
    c = np.array([[0.5, 0.5], [0.625, 0.375]])
    substrate = Substrate.from_factors([a, a, c], parents=[(0,), (1,), (2,)])
    with config.override(**presets.iit4_2026, cache_repertoires=True):
        system = System(substrate, (0, 0, 0))
        units = (2, 0)
        state = (letter(0), letter(1))
        past = (letter(1), letter(0))
        cause = (a[:, 1, None] * c[:, 0])[:, None, :]
        effect = (a[1, :, None] * c[0, :])[:, None, :]
        selected = np.full_like(cause, np.nan)
        selected[0, 0, 1] = cause[0, 0, 1]

        ra.clear_caches(system)
        full = system.forward_repertoire(
            Direction.CAUSE, units, units, mechanism_state=state
        )
        np.testing.assert_array_equal(full, cause)
        single = system.forward_repertoire(
            Direction.CAUSE, units, units, past, mechanism_state=state
        )
        np.testing.assert_array_equal(single, selected)
        # The same states in canonical order must also work on a warm cache.
        canonical = (0, 2)
        again = system.forward_repertoire(
            Direction.CAUSE, canonical, canonical, (0, 1), mechanism_state=(1, 0)
        )
        np.testing.assert_array_equal(again, selected)
        np.testing.assert_array_equal(
            system.forward_repertoire(
                Direction.EFFECT, units, units, mechanism_state=state
            ),
            effect,
        )

        ra.clear_caches(system)
        core = ra.forward_repertoire(
            system,
            Direction.CAUSE,
            canonical,
            canonical,
            np.array(past[::-1]),
            mechanism_state=list(state[::-1]),
        )
        np.testing.assert_array_equal(core, selected)


def test_forward_cause_dispatch_rejects_unknown_keywords(system):
    with pytest.raises(TypeError, match="unexpected keyword"):
        system.forward_repertoire(Direction.CAUSE, (0,), (0,), state=(1,))


def test_selected_forward_cause_repertoire_obeys_array_limit(system, monkeypatch):
    # A selected entry still needs a full array for the NaNs elsewhere.
    units = system.unit_indices
    monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", 1)
    with pytest.raises(ValueError, match="forward cause repertoire"):
        ra.forward_cause_repertoire(system, units, units, (0,) * len(units))


@pytest.mark.parametrize("direction", Direction.both())
def test_dense_repertoire_limit_counts_output_entries(system, direction, monkeypatch):
    units = system.unit_indices
    sizes = system.substrate.factored_tpm.alphabet_sizes
    entries = math.prod(sizes[u] for u in units)
    state = (0,) * len(units)
    ra.clear_caches(system)
    monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", entries - 1)
    with pytest.raises(ValueError, match="infeasible"):
        system.repertoire(direction, units, units)
    with pytest.raises(ValueError, match="infeasible"):
        system.unconstrained_repertoire(direction, units)
    with pytest.raises(ValueError, match="infeasible"):
        system.forward_repertoire(direction, units, units, purview_state=state)
    # Scalar queries need no joint array. An array at the limit is allowed.
    probability = system.forward_probability(
        direction, units, units, purview_state=state
    )
    monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", entries)
    assert system.repertoire(direction, units, units).size == entries
    assert system.unconstrained_repertoire(direction, units).size == entries
    full = system.forward_repertoire(direction, units, units)
    assert full.size == entries
    assert full.flat[0] == pytest.approx(probability)


@pytest.mark.parametrize("direction", Direction.both())
def test_dense_repertoire_limit_covers_broadcast_products(
    system, direction, monkeypatch
):
    from pyphi.models.partitions import JointPartition
    from pyphi.models.partitions import Part

    units = system.unit_indices
    left, right = units[:1], units[1:]
    cut = JointPartition(Part(left, left), Part(right, right))
    sizes = system.substrate.factored_tpm.alphabet_sizes
    entries = math.prod(sizes[u] for u in units)
    monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", entries - 1)
    # Both factors fit on their own.
    small = system.repertoire(direction, left, left)
    system.repertoire(direction, right, right)
    with pytest.raises(ValueError, match="infeasible"):
        system.expand_repertoire(direction, small)
    with pytest.raises(ValueError, match="infeasible"):
        system.partitioned_repertoire(direction, cut, mechanism_measure="L1")
    probability = system.partitioned_repertoire(
        direction,
        cut,
        mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
        state=(0,) * len(units),
    )
    assert 0 <= probability <= 1
    monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", entries)
    assert system.expand_repertoire(direction, small).size == entries
    result = system.partitioned_repertoire(direction, cut, mechanism_measure="L1")
    assert result.size == entries


def test_effect_factor_reuses_only_the_same_retained_inputs():
    system = examples.basic_system()
    unit = system.unit_indices[0]
    kept = frozenset(system._index2unit[unit].inputs)
    assert kept
    full = ra._marginalized_effect_factor(system, unit, kept)
    averaged = ra._marginalized_effect_factor(system, unit, frozenset())
    assert full[1] != averaged[1]
    assert ra._marginalized_effect_factor(system, unit, kept) is full
    assert not full[0].flags.writeable


def test_unconstrained_forward_effect_repertoire_matches_the_average_over_states(system):
    """Summing the mechanism units out one at a time gives the average of the
    forward effect repertoire over the mechanism's states."""
    for mechanism, purview in _pairs(system):
        eliminated = ra.unconstrained_forward_effect_repertoire(
            system, mechanism, purview
        )
        averaged = ra._unconstrained_forward_effect_repertoire_by_states(
            system, mechanism, purview
        )
        assert eliminated.shape == averaged.shape
        assert np.max(np.abs(eliminated - averaged)) <= 1e-14


def test_forward_repertoires_refuse_an_array_too_large_to_build(monkeypatch):
    """The bound is on the size of the arrays built, not on the number of
    mechanism states, so a sparse substrate of any size stays in reach."""
    with config.override(**presets.iit4_2023, progress_bars=False):
        system = _systems()["binary"]
        units = system.unit_indices
        monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", 2)
        with pytest.raises(ValueError, match="infeasible"):
            ra.forward_cause_repertoire(system, units, units)
        # Too large to eliminate, and too many states to average one by one.
        monkeypatch.setattr(ra, "_MAX_FORWARD_SWEEP_STATES", 2)
        with pytest.raises(ValueError, match="infeasible"):
            ra.unconstrained_forward_effect_repertoire(system, units, units)


def test_unconstrained_forward_effect_repertoire_reaches_seventeen_units():
    """A ring of 17 binary units has 2¹⁷ mechanism states, above the bound on
    averaging state by state, but each unit has two inputs."""
    n = 17
    rng = np.random.default_rng(17)
    factors, cm = [], np.zeros((n, n), dtype=int)
    for i in range(n):
        cm[i, i] = cm[(i - 1) % n, i] = 1
        shape = [2 if cm[j, i] else 1 for j in range(n)] + [2]
        table = rng.uniform(0.05, 1.0, size=shape)
        table = table / table.sum(axis=-1, keepdims=True)
        factors.append(table)
    substrate = Substrate(
        marginals=[np.broadcast_to(f, (*([2] * n), 2)) for f in factors],
        state_space=tuple((0, 1) for _ in range(n)),
        cm=cm,
    )
    with config.override(**presets.iit4_2023, progress_bars=False):
        system = System(substrate, (0,) * n)
        units = system.unit_indices
        purview = (0, 1, 2)
        repertoire = ra.unconstrained_forward_effect_repertoire(system, units, purview)
        # Purview unit i depends on units i − 1 and i alone, so averaging over
        # the whole ring equals averaging over units 0, 1, 2 and 16.
        local = ra.unconstrained_forward_effect_repertoire(
            system, (0, 1, 2, 16), purview
        )
    assert np.max(np.abs(repertoire - local)) <= 1e-14
    assert abs(float(repertoire.sum()) - 1.0) <= 1e-12


def test_potential_purviews_are_the_connected_subsets_of_the_system(system):
    units = system.unit_indices
    for direction in (Direction.CAUSE, Direction.EFFECT):
        for mechanism in powerset(units, nonempty=True):
            purviews = ra.potential_purviews(system, direction, mechanism)
            assert isinstance(purviews, tuple)
            assert list(purviews) == sorted(purviews, key=lambda p: (len(p), p))
            assert all(set(purview) <= set(units) for purview in purviews)
            reference = system.substrate.potential_purviews(direction, mechanism)
            assert set(purviews) == {tuple(p) for p in reference if set(p) <= set(units)}
            capped = ra.potential_purviews(system, direction, mechanism, max_order=1)
            assert capped == tuple(p for p in purviews if len(p) <= 1)


def test_blas_unconstrained_effect_matches_explicit_state_average(system, monkeypatch):
    """Chunked split-purview BLAS matches explicit averaging over mechanism states
    across binary, k-ary, mixed-alphabet, unsorted, and multi-chunk calls."""
    from pyphi.utils import all_states

    sizes = system.substrate.factored_tpm.alphabet_sizes
    monkeypatch.setattr(ra, "_UNCONSTRAINED_BLAS_BUFFER_FLOATS", 6)
    for mechanism, purview in _pairs(system):
        mech_k = tuple(sizes[i] for i in mechanism)
        expected = np.mean(
            [
                ra.forward_effect_repertoire(
                    system, mechanism, purview, mechanism_state=s
                )
                for s in all_states(mech_k)
            ],
            axis=0,
        )
        batched = ra._unconstrained_forward_effect_repertoire_by_states(
            system, mechanism, purview
        )
        assert batched.shape == expected.shape
        assert np.max(np.abs(batched - expected)) <= 1e-14
        # Unsorted purview produces identical canonical repertoire.
        if len(purview) > 1:
            rev = ra._unconstrained_forward_effect_repertoire_by_states(
                system, mechanism, purview[::-1]
            )
            assert np.max(np.abs(rev - expected)) <= 1e-14

    # Empty mechanism and forced fallback from unconstrained_forward_effect_repertoire.
    units = system.unit_indices
    empty = ra._unconstrained_forward_effect_repertoire_by_states(system, (), units)
    ref_empty = ra.unconstrained_forward_effect_repertoire(system, (), units)
    assert np.max(np.abs(empty - ref_empty)) <= 1e-14

    monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", max(1, empty.size))
    if len(units) >= 2:
        via_fallback = ra.unconstrained_forward_effect_repertoire(system, units, units)
        via_direct = ra._unconstrained_forward_effect_repertoire_by_states(
            system, units, units
        )
        assert np.max(np.abs(via_fallback - via_direct)) <= 1e-14


def test_potential_purviews_bitmask_prefilter_matches_bruteforce():
    """The candidates are the sets of connected units that pass the irreducibility
    test, in sparse, disconnected and subset systems."""
    from pyphi.connectivity import irreducibility_test

    rng = np.random.default_rng(2026)
    for trial in range(20):
        n = 4 if trial < 10 else 5
        p_edge = 0.25 if trial % 2 == 0 else 0.55
        cm = (rng.random((n, n)) < p_edge).astype(int)
        # Build a TPM whose effective connectivity equals ``cm``: each unit's
        # probability shifts slightly with every declared parent.
        bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
        weights = np.array([1.0 / (4 << k) for k in range(n)])
        tpm = 0.25 + (bits @ (cm * weights[:, None]))
        sub = Substrate(tpm, cm=cm)
        assert np.array_equal(sub.factored_tpm.infer_cm(), cm)
        subset = tuple(range(n)) if trial % 3 else (0, 2, n - 1)
        sys = System(sub, (0,) * n, subset=subset)
        dense_sys = System(Substrate(tpm, cm=None), (0,) * n, subset=subset)
        units = tuple(sorted(sys.unit_indices))
        all_subsets = list(powerset(units, nonempty=True))
        for direction in (Direction.CAUSE, Direction.EFFECT):
            assert ra.potential_purviews(sys, direction, ()) == ()
            for mechanism in powerset(units, nonempty=True):
                irreducible = irreducibility_test(sys.cm, direction, mechanism)
                links = sys.cm if direction == Direction.EFFECT else sys.cm.T
                connected = links[list(mechanism)].any(axis=0)
                expected = tuple(
                    purview
                    for purview in all_subsets
                    if irreducible(purview) and connected[list(purview)].all()
                )
                got = ra.potential_purviews(sys, direction, mechanism)
                assert got == expected
                # Unused connections in cm=None do not add spurious purviews.
                assert ra.potential_purviews(dense_sys, direction, mechanism) == got
                capped = ra.potential_purviews(sys, direction, mechanism, max_order=2)
                assert capped == tuple(p for p in expected if len(p) <= 2)


def test_elimination_order_tracks_fill_and_partial_product_cost():
    """Protect a purview and one mechanism unit across both fill steps."""
    a, b, c, keep = (("m", i) for i in range(4))
    z = ("z", 0)
    sizes = {a: 2, b: 2, c: 2, keep: 3, z: 3}
    scopes = [(keep, b), (b, c), (z, a), (a, c)]
    eliminate = frozenset((a, b, c, z))

    def plan(limit):
        return ra._elimination_order_with_cost(scopes, sizes, limit, eliminate=eliminate)

    # c has the smallest product. It connects a and b, which now tie.
    # Removing a connects b to z. The final factor spans keep and z.
    assert plan(18) == ([c, a, b], 8 + 12 + 18 + 9)
    assert plan(17) is None

    # With no private variables, the entire cost is the final product.
    keep_all = frozenset()
    assert ra._elimination_order_with_cost(scopes, sizes, 72, eliminate=keep_all) == (
        [],
        72,
    )
    assert ra._elimination_order_with_cost(scopes, sizes, 71, eliminate=keep_all) is None


def test_full_contraction_retries_a_mixed_cycle_with_a_smaller_peak():
    """The cheapest first step later needs 36 entries. Another needs 24."""
    a, b, c, d = (("m", i) for i in range(4))
    scopes = [(a, b), (b, c), (c, d), (d, a)]
    sizes = {a: 3, b: 2, c: 3, d: 4}
    plan = ra._elimination_order_with_cost
    assert plan(scopes, sizes, 36) == ([b, a, c, d], 18 + 36 + 12 + 4)
    assert plan(scopes, sizes, 24) == ([a, d, c, b], 24 + 24 + 6 + 2)
    assert ra.elimination_work_entries(scopes, sizes, 24) == 56
    assert plan(scopes, sizes, 23) is None

    arrays = [
        np.arange(1, sizes[i] * sizes[j] + 1).reshape(sizes[i], sizes[j]) / 16
        for i, j in scopes
    ]
    log_factors = [(np.log(a), scope) for a, scope in zip(arrays, scopes, strict=True)]
    expected = math.log(np.einsum("ab,bc,cd,da->", *arrays))
    actual = ra.contract_log_sum_exp(log_factors, sizes, max_entries=24)
    assert actual == pytest.approx(expected, abs=1e-14, rel=0)
    assert ra.contract_log_sum_exp(log_factors, sizes, max_entries=23) is None


def test_full_contraction_looks_ahead_on_binary_inputs():
    """Eliminating c first joins three leaves. A leaf adds only two edges."""
    a, b, c, x, y, z = (("m", i) for i in range(6))
    scopes = [(a, b), *itertools.product((a, b, c), (x, y, z))]
    sizes = dict.fromkeys((a, b, c, x, y, z), 2)
    assert ra._elimination_order_with_cost(scopes, sizes, 16) == (
        [x, y, a, b, c, z],
        16 + 16 + 16 + 8 + 4 + 2,
    )


def test_increasing_the_entry_limit_preserves_a_feasible_contraction():
    """A larger cap can expose extra first steps that get stuck later."""
    a, b, c, d, e, f = (("m", i) for i in range(6))
    sizes = {a: 2, b: 3, c: 4, d: 4, e: 4, f: 4}
    scopes = [(a, c, d), (d, e), (b, c), (a, f), (b, e, f)]
    plan = ra._elimination_order_with_cost
    assert plan(scopes, sizes, 95) is None
    expected = ([f, c, d, e, b, a], 320)
    assert plan(scopes, sizes, 96) == plan(scopes, sizes, 128) == expected


def test_full_contraction_searches_subsets_after_both_greedy_orders_fail():
    # Both local choices start with b and reach 192 entries. Eliminating
    # c and e first keeps the largest product at 144.
    a, b, c, d, e, f = (("m", i) for i in range(6))
    sizes = {a: 4, b: 3, c: 2, d: 3, e: 4, f: 4}
    scopes = [(a, c, e), (a, d, f), (a, d, e), (b, c, e), (b, f)]
    plan = ra._elimination_order_with_cost
    assert plan(scopes, sizes, 143) is None
    assert plan(scopes, sizes, 144) == ([c, e, a, b, d, f], 436)
    # With larger alphabets the same choices straddle the default cap.
    scaled = {v: 18 * size for v, size in sizes.items()}
    assert ra.elimination_work_entries(scopes, scaled) == 40_524_696


def test_elimination_order_can_shrink_an_oversized_neighborhood():
    """Removing a leaf makes the middle variable fit the entry limit."""
    a, b, c = (("m", i) for i in range(3))
    sizes = {a: 2, b: 2, c: 2}
    assert ra._elimination_order_with_cost([(b, c), (a, b)], sizes, 4) == (
        [a, b, c],
        4 + 4 + 2,
    )


def test_split_purview_elimination_matches_exact_on_permuted_ring_and_kary():
    """Balanced split-purview elimination matches direct elimination to machine epsilon,
    including when unit indices are permuted (Fiedler split) and over mixed alphabets."""
    # Permuted 8-unit ring
    n = 8
    perm = [0, 4, 1, 5, 2, 6, 3, 7]
    inv = [0] * n
    for pos, u in enumerate(perm):
        inv[u] = pos
    parents = []
    factors = []
    idx = np.arange(8, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(3, dtype=np.uint32)) & 1).astype(float)
    p1 = 1.0 / (1.0 + np.exp(-2.5 * (2.0 * bits - 1.0).sum(axis=1)))
    ring_factor = np.stack([1.0 - p1, p1], axis=-1).reshape(2, 2, 2, 2)
    for u in range(n):
        pos = inv[u]
        ring_ps = (perm[(pos - 1) % n], u, perm[(pos + 1) % n])
        order = sorted(range(3), key=lambda k: ring_ps[k])
        ps = tuple(ring_ps[k] for k in order)
        parents.append(ps)
        factors.append(ring_factor.transpose((*order, 3)))
    sub = pyphi.Substrate.from_factors(factors, parents=parents)
    sys_obj = pyphi.System(sub, (1,) * n)
    units = sys_obj.unit_indices

    ref = ra.unconstrained_forward_effect_repertoire(sys_obj, units, units)
    # Build factor list and invoke split elimination directly
    nodes = sys_obj._index2unit
    mech_set = frozenset(units)
    eff_factors = []
    sizes: dict[tuple[str, int], int] = {}
    for u in units:
        kept = frozenset(nodes[u].inputs & mech_set)
        arr, variables, local_sizes = ra._marginalized_effect_factor(sys_obj, u, kept)
        sizes.update(local_sizes)
        eff_factors.append((arr, variables))
    shape = ra.repertoire_shape(
        sys_obj.substrate.unit_indices,
        units,
        alphabet_sizes=sys_obj.substrate.factored_tpm.alphabet_sizes,
    )
    got = ra._unconstrained_forward_effect_split_elim(
        eff_factors, sizes, shape, ra._MAX_FORWARD_ARRAY_ENTRIES
    )
    assert got is not None
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-13)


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

    got_lse = ra.contract_log_sum_exp(log_factors, sizes)
    assert got_lse is not None
    assert math.isclose(got_lse, expected_lse, rel_tol=1e-12, abs_tol=1e-12)

    factors = [(f0, (("m", 0), ("m", 1))), (f1, (("m", 1), ("m", 2)))]
    posteriors = ra.contract_log_posteriors(factors, sizes)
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
    posteriors3 = ra.contract_log_posteriors(factors, sizes3)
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
        result = ra.contract_log_posteriors(factors, sizes, at=at)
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
    result = ra.contract_log_posteriors([(weights, (x, y))], {x: 2, y: 2})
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

        result = ra.contract_log_posteriors(factors, sizes)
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
    assert ra.contract_log_posteriors(factors, sizes, max_entries=5) is None
    result = ra.contract_log_posteriors(factors, sizes, max_entries=6)
    assert result is not None
    first, second, assign, total = result
    assert math.exp(total) == pytest.approx(joint.sum())
    assert first == second
    assert math.exp(first) == pytest.approx(posterior.max())
    assert posterior[tuple(assign[k] for k in sizes)] == posterior.max()
    for state in np.ndindex(joint.shape):
        at = dict(zip(sizes, state, strict=True))
        result = ra.contract_log_posteriors(factors, sizes, at=at)
        assert result is not None
        assert math.exp(result[0]) == pytest.approx(posterior[state])


@pytest.mark.parametrize("n", [25, 66])
def test_scalar_probabilities_do_not_build_joint_repertoires(monkeypatch, n):
    """A single likelihood only needs one entry per target, in either direction."""
    units = tuple(range(n))
    order = units[::-1]
    before = tuple(int(i % 3 == 0) for i in units)
    after = tuple(int(i % 5 == 1) for i in units)
    table = np.array([[0.75, 0.25], [0.125, 0.875]])
    parents = [((i - 1) % n,) for i in units]
    sub = Substrate.from_factors([table] * n, parents=parents)
    expected = math.prod(float(table[before[i - 1], after[i]]) for i in units)

    def reject(*args, **kwargs):
        pytest.fail("A scalar probability requested a joint repertoire.")

    with config.override(**presets.iit4_2026, progress_bars=False):
        current = (0,) * n
        pyphi.estimate_analysis(sub, current, compute="sia")
        system = System(sub, current)
        monkeypatch.setattr(ra, "_effect_repertoire_inner", reject)
        cause = system.forward_probability(
            Direction.CAUSE, order, units, before, mechanism_state=after[::-1]
        )
        effect = system.forward_probability(
            Direction.EFFECT, order, units, after, mechanism_state=before[::-1]
        )
        generic = system.forward_probability(
            Direction.EFFECT, units, order, after[::-1], mechanism_state=before
        )
        assert cause == effect == generic == expected


def test_effect_probability_respects_the_given_mechanism_state(system):
    mechanism = system.unit_indices[::-1]
    purview = system.unit_indices
    sizes = system.substrate.factored_tpm.alphabet_sizes
    state = tuple(sizes[i] - 1 - system.state[i] for i in mechanism)
    expected = system.effect_repertoire(
        mechanism, purview, mechanism_state=state
    ).squeeze()
    for outcome in itertools.product(*(range(sizes[u]) for u in purview)):
        actual = system.forward_probability(
            Direction.EFFECT, mechanism, purview, outcome, mechanism_state=state
        )
        assert actual == expected[outcome]


def _parity_case(state):
    """Nine units that read the parity of all nine, and all of their purviews.

    Unit i is on with probability (2i + 1)/32 after an even number of active units, and
    with 1 minus that after an odd number.
    """
    even_on = np.arange(1, 18, 2) / 32
    odd = np.array([i.bit_count() % 2 for i in range(1 << 9)])[:, None]
    substrate = Substrate(np.where(odd, 1 - even_on, even_on))
    units = tuple(range(9))
    system = System(substrate, (state,) * 9)
    return even_on, system, units, tuple(powerset(units, nonempty=True))


def test_effect_repertoires_of_parity_units():
    """With all units off, the parity is even. On average, half of the states are odd."""
    with config.override(**presets.iit4_2026):
        even_on, system, units, purviews = _parity_case(state=0)
        repertoires = _effect_purviews.by_purview(system, units, purviews)
        for purview in purviews:
            constrained, unconstrained = repertoires(purview)
            on = even_on[list(purview)]
            states = np.indices((2,) * len(purview)).reshape(len(purview), -1).T
            # These products have few digits, so they are exact.
            expected = np.where(states, on, 1 - on).prod(axis=1)
            np.testing.assert_array_equal(constrained.ravel(), expected)
            np.testing.assert_array_equal(
                unconstrained.ravel(), (expected + expected[::-1]) / 2
            )


def test_cause_repertoires_of_parity_units():
    """If one input is unknown, every unit is on with probability 1/2."""
    with config.override(**presets.iit4_2026):
        even_on, system, units, purviews = _parity_case(state=1)
        forward = _cause_purviews.by_purview(system, units, purviews)
        assert forward is not None
        parity = np.indices((2,) * len(units)).sum(axis=0) % 2
        whole = np.where(parity, (1 - even_on).prod(), even_on.prod()).ravel()
        for purview in purviews:
            expected = whole if purview == units else np.full(1 << len(purview), 0.5**9)
            np.testing.assert_array_equal(forward(purview).ravel(), expected)


@pytest.mark.parametrize("n", [2, 64])
def test_scalar_boolean_letters_are_indices(n):
    table = np.array([[0.75, 0.25], [0.125, 0.875]])
    sub = Substrate.from_factors([table] * n, parents=[(i,) for i in range(n)])
    state = (0,) * n
    unit = (0,)
    with config.override(**presets.iit4_2026, progress_bars=False):
        if n > 4:
            pyphi.estimate_analysis(sub, state, compute="sia")
        system = System(sub, state)
        for letter in (bool, np.bool_):
            off, on = (letter(0),), (letter(1),)
            for direction, current, given in (
                (Direction.CAUSE, 0.125, 0.25),
                (Direction.EFFECT, 0.25, 0.125),
            ):
                args = (direction, unit, unit)
                assert system.forward_probability(*args, on) == current
                assert (
                    system.forward_probability(*args, off, mechanism_state=on) == given
                )
