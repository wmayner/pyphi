"""Time representative computations against recorded outputs.

Reference milliseconds are medians of seven warm Linux x86-64 runs on
CPython 3.13 with coverage off. Run with `uv run pytest -m perf`.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest

from pyphi import CESScope
from pyphi import System
from pyphi import config
from pyphi import estimate_analysis
from pyphi.conf import presets
from pyphi.models._lazy_ties import ComponentPreservingFamily
from pyphi.partition import all_joint_partitions
from pyphi.partition import directed_set_partitions
from test.example_substrates import and_xor_substrate
from test.example_substrates import majority_ring_substrate
from test.golden.compare import assert_matches_golden
from test.golden.compute import compute_all_layers
from test.golden.perf import FIXTURES_BY_NAME
from test.golden.perf_fixtures import noisy_ring
from test.golden.scale import scale_case
from test.macro.test_macro_goldens import bbx_substrate
from test.macro.test_macro_goldens import load_summary

pytestmark = pytest.mark.perf


def _timed(reference_ms, compute):
    """Retry only a missed budget so a single busy runner cannot fail CI."""
    limit_ms = max(100, 6 * reference_ms)
    samples = []
    for _ in range(3):
        start = perf_counter()
        result = compute()
        elapsed_ms = 1000 * (perf_counter() - start)
        if elapsed_ms <= limit_ms:
            return result
        samples.append(round(elapsed_ms, 1))
    pytest.fail(
        f"All three runs exceeded {limit_ms} ms (reference {reference_ms} ms). "
        f"Measured {samples} ms. Profile the regression before updating timings."
    )


GOLDEN_MS = {
    "basic_iit3_emd": 154,
    "basic_iit4_2023": 216,
    "basic_iit4_2026": 218,
    "xor_iit4_2026": 366,
    "logistic3_k8_iit4_2026": 268,
}


@pytest.mark.parametrize("name", GOLDEN_MS)
def test_golden_budget(name):
    fixture = FIXTURES_BY_NAME[name]
    with fixture.config_context():
        actual = _timed(GOLDEN_MS[name], lambda: compute_all_layers(fixture))
    assert_matches_golden(fixture, *actual)


def test_state_tie_budget():
    substrate = and_xor_substrate()
    with config.override(**presets.iit4_2026, parallel=False):
        sia = _timed(7, lambda: System(substrate, (0, 1)).sia())
    assert sia.phi == 0.0
    assert {spec.state for spec in sia.system_state.cause.ties} == {(1, 0), (0, 1)}
    assert sia.system_state.cause.state == (1, 0)
    assert sia.system_state.effect.state == (0, 1)


def test_bbx_budget():
    substrate = bbx_substrate()
    with config.override(**presets.iit4_2023, parallel=False):
        sia = _timed(226, lambda: System(substrate, (1,) * 8).sia())
    expected = load_summary("bbx_micro")["ABCDEFGH"]
    assert sia.phi == pytest.approx(expected, abs=1e-13)
    assert sia.partition.num_connections_cut() == 24


@pytest.mark.parametrize(
    "n,search,reference_ms,phi,cut",
    [
        (10, "EXACT", 425, 8.8641974605822e-05, 50),
        (26, "UPPER_BOUND", 110, 3.1669616583847325e-06, 338),
    ],
    ids=["exact-10", "factored-26"],
)
def test_ring_budget(n, search, reference_ms, phi, cut):
    """Exercise the exact DP solver and the factored specified-state search."""
    substrate = majority_ring_substrate(n)
    state = (1,) * n
    with config.override(**presets.iit4_2026, mip_search=search, parallel=False):
        sia = _timed(reference_ms, lambda: System(substrate, state).sia())
    assert sia.system_state.cause.state == sia.system_state.effect.state == state
    assert sia.partition.num_connections_cut() == cut
    assert sia.phi == pytest.approx(phi, abs=1e-13)
    assert sia.normalized_phi == pytest.approx(phi / cut, abs=1e-13)
    if search == "UPPER_BOUND":
        assert sia.specified_state_certified is True


def test_macro_pair_budget():
    cause, effect = _timed(12, scale_case("macro_pairs"))
    assert cause == effect
    assert cause.n_units == 8
    # Average the two logistic probabilities' product over the three
    # OFF preimages and the one ON preimage of each adjacent pair.
    local = np.array(
        [
            [
                [0.1115200249115253, 0.1599099500083553],
                [0.875508049460558, 0.910799440040286],
            ],
            [
                [0.1599099500083553, 0.2249053957923929],
                [0.910799440040286, 0.9475134129135959],
            ],
        ]
    )
    for i in range(8):
        axes = ((i - 1) % 8, i, (i + 1) % 8)
        on = np.moveaxis(cause.factor(i)[..., 1], axes, (-3, -2, -1))
        np.testing.assert_allclose(
            on, np.broadcast_to(local, (2,) * 8), rtol=0, atol=1e-14
        )


def test_unused_macro_background_budget():
    """A pair drives twenty sites but receives no inputs from them."""
    from pyphi import Substrate
    from pyphi.macro import MacroUnit
    from pyphi.macro.tpm import macro_tpms

    n = 22

    def compute():
        p = np.array([[0.75, 0.25], [0.25, 0.75]])
        q = np.array([[0.875, 0.125], [0.125, 0.875]])
        sub = Substrate.from_factors(
            [p, q, *([p] * (n - 2))],
            parents=[(1,), (0,), *((i - 1,) for i in range(2, n))],
        )
        gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
        return macro_tpms(sub, (gate,), ((0,) * n,))

    with config.override(**presets.iit4_2026):
        cause, effect = _timed(5, compute)
    # OFF gives three equiprobable inputs with probabilities 1, 7 and
    # 3 over 32 of next AND=1. ON has the single preimage 11.
    for tpm in (cause, effect):
        np.testing.assert_allclose(
            tpm.factors[0][:, 1], [11 / 96, 21 / 32], atol=5e-16, rtol=0
        )


def test_correlated_macro_background_budget():
    """Time two distant inputs constrained by nineteen observed XORs."""
    from pyphi import Substrate
    from pyphi.macro import MacroUnit
    from pyphi.macro.tpm import macro_tpms

    n = 22

    def compute():
        p = np.array([[0.75, 0.25], [0.25, 0.75]])
        q = np.array([[0.875, 0.125], [0.125, 0.875]])
        xor = np.eye(2)[[[0, 1], [1, 0]]]
        sub = Substrate.from_factors(
            [p, q, *([xor] * (n - 3)), np.array([0.5, 0.5])],
            parents=[(n - 1,), (2,), *((i + 1, i) for i in range(2, n - 1)), ()],
        )
        gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
        return macro_tpms(sub, (gate,), ((0,) * n,))

    with config.override(**presets.iit4_2026):
        cause, effect = _timed(8, compute)
    # Both ends must agree. The all-OFF and all-ON pasts have odds
    # 21:1 and give AND probabilities 1/32 and 21/32 respectively.
    np.testing.assert_allclose(cause.factor(0)[:, 1], 21 / 352, rtol=0, atol=5e-16)
    np.testing.assert_allclose(effect.factor(0)[:, 1], 1 / 32, rtol=0, atol=5e-16)


def test_temporal_majority_budget():
    """Three readings of a five-site majority on a noisy six-site copy ring."""
    from pyphi import Substrate
    from pyphi.macro import MacroUnit
    from pyphi.macro.tpm import macro_tpms

    # Site i copies i-1 with probability 3/4. Site 5 is background.
    inputs = (np.arange(64)[:, None] >> np.array([5, 0, 1, 2, 3, 4])) & 1
    history = ((0,) * 6, (0,) * 6, (1,) * 6)

    def compute():
        sub = Substrate(0.25 + inputs * 0.5)
        majority = tuple(int(x.bit_count() >= 3) for x in range(32))
        child = MacroUnit(tuple(range(5)), 1, majority)
        unit = MacroUnit((child,), 3, (0, 1, 0, 0, 1, 0, 1, 1))
        return macro_tpms(sub, (unit,), history)

    with config.override(**presets.iit4_2026):
        cause, effect = _timed(6, compute)
    # Integer path sums. The background has cause weights (3/4, 1/4)
    # and effect weights (0, 1). Each formal preimage has 2**14 words.
    on = np.array([[1083607, 1149289], [1172086, 1230346]]) / 2**21
    actual = np.stack([cause.factors[0], effect.factors[0]])
    np.testing.assert_array_equal(actual, np.stack([1 - on, on], axis=-1))


def test_compact_scope_budget():
    distinctions = _timed(346, scale_case("compact_scope"))
    assert [
        (d.mechanism, d.cause.purview, d.effect.purview, d.phi) for d in distinctions
    ] == [((i,), ((i - 1) % 64,), ((i + 1) % 64,), 1.0) for i in range(64)]


def test_near_tie_budget():
    sia = _timed(12, scale_case("near_tie"))
    assert sia.system_state.cause.state == sia.system_state.effect.state == (1,) * 5
    # The 1,061 directed cuts give 65 distinct (product, weight) pairs.
    # Ten cuts each at weights 6 and 12 attain the same minimum. The
    # 12-link cuts win on raw φ. The next product has a positive gap.
    assert sia.partition.num_connections_cut() == 12
    assert sia.partition_margin == 0.0
    assert sia.runner_up.gap == pytest.approx(3.336902609334857e-18, rel=1e-13, abs=0)
    assert sia.phi == pytest.approx(5.769371133357109e-13, rel=1e-13, abs=0)


def test_composition_budget():
    resolved, score = _timed(25, scale_case("composition"))
    assert resolved.resolution_method == "exact"
    assert score == pytest.approx(1796.7487222862676, rel=1e-13)
    # Three final pairs tie at the maximum. Only the first is canonical.
    whole = next(d for d in resolved if len(d.mechanism) == 5)
    assert (whole.cause.purview, whole.effect.purview) == ((0, 1, 3), (0, 1, 2, 4))


def test_sparse_estimate_budget():
    ring = noisy_ring(12, seed=0)
    with config.override(**presets.iit4_2026, parallel=False):
        estimate = _timed(0.2, lambda: estimate_analysis(ring))
    assert estimate.walk_capped
    assert estimate.purview_evaluations == 170


def test_scoped_estimate_budget():
    ring = majority_ring_substrate(100, beta=0.0)
    scope = CESScope.up_to_order(3)
    with config.override(**presets.iit4_2026, mip_search="UPPER_BOUND", parallel=False):
        estimate = _timed(
            427, lambda: estimate_analysis(ring, compute="full", scope=scope)
        )
    assert not estimate.walk_capped
    assert estimate.purview_evaluations == 27_000
    assert estimate.specified_state_evaluations == 6_204


@pytest.mark.parametrize(
    "generate,args,reference_ms,expected",
    [
        (directed_set_partitions, (tuple(range(6)),), 154, 7_896),
        (all_joint_partitions, (tuple(range(6)), tuple(range(4))), 159, 40_341),
        (all_joint_partitions, (tuple(range(11)), (0,)), 21.5, 2_047),
    ],
    ids=["directed", "joint", "single-purview-unit"],
)
def test_generator_budget(generate, args, reference_ms, expected):
    with config.override(**presets.iit4_2026, parallel=False):
        count = _timed(reference_ms, lambda: sum(1 for _ in generate(*args)))
    assert count == expected


def _dense_parity_case():
    from pyphi import Substrate
    from pyphi.utils import powerset

    n = 9
    units = tuple(range(n))
    purviews = tuple(powerset(units, nonempty=True))
    odd = np.array([i.bit_count() % 2 for i in range(1 << n)])[:, None]
    even_on = np.arange(1, 2 * n, 2) / 32
    return units, purviews, even_on, Substrate(np.where(odd, 1 - even_on, even_on))


def test_dense_effect_budget():
    """All inputs shared, with a padded product over the 32 MiB slice limit."""
    from pyphi.formalism.iit4 import _effect_purviews

    units, purviews, even_on, substrate = _dense_parity_case()

    def compute():
        system = System(substrate, (0,) * len(units))
        pair = _effect_purviews.by_purview(system, units, purviews)
        return [pair(p) for p in purviews]

    with config.override(**presets.iit4_2026, parallel=False):
        results = _timed(133, compute)

    # All OFF has even parity. Half the inputs have odd parity and
    # complement every output. These dyadic products are exact in float64.
    assert len(results) == 511
    for p, (rep, ue) in zip(purviews, results, strict=True):
        states = np.indices((2,) * len(p)).reshape(len(p), -1).T
        on = even_on[list(p)]
        expected = np.where(states, on, 1 - on).prod(axis=1)
        np.testing.assert_array_equal(rep.ravel(), expected)
        np.testing.assert_array_equal(ue.ravel(), (expected + expected[::-1]) / 2)


def test_dense_cause_budget():
    """An omitted parity input makes every unit fair independently."""
    from pyphi.formalism.iit4 import _cause_purviews

    units, purviews, even_on, substrate = _dense_parity_case()
    n = len(units)

    def compute():
        system = System(substrate, (1,) * n)
        forward = _cause_purviews.by_purview(system, units, purviews)
        assert forward is not None
        return [forward(p) for p in purviews]

    with config.override(**presets.iit4_2026, parallel=False):
        results = _timed(21.7, compute)

    # All units are ON. For the full purview only the input parity
    # matters. These products have at most 5 * 9 significant bits.
    parity = np.indices((2,) * n).sum(axis=0) % 2
    full = np.where(parity, (1 - even_on).prod(), even_on.prod()).ravel()
    assert len(results) == 511
    for p, fwd in zip(purviews, results, strict=True):
        expected = full if p == units else np.full(1 << len(p), 0.5**n)
        np.testing.assert_array_equal(fwd.ravel(), expected)


def test_three_target_budget():
    """Keep the minimum and all eight runners-up among 4,423,976,379 cuts."""
    from pyphi import Direction
    from pyphi.formalism.iit4 import _few_targets_mip
    from pyphi.formalism.iit4 import _kernels

    # At all ON, each target needs every input of the same parity.
    # Losing a required input halves that target's likelihood.
    even, odd = 0x5555, 0xAAAA
    required = np.array([even, odd, even])
    lost = np.bitwise_count(required[:, None] & ~np.arange(1 << 16))
    values = _kernels.MechanismFactors(np.exp2(-lost.astype(float)), 1.0, 1.0, None)

    def compute():
        return _few_targets_mip.candidates(values, Direction.EFFECT, 1e-13)

    with config.override(**presets.iit4_2026, parallel=False, precision=13):
        result = _timed(30.6, compute)

    # The unique optimum cuts 24 unused links. Dropping one odd input
    # raises the normalized loss to 1/25. Two losses cost at least 2/48.
    expected = {(even, odd, even)}
    expected.update((even, odd ^ (1 << i), even) for i in range(1, 16, 2))
    assert result is not None and result.complete
    assert set(map(tuple, result.shared.tolist())) == expected
    scores = values.signed_phi(result.shared)
    assert scores is not None
    np.testing.assert_array_equal(np.sort(scores), [0] + [1] * 8)


def test_relation_queries_budget():
    """Every subset shares one atom and contributes exactly one bit."""
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.relations import AnalyticalRelations
    from test.relations.oracle import make_distinctions
    from test.relations.oracle import mechanisms

    n = 512
    names = mechanisms(n, n_units=10)

    def queries():
        ds = ResolvedDistinctions(source)
        relations = AnalyticalRelations(ds)
        ces = CauseEffectStructure(None, ds, relations)
        return ces.distinction_importance(), relations.sum_phi_by_distinction()

    with config.override(**presets.iit4_2026, parallel=False):
        source = make_distinctions([(m, 1.0, {0: 1}, {0: 1}) for m in names], n_units=10)
        ranking, incident = _timed(15, queries)

    # Symmetry splits every nonempty subset equally in aggregate.
    expected = 1.0 + ((1 << n) - 1) / n
    assert [(d.mechanism, v) for d, v in ranking] == [
        (m, expected) for m in sorted(names)
    ]
    assert incident == (float(1 << (n - 1)),) * n


@pytest.mark.parametrize(
    "positions,reference_ms",
    [(range(8), 1.2), (range(8, 16), 6.7), (range(1, 16, 2), 5.6)],
)
def test_driver_family_last_partition_budget(positions, reference_ms):
    """The routine last-partition probe must also be cheap with late pins."""

    def compute():
        components = tuple(((i,), (j,)) for i, j in enumerate(positions))
        family = ComponentPreservingFamily(tuple(range(8)), tuple(range(16)), components)
        return family.rank(family[-1])

    assert _timed(reference_ms, compute) == 4_538_436_782
