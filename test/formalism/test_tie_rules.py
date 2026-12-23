"""Rules that select a minimum information partition among candidates.

Three rules are pinned here.

IIT 4.0 compares signed normalized scores before the lexicographic
fallback. When cuts of different weights still tie at a negative score,
the unit order can determine the raw signed value.

IIT 3.0: the minimum information partition is the one whose Φ is smallest in
absolute value. Φ can be negative when ``ces_measure`` is a signed
difference; the reported Φ keeps its sign and a negative Φ is falsy.

Actual causation: the minimum information partition minimizes the signed α.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import examples
from pyphi import resolve_ties
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf.formalism import IITConfig
from pyphi.formalism import iit3
from test import example_substrates as es
from test.conftest import IIT_4_CONFIG

NEW_DEFAULT = (
    "NORMALIZED_PHI",
    "SIGNED_NORMALIZED_PHI",
    "NEGATIVE_PHI",
    "PARTITION_LEX",
)
WITHOUT_SIGNED_LEVEL = ("NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX")


# IIT 4.0: the signed normalized φ level
# -----------------------------------------------------------------------------


class TestSiaTieResolutionDefault:
    def test_field_default(self) -> None:
        assert IITConfig().sia_tie_resolution == NEW_DEFAULT

    @pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
    def test_iit4_presets_pin_the_default(self, preset: str) -> None:
        with config.override(**getattr(presets, preset)):
            assert tuple(config.formalism.iit.sia_tie_resolution) == NEW_DEFAULT

    def test_iit3_preset_does_not_use_the_signed_level(self) -> None:
        with config.override(**presets.iit3):
            strategy = tuple(config.formalism.iit.sia_tie_resolution)
        assert "SIGNED_NORMALIZED_PHI" not in strategy

    def test_strategy_is_registered(self) -> None:
        assert (
            "SIGNED_NORMALIZED_PHI" in resolve_ties.phi_object_tie_resolution_strategies
        )

    def test_signed_level_comes_right_after_normalized_phi(self) -> None:
        index = NEW_DEFAULT.index("NORMALIZED_PHI")
        assert NEW_DEFAULT[index + 1] == "SIGNED_NORMALIZED_PHI"


@dataclass(frozen=True)
class _Analysis:
    normalized_phi: float
    signed_normalized_phi: float | None
    phi: float
    key: bytes

    @property
    def partition(self):
        return self

    def lex_key(self) -> bytes:
        return self.key


class TestSignedNormalizedPhiStrategy:
    def test_separates_partitions_tied_at_a_clamped_zero(self) -> None:
        # Both clamp to zero. The lexicographic fallback would pick ``a``;
        # the value before the clamp picks ``b``.
        a = _Analysis(0.0, -0.1, 0.0, b"\x01")
        b = _Analysis(0.0, -0.3, 0.0, b"\x02")
        for candidates in ([a, b], [b, a]):
            assert list(resolve_ties.sias(candidates, strategy=list(NEW_DEFAULT))) == [b]
            assert list(
                resolve_ties.sias(candidates, strategy=list(WITHOUT_SIGNED_LEVEL))
            ) == [a]

    def test_does_not_separate_partitions_with_positive_normalized_phi(self) -> None:
        # With a positive clamped value the signed value is the same number,
        # so the level decides nothing and the later levels do.
        a = _Analysis(0.2, 0.2, 0.4, b"\x02")
        b = _Analysis(0.2, 0.2, 0.6, b"\x01")
        for candidates in ([a, b], [b, a]):
            assert list(resolve_ties.sias(candidates, strategy=list(NEW_DEFAULT))) == [b]
            assert list(
                resolve_ties.sias(candidates, strategy=list(WITHOUT_SIGNED_LEVEL))
            ) == [b]

    def test_distinct_signed_values_precede_lexical_order(self) -> None:
        a = _Analysis(0.0, -0.1, 0.0, b"\x02")
        b = _Analysis(0.0, -0.1 + 3e-16, 0.0, b"\x01")
        for candidates in ([a, b], [b, a]):
            with IIT_4_CONFIG:
                assert list(
                    resolve_ties.sias(candidates, strategy=list(NEW_DEFAULT))
                ) == [a]

    def test_missing_signed_value_falls_back_to_normalized_phi(self) -> None:
        a = _Analysis(0.25, None, 0.5, b"\x01")
        key = resolve_ties.phi_object_tie_resolution_strategies["SIGNED_NORMALIZED_PHI"]
        assert key(a) == a.normalized_phi


def _random_system(seed: int, n: int = 3) -> System:
    rng = np.random.default_rng(seed)
    return System(Substrate(rng.random((2,) * n + (n,))), (0,) * n)


def _mip_values_over_relabelings(seed: int, strategy: tuple[str, ...]) -> list[tuple]:
    values = []
    with config.override(
        **presets.iit4_2023,
        progress_bars=False,
        shortcircuit_sia=False,
        sia_tie_resolution=strategy,
    ):
        system = _random_system(seed)
        for perm in itertools.permutations(range(3)):
            sia = es.permuted_system(system, perm).sia()
            values.append(
                (float(sia.phi), float(sia.signed_phi), float(sia.signed_normalized_phi))
            )
    return values


# Seeded random three-unit systems with φₛ = 0 in which several partitions
# clamp to zero with different values before the clamp.
REDUCIBLE_SEEDS = [13, 35, 45, 56]
# Seeded random three-unit systems with φₛ > 0 under both IIT 4.0 formalisms.
IRREDUCIBLE_SEEDS = [0, 2, 4, 9, 12, 20]


@pytest.mark.parametrize("seed", REDUCIBLE_SEEDS)
def test_signed_level_stabilizes_the_score_on_reducible_examples(seed: int) -> None:
    values = _mip_values_over_relabelings(seed, NEW_DEFAULT)
    assert all(phi == 0.0 for phi, _, _ in values)
    signed = [v[1] for v in values]
    signed_normalized = [v[2] for v in values]
    assert max(signed) - min(signed) <= 1e-13
    assert max(signed_normalized) - min(signed_normalized) <= 1e-13
    assert max(signed_normalized) < 0

    # Compare the same six orders without the signed level.
    control = [v[2] for v in _mip_values_over_relabelings(seed, WITHOUT_SIGNED_LEVEL)]
    assert max(control) - min(control) > 1e-3
    for selected, other in zip(signed_normalized, control, strict=True):
        assert selected <= other + 1e-13


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_equal_signed_normalized_scores_can_have_different_raw_values(preset: str):
    # For 000, exactly two cuts of weight w give partitioned probability
    # (3/4)^3 (17/16)^w. All other cuts give less for their weight.
    numerators = np.array(
        [
            [128, 128, 128],
            [384, 128, 128],
            [128, 384, 80],
            [384, 384, 176],
            [144, 29, 384],
            [384, 29, 384],
            [16, 384, 384],
            [384, 384, 384],
        ]
    )
    signed_per_link = (3 / 4) ** 3 * np.log2(16 / 17)
    with config.override(
        **getattr(presets, preset),
        shortcircuit_sia=False,
        sia_tie_resolution=NEW_DEFAULT,
    ):
        system = System(Substrate(numerators / 512), (0, 0, 0))
        for order, weight in [((0, 1, 2), 4), ((1, 0, 2), 2)]:
            sia = es.permuted_system(system, order).sia()
            assert sia.phi == 0
            assert len(sia.partition.removed_edges()) == weight
            assert sia.signed_normalized_phi == pytest.approx(signed_per_link, abs=1e-13)
            assert sia.signed_phi == pytest.approx(weight * signed_per_link, abs=1e-13)


def _irreducible_cases() -> list:
    cases = []
    for preset in ("iit4_2023", "iit4_2026"):
        cases.extend(
            pytest.param(
                lambda seed=seed: _random_system(seed),
                preset,
                id=f"seed{seed}-{preset}",
            )
            for seed in IRREDUCIBLE_SEEDS
        )
        cases.append(pytest.param(examples.grid3_system, preset, id=f"grid3-{preset}"))
    # Deterministic systems: φₛ > 0 under the 2023 formalism only (their
    # intrinsic differentiation is zero, so the 2026 requirement gives 0).
    cases.append(pytest.param(examples.basic_system, "iit4_2023", id="basic-iit4_2023"))
    cases.append(pytest.param(examples.xor_system, "iit4_2023", id="xor-iit4_2023"))
    return cases


@pytest.mark.parametrize(("build", "preset"), _irreducible_cases())
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_signed_level_changes_nothing_when_phi_is_positive(
    build, preset: str, shortcircuit: bool
) -> None:
    results = []
    for strategy in (NEW_DEFAULT, WITHOUT_SIGNED_LEVEL):
        with config.override(
            **getattr(presets, preset),
            progress_bars=False,
            shortcircuit_sia=shortcircuit,
            sia_tie_resolution=strategy,
        ):
            results.append(build().sia())
    new, old = results
    assert float(old.phi) > 0, "the case must have positive φₛ"
    assert float(new.phi) == float(old.phi)
    assert float(new.normalized_phi) == float(old.normalized_phi)
    assert new.partition == old.partition


# IIT 3.0: the partition with the smallest |Φ|
# -----------------------------------------------------------------------------

IIT3_SIGNED = {**presets.iit3, "ces_measure": "SUM_SMALL_PHI", "progress_bars": False}

# State-by-node TPMs (rows are previous states, first unit least significant).
# Under SUM_SMALL_PHI the six partitions of the first system in state
# (0, 0, 0) have Φ = [-0.2, 0, 0.125, -0.05, 0, -0.175].
TPM_WITH_ZERO_AND_NEGATIVE = [
    [0, 1, 1],
    [0, 1, 1],
    [0, 0, 0],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
    [1, 1, 1],
    [0, 0, 0],
]
# The six partitions of the second system in state (1, 1, 1) have
# Φ = [0.6, 0.291666, -0.316667, -0.083334, 0.625, 0.208333]: none is zero,
# and the smallest in absolute value is negative.
TPM_WITH_NEGATIVE_MINIMUM = [
    [0, 1, 1],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 1, 1],
    [0, 0, 1],
    [1, 1, 1],
]


def _partition_orders(n: int) -> list[tuple[int, ...]]:
    """A few orders of ``n`` partitions: as listed, reversed, and each
    partition moved to the front. Every partition is evaluated first in one
    of them, which is what an order-dependent sweep is sensitive to."""
    identity = tuple(range(n))
    orders = [identity, identity[::-1]]
    orders += [(i, *(j for j in identity if j != i)) for i in range(1, n)]
    return orders


def _iit3_partition_values(tpm, state):
    system = System(Substrate(np.array(tpm, dtype=float)), state)
    ces = iit3._ces(system, progress=False)
    cuts = list(iit3.sia_partitions(system.unit_indices, system.unit_labels))
    values = [float(iit3.evaluate_partition(cut, system, ces).phi) for cut in cuts]
    return system, ces, cuts, values


def test_iit3_phi_does_not_depend_on_partition_order() -> None:
    with config.override(**IIT3_SIGNED):
        system, ces, cuts, values = _iit3_partition_values(
            TPM_WITH_ZERO_AND_NEGATIVE, (0, 0, 0)
        )
        np.testing.assert_allclose(
            values, [-0.2, 0.0, 0.125, -0.05, 0.0, -0.175], atol=1e-6
        )
        results = []
        for order in _partition_orders(len(cuts)):
            sia = iit3._sia_map_reduce(
                [cuts[i] for i in order], system, ces, progress=False
            )
            results.append(float(sia.phi))
        assert set(results) == {0.0}
        assert float(system.sia().phi) == 0.0
        assert not system.sia()


def test_iit3_mip_has_the_smallest_absolute_phi_and_keeps_its_sign() -> None:
    with config.override(**IIT3_SIGNED):
        system, ces, cuts, values = _iit3_partition_values(
            TPM_WITH_NEGATIVE_MINIMUM, (1, 1, 1)
        )
        assert all(abs(value) > 1e-6 for value in values)
        smallest = min(values, key=abs)
        assert smallest < 0
        # The signed minimum is a different partition.
        assert min(values) < smallest
        results = set()
        for order in _partition_orders(len(cuts)):
            sia = iit3._sia_map_reduce(
                [cuts[i] for i in order], system, ces, progress=False
            )
            results.add(float(sia.phi))
        assert results == {smallest}
        sia = system.sia()
        assert float(sia.phi) == pytest.approx(smallest)
        # A negative Φ means the partition does not lower the summed φ: the
        # system is reducible, so its analysis is falsy.
        assert not sia


def test_iit3_emd_results_are_unchanged_by_the_absolute_value_rule() -> None:
    # With a distance for ``ces_measure`` every Φ is non-negative, so the
    # smallest |Φ| is the smallest Φ.
    with config.override(**presets.iit3, progress_bars=False):
        system = examples.basic_system()
        ces = iit3._ces(system, progress=False)
        cuts = list(iit3.sia_partitions(system.unit_indices, system.unit_labels))
        values = [float(iit3.evaluate_partition(cut, system, ces).phi) for cut in cuts]
        assert min(values) >= 0
        assert float(system.sia().phi) == pytest.approx(min(values))


@dataclass(frozen=True)
class _Iit3Analysis:
    phi: float
    key: bytes

    @property
    def partition(self):
        return self

    @property
    def cut(self):
        return self

    def lex_key(self) -> bytes:
        return self.key


class TestIit3Sias:
    def test_keeps_only_the_smallest_absolute_phi(self) -> None:
        a = _Iit3Analysis(-0.2, b"\x01")
        b = _Iit3Analysis(0.125, b"\x02")
        c = _Iit3Analysis(-0.05, b"\x03")
        for order in itertools.permutations([a, b, c]):
            assert list(resolve_ties.iit3_sias(order, strategy="NONE")) == [c]

    def test_opposite_signs_of_equal_magnitude_are_tied(self) -> None:
        a = _Iit3Analysis(-0.05, b"\x01")
        b = _Iit3Analysis(0.05 + 3e-16, b"\x02")
        c = _Iit3Analysis(0.2, b"\x03")
        for order in itertools.permutations([a, b, c]):
            assert set(resolve_ties.iit3_sias(order, strategy="NONE")) == {a, b}

    def test_zero_wins_over_a_negative_value(self) -> None:
        a = _Iit3Analysis(-0.2, b"\x01")
        b = _Iit3Analysis(0.0, b"\x02")
        for order in ([a, b], [b, a]):
            assert list(resolve_ties.iit3_sias(order, strategy="NONE")) == [b]


# Truth value of results
# -----------------------------------------------------------------------------


class TestTruthValue:
    def test_iit3_analysis_with_negative_phi_is_falsy(self) -> None:
        from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

        with config.override(**IIT3_SIGNED):
            sia = System(
                Substrate(np.array(TPM_WITH_NEGATIVE_MINIMUM, dtype=float)), (1, 1, 1)
            ).sia()
        assert isinstance(sia, IIT3SystemIrreducibilityAnalysis)
        assert float(sia.phi) < 0
        assert bool(sia) is False

    def test_complex_follows_its_analysis(self) -> None:
        from types import SimpleNamespace

        from pyphi.models.complex import Complex

        for phi, expected in [
            (0.25, True),
            (0.0, False),
            (3e-16, False),
            (-0.25, False),
        ]:
            sia = SimpleNamespace(phi=phi)
            assert bool(Complex(sia, substrate=None)) is expected

    def test_positive_analyses_are_truthy(self) -> None:
        with config.override(**presets.iit4_2023, progress_bars=False):
            assert examples.basic_system().sia()
        with config.override(**presets.iit3, progress_bars=False):
            assert examples.basic_system().sia()


# Actual causation: the signed α
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _AcAnalysis:
    alpha: float
    key: bytes
    purview: tuple = (0,)

    @property
    def partition(self):
        return self

    def lex_key(self) -> bytes:
        return self.key


class TestAcPartitionTie:
    """The minimum information partition minimizes a signed difference:
    the cause or effect information without the partition minus the same
    with it (Albantakis et al. 2019, Section 2.4, the definition before
    Eqs. 15 and 16)."""

    @staticmethod
    def _resolve(analyses):
        context = resolve_ties.ResolutionContext(max_escalation_level="Determinism")
        return resolve_ties.resolve_ac_partition_tie(analyses, context=context)

    def test_negative_alpha_is_below_a_small_positive_one(self) -> None:
        negative = _AcAnalysis(-0.3, b"\x02")
        positive = _AcAnalysis(0.1, b"\x01")
        for order in ([negative, positive], [positive, negative]):
            assert self._resolve(order).resolved is negative

    def test_negative_alpha_is_below_zero(self) -> None:
        negative = _AcAnalysis(-0.2, b"\x02")
        zero = _AcAnalysis(0.0, b"\x01")
        for order in ([negative, zero], [zero, negative]):
            assert self._resolve(order).resolved is negative

    def test_opposite_signs_are_not_tied(self) -> None:
        # Equal in magnitude, so tied under an absolute-value key, where the
        # lexicographic level would then pick ``positive``.
        negative = _AcAnalysis(-0.2, b"\x02")
        positive = _AcAnalysis(0.2, b"\x01")
        for order in ([positive, negative], [negative, positive]):
            outcome = self._resolve(order)
            assert outcome.resolved is negative
            # Decided at the Integration level, not by the fallback.
            assert outcome.cascade_level == "Integration"

    def test_tie_at_the_signed_minimum_falls_to_the_lexicographic_level(self) -> None:
        first = _AcAnalysis(-0.2, b"\x01")
        second = _AcAnalysis(-0.2 + 3e-16, b"\x02")
        other = _AcAnalysis(0.1, b"\x00")
        for order in itertools.permutations([first, second, other]):
            outcome = self._resolve(list(order))
            assert outcome.resolved is first
            assert outcome.cascade_level == "Determinism"
            assert set(outcome.tied_set) == {first, second}
