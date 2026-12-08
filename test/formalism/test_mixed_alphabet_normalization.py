"""Normalization of φ over units that do not all have two states.

The minimum partition is selected by φ relative to the maximum φ the
partition could have over all TPMs (Albantakis et al. 2023, Eq. 23 for
systems and Eq. 43 for mechanisms). Over binary units that maximum is the
number of connections the partition severs. A severed connection whose
earlier unit has k states can carry log₂ k bits, so in general the maximum is
the sum of log₂ k over the severed connections, k being the number of states
of the unit at the earlier end: the source unit of a system partition, the
mechanism unit for an effect, the purview unit for a cause.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import examples
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.exceptions import StateUnreachableError
from pyphi.formalism import iit4
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import TotalCut
from pyphi.partition import mechanism_partitions
from pyphi.partition import system_partitions
from test.conftest import IIT_4_CONFIG

TOL = 1e-12


def random_substrate(alphabet: tuple[int, ...], seed: int) -> Substrate:
    """A substrate with strictly positive random transition probabilities."""
    rng = np.random.default_rng(seed)
    factors = []
    for k in alphabet:
        factor = rng.uniform(0.05, 1.0, size=(*alphabet, k))
        factors.append(factor / factor.sum(axis=-1, keepdims=True))
    return Substrate(marginals=factors)


def nonempty_subsets(units):
    for size in range(1, len(units) + 1):
        yield from itertools.combinations(units, size)


# The maximum possible φ of a partition
# -----------------------------------------------------------------------------


class TestMaxPossiblePhi:
    def test_binary_is_the_number_of_severed_connections(self) -> None:
        for partition in system_partitions((0, 1, 2)):
            count = partition.num_connections_cut()
            assert partition.max_possible_phi() == count
            binary = partition.max_possible_phi((2, 2, 2))
            assert binary == count
            assert isinstance(binary, int)

    def test_binary_mechanism_partitions(self) -> None:
        for direction in Direction.both():
            for partition in mechanism_partitions((0, 1), (0, 1, 2)):
                count = partition.num_connections_cut()
                assert partition.max_possible_phi() == count
                binary = partition.max_possible_phi((2, 2, 2), direction)
                assert binary == count
                assert isinstance(binary, int)

    @pytest.mark.parametrize("k", [3, 4, 5])
    def test_uniform_alphabet_scales_the_count_by_log2_k(self, k: int) -> None:
        sizes = (k, k, k)
        for partition in system_partitions((0, 1, 2)):
            assert partition.max_possible_phi(sizes) == pytest.approx(
                math.log2(k) * partition.num_connections_cut(), rel=1e-15
            )
        for direction in Direction.both():
            for partition in mechanism_partitions((0, 2), (0, 1)):
                assert partition.max_possible_phi(sizes, direction) == pytest.approx(
                    math.log2(k) * partition.num_connections_cut(), rel=1e-15
                )

    def test_system_partition_weights_each_connection_by_its_source(self) -> None:
        sizes = (2, 3, 4)
        for partition in system_partitions((0, 1, 2)):
            expected = math.fsum(
                math.log2(sizes[source]) for source, _ in partition.removed_edges()
            )
            assert partition.max_possible_phi(sizes) == pytest.approx(
                expected, rel=1e-15
            )

    def test_total_cut_severs_every_connection(self) -> None:
        sizes = (2, 3, 4)
        cut = TotalCut((0, 1, 2))
        # Each unit sends a connection to all three units.
        assert cut.max_possible_phi(sizes) == pytest.approx(
            3 * (1 + math.log2(3) + 2), rel=1e-15
        )
        assert cut.max_possible_phi() == 9

    def test_mechanism_partition_uses_the_earlier_unit(self) -> None:
        sizes = (2, 3, 4)
        mechanism, purview = (0,), (1, 2)
        (complete,) = [
            partition
            for partition in mechanism_partitions(mechanism, purview)
            if partition.num_connections_cut() == len(mechanism) * len(purview)
        ]
        # Effect: both severed connections leave the mechanism unit (k = 2).
        assert complete.max_possible_phi(sizes, Direction.EFFECT) == 2
        # Cause: they leave the purview units (k = 3 and k = 4).
        assert complete.max_possible_phi(sizes, Direction.CAUSE) == pytest.approx(
            math.log2(3) + 2, rel=1e-15
        )

    def test_mechanism_partition_needs_a_direction(self) -> None:
        partition = next(iter(mechanism_partitions((0,), (1,))))
        with pytest.raises(ValueError, match="direction"):
            partition.max_possible_phi((2, 3))

    def test_edge_cut_normalization_factor(self) -> None:
        sizes = (2, 3, 4)
        for partition in system_partitions((0, 1, 2)):
            assert isinstance(partition, DirectedSetPartition)
            # Without alphabet sizes: one over the number of connections.
            assert partition.normalization_factor() == (
                1 / partition.num_connections_cut()
            )
            assert partition.normalization_factor(sizes) == pytest.approx(
                1 / partition.max_possible_phi(sizes), rel=1e-15
            )


# Binary systems are unchanged
# -----------------------------------------------------------------------------


BINARY_EXAMPLES = [examples.basic_system, examples.xor_system, examples.grid3_system]


@pytest.mark.parametrize("build", BINARY_EXAMPLES)
def test_binary_system_takes_the_connection_count_path(build) -> None:
    with IIT_4_CONFIG:
        system = build()
        # ``None`` selects the binary rule, which counts severed connections.
        assert iit4._alphabet_sizes_unless_binary(system) is None
        sia = system.sia()
        if sia.partition is not None and float(sia.phi) > 0:
            count = sia.partition.num_connections_cut()
            assert iit4.normalization_factor(sia.partition) == 1 / count
            assert float(sia.normalized_phi) == float(sia.phi) * (1 / count)


@pytest.mark.parametrize("build", BINARY_EXAMPLES)
def test_binary_mechanism_normalized_phi_divides_by_the_connection_count(build) -> None:
    with IIT_4_CONFIG:
        system = build()
        units = system.node_indices
        for direction in Direction.both():
            for mechanism in nonempty_subsets(units):
                for purview in nonempty_subsets(units):
                    mip = system.find_mip(direction, mechanism, purview)
                    if mip.partition is None or mip.signed_normalized_phi is None:
                        continue
                    count = mip.partition.num_connections_cut()
                    expected = float(mip.signed_phi) * (1 / count if count else 1)
                    # Bit for bit: the binary path is the count rule itself.
                    assert mip.signed_normalized_phi == expected


# Uniform alphabets: a constant factor
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(("k", "seed"), [(3, 0), (3, 1), (4, 2)])
def test_uniform_alphabet_keeps_the_mechanism_mip_and_rescales(
    k: int, seed: int
) -> None:
    alphabet = (k, k)
    with IIT_4_CONFIG:
        system = System(random_substrate(alphabet, seed), (0, 0))
        for direction in Direction.both():
            for mechanism in nonempty_subsets((0, 1)):
                for purview in nonempty_subsets((0, 1)):
                    mip = system.find_mip(direction, mechanism, purview)
                    if mip.partition is None:
                        continue
                    count = mip.partition.num_connections_cut()
                    assert mip.signed_normalized_phi == pytest.approx(
                        float(mip.signed_phi) / (math.log2(k) * count), rel=1e-13
                    )
                    # The same partition minimizes φ per severed connection,
                    # the rule for binary units.
                    by_count = min(
                        float(
                            system.evaluate_partition(
                                direction,
                                mechanism,
                                purview,
                                partition,
                                state=mip.specified_state,
                            ).phi
                        )
                        / partition.num_connections_cut()
                        for partition in mechanism_partitions(mechanism, purview)
                    )
                    assert float(mip.phi) / count == pytest.approx(by_count, abs=TOL)


@pytest.mark.parametrize(("k", "seed"), [(3, 0), (4, 2)])
def test_uniform_alphabet_system_normalization(k: int, seed: int) -> None:
    alphabet = (k, k)
    with IIT_4_CONFIG, config.override(shortcircuit_sia=False):
        sia = System(random_substrate(alphabet, seed), (0, 0)).sia()
        count = sia.partition.num_connections_cut()
        assert float(sia.signed_normalized_phi) == pytest.approx(
            float(sia.signed_phi) / (math.log2(k) * count), rel=1e-13
        )


# Mixed alphabets: φ never exceeds the maximum, and the maximum is attained
# -----------------------------------------------------------------------------

MIXED_CASES = [
    ((2, 3), 0),
    ((3, 2), 1),
    ((2, 4), 2),
    ((3, 4), 3),
    ((2, 3, 2), 4),
    ((3, 2, 2), 5),
    ((2, 2, 3), 6),
]


@pytest.mark.parametrize(("alphabet", "seed"), MIXED_CASES)
def test_mechanism_phi_is_at_most_the_maximum_for_every_partition(
    alphabet: tuple[int, ...], seed: int
) -> None:
    """Exhaustive over states, directions, mechanisms, purviews and
    partitions of a random substrate."""
    substrate = random_substrate(alphabet, seed)
    units = tuple(range(len(alphabet)))
    checked = 0
    largest_ratio = 0.0
    with IIT_4_CONFIG:
        for state in itertools.product(*(range(k) for k in alphabet)):
            try:
                system = System(substrate, state)
            except StateUnreachableError:
                continue
            for direction in Direction.both():
                for mechanism in nonempty_subsets(units):
                    for purview in nonempty_subsets(units):
                        specified = system.find_mip(
                            direction, mechanism, purview
                        ).specified_state
                        if specified is None:
                            continue
                        for partition in mechanism_partitions(mechanism, purview):
                            analysis = system.evaluate_partition(
                                direction,
                                mechanism,
                                purview,
                                partition,
                                state=specified,
                            )
                            maximum = partition.max_possible_phi(alphabet, direction)
                            phi = float(analysis.phi)
                            assert phi <= maximum + TOL
                            if maximum:
                                largest_ratio = max(largest_ratio, phi / maximum)
                                assert analysis.normalized_phi == pytest.approx(
                                    phi / maximum, abs=TOL
                                )
                                assert analysis.normalized_phi <= 1 + TOL
                            checked += 1
    assert checked > 100
    assert 0 < largest_ratio <= 1 + TOL


@pytest.mark.parametrize(("alphabet", "seed"), MIXED_CASES)
def test_system_phi_is_at_most_the_maximum_for_every_partition(
    alphabet: tuple[int, ...], seed: int
) -> None:
    substrate = random_substrate(alphabet, seed)
    units = tuple(range(len(alphabet)))
    checked = 0
    with IIT_4_CONFIG, config.override(shortcircuit_sia=False):
        from pyphi.measures.distribution import resolve_mechanism_measure
        from pyphi.measures.distribution import resolve_system_measure

        system_measure = resolve_system_measure(config.formalism.iit.system_phi_measure)
        specification_measure = resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        )
        for state in itertools.product(*(range(k) for k in alphabet)):
            try:
                system = System(substrate, state)
            except StateUnreachableError:
                continue
            system_state = iit4.system_intrinsic_specification(
                system, specification_measure=specification_measure
            )
            values = []
            for partition in system_partitions(units):
                analysis = iit4.evaluate_partition(
                    partition, system, system_state, system_measure=system_measure
                )
                maximum = partition.max_possible_phi(alphabet)
                assert float(analysis.phi) <= maximum + TOL
                assert float(analysis.normalized_phi) == pytest.approx(
                    float(analysis.phi) / maximum, abs=TOL
                )
                assert float(analysis.normalized_phi) <= 1 + TOL
                values.append(float(analysis.normalized_phi))
                checked += 1
            # The reported minimum partition minimizes the normalized value.
            sia = system.sia()
            if sia.partition is not None:
                assert float(sia.normalized_phi) == pytest.approx(min(values), abs=TOL)
    assert checked > 10


@pytest.mark.parametrize(("alphabet", "seed"), MIXED_CASES[:4])
def test_mechanism_mip_minimizes_phi_relative_to_the_maximum(
    alphabet: tuple[int, ...], seed: int
) -> None:
    system_state = tuple(0 for _ in alphabet)
    units = tuple(range(len(alphabet)))
    with IIT_4_CONFIG:
        system = System(random_substrate(alphabet, seed), system_state)
        for direction in Direction.both():
            for mechanism in nonempty_subsets(units):
                for purview in nonempty_subsets(units):
                    mip = system.find_mip(direction, mechanism, purview)
                    if mip.partition is None:
                        continue
                    normalized = [
                        system.evaluate_partition(
                            direction,
                            mechanism,
                            purview,
                            partition,
                            state=mip.specified_state,
                        ).normalized_phi
                        for partition in mechanism_partitions(mechanism, purview)
                    ]
                    assert mip.normalized_phi == pytest.approx(min(normalized), abs=TOL)


def _ternary_drives_binary() -> Substrate:
    """Unit A has three states and keeps its state; unit B has two states and
    is ON exactly when A was in state 0."""
    factor_a = np.zeros((3, 2, 3))
    factor_b = np.zeros((3, 2, 2))
    for a, b in itertools.product(range(3), range(2)):
        factor_a[a, b, a] = 1.0
        factor_b[a, b, 1 if a == 0 else 0] = 1.0
    return Substrate(marginals=[factor_a, factor_b])


class TestTheMaximumIsAttained:
    """A ternary unit that fully determines a binary one. The connection
    A → B carries log₂ 3 bits in both directions, which is the maximum for
    the earlier unit A and exceeds one bit, the number of states of the later
    unit B would allow."""

    def test_effect(self) -> None:
        with IIT_4_CONFIG:
            system = System(_ternary_drives_binary(), (0, 1))
            mip = system.find_mip(Direction.EFFECT, (0,), (1,))
        assert float(mip.phi) == pytest.approx(math.log2(3), abs=TOL)
        assert mip.partition.max_possible_phi((3, 2), Direction.EFFECT) == (
            pytest.approx(math.log2(3))
        )
        assert mip.normalized_phi == pytest.approx(1.0, abs=TOL)

    def test_cause(self) -> None:
        with IIT_4_CONFIG:
            system = System(_ternary_drives_binary(), (0, 1))
            mip = system.find_mip(Direction.CAUSE, (1,), (0,))
        assert float(mip.phi) == pytest.approx(math.log2(3), abs=TOL)
        assert mip.partition.max_possible_phi((3, 2), Direction.CAUSE) == (
            pytest.approx(math.log2(3))
        )
        assert mip.normalized_phi == pytest.approx(1.0, abs=TOL)

    def test_counting_connections_would_give_more_than_one(self) -> None:
        # One severed connection: the count rule would report a normalized φ
        # of log₂ 3 > 1 for a partition at its maximum.
        with IIT_4_CONFIG:
            system = System(_ternary_drives_binary(), (0, 1))
            mip = system.find_mip(Direction.EFFECT, (0,), (1,))
        assert mip.partition.num_connections_cut() == 1
        assert float(mip.phi) / mip.partition.num_connections_cut() > 1


def test_no_normalization_leaves_phi_unscaled_over_mixed_alphabets() -> None:
    with IIT_4_CONFIG, config.override(distinction_phi_normalization="NONE"):
        system = System(random_substrate((2, 3), 0), (0, 0))
        for direction in Direction.both():
            mip = system.find_mip(direction, (0, 1), (0, 1))
            assert mip.signed_normalized_phi == float(mip.signed_phi)


def test_presets_give_the_same_mechanism_normalization() -> None:
    values = []
    for preset in (presets.iit4_2023, presets.iit4_2026):
        with config.override(**preset, progress_bars=False):
            system = System(random_substrate((2, 3), 0), (0, 0))
            mip = system.find_mip(Direction.CAUSE, (0, 1), (0, 1))
            values.append((mip.normalized_phi, mip.partition))
    assert values[0] == values[1]
