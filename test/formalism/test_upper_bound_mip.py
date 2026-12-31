"""The faster search for the partition of a system, ``mip_search="UPPER_BOUND"``.

What it finds in small systems is compared with the minimum partition that the exact
search finds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyphi
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.dynamics import simulate
from pyphi.exceptions import ConfigurationError
from pyphi.formalism.iit4 import _upper_bound_mip
from pyphi.formalism.iit4 import evaluate_partition
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import TotalCut
from pyphi.partition import directed_set_partitions
from test.example_substrates import majority_ring_substrate
from test.example_substrates import noisy_copy_ring
from test.formalism.search_systems import first_state
from test.formalism.search_systems import random_substrate
from test.formalism.search_systems import settings


@pytest.fixture
def small_systems_too(monkeypatch):
    """Let the faster search apply to systems of any size."""
    monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 1)


def _search(substrate, state, preset="iit4_2023", *, early_stop=True, **options):
    """Return the results of the exact search and of the faster one."""
    results = []
    for method in ("EXACT", "UPPER_BOUND"):
        options["mip_search"] = method
        with config.override(**settings(preset, early_stop, **options)):
            results.append(System(substrate, state).sia())
    return results


class TestMipSearchConfig:
    def test_default_is_exact(self):
        assert config.mip_search == "EXACT"
        assert config.mip_search == "EXACT"

    @pytest.mark.parametrize("value", ["BOGUS", 123])
    def test_invalid_value_rejected(self, value):
        with (
            pytest.raises(ConfigurationError, match="mip_search"),
            config.override(mip_search=value),
        ):
            pass
        assert config.mip_search == "EXACT"

    def test_rejected_under_iit3_and_restores_state(self):
        with (
            pytest.raises(ConfigurationError, match=r"accepts \['EXACT'\]"),
            config.override(presets.iit3, mip_search="UPPER_BOUND"),
        ):
            pass
        assert config.mip_search == "EXACT"

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_presets_reset_mip_search_to_exact(self, preset):
        with config.override(mip_search="UPPER_BOUND"):
            assert config.mip_search == "UPPER_BOUND"
            with config.override(preset):
                assert config.mip_search == "EXACT"


# ---- when it applies ----


@pytest.mark.parametrize(("n_units", "used"), [(12, "EXACT"), (13, "UPPER_BOUND")])
def test_systems_of_up_to_12_units_are_searched_exactly(n_units, used):
    exact, found = _search(majority_ring_substrate(n_units), (1,) * n_units)
    assert exact.mip_search == "EXACT"
    assert found.mip_search == used
    assert found.phi == pytest.approx(exact.phi, rel=1e-12)
    assert found.partition_score == pytest.approx(exact.partition_score, rel=1e-12)
    assert ("the partition isn't certain" in str(found)) == (used == "UPPER_BOUND")
    assert ("UPPER_BOUND" in str(found.explain())) == (used == "UPPER_BOUND")


@pytest.mark.usefixtures("small_systems_too")
@pytest.mark.parametrize(
    "scheme", ["DIRECTED_BIPARTITION", "DIRECTED_BIPARTITION_CUT_ONE"]
)
def test_other_partition_schemes_are_searched_exactly(scheme):
    exact, found = _search(
        examples.iit4_2023_fig1a_substrate(), (0, 1, 1), system_partition_scheme=scheme
    )
    assert found.mip_search == "EXACT"
    assert found.partition == exact.partition
    assert found.partition_margin == exact.partition_margin > 0
    assert "UPPER_BOUND" not in str(found) + str(found.explain())


@pytest.mark.usefixtures("small_systems_too")
def test_mechanisms_are_searched_exactly():
    substrate, state = examples.iit4_2023_fig1a_substrate(), (0, 1, 1)
    with config.override(**settings("iit4_2026", True)):
        exact = pyphi.analyze(substrate, state)
        with config.override(mip_search="UPPER_BOUND"):
            found = pyphi.analyze(substrate, state)
    assert "UPPER_BOUND" in str(found.explain())
    assert found.big_phi == exact.big_phi
    for one, other in zip(found.distinctions, exact.distinctions, strict=True):
        assert one == other
        for side in ("cause", "effect"):
            mice, expected = getattr(one, side), getattr(other, side)
            assert mice.partition == expected.partition
            assert mice.partition_margin == expected.partition_margin
            assert mice.purview_margin == expected.purview_margin


@pytest.mark.usefixtures("small_systems_too")
def test_a_structure_doesnt_depend_on_the_search_for_the_system_partition():
    """Φ of some of the mechanisms is a lower bound with either search."""
    system, scope = examples.iit4_2023_fig1a_system(), pyphi.CESScope.up_to_order(2)
    for search in ("EXACT", "UPPER_BOUND"):
        with config.override(**settings("iit4_2026", True, mip_search=search)):
            found = system.ces(scope=scope)
        assert found.sia.mip_search == search
        assert found.big_phi_is_lower_bound


# ---- the partition that it finds ----


def _follower_substrate(seed, sizes, density):
    """Return units that tend to take the states of their inputs.

    The connections have random strengths. If all units are in the same state, the
    system is irreducible.
    """
    rng = np.random.default_rng(seed)
    n_units = len(sizes)
    parents, factors = [], []
    for unit, size in enumerate(sizes):
        inputs = [
            u
            for u in range(n_units)
            if u == (unit - 1) % n_units or rng.random() < density
        ]
        states = np.indices([sizes[u] for u in inputs])
        weights = np.zeros((*states.shape[1:], size))
        for own, strength in zip(states, rng.exponential(3, len(inputs)), strict=True):
            followed = np.minimum(own, size - 1)[..., None] == np.arange(size)
            weights += strength * followed
        table = np.exp(weights)
        parents.append(inputs)
        factors.append(table / table.sum(axis=-1, keepdims=True))
    return Substrate.from_factors(factors, parents)


def _sparse_substrate(seed, n_units, sizes=(2,)):
    """Return units with two or three inputs and some transitions that never happen."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice(sizes, n_units).tolist()
    parents, factors = [], []
    for unit, size in enumerate(sizes):
        others = rng.permutation(
            [u for u in range(n_units) if u != (unit - 1) % n_units]
        )
        inputs = [(unit - 1) % n_units, *others[: rng.integers(1, 3)].tolist()]
        shape = [sizes[u] for u in inputs]
        table = rng.dirichlet(np.full(size, 0.8), size=shape)
        table[table < 0.05] = 0
        parents.append(inputs)
        factors.append(table / table.sum(axis=-1, keepdims=True))
    return Substrate.from_factors(factors, parents)


def _later_state(substrate, seed):
    """Return a state in which the units can be, a few updates after the first one."""
    start = first_state(substrate)
    states = simulate(substrate.tpm, start, timesteps=10, seed=seed)
    return tuple(int(x) for x in states[-1])


@pytest.mark.usefixtures("small_systems_too")
@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize(
    ("create", "state"),
    [
        (examples.iit4_2023_fig1a_substrate, (0, 1, 1)),
        (examples.iit4_2023_fig6a_substrate, (0,) * 6),
        (examples.iit4_2023_fig6d_substrate, (0,) * 6),
        (examples.iit4_2023_fig7_substrate, (0,) * 5),
        (examples.rule110_substrate, (1, 0, 1)),
        (lambda: majority_ring_substrate(6), (1,) * 6),
    ],
)
def test_finds_the_minimum_partition_of_examples(create, state, preset, tmp_path):
    exact, found = _search(create(), state, preset)
    assert found.mip_search == "UPPER_BOUND"
    assert found.partition_score == pytest.approx(exact.partition_score, rel=1e-12)
    assert found.phi == pytest.approx(exact.phi, rel=1e-12)
    # Nothing is known about the partitions that weren't evaluated.
    assert found.partition_margin is None
    assert found.runner_up is None

    # The search uses its own random numbers, always the same ones.
    assert _search(create(), state, preset)[1] == found
    path = tmp_path / "found.json"
    pyphi.save(found, path)
    loaded = pyphi.load(path)
    assert loaded == found
    assert loaded.mip_search == "UPPER_BOUND"
    assert loaded.partition_score == found.partition_score
    assert str(loaded.explain()) == str(found.explain())


@pytest.mark.usefixtures("small_systems_too")
@pytest.mark.parametrize(
    ("sizes", "density"),
    [((2,) * 6, 1.0), ((2,) * 7, 0.2), ((3,) * 5, 0.2), ((2, 3, 4, 2), 0.5)],
)
def test_finds_the_minimum_partition_of_irreducible_systems(sizes, density):
    for seed in range(12):
        substrate = _follower_substrate(seed, sizes, density)
        exact, found = _search(substrate, (1,) * len(sizes))
        assert found.mip_search == "UPPER_BOUND"
        assert exact.phi > 0
        assert found.phi == pytest.approx(exact.phi, rel=1e-12)
        assert found.normalized_phi == pytest.approx(exact.normalized_phi, rel=1e-12)


@pytest.mark.usefixtures("small_systems_too")
@pytest.mark.parametrize(
    ("seed", "n_units", "density"),
    [
        # Connections in one direction are cut. Those in the other are strong.
        (96, 10, 0.1),
        # From every start, two parts have to be joined on the way.
        (41, 12, 0.05),
    ],
)
def test_finds_a_minimum_partition_that_most_starts_miss(seed, n_units, density):
    substrate = _follower_substrate(seed, (2,) * n_units, density)
    exact, found = _search(substrate, (1,) * n_units)
    assert found.mip_search == "UPPER_BOUND"
    assert found.normalized_phi == pytest.approx(exact.normalized_phi, rel=1e-12)
    assert exact.phi > 0


def test_cuts_connections_that_are_weak_in_one_direction_only():
    """One ring of 15 units drives another, which has only a weak influence on it.

    The search has to find a partition at least as good as the one that cuts the weak
    connections.
    """
    n_units, size = 30, 15
    on = 2 * np.indices((2, 2, 2)) - 1
    parents, factors = [], []
    for unit in range(n_units):
        previous = unit // size * size + (unit - 1) % size
        parents.append([previous, unit, (unit + size) % n_units])
        weights = [1, 0.5, 0.2 if unit < size else 1]
        p_on = 1 / (1 + np.exp(-2 * np.tensordot(weights, on, axes=1)))
        factors.append(np.stack([1 - p_on, p_on], axis=-1))
    substrate = Substrate.from_factors(factors, parents)
    cut = np.zeros((n_units, n_units), dtype=int)
    cut[size:, :size] = 1
    rings = [tuple(range(size)), tuple(range(size, n_units))]
    weak = DirectedSetPartition(tuple(range(n_units)), cut, set_partition=rings)
    with config.override(**settings("iit4_2023", True, mip_search="UPPER_BOUND")):
        system = System(substrate, (1,) * n_units)
        found, expected = system.sia(), system.sia(partitions=[weak])
    assert expected.partition == weak
    assert 0 < found.normalized_phi <= expected.normalized_phi * (1 + 1e-12)


@pytest.mark.usefixtures("small_systems_too")
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize(
    "create",
    [
        lambda seed: random_substrate(seed, (2,) * 5),
        lambda seed: random_substrate(seed, (2, 3, 4, 2)),
        lambda seed: _sparse_substrate(seed, 6),
        lambda seed: _sparse_substrate(seed, 5, sizes=(2, 3)),
    ],
    ids=["dense", "dense, 2-4 states", "sparse", "sparse, 2-3 states"],
)
def test_most_random_systems_are_reducible(create, early_stop):
    """Without an early stop, the lowest value is found, and it can be negative."""
    n_reducible = 0
    for seed in range(12):
        substrate = create(seed)
        state = _later_state(substrate, seed)
        exact, found = _search(substrate, state, early_stop=early_stop)
        if exact.mip_search is None:
            # There is no cause or no effect, or the system isn't strongly connected.
            assert found == exact
            continue
        assert found.mip_search == "UPPER_BOUND"
        n_reducible += exact.phi == 0
        assert (found.phi > 0) == (exact.phi > 0)
        if exact.phi > 0 or not early_stop:
            lowest = pytest.approx(exact.signed_normalized_phi, rel=1e-10, abs=1e-14)
            assert found.signed_normalized_phi == lowest
    assert n_reducible > 2


@pytest.mark.usefixtures("small_systems_too")
def test_zero_after_rounding_doesnt_end_the_search():
    """Over some partitions φ is 0 on paper but 1e-17 as stored. Over others it is < 0."""
    # A unit is ON with probability 0.7, 0.8 or 0.9 if no, one or both others are ON.
    states = np.arange(8)[:, None] >> np.arange(3) & 1
    others = states.sum(axis=1, keepdims=True) - states
    substrate = Substrate(np.array([0.7, 0.8, 0.9])[others])
    exact, found = _search(substrate, (0, 1, 1))
    assert exact.phi == found.phi == 0


@pytest.mark.usefixtures("small_systems_too")
def test_a_unit_with_three_states_counts_log2_of_3_bits():
    """The minimum partition cuts the output of the unit with three states.

    φ over it is larger than over the partition that cuts the output of the binary unit.
    It is smaller only relative to its largest possible value.
    """
    exact, found = _search(random_substrate(75, (3, 2)), (0, 0))
    assert found.partition == exact.partition
    assert found.partition.removed_edges() == {(0, 1)}
    assert found.normalized_phi == pytest.approx(found.phi / math.log2(3), rel=1e-13)
    assert exact.runner_up.phi < exact.phi


@pytest.mark.usefixtures("small_systems_too")
def test_finds_a_partition_in_which_no_single_connection_matters():
    """Cutting both extra inputs matters even though neither matters alone."""
    # A' = F or (C and D). The other five units copy their predecessor. If all units
    # are OFF, changing one input has the same effect as in a ring of copies.
    a, b, c, d, e, f = (np.arange(64)[:, None] >> np.arange(6) & 1).T
    substrate = Substrate(np.stack([f | (c & d), a, b, c, d, e], axis=1).astype(float))
    exact, found = _search(substrate, (0,) * 6, early_stop=False)
    assert len(found.partition.removed_edges()) == 20
    assert found.partition_score == pytest.approx(2 / 20, abs=1e-13)
    assert exact.partition_score == pytest.approx(2 / 20, abs=1e-13)


@pytest.mark.usefixtures("small_systems_too")
def test_the_partition_that_cuts_every_connection():
    """Each unit is the parity of the two others, so cutting one input is enough.

    The maximum of φ is largest if all connections are cut. Then φ is also cut from the
    units to themselves, if the option allows it.
    """
    substrate = examples.xor_substrate()
    for total, n_cut in ((False, 6), (True, 9)):
        exact, found = _search(
            substrate, (0, 0, 0), system_partition_include_total=total
        )
        assert isinstance(found.partition, TotalCut) == total
        assert len(found.partition.removed_edges()) == n_cut
        assert found.partition == exact.partition
        assert found.phi == exact.phi > 0


@pytest.mark.usefixtures("small_systems_too")
def test_specified_states_that_tie():
    """Each pair of tied states has its own search, and the best pair is chosen."""
    exact, found = _search(examples.xor_substrate(), (0, 0, 0), "iit4_2026")
    assert len(found.ties) == len(exact.ties) == 2
    for tie, expected in zip(found.ties, exact.ties, strict=True):
        assert tie.mip_search == "UPPER_BOUND"
        assert tie.system_state == expected.system_state
        assert tie.phi == expected.phi


def _rare_cycle(on_after_off, on_after_on, exponent):
    """Return a cycle in which each unit is ON with a tiny probability.

    This is one of the two numbers times 2**-exponent, by the state of its input.
    """
    p = np.array([on_after_off, on_after_on]) * 2.0**-exponent
    table = np.stack([1 - p, p], axis=1)
    return Substrate.from_factors([table] * 3, parents=[(2,), (0,), (1,)])


@pytest.mark.usefixtures("small_systems_too")
@pytest.mark.parametrize(
    ("off", "on", "exponent"), [(0, 1, 1074), (1, 2, 359), (1, 2, 1074)]
)
def test_probabilities_near_the_smallest_number(off, on, exponent):
    """In the first cycle, the mean over a cut input is 2**-1075, which rounds to 0.

    In the second, the probability of the state with and without the partition is about
    2**-1074, although their ratio is 16/9. In the third, the mean over an input rounds
    to the probability given this input.
    """
    substrate = _rare_cycle(off, on, exponent)
    with config.override(**settings("iit4_2023", True, mip_search="UPPER_BOUND")):
        found = System(substrate, (1, 1, 1)).sia(directions=[Direction.CAUSE])
    # Two of the three connections are cut. The maximum is that of five.
    expected = (on / (off + on)) ** 3 * math.log2(2 * on / (off + on))
    assert found.partition.num_connections_cut() == 5
    assert found.phi == pytest.approx(2 * expected, rel=1e-13)


# ---- its parts ----


def _all_partitions(n_units):
    """Return every row of integers that describes a partition."""
    rows = np.indices((3 * n_units,) * n_units).reshape(n_units, -1).T
    return _upper_bound_mip._divided(rows)


def test_rows_describe_the_directed_set_partitions():
    """Every partition of a system has a row, and every row is a partition."""
    substrate, _ = noisy_copy_ring(3)
    system = System(substrate, (0, 0, 0))
    found = {_upper_bound_mip._partition(system, row) for row in _all_partitions(3)}
    expected = set(directed_set_partitions((0, 1, 2)))
    assert len(expected) == 22
    assert {p.removed_edges() for p in found} == {p.removed_edges() for p in expected}


def test_all_partitions_can_be_reached():
    """There is a series of single changes from each partition to every other."""
    linked = np.ones((4, 4), dtype=bool)

    def name(row):
        """Write a partition in a way that doesn't depend on the order of the parts."""
        return frozenset(
            (tuple(np.flatnonzero(row == part)), part % 3) for part in np.unique(row)
        )

    start = np.array([0, 1, 1, 1])
    reached, new = {name(start)}, [start]
    while new:
        changed = np.concatenate([_upper_bound_mip._changed(row, linked) for row in new])
        new = []
        for row in changed:
            if name(row) not in reached:
                reached.add(name(row))
                new.append(row)
    assert reached == set(map(name, _all_partitions(4)))


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize(
    "substrate",
    [
        random_substrate(1, (2,) * 5, 0.6),
        random_substrate(2, (2, 3, 4, 2)),
        _sparse_substrate(3, 6, sizes=(2, 3)),
    ],
)
def test_values_of_many_partitions(substrate, preset):
    """φ_c and φ_e over many partitions at once are the same as over each of them."""
    rng = np.random.default_rng(0)
    system = System(substrate, _later_state(substrate, 0))
    with config.override(**settings(preset, True)):
        states = system.sia().system_state
        assert states is not None
        rows = rng.integers(0, 3 * rng.integers(1, 4, size=(60, 1)), (60, len(system)))
        rows = _upper_bound_mip._divided(rows)
        values = [
            _upper_bound_mip._DirectionPhi(system, direction, states[direction].state)(
                rows
            )
            for direction in Direction.both()
        ]
        for i, row in enumerate(rows):
            expected = evaluate_partition(
                _upper_bound_mip._partition(system, row),
                system,
                states,
                system_measure=resolve_system_measure(config.system_phi_measure),
            )
            for (phi, normalized), side in zip(
                values, (expected.cause, expected.effect), strict=True
            ):
                assert phi[i] == pytest.approx(side.signed_phi, abs=1e-13)
                assert normalized[i] == pytest.approx(
                    side.signed_normalized_phi, abs=1e-13
                )


def test_an_impossible_state_makes_no_difference_over_any_partition():
    """φ is zero, because the probability of the specified state is a factor of it."""
    # A unit that is ON was ON before, and can also turn OFF.
    table = np.array([[1.0, 0.0], [0.5, 0.5]])
    substrate = Substrate.from_factors([table] * 3, parents=[(2,), (0,), (1,)])
    system = System(substrate, (1, 1, 1))
    phi_c = _upper_bound_mip._DirectionPhi(system, Direction.CAUSE, (0, 1, 1))
    assert not phi_c(_all_partitions(3)).any()


@pytest.mark.usefixtures("small_systems_too")
def test_upper_bound_matches_exact_on_four_unit_random_substrate():
    """UPPER_BOUND finds the 3-part minimum partition on this 4-unit substrate."""
    tpm = np.array(
        [
            [
                0.024323937221957585,
                0.9137480355871757,
                0.06363123568351937,
                0.7661718003748521,
            ],
            [
                0.5381623083305348,
                0.16465246809946277,
                0.7352595751503999,
                0.7662945022211992,
            ],
            [
                0.2248014817486533,
                0.6215707225906824,
                0.9753675475515292,
                0.10740203778462053,
            ],
            [
                0.7672544305197706,
                0.35760909092253274,
                0.8604051298495788,
                0.9683113121314937,
            ],
            [
                0.548922923239779,
                0.9314107725268886,
                0.34344859740396505,
                0.050402248095785,
            ],
            [
                0.3681688901909977,
                0.31110256955884835,
                0.45620965069553976,
                0.09437016945331653,
            ],
            [
                0.4029448396465677,
                0.23585535550990328,
                0.6303335729048674,
                0.6331658725520836,
            ],
            [
                0.5119322898600849,
                0.642351238686257,
                0.24770541947058736,
                0.8673646741468559,
            ],
            [
                0.6264845303618974,
                0.856113707683027,
                0.3008137152752314,
                0.6989679413637804,
            ],
            [
                0.7965490104599112,
                0.4185758948551891,
                0.8390882459419395,
                0.40027086460341843,
            ],
            [
                0.9347906787968501,
                0.1304278647148592,
                0.1255539918668291,
                0.8182368475279143,
            ],
            [
                0.6552690271230656,
                0.18087155360163482,
                0.5188531200467053,
                0.402481269246968,
            ],
            [
                0.3445721344078981,
                0.3937004252838326,
                0.3610907282719779,
                0.6742265785136803,
            ],
            [
                0.9133075476308901,
                0.8261512111972268,
                0.332336914670032,
                0.2733967775609345,
            ],
            [
                0.47240476784934027,
                0.828645393144016,
                0.8262876987603235,
                0.7082353498412937,
            ],
            [
                0.056365854673276844,
                0.08000182136225728,
                0.5233891955416223,
                0.7905111497684868,
            ],
        ],
        dtype=float,
    )
    substrate = Substrate(tpm)
    exact, found = _search(substrate, (0, 1, 1, 0), preset="iit4_2023")
    assert exact.mip_search == "EXACT"
    assert found.mip_search == "UPPER_BOUND"
    assert exact.partition.num_connections_cut() == 7
    assert float(found.phi) == pytest.approx(float(exact.phi), abs=1e-12)
    assert float(found.normalized_phi) == pytest.approx(
        float(exact.normalized_phi), abs=1e-12
    )
    assert float(found.phi) == pytest.approx(0.03020541, abs=1e-7)
    assert float(found.normalized_phi) == pytest.approx(0.00431506, abs=1e-7)
