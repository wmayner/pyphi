"""The minimum partition of a mechanism over a purview.

A small pair is evaluated from a table of all its partitions, and a larger one with a
search. Both are compared with the general search, which evaluates one partition at a
time and runs if the tables are switched off, and with values worked out by hand.
"""

from __future__ import annotations

import itertools
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from pyphi import FactoredTPM
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.direction import Direction
from pyphi.formalism import _queries
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _mechanism_mip
from pyphi.formalism.iit4._mechanism_mip import BelowCutoff
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.state_specification import StateSpecification
from pyphi.partition import all_joint_partitions
from pyphi.partition import directed_set_partitions
from pyphi.warnings import MechanismFallbackWarning
from test.conftest import IIT_4_CONFIG
from test.formalism.search_results import assert_same_mip
from test.formalism.search_systems import FAST
from test.formalism.search_systems import SEED
from test.formalism.search_systems import WITH_BACKGROUND
from test.formalism.search_systems import build
from test.formalism.search_systems import exact_factors
from test.formalism.search_systems import exact_phi
from test.formalism.search_systems import first_state
from test.formalism.search_systems import one_stronger_connection
from test.formalism.search_systems import pairs
from test.formalism.search_systems import random_substrate
from test.formalism.search_systems import sample
from test.formalism.search_systems import settings

CAUSE, EFFECT = Direction.CAUSE, Direction.EFFECT
QUIET = {"parallel": False, "progress_bars": False}


def tabulate_everything(patch):
    """Evaluate every pair from the table of its partitions."""
    patch.setattr(_mechanism_mip, "MAX_TABULATED_ENTRIES", 10**12)
    patch.setattr(_mechanism_mip, "MAX_TABULATED_PARTITIONS", 10**12)


def search_everything(patch):
    """Use the search for every pair."""
    patch.setattr(_mechanism_mip, "MAX_TABULATED_ENTRIES", 0)


@pytest.fixture
def no_fallback():
    """Fail if a large pair falls back to the general search."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", MechanismFallbackWarning)
        yield


# ---- against the general search ----


def _assert_matches(monkeypatch, system, chosen):
    """Compare the table and the search with the general search on each pair."""
    chosen = list(chosen)
    assert chosen
    for pair in chosen:
        with _kernels.disabled():
            expected = system.find_mip(*pair)
        with monkeypatch.context() as patch:
            tabulate_everything(patch)
            assert_same_mip(system.find_mip(*pair), expected)
        with monkeypatch.context() as patch:
            search_everything(patch)
            assert_same_mip(system.find_mip(*pair), expected, same_zero=False)


@pytest.mark.parametrize("name", [*FAST, *WITH_BACKGROUND])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_matches_the_general_search(name, shortcircuit, monkeypatch):
    with config.override(**settings("iit4_2023", shortcircuit)):
        system = build(name)
        _assert_matches(monkeypatch, system, pairs(system, largest=150))


@pytest.mark.parametrize("name", ["basic", "mixed_233"])
def test_matches_under_the_2026_formalism(name, monkeypatch):
    with config.override(**settings("iit4_2026", False)):
        system = build(name)
        _assert_matches(monkeypatch, system, pairs(system, largest=150))


@pytest.mark.parametrize("name", WITH_BACKGROUND)
def test_matches_with_a_background_in_its_current_state(name, monkeypatch):
    options = settings(
        "iit4_2023", False, background_conditioning="CONDITION_CURRENT_STATE"
    )
    with config.override(**options):
        system = build(name)
        _assert_matches(monkeypatch, system, pairs(system, largest=150))


@pytest.mark.parametrize("shortcircuit", [True, False])
@pytest.mark.parametrize(
    "strategy",
    [
        ["NORMALIZED_PHI"],
        ["NORMALIZED_PHI", "PHI"],
        ["NORMALIZED_PHI", "PARTITION_LEX"],
        ["NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"],
        ["PHI", "PARTITION_LEX"],
    ],
    ids=str,
)
def test_matches_under_other_rules_for_ties(strategy, shortcircuit, monkeypatch):
    options = settings("iit4_2023", shortcircuit, mip_tie_resolution=strategy)
    with config.override(**options):
        for name in ("basic", "near_tied_rivals"):
            system = build(name)
            _assert_matches(monkeypatch, system, pairs(system, largest=50))


@pytest.mark.parametrize("name", ["binary4", "mixed_with_background", "rule110"])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_matches_on_every_pair(name, shortcircuit, monkeypatch):
    with config.override(**settings("iit4_2023", shortcircuit)):
        system = build(name)
        _assert_matches(monkeypatch, system, pairs(system))


def test_matches_on_a_pair_too_large_to_tabulate():
    """Five mechanism units over six purview units have 245,491 partitions."""
    pair = CAUSE, tuple(range(5)), tuple(range(6))
    with config.override(**settings("iit4_2023", True)):
        system = examples.iit4_2023_fig6d_system()
        assert _mechanism_mip.solver(5, 6, CAUSE) == "searched"
        actual = system.find_mip(*pair)
        with _kernels.disabled():
            assert_same_mip(actual, system.find_mip(*pair))


# ---- the search against the table ----


def _assert_search_matches_table(monkeypatch, system, chosen):
    for pair in chosen:
        with monkeypatch.context() as patch:
            tabulate_everything(patch)
            expected = system.find_mip(*pair)
        with monkeypatch.context() as patch:
            search_everything(patch)
            assert_same_mip(system.find_mip(*pair), expected, same_zero=False)


def _five_units(seed):
    substrate = random_substrate(seed, (2,) * 5, 0.6)
    return System(substrate, first_state(substrate))


@pytest.mark.parametrize("shortcircuit", [True, False])
@pytest.mark.parametrize(
    "system",
    [lambda: _five_units(SEED), examples.iit4_2023_fig6d_system],
    ids=["random", "fig6d"],
)
def test_search_matches_the_table_on_larger_pairs(system, shortcircuit, monkeypatch):
    with config.override(**settings("iit4_2023", shortcircuit)):
        system = system()
        large = [
            pair
            for pair in pairs(system, largest=50_000)
            if min(len(pair[1]), len(pair[2])) >= 3
        ]
        _assert_search_matches_table(monkeypatch, system, sample(large, 40))


@pytest.mark.slow
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_search_matches_the_table_on_every_pair_of_five_units(shortcircuit, monkeypatch):
    with config.override(**settings("iit4_2023", shortcircuit)):
        system = _five_units(SEED + 1)
        _assert_search_matches_table(monkeypatch, system, pairs(system))


# ---- which method applies ----


def test_choice_of_method():
    solver = _mechanism_mip.solver
    with IIT_4_CONFIG:
        assert solver(4, 5, EFFECT) == solver(5, 4, CAUSE) == "tabulated"
        assert solver(5, 5, EFFECT) == solver(5, 5, CAUSE) == "searched"
        assert solver(16, 20, EFFECT) == solver(20, 16, CAUSE) == "searched"
        # A search needs a number for each of the 2ⁿ sets of n sources.
        assert solver(17, 4, EFFECT) == solver(4, 17, CAUSE) == "enumerated"
        assert solver(17, 4, CAUSE) == solver(4, 17, EFFECT) == "searched"
        # One mechanism unit has a single partition.
        assert solver(1, 65, EFFECT) == solver(1, 65, CAUSE) == "tabulated"
        # Without a direction, the harder one counts.
        assert solver(17, 4) == solver(4, 17) == "enumerated"
        # The search is for normalized φ.
        with config.override(mip_tie_resolution=["PHI", "PARTITION_LEX"]):
            assert solver(5, 5, EFFECT) == "tabulated"
            assert solver(5, 6, EFFECT) == "enumerated"


def _another_measure(*_args):
    return 0.0


def test_declines_what_it_does_not_reproduce():
    system = build("binary")

    def applicable(mechanism=(0, 1), measure=generalized_intrinsic_difference):
        return _mechanism_mip.applicable(system, EFFECT, mechanism, (1, 2), measure)

    with config.override(**settings("iit4_2023", True)):
        assert applicable()
        assert not applicable(mechanism=(1, 0))
        assert not applicable(measure=_another_measure)
        with _kernels.disabled():
            assert not applicable()
        with config.override({"iit.mechanism_partition_scheme": "JOINT_BIPARTITION"}):
            assert not applicable()
            assert system.find_mip(EFFECT, (0, 1), (1, 2)).partition is not None
        # A partitioned system isn't described by the tables.
        cut = next(iter(directed_set_partitions(system.unit_indices)))
        assert not _kernels.supports(system.apply_partition(cut))


def test_general_search_warns_before_the_first_partition(monkeypatch):
    """The warning counts the partitions, and can stop a run before the first."""

    class Reached(Exception):
        pass

    def general(*_args, **_kwargs):
        raise Reached

    monkeypatch.setattr(_mechanism_mip, "find_mip", lambda *_a, **_kw: None)
    monkeypatch.setattr(_queries, "find_mip_by_enumeration", general)
    n = 11
    large, small = tuple(range(n)), tuple(range(4))
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(Substrate(np.full((1 << n, n), 0.3)), (0,) * n)
        for pair, count in [
            ((CAUSE, small, large), "74,150,619"),
            ((EFFECT, large, small), "74,152,651"),
        ]:
            with (
                pytest.warns(MechanismFallbackWarning, match=count),
                pytest.raises(Reached),
            ):
                system.find_mip(*pair)
            with warnings.catch_warnings():
                warnings.simplefilter("error", MechanismFallbackWarning)
                with pytest.raises(MechanismFallbackWarning, match=count):
                    system.find_mip(*pair)


@pytest.mark.parametrize("direction", Direction.both())
def test_minimum_among_too_many_ties(direction, no_fallback):
    """φ is a sum of equal terms for all severed connections but the stronger one.

    So all partitions that spare this connection have the same normalized φ, and φ is
    the largest over the one that severs every other connection. A severed input that is
    OFF is replaced by noise, which leaves 3/4 of the probability of staying OFF.
    """
    n = 6
    units = tuple(range(n))
    with config.override(**settings("iit4_2023", False)):
        system = System(one_stronger_connection(n, self_connected=True), (0,) * n)
        mip = system.find_mip(direction, units, units)
    assert mip.partition.num_connections_cut() == n * n - 1
    # The probability of the purview's state, given that of the mechanism.
    selectivity = {
        EFFECT: 1.0,
        CAUSE: 1 / ((1 + 2.0 ** -(n + 1)) * (1 + 2.0**-n) ** (n - 1)),
    }[direction]
    assert mip.phi == pytest.approx(
        selectivity * (n * n - 1) * math.log2(4 / 3), abs=1e-12
    )
    assert mip.partition_margin == 0


# ---- the table of partitions ----


@pytest.mark.parametrize("direction", Direction.both())
@pytest.mark.parametrize(
    ("n_mechanism", "n_purview"),
    [(m, z) for m in range(1, 5) for z in range(1, 5) if m + z <= 7] + [(1, 18)],
)
def test_table_is_pyphis_enumeration(n_mechanism, n_purview, direction):
    """The table and the order of ties agree with ``all_joint_partitions``."""
    mechanism = tuple(range(10, 10 + n_mechanism))
    purview = tuple(range(30, 30 + n_purview))
    reference = list(all_joint_partitions(mechanism, purview))
    table = _mechanism_mip.joint_partition_table(n_mechanism, n_purview)
    assert len(table.n_severed) == len(reference)
    pair = _mechanism_mip.Pair(
        SimpleNamespace(unit_labels=None), direction, mechanism, purview, ()
    )
    places = []
    for kept, n_severed, partition in zip(
        table.kept(direction).tolist(), table.n_severed, reference, strict=True
    ):
        place, parts = pair.parts(kept)
        found = pair.partition(parts)
        assert found == partition
        assert found.parts == partition.parts
        assert n_severed == partition.num_connections_cut()
        places.append(place)
    assert all(one < other for one, other in itertools.pairwise(places))


def test_severed_weight_is_the_maximum_possible_phi():
    sizes = (2, 3, 5, 2, 3, 7)
    weight = _kernels.severed_weight(sizes)
    for kept, value in enumerate(weight.tolist()):
        severed = [size for i, size in enumerate(sizes) if not kept >> i & 1]
        assert value == pytest.approx(math.log2(math.prod(severed)), abs=1e-14)
    whole = _kernels.severed_weight((2,) * 6)
    assert whole.tolist() == [6 - kept.bit_count() for kept in range(64)]


# ---- values worked out by hand ----


@pytest.mark.parametrize("keep_ties", [False, True])
@pytest.mark.parametrize("direction", Direction.both())
def test_every_partition_ties(direction, keep_ties, monkeypatch):
    """Of all partitions, which tie in normalized φ, the complete cut has the largest φ."""
    units = tuple(range(3))
    on = np.ones((8, 3))
    on[0] = 0.25
    options = {"mip_tie_resolution": ["NORMALIZED_PHI"]} if keep_ties else {}
    with IIT_4_CONFIG, config.override(**QUIET, **options):
        system = System(Substrate(on), (0, 0, 0))
        _assert_matches(monkeypatch, system, [(direction, units, units)])
        found = system.find_mip(direction, units, units)
    assert found.partition_margin == 0
    assert len(found.partition_ties) == (121 if keep_ties else 1)
    if not keep_ties:
        assert found.partition.num_connections_cut() == 9


@pytest.mark.usefixtures("no_fallback")
def test_every_one_of_many_partitions_ties():
    """The complete cut has the largest φ of 245,523 partitions that tie."""
    on = np.ones((64, 6))
    on[0] = 0.25
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(Substrate(on), (0,) * 6)
        found = system.find_mip(EFFECT, tuple(range(6)), tuple(range(5)))
    assert found.partition.num_connections_cut() == 30
    assert len(found.partition_ties) == 1
    assert found.partition_margin == 0
    assert found.phi == 30 * 0.75**5


@pytest.mark.parametrize("direction", Direction.both())
@pytest.mark.parametrize("n", [10, 11])
@pytest.mark.usefixtures("no_fallback")
def test_noisy_parity_with_a_strong_self_connection(direction, n):
    """Each unit keeps only its own connection in the minimum partition."""
    units = tuple(range(n))
    states = np.arange(2**n)[:, None] >> np.arange(n) & 1
    parity = states.sum(axis=1, keepdims=True) % 2
    off = 0.875 * 0.25**states * 0.5**parity
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(Substrate(1 - off), (0,) * n)
        found = system.find_mip(direction, units, units)
    # A unit that loses any input keeps 3/4 of its probability to be OFF if it keeps its
    # own connection, and at most (3/4)² otherwise. Losing its own connection therefore
    # adds a term for at most one more severed connection. The next partition joins two
    # of the units.
    selectivity = 0.875**n
    if direction == CAUSE:
        selectivity /= off.prod(axis=1).sum()
    phi = selectivity * n * np.log2(4 / 3)
    k = n * (n - 1)
    assert tuple(found.specified_state.state) == (0,) * n
    assert len(found.partition_ties) == 1
    assert found.partition.num_connections_cut() == k
    assert found.phi == pytest.approx(phi, abs=1e-13)
    assert found.partition_margin == pytest.approx(phi / (k - 2) - phi / k, abs=1e-14)


@pytest.mark.parametrize(
    ("direction", "n_sources", "n_targets"),
    [
        (direction, *sizes)
        for direction in Direction.both()
        for sizes in [(2, 11), (2, 16), (11, 2), (16, 2), (11, 3)]
    ]
    + [(EFFECT, 16, 1)],
)
@pytest.mark.usefixtures("no_fallback")
def test_weak_connections_are_severed(direction, n_sources, n_targets):
    """In the all-OFF state, a weak connection makes a factor of 7/8, a strong one 5/8.

    A connection is weak if source and target differ in parity, or for a single target
    if the source is the last one.
    """
    n = max(n_sources, n_targets)
    sources, targets = tuple(range(n_sources)), tuple(range(n_targets))
    responses = []
    for target in targets:
        off = np.array(0.875)
        for source in sources:
            weak = source == n_sources - 1 if n_targets == 1 else (source - target) % 2
            off = np.multiply.outer(off, [1.0, 0.75 if weak else 0.25])
        responses.append(off)
    shape = (2,) * n_sources + (1,) * (n - n_sources) + (2,)
    factors = [np.stack((p, 1 - p), axis=-1).reshape(shape) for p in responses]
    factors.extend(np.full((1,) * n + (2,), 0.5) for _ in range(n - n_targets))
    cm = np.zeros((n, n), dtype=int)
    cm[:n_sources, :n_targets] = 1
    mechanism, purview = (targets, sources) if direction == CAUSE else (sources, targets)
    with IIT_4_CONFIG, config.override(**QUIET):
        substrate = Substrate.from_factored(FactoredTPM(factors=factors), cm=cm)
        system = System(substrate, (0,) * n)
        found = system.find_mip(direction, mechanism, purview)
        mice = system.find_mice(direction, mechanism, purviews=[purview])
    # The minimum partition severs the weak connections. The next one severs a strong
    # connection too.
    k = 1 if n_targets == 1 else sum((i - j) % 2 for i in sources for j in targets)
    selectivity = 0.875**n_targets
    if direction == CAUSE:
        selectivity /= np.prod(responses, axis=0).sum()
    phi = selectivity * k * np.log2(8 / 7)
    margin = selectivity * np.log2(7 / 5) / (k + 1)
    assert tuple(found.specified_state.state) == (0,) * len(purview)
    assert len(found.partition_ties) == 1
    assert found.partition.num_connections_cut() == k
    assert found.phi == pytest.approx(phi, abs=1e-13)
    assert found.normalized_phi == pytest.approx(phi / k, abs=1e-14)
    assert found.partition_margin == pytest.approx(margin, abs=1e-14)
    assert mice.partition == found.partition
    assert mice.phi == found.phi


@pytest.mark.parametrize("direction", Direction.both())
@pytest.mark.usefixtures("no_fallback")
def test_four_targets_keep_their_own_sources(direction):
    """The minimum partition keeps four pairs, and the next adds an unused source."""
    n = 11
    rows = np.arange(1 << n)[:, None]
    bits = (rows >> np.arange(n)) & 1
    on = 0.25 + 0.375 * bits + 0.125 * (rows == (1 << n) - 1)
    few, many = tuple(range(4)), tuple(range(n))
    pair = (few, many) if direction == CAUSE else (many, few)
    with IIT_4_CONFIG, config.override(**QUIET):
        found = System(Substrate(on), (1,) * n).find_mip(direction, *pair)
    assert len(found.partition_ties) == len(found.state_ties) == 1
    assert found.specified_state.state == (1,) * len(pair[1])
    kept = {
        (i, j) for part in found.partition for i in part.mechanism for j in part.purview
    }
    assert kept == {(i, i) for i in range(4)}
    # A target that keeps its own source has the extra 1/8 only if all the others are ON.
    p = 0.75**4
    selectivity = p / math.fsum(math.prod(row[:4]) for row in on)
    if direction == EFFECT:
        selectivity = p

    def loss(n_severed):
        return math.log2(0.75 / (0.625 + 0.125 * 2.0**-n_severed))

    k = n - 1
    phi = selectivity * 4 * loss(k)
    following = selectivity * (3 * loss(k) + loss(k - 1)) / (4 * k - 1)
    assert found.phi == pytest.approx(phi, rel=0, abs=1e-14)
    assert found.partition_margin == pytest.approx(
        following - phi / (4 * k), rel=0, abs=1e-15
    )


@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.parametrize("direction", Direction.both())
@pytest.mark.parametrize("nearly", [False, True], ids=["equal", "nearly-equal"])
@pytest.mark.usefixtures("no_fallback")
def test_connections_with_equal_and_nearly_equal_strength(nearly, direction, stop):
    """The complete cut wins only if every connection loses the same.

    Each connection takes a factor of 7/8. In the second network, half of them take
    2⁻⁴⁵ less, and the minimum partition severs only the others.
    """
    n_sources, n_targets = 11, 4
    x = np.arange(1 << n_sources)
    bits = (x[None, :] >> np.arange(n_sources)[:, None]) & 1
    odd = (np.arange(n_targets)[:, None] + np.arange(n_sources)) % 2
    rate = 0.75 - 2.0**-44 if nearly else 0.75
    off = 0.875 * rate ** ((1 - odd) @ bits) * 0.75 ** (odd @ bits)
    on = np.full((1 << n_sources, n_sources), 0.5)
    on[:, :n_targets] = 1.0 - off.T
    few, many = tuple(range(n_targets)), tuple(range(n_sources))
    pair = (few, many) if direction == CAUSE else (many, few)
    with IIT_4_CONFIG, config.override(**QUIET, shortcircuit_sia=stop):
        system = System(Substrate(on), (0,) * n_sources)
        found = system.find_mip(direction, *pair)
        with _kernels.disabled():
            direct = system.evaluate_partition(
                direction, *pair, found.partition, state=found.specified_state
            )
    assert len(found.partition_ties) == len(found.state_ties) == 1
    assert found.specified_state.state == (0,) * len(pair[1])
    if nearly:
        assert found.partition.num_connections_cut() == 22
        assert all((i + j) % 2 for i, j in found.partition.removed_edges())
        assert 0 < found.partition_margin < 1e-13
    else:
        assert found.partition.num_connections_cut() == n_sources * n_targets
        assert found.partition_margin == 0.0
    assert found.phi == direct.phi
    assert found.normalized_phi == direct.normalized_phi


@pytest.mark.usefixtures("no_fallback")
def test_next_partition_may_not_keep_the_whole_mechanism():
    """A partition that keeps every source of a target isn't disintegrating."""
    n = 11
    states = np.arange(1 << n)
    full = (1 << n) - 1
    on = np.full((1 << n, n), 0.75)
    on[:, 2] = 0.25 + 0.5 * ((states >> 1) == (full >> 1)) + 0.125 * (states == full)
    with IIT_4_CONFIG, config.override(**QUIET):
        found = System(Substrate(on), (1,) * n).find_mip(
            EFFECT, tuple(range(n)), tuple(range(4))
        )
    # Only target 2 depends on the sources. If it loses source 0, its probability falls
    # from 14/16 to 13/16. The next partitions join that source to another target, which
    # severs one connection fewer.
    phi = 0.875 * 0.75**3 * math.log2(14 / 13)
    normalized = phi / (3 * n + 1)
    assert found.normalized_phi == pytest.approx(normalized, rel=0, abs=1e-15)
    assert found.partition_margin == pytest.approx(
        phi / (3 * n) - normalized, rel=0, abs=1e-15
    )


@pytest.mark.parametrize(
    ("n", "n_mechanism", "normalized"),
    [(5, 5, 0.0005154765883176474), (9, 2, 5.297148207918032e-7)],
)
def test_a_mechanism_in_one_piece_is_not_partitioned(
    n, n_mechanism, normalized, monkeypatch
):
    """Not all targets of a cause may keep the same sources.

    All units have the same inputs. In the first network, a unit can keep source 1 or
    source 2 with the same loss. In the second, the best is to keep sources 1 and 2 for
    both units, which is not a partition of the mechanism.
    """
    x = np.arange(1 << n)
    if n == 5:
        on = 0.5 + (x != 0) / 64 + ((x & 6) == 6) / 4
    else:
        both = ((x & 8) != 0) & np.isin(x & 6, [2, 4])
        on = np.select(
            [x == 0, x == 8, np.isin(x, [2, 4, 6]), both],
            [0.5, 0.5419744040113557, 0.5856670596355638, 0.5391635704451019],
            default=0.500010576474754,
        )
    mechanism, purview = tuple(range(n_mechanism)), tuple(range(n))
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(Substrate(np.tile(on[:, None], (1, n))), (0,) * n)
        _assert_search_matches_table(monkeypatch, system, [(CAUSE, mechanism, purview)])
        found = system.find_mip(CAUSE, mechanism, purview)
    assert found.normalized_phi == pytest.approx(normalized, rel=1e-12)
    assert found.partition_margin == 0
    assert all(part.mechanism != mechanism for part in found.partition)


@pytest.mark.parametrize(("n_targets", "n_sources"), [(14, 1), (9, 2)])
@pytest.mark.usefixtures("no_fallback")
def test_one_target_loses_its_inputs(n_targets, n_sources):
    """Only the last mechanism unit depends weakly on the purview.

    It loses all its inputs in the minimum partition, because each other connection
    that is severed makes a much larger difference.
    """
    mechanism, purview = tuple(range(n_targets)), tuple(range(n_sources))
    ratios = [0.25] * (n_targets - 1) + [63 / 64]
    factors = []
    for ratio in ratios:
        on = np.full((2,) * n_sources, 0.75 * ratio)
        on[(1,) * n_sources] = 0.75
        factors.append(np.stack([1 - on, on], axis=-1))
    substrate = Substrate.from_factors(factors, parents=[purview] * n_targets)
    with IIT_4_CONFIG, config.override(**QUIET):
        found = System(substrate, (1,) * n_targets).find_mip(CAUSE, mechanism, purview)
    others = 2**n_sources - 1
    posterior = 1 / (1 + others * math.prod(ratios))
    phi = posterior * math.log2((1 + others) / (1 + others * ratios[-1]))
    assert found.normalized_phi == pytest.approx(phi / n_sources, rel=1e-13)
    parts = {part.mechanism: part.purview for part in found.partition}
    assert parts == {mechanism[:-1]: purview, mechanism[-1:]: (), (): ()}


def _parity_ring(n, noise=0.1):
    """Return a ring in which each unit is the noisy parity of itself and its neighbors."""
    states = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    parity = states ^ np.roll(states, 1, axis=1) ^ np.roll(states, -1, axis=1)
    return Substrate(np.where(parity, 1 - noise, noise))


@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.parametrize("direction", Direction.both())
@pytest.mark.usefixtures("no_fallback")
def test_all_ties_on_a_ring_of_twelve_units(direction, stop):
    """Rotations and reflections turn a minimum partition into every other one."""
    n = 12
    units = tuple(range(n))

    def image(partition, sign, shift):
        return frozenset(
            tuple(
                tuple(sorted((sign * i + shift) % n for i in side))
                for side in (part.mechanism, part.purview)
            )
            for part in partition
        )

    with IIT_4_CONFIG, config.override(**QUIET, shortcircuit_sia=stop):
        system = System(_parity_ring(n), (0,) * n)
        found = system.find_mip(direction, units, units)
        # Four of the units have no effect on the first six.
        reducible = system.find_mip(EFFECT, units, units[:6])
    assert found.phi > 0
    assert set(found.specified_state.state) == {0}
    assert found.partition_margin == 0
    ties = {image(tie.partition, 1, 0) for tie in found.partition_ties}
    assert len(ties) == len(found.partition_ties) == 6
    assert ties == {
        image(found.partition, sign, shift) for sign in (1, -1) for shift in range(n)
    }
    assert reducible.phi == 0
    assert len(reducible.partition_ties) == 1
    assert reducible.partition_margin == (None if stop else 0)


# ---- reducible pairs ----


def _drivers(n_sources, n_targets):
    """Give each target one source, with the sources used in turn."""
    n = max(n_sources, n_targets)
    on = np.full((1 << n, n), 0.5)
    source = np.arange(n_targets) % n_sources
    on[:, :n_targets] = np.where(
        (np.arange(1 << n)[:, None] >> source) & 1, 0.625, 0.125
    )
    return on


def _specify(direction, purview, state):
    """Return a specified state that is given, not computed."""
    return StateSpecification(direction, purview, state, 0.0, None, None)


@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.parametrize(
    ("on", "direction", "n_sources"),
    [
        (_drivers(16, 4), CAUSE, 16),
        (np.full((1 << 11, 11), 0.3), CAUSE, 11),
        (np.full((1 << 11, 11), 0.3), EFFECT, 11),
    ],
    ids=["drivers", "independent-cause", "independent-effect"],
)
@pytest.mark.usefixtures("no_fallback")
def test_one_partition_shows_that_a_large_pair_is_reducible(
    on, direction, n_sources, stop
):
    """Hundreds of millions of partitions have φ = 0, and one of them is reported."""
    few, many = tuple(range(4)), tuple(range(n_sources))
    mechanism, purview = (few, many) if direction == CAUSE else (many, few)
    state = (0,) * n_sources
    specified = _specify(direction, purview, state[: len(purview)])
    with IIT_4_CONFIG, config.override(**QUIET, shortcircuit_sia=stop):
        system = System(Substrate(on), state)
        found = system.find_mip(direction, mechanism, purview, state=specified)
        assert found.phi == found.signed_phi == 0
        assert found.partition_ties == (found,)
        assert found.partition_margin == (None if stop else 0)
        direct = system.evaluate_partition(
            direction, mechanism, purview, found.partition, state=specified
        )
    assert direct.phi == 0


@pytest.mark.parametrize("stop", [True, False])
def test_specified_states_that_tie_each_have_a_partition(stop):
    """Every one of 128 states of a cause has φ = 0, with its own analysis."""
    n = 12
    table = _drivers(11, 4)
    # While the last unit is ON, the targets also depend on the parity of the others.
    odd = np.bitwise_count(np.arange(len(table))) % 2
    gated = table.copy()
    gated[:, :4] += 0.0625 * odd[:, None]
    gate = np.repeat([0.0, 1.0], len(table))
    substrate = Substrate(np.column_stack([np.concatenate([table, gated]), gate]))
    mechanism, purview = tuple(range(4)), tuple(range(11))
    with IIT_4_CONFIG, config.override(**QUIET, shortcircuit_sia=stop):
        system = System(substrate, (0,) * n, subset=purview)
        found = system.find_mip(CAUSE, mechanism, purview)
        assert len(found.state_ties) == 128
        for tie in found.state_ties:
            assert tie.phi == 0
            assert tie.partition_ties == (tie,)
            assert tie.partition_margin == (None if stop else 0)
        last = found.state_ties[-1]
        alone = system.find_mip(CAUSE, mechanism, purview, state=last.specified_state)
        assert alone.partition == last.partition


@pytest.mark.parametrize("direction", Direction.both())
def test_a_zero_over_the_last_partition_leaves_a_margin(direction):
    """All 2,085 partitions are evaluated if only the last one has φ = 0."""
    # In the all-ON state, a target has probability 48/64 if it keeps every source or
    # only the one in the reverse position, and 47/64 for every other set.
    odd = np.bitwise_count(np.arange(16)) % 2
    on = np.tile((48.0 - 2 * odd)[:, None], (1, 4))
    on[0] -= 8
    on[[8, 4, 2, 1], np.arange(4)] += 8
    units, state = tuple(range(4)), (1,) * 4
    specified = _specify(direction, units, state)
    with IIT_4_CONFIG, config.override(**QUIET, shortcircuit_sia=True):
        system = System(Substrate(on / 64), state)
        found = system.find_mip(direction, units, units, state=specified)
        with _kernels.disabled():
            expected = system.find_mip(direction, units, units, state=specified)
    assert found.phi == 0
    assert found.partition_margin > 0
    assert_same_mip(found, expected)


# ---- values that are close to each other ----


@pytest.mark.parametrize(
    ("shortcircuit", "more", "direction", "mechanism", "purview"),
    [
        (True, {}, EFFECT, (0, 1), (0, 2, 3)),
        (False, {}, EFFECT, (1, 2), (0, 1, 2, 3)),
        (
            False,
            {"mip_tie_resolution": ["PHI", "PARTITION_LEX"]},
            CAUSE,
            (0, 1, 2),
            (1,),
        ),
    ],
)
def test_margin_with_several_partitions_at_the_same_distance(
    shortcircuit, more, direction, mechanism, purview, monkeypatch
):
    with config.override(**settings("iit4_2023", shortcircuit, **more)):
        system = build("near_tied_rivals")
        _assert_matches(monkeypatch, system, [(direction, mechanism, purview)])


def test_mean_over_a_large_input(monkeypatch):
    """The two closest partitions differ by less than the rounding of a long sum."""
    n = 16384
    p, q = 0.73, 0.79
    a, b = 0.95, 0.2499999999988
    factors = []
    for table in (
        [[p, p * a], [p / 4, p * a / 4]],
        [[q, q * b], [q * a, q * a * b]],
    ):
        x = np.broadcast_to(np.array(table)[..., None], (2, 2, n))
        factors.append(np.stack((x, 1 - x), axis=-1))
    factors.append(np.full(n, 1 / n))
    substrate = Substrate.from_factors(factors, parents=[(0, 1, 2), (0, 1, 2), ()])
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(substrate, first_state(substrate))
        assert system.find_mip(CAUSE, (0, 1), (0, 1)).partition_margin > 0
        _assert_matches(monkeypatch, system, [(CAUSE, (0, 1), (0, 1))])


@pytest.mark.parametrize(
    ("direction", "probabilities", "rates", "alphabet"),
    [
        # Two partitions nearly tie in normalized φ.
        (EFFECT, (0.91, 0.93, 0.95), (0.75, 0.7499999999992456, 0.75), 2),
        (CAUSE, (0.87, 0.89, 0.91), (0.75, 0.7499999999990548, 0.75), 2),
        # φ over two partitions is close to zero.
        (
            EFFECT,
            (0.872, 0.832, 0.858),
            (0.9999999999995546, 1.0000000000005569, 1.0000000000000555),
            2,
        ),
        # A mean over eight states decides.
        (CAUSE, (0.87, 0.89), (0.75, 0.7499999999971778, 0.6227678571428571), 8),
    ],
)
def test_nearly_tied_partitions(direction, probabilities, rates, alphabet, monkeypatch):
    a, b, c = rates
    factors = []
    for j, probability in enumerate(probabilities):
        x = np.array(probability)
        row = (c, b, c) if j == 1 else (0.25, a, 0.25)
        if j == 1 and alphabet == 8:
            row = (a, b, c)
        for size, rate in zip((2, 2, alphabet), row, strict=True):
            x = np.multiply.outer(x, (1.0,) + (rate,) * (size - 1))
        factors.append(np.stack((x, 1 - x), axis=-1))
    if len(probabilities) == 2:
        factors.append(np.full((1, 1, 1, alphabet), 1.0 / alphabet))
    cm = np.zeros((3, 3), dtype=int)
    cm[:, : len(probabilities)] = 1
    substrate = Substrate.from_factored(FactoredTPM(factors=factors), cm=cm)
    pair = direction, tuple(range(len(probabilities))), (0, 1, 2)
    with IIT_4_CONFIG, config.override(**QUIET, shortcircuit_sia=True):
        _assert_matches(monkeypatch, System(substrate, (0, 0, 0)), [pair])


# ---- very small probabilities ----


@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize("ratio", [1.625, 1.5])
def test_partitioned_probability_below_the_smallest_normal_float(
    ratio, search, monkeypatch
):
    """φ is a sum of logarithms, in which small probabilities aren't multiplied."""
    mean, b, c = 2.0**-340, 0.9 * 2.0**-341, 2.0**-341
    a = ratio * mean
    values = np.array([[2 * mean - a, a], [1.25 * b, b], [1.25 * c, c]])
    # The product is large enough in the specified state, but not if the first unit
    # loses its input.
    assert mean * b * c < np.finfo(float).tiny < a * b * c
    substrate = Substrate.from_factors(
        [np.stack([1 - row, row], axis=1) for row in values], parents=[(0,)] * 3
    )
    if search:
        search_everything(monkeypatch)
    pair = CAUSE, (0, 1, 2), (0,)
    with IIT_4_CONFIG, config.override(**QUIET, shortcircuit_sia=True):
        system = System(substrate, (1, 1, 1))
        found = system.find_mip(*pair)
    factors = exact_factors(system, *pair, found.specified_state.state)
    # The seven partitions sever the purview from some of the mechanism units, or all.
    values = [
        exact_phi(factors, kept, found.selectivity) / kept.count(0)
        for kept in itertools.product((0, 1), repeat=3)
        if 0 in kept
    ]
    assert len(values) == 7
    assert found.signed_normalized_phi == pytest.approx(min(values), rel=1e-14)


def test_probability_below_the_smallest_normal_float():
    """The probability of the specified state itself is too small."""
    on = np.full((4, 2), 2.0**-700)
    on[-1] *= 2
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(Substrate(on), (1, 1))
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.find_mip(CAUSE, (0, 1), (0, 1))
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.mic((0, 1))


# ---- the cutoff ----


@pytest.mark.parametrize("name", ["binary4", "mixed_233"])
def test_cutoff_rules_out_only_what_it_should(name, monkeypatch):
    """The search may stop only if φ is at most the cutoff, and then has to."""
    search_everything(monkeypatch)
    stopped = 0
    with config.override(**settings("iit4_2026", True)):
        system = build(name)
        for direction, mechanism, purview in sample(list(pairs(system)), 40):
            found = system.find_mip(direction, mechanism, purview)
            if not found.phi:
                continue

            def minimum(cutoff, *pair, found=found):
                return _mechanism_mip.minimum_partition(
                    system,
                    *pair,
                    tuple(found.specified_state.state),
                    float(found.selectivity),
                    phi_cutoff=cutoff,
                )

            pair = direction, mechanism, purview
            for factor in (0.5, 0.99):
                same = minimum(factor * found.phi, *pair)
                assert same is not None
                assert same.phi == pytest.approx(found.phi, rel=1e-12)
                assert same.partition == found.partition
                assert same.margin == pytest.approx(found.partition_margin, abs=1e-14)
            # φ over the minimum partition is at most the least normalized φ times the
            # largest maximum possible φ, which is that of the complete cut.
            sources, targets = direction.order(mechanism, purview)
            sizes = [system.substrate.factored_tpm.alphabet_sizes[u] for u in sources]
            largest = len(targets) * sum(map(math.log2, sizes))
            with pytest.raises(BelowCutoff):
                minimum(found.normalized_phi * largest * (1 + 1e-9), *pair)
            stopped += 1
    assert stopped > 10
