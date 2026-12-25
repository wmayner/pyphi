"""The exact IIT 4.0 kernels select what the general partition searches select.

Every fast search in ``pyphi.formalism.iit4`` is compared with the general
search, which evaluates one partition at a time and is reached by disabling
the kernels (``_kernels.disabled()``). The comparison covers the reported
values (``phi``, ``normalized_phi``, ``signed_phi``,
``signed_normalized_phi``), the partition, the partition margin, the runner-up
and the complete list of tied partitions.

Three further comparisons pin the searches to one another and to PyPhi's own
enumerations: the tables hold exactly the partitions PyPhi yields, in its
order; the search for pairs too large to tabulate agrees with the table on
pairs small enough for both; and the streamed system search agrees with the
tabulated one.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest

from pyphi import FactoredTPM
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.cost import partition_sweep_count
from pyphi.direction import Direction
from pyphi.formalism import iit4
from pyphi.formalism.iit4 import _cause_purviews
from pyphi.formalism.iit4 import _dependence
from pyphi.formalism.iit4 import _effect_purviews
from pyphi.formalism.iit4 import _few_targets_mip
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _mechanism_mip
from pyphi.formalism.iit4 import _mechanism_sweep
from pyphi.formalism.iit4 import _separable_mip
from pyphi.formalism.iit4 import _system_dp
from pyphi.formalism.iit4 import _system_mip
from pyphi.formalism.iit4 import bounds
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.partition import all_joint_partitions
from pyphi.partition import directed_set_partitions
from pyphi.utils import powerset
from test.conftest import IIT_4_CONFIG
from test.example_substrates import majority_ring_substrate
from test.example_substrates import noisy_copy_ring

SEED = 20261208


# ---- fixtures ----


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


def first_state(substrate):
    """Every unit in state 0: reachable, since every probability is positive."""
    return (0,) * len(substrate.factored_tpm.alphabet_sizes)


def _systems():
    """``(name, substrate, state, subset)`` for the systems compared."""
    return {
        "basic": (examples.basic_substrate(), (1, 0, 0), None),
        "basic_subset": (examples.basic_substrate(), (1, 0, 0), (0, 1)),
        "rule110": (examples.rule110_substrate(), (1, 0, 1), None),
        "binary": (random_substrate(1, (2, 2, 2), 0.7), None, None),
        "binary4": (random_substrate(2, (2, 2, 2, 2), 0.6), None, None),
        "near_tied_rivals": (random_substrate(0, (2, 2, 2, 2), 0.6), (1, 1, 1, 1), None),
        "uniform_k3": (random_substrate(300, (3, 3, 3), 0.8), None, None),
        "mixed_233": (random_substrate(400, (2, 3, 3), 1.0), None, None),
        "binary_with_background": (
            random_substrate(600, (2,) * 5, 0.7),
            None,
            (0, 1, 3),
        ),
        "mixed_with_background": (
            random_substrate(700, (2, 3, 3, 2), 0.8),
            None,
            (1, 2, 3),
        ),
    }


SYSTEMS = _systems()
FAST = ("basic", "basic_subset", "rule110", "binary", "uniform_k3", "mixed_233")
WITH_BACKGROUND = ("binary_with_background", "mixed_with_background")


def build(name):
    substrate, state, subset = SYSTEMS[name]
    return System(
        substrate, first_state(substrate) if state is None else state, subset=subset
    )


def _settings(preset, shortcircuit, **more):
    return dict(
        **getattr(presets, preset),
        shortcircuit_sia=shortcircuit,
        progress_bars=False,
        **more,
    )


# ---- what is compared ----

VALUES = (
    "phi",
    "normalized_phi",
    "signed_phi",
    "signed_normalized_phi",
    "partition_margin",
)


def _number(value):
    return None if value is None else float(value)


def sia_summary(sia):
    runner_up = getattr(sia, "runner_up", None)
    return {
        **{name: _number(getattr(sia, name, None)) for name in VALUES},
        "partition": sia.partition,
        "ties": tuple(tie.partition for tie in sia.ties),
        "runner_up": None
        if runner_up is None
        else (
            runner_up.partition,
            _number(runner_up.phi),
            _number(runner_up.normalized_phi),
            _number(runner_up.gap),
        ),
    }


def mip_summary(mip):
    state = mip.specified_state
    return {
        **{name: _number(getattr(mip, name, None)) for name in VALUES},
        "partition": mip.partition,
        "partition_ties": tuple(tie.partition for tie in mip.partition_ties),
        "state": None if state is None else tuple(state.state),
        "state_ties": tuple(
            (
                None
                if tie.specified_state is None
                else tuple(tie.specified_state.state),
                tie.partition,
            )
            for tie in mip.state_ties
        ),
    }


def pairs(system, largest=None):
    """Every direction, mechanism and purview of a system, optionally capped
    by the number of partitions of the pair."""
    for direction in (Direction.CAUSE, Direction.EFFECT):
        for mechanism in powerset(system.unit_indices, nonempty=True):
            for purview in powerset(system.unit_indices, nonempty=True):
                count = partition_sweep_count(len(mechanism), len(purview))
                if largest is None or count <= largest:
                    yield direction, mechanism, purview


class Spy:
    """Count the calls of a module-level function, and its ``None`` results."""

    def __init__(self, monkeypatch, module, name):
        self.calls = self.declined = 0
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            self.calls += 1
            result = original(*args, **kwargs)
            self.declined += result is None
            return result

        monkeypatch.setattr(module, name, wrapper)


def test_margin_stops_on_exact_zero():
    def values():
        yield 1.5
        yield 1.0
        pytest.fail("The margin cannot decrease further.")

    assert _kernels.partition_margin(1.0, values()) == 0


def test_margin_retains_a_positive_gap_smaller_than_tie_tolerance():
    closest = np.nextafter(1.0, 2.0)
    assert _kernels.partition_margin(1.0, [1.25, closest]) == closest - 1.0
    assert _kernels.partition_margin(1.0, []) is None


@pytest.mark.parametrize("total", [False, True])
def test_lazy_competitors_preserve_system_selection(monkeypatch, total):
    substrate, state = noisy_copy_ring(4, 1e-13)
    with config.override(
        **presets.iit4_2026,
        system_partition_include_total=total,
        parallel=False,
        progress_bars=False,
    ):
        with _kernels.disabled():
            reference = System(substrate, state).sia()
        evaluate = Spy(monkeypatch, iit4, "evaluate_partition")
        create = Spy(monkeypatch, _system_mip, "cut_matrix")
        fast = System(substrate, state).sia()
    assert fast.partition_margin == 0
    assert sia_summary(fast) == sia_summary(reference)
    assert 0 < evaluate.calls < 10
    assert 0 < create.calls < 10


# ---- the system search against the general search ----

SIA_VARIANTS = [
    (preset, shortcircuit, total)
    for preset in ("iit4_2023", "iit4_2026")
    for shortcircuit in (True, False)
    for total in (False, True)
]


def _assert_sia_parity(name, settings):
    with config.override(**settings):
        fast = sia_summary(build(name).sia())
        with _kernels.disabled():
            general = sia_summary(build(name).sia())
    assert fast == general


@pytest.mark.parametrize("name", FAST)
@pytest.mark.parametrize(("preset", "shortcircuit", "total"), SIA_VARIANTS)
def test_system_search_matches_the_general_search(name, preset, shortcircuit, total):
    _assert_sia_parity(
        name, _settings(preset, shortcircuit, system_partition_include_total=total)
    )


@pytest.mark.parametrize("name", WITH_BACKGROUND)
@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize(
    "background", ["CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"]
)
def test_system_search_matches_under_each_background_convention(
    name, preset, background
):
    _assert_sia_parity(
        name, _settings(preset, False, background_conditioning=background)
    )


@pytest.mark.parametrize(
    "strategy",
    [
        ["NORMALIZED_PHI"],
        ["PHI", "PARTITION_LEX"],
        ["NORMALIZED_PHI", "NEGATIVE_PHI"],
        ["SIGNED_NORMALIZED_PHI", "PARTITION_LEX"],
    ],
)
def test_system_search_matches_under_other_tie_strategies(strategy):
    for name in ("basic", "binary"):
        _assert_sia_parity(
            name, _settings("iit4_2023", False, sia_tie_resolution=strategy)
        )


@pytest.mark.parametrize(("preset", "shortcircuit", "total"), SIA_VARIANTS)
def test_system_search_matches_on_four_units(preset, shortcircuit, total):
    _assert_sia_parity(
        "binary4", _settings(preset, shortcircuit, system_partition_include_total=total)
    )


def test_the_system_search_is_used(monkeypatch):
    """The comparisons above compare two different searches."""
    spy = Spy(monkeypatch, _system_mip, "find_minimum_partition")
    with config.override(**_settings("iit4_2023", True)):
        build("binary").sia()
        assert spy.calls == 1
        with _kernels.disabled():
            build("binary").sia()
        assert spy.calls == 1


# ---- the mechanism search against the general search ----


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("keep_ties", [False, True])
def test_lazy_competitors_preserve_mechanism_ties(monkeypatch, direction, keep_ties):
    """All 121 cuts tie on normalized φ. Only the complete cut wins on raw φ."""
    units = (0, 1, 2)
    on = np.ones((8, 3))
    on[0] = 0.25
    sub = Substrate(on)
    options = {"mip_tie_resolution": ["NORMALIZED_PHI"]} if keep_ties else {}
    with IIT_4_CONFIG, config.override(precision=13, parallel=False, **options):
        with _kernels.disabled():
            reference = System(sub, (0, 0, 0)).find_mip(direction, units, units)
        evaluate = Spy(monkeypatch, _mechanism_mip, "evaluate_partition")
        create = Spy(monkeypatch, _mechanism_mip, "_materialize")
        fast = System(sub, (0, 0, 0)).find_mip(direction, units, units)
    assert mip_summary(fast) == mip_summary(reference)
    assert fast.partition_margin == 0
    assert len(fast.partition_ties) == (121 if keep_ties else 1)
    if not keep_ties:
        assert evaluate.calls == create.calls == 2


def _assert_mip_parity(name, settings, largest):
    with config.override(**settings):
        fast_system, general_system = build(name), build(name)
        for direction, mechanism, purview in pairs(fast_system, largest):
            fast = mip_summary(fast_system.find_mip(direction, mechanism, purview))
            with _kernels.disabled():
                general = mip_summary(
                    general_system.find_mip(direction, mechanism, purview)
                )
            assert fast == general, (direction, mechanism, purview)


@pytest.mark.parametrize("name", [*FAST, *WITH_BACKGROUND])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_mechanism_search_matches_the_general_search(name, shortcircuit):
    _assert_mip_parity(name, _settings("iit4_2023", shortcircuit), largest=150)


@pytest.mark.parametrize("name", ["basic", "mixed_233"])
def test_mechanism_search_matches_under_the_2026_formalism(name):
    _assert_mip_parity(name, _settings("iit4_2026", False), largest=150)


@pytest.mark.parametrize("name", WITH_BACKGROUND)
def test_mechanism_search_matches_with_a_frozen_background(name):
    _assert_mip_parity(
        name,
        _settings("iit4_2023", False, background_conditioning="CONDITION_CURRENT_STATE"),
        largest=150,
    )


@pytest.mark.parametrize(
    "strategy", [["NORMALIZED_PHI"], ["PHI", "PARTITION_LEX"], "NONE"]
)
def test_mechanism_search_matches_under_other_tie_strategies(strategy):
    _assert_mip_parity(
        "basic", _settings("iit4_2023", False, mip_tie_resolution=strategy), largest=150
    )


@pytest.mark.parametrize("name", ["binary4", "mixed_with_background", "rule110"])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_mechanism_search_matches_on_every_pair(name, shortcircuit):
    _assert_mip_parity(name, _settings("iit4_2023", shortcircuit), largest=None)


@pytest.mark.parametrize(
    ("shortcircuit", "more", "direction", "mechanism", "purview"),
    [
        (True, {}, Direction.EFFECT, (0, 1), (0, 2, 3)),
        (False, {}, Direction.EFFECT, (1, 2), (0, 1, 2, 3)),
        (
            False,
            {"mip_tie_resolution": ["PHI", "PARTITION_LEX"]},
            Direction.CAUSE,
            (0, 1, 2),
            (1,),
        ),
    ],
)
def test_margin_is_measured_to_the_nearest_partition_as_evaluated(
    shortcircuit, more, direction, mechanism, purview
):
    """Partitions that tie with each other, but not with the minimum, all count.

    For these pairs several partitions other than the reported one have the
    same normalized φ up to rounding, and the tables do not order them as
    their evaluations do. The margin is the least of their evaluated values;
    measuring it to the one the tables rank first is off in the last digits.
    """
    with config.override(**_settings("iit4_2023", shortcircuit, **more)):
        fast = mip_summary(
            build("near_tied_rivals").find_mip(direction, mechanism, purview)
        )
        with _kernels.disabled():
            general = mip_summary(
                build("near_tied_rivals").find_mip(direction, mechanism, purview)
            )
    assert general["partition_margin"] is not None
    assert fast == general


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("extra", [False, True])
def test_large_input_mean_preserves_the_selected_cause(preset, extra):
    # Each singleton has one cut. The two off-diagonal means are
    # 0.07 + 8e-14 and 0.07. A long sequential sum of the same numbers
    # in opposite orders used to give the second singleton the lead.
    n = 4096
    x = np.empty((2, 2, n))
    x[0, 0] = 0.9
    x[1, 1] = 0.07
    x[0, 1] = np.repeat([0.13, 0.01], n // 2) + 8e-14
    x[1, 0] = np.repeat([0.01, 0.13], n // 2)
    if extra:
        # An unambiguous third winner leaves the same two close rivals
        # to set its purview margin.
        x = np.stack((x, np.zeros_like(x)), axis=2)
    parents = tuple(range(x.ndim))
    factors = [np.stack((x, 1 - x), axis=-1)]
    factors.extend(np.full(k, 1 / k) for k in x.shape[1:])
    substrate = Substrate.from_factors(factors, parents=[parents] + [()] * (x.ndim - 1))
    purviews = tuple((i,) for i in parents[:-1])

    def search():
        system = System(substrate, first_state(substrate))
        cause = system.mic((0,), purviews=purviews)
        return (
            cause.purview,
            tuple(t.purview for t in cause.purview_ties),
            cause.phi,
            cause.purview_margin,
        )

    with config.override(
        **getattr(presets, preset), precision=14, parallel=False, mip_search="EXACT"
    ):
        with _kernels.disabled():
            reference = search()
        if extra:
            assert reference[0] == (2,)
        else:
            # For posterior p, the loss is p log2(2p). Evaluating this
            # from the four cell means puts (0,) ahead by 16 tolerances.
            assert reference[0] == (0,)
            assert reference[1] == ((0,),)
            assert reference[2] == pytest.approx(0.7039027626684088, abs=1e-15, rel=0)
            assert reference[3] == pytest.approx(1.6202356454e-13, abs=1.5e-15, rel=0)
        assert search() == reference


def _check_binary_cause(substrate, purviews, precision):
    def search():
        system = System(substrate, (1, 1, 1))
        cause = system.mic((0, 1, 2), purviews=purviews)
        return (
            cause.purview,
            cause.phi,
            tuple(t.purview for t in cause.purview_ties),
            cause.purview_margin,
            tuple(t.specified_state.state for t in cause.state_ties),
        )

    with (
        IIT_4_CONFIG,
        config.override(
            precision=precision,
            parallel=False,
            mip_search="EXACT",
            state_tie_resolution="NORMALIZED_PHI",
            purview_tie_resolution="PHI",
        ),
    ):
        # Logarithm rounding can vary across platforms. Use the general
        # search on this platform as the reference for the tie decision.
        with _kernels.disabled():
            reference = search()
        assert reference[1] > 0
        assert search() == reference


def test_binary_state_tie_can_change_the_winning_purview():
    # The two maximally informative histories of (0, 1) have the same
    # intact likelihood. Their best cuts lose four and two links. A change
    # of one bit in the cut probability can therefore halve the raw score
    # selected under NORMALIZED_PHI, putting (2,) ahead of (0, 1).
    off = [0.09346984627842397, 0.12471984627855837, 0.15591381553427008]
    pair = np.array([[7 / 16, 5 / 16, 6 / 16], off, off, [5 / 16, 6 / 16, 7 / 16]])
    gain = np.array([0.25, 0.5, 0.5])
    substrate = Substrate(np.vstack([pair * (1 - gain), pair * (1 + gain)]))
    _check_binary_cause(substrate, ((0, 1), (2,)), precision=13)


@pytest.mark.parametrize(("count", "precision"), [(2, 17), (3, 13)])
def test_binary_cause_rivals_are_compared_in_part_order(count, precision):
    # The cut disconnects the first receiver. Grouping the last two
    # factors reverses the ranking of (0,) and (1,). Adding (2,) turns
    # the same comparison into a test of the winner's purview margin.
    cells = np.tile([0.098, 0.146, 0.112], (8, 1))
    gains = [[0.24, 0.5, 0.7], [0.24, 0.7, 0.5], [0.4, 0.6, 0.75]]
    for i, gain in enumerate(gains):
        sign = 2 * ((np.arange(8) >> i) & 1) - 1
        cells *= 1 + sign[:, None] * gain
    purviews = tuple((i,) for i in range(count))
    _check_binary_cause(Substrate(cells), purviews, precision)


def test_large_input_mean_preserves_the_nearest_partition(monkeypatch):
    # Summing the last input with or without the output axis can
    # reverse the order of the two closest rivals at precision 13.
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
    pair = (0, 1)

    def search():
        return System(substrate, first_state(substrate)).find_mip(
            Direction.CAUSE, pair, pair
        )

    with IIT_4_CONFIG, config.override(precision=13, parallel=False, mip_search="EXACT"):
        with _kernels.disabled():
            reference = search()
        assert reference.partition_margin > 0
        expected = mip_summary(reference)
        assert mip_summary(search()) == expected
        monkeypatch.setattr(_mechanism_mip, "SEARCH_ABOVE_PARTITIONS", 0)
        assert mip_summary(search()) == expected
        monkeypatch.setattr(_few_targets_mip, "supports", lambda *_: False)
        assert mip_summary(search()) == expected


@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize(
    ("direction", "probs", "rates", "alphabet"),
    [
        # Products grouped by part and by target straddle a normalized tie.
        (
            Direction.EFFECT,
            (0.91, 0.93, 0.95),
            (0.75, 0.7499999999992456, 0.75),
            2,
        ),
        (
            Direction.CAUSE,
            (0.87, 0.89, 0.91),
            (0.75, 0.7499999999990548, 0.75),
            2,
        ),
        # The raw loss at row 67 straddles zero tolerance. Row 72 can win.
        (
            Direction.EFFECT,
            (0.872, 0.832, 0.858),
            (0.9999999999995546, 1.0000000000005569, 1.0000000000000555),
            2,
        ),
        # Even two targets can disagree when an octary mean changes order.
        (
            Direction.CAUSE,
            (0.87, 0.89),
            (0.75, 0.7499999999971778, 0.6227678571428571),
            8,
        ),
    ],
)
def test_mechanism_decisions_near_tolerance(
    monkeypatch, search, direction, probs, rates, alphabet
):
    """Match scalar arithmetic before truncation and at each tie key."""
    a, b, c = rates
    factors = []
    for j, probability in enumerate(probs):
        x = np.array(probability)
        row = (c, b, c) if j == 1 else (0.25, a, 0.25)
        if j == 1 and alphabet == 8:
            row = (a, b, c)
        for size, rate in zip((2, 2, alphabet), row, strict=True):
            x = np.multiply.outer(x, (1.0,) + (rate,) * (size - 1))
        factors.append(np.stack((x, 1 - x), axis=-1))
    if len(probs) == 2:
        factors.append(np.full((1, 1, 1, alphabet), 1.0 / alphabet))
    cm = np.zeros((3, 3), dtype=int)
    cm[:, : len(probs)] = 1
    substrate = Substrate.from_factored(FactoredTPM(factors=factors), cm=cm)
    mechanism, purview = tuple(range(len(probs))), (0, 1, 2)
    state = (0, 0, 0)
    with IIT_4_CONFIG, config.override(precision=13, shortcircuit_sia=True):
        with _kernels.disabled():
            expected = System(substrate, state).find_mip(direction, mechanism, purview)
        if search:
            monkeypatch.setattr(_mechanism_mip, "SEARCH_ABOVE_PARTITIONS", 0)
        spy = Spy(monkeypatch, _mechanism_mip, "_select_pending")
        fast = System(substrate, state).find_mip(direction, mechanism, purview)
        system = System(substrate, state)
        deferred = system.mie if direction == Direction.EFFECT else system.mic
        outer = deferred(mechanism, purviews=[purview]).ria
    assert spy.calls == 2 and spy.declined == 0
    assert mip_summary(fast) == mip_summary(expected)
    assert mip_summary(outer) == mip_summary(expected)


@pytest.mark.parametrize("shortcircuit", [True, False])
@pytest.mark.parametrize("alphabet", [2, 4])
def test_review_reuses_likelihoods_and_stops_at_first_zero(
    monkeypatch, shortcircuit, alphabet
):
    """All 2,085 partitions have the same probability and zero φ."""
    from pyphi.core import repertoire_algebra as ra

    units = tuple(range(4))
    state = (0,) * 4
    sizes = (2, 2, 2, alphabet)
    factors = [np.full((*sizes, k), 1 / k) for k in sizes]
    substrate = Substrate.from_factors(factors, parents=[units] * 4)
    with IIT_4_CONFIG, config.override(precision=15, shortcircuit_sia=shortcircuit):
        system = System(substrate, state)
        rep = system.repertoire(Direction.EFFECT, units, units)
        rows = Spy(monkeypatch, _mechanism_mip.JointPartitionTable, "partition")
        likelihoods = Spy(monkeypatch, ra, "forward_probability")
        scores = Spy(monkeypatch, _mechanism_mip, "generalized_intrinsic_difference")
        result = _mechanism_mip._select_pending(
            system, Direction.EFFECT, units, units, state, rep
        )
    assert result is not None and result.phi == 0
    if shortcircuit:
        assert rows.calls <= 1
    # One intact likelihood and at most one per target and source mask.
    assert likelihoods.calls <= 1 + (0 if alphabet == 2 else 4 * 2**4)
    assert scores.calls <= 1


def test_the_mechanism_search_is_used(monkeypatch):
    spy = Spy(monkeypatch, _mechanism_mip, "find_mip")
    with config.override(**_settings("iit4_2023", True)):
        system = build("binary")
        system.find_mip(Direction.EFFECT, (0, 1), (1, 2))
        assert spy.calls >= 1
        assert spy.declined == 0
        calls = spy.calls
        with _kernels.disabled():
            system.find_mip(Direction.EFFECT, (0, 1), (1, 2))
        assert spy.calls == calls


# ---- outside the certified domain the general search runs ----


def _another_measure(*_args):
    return 0.0


def test_searches_decline_what_they_do_not_reproduce():
    system = build("binary")
    units = system.unit_indices
    measure = generalized_intrinsic_difference
    direction = Direction.EFFECT
    with config.override(**_settings("iit4_2023", True)):
        assert _mechanism_mip.applicable(system, direction, (0, 1), (1, 2), measure)
        assert _system_mip.applicable(
            system, "DIRECTED_SET_PARTITION", measure, Direction.both()
        )
        # A mechanism given out of order, or a measure that is not the
        # generalized intrinsic difference.
        assert not _mechanism_mip.applicable(system, direction, (1, 0), (1, 2), measure)
        assert not _mechanism_mip.applicable(
            system, direction, (0, 1), (1, 2), _another_measure
        )
        assert not _system_mip.applicable(
            system, "DIRECTED_BIPARTITION", measure, Direction.both()
        )
        assert not _system_mip.applicable(
            system, "DIRECTED_SET_PARTITION", _another_measure, Direction.both()
        )
        with _kernels.disabled():
            assert not _mechanism_mip.applicable(
                system, direction, (0, 1), (1, 2), measure
            )
            assert not _system_mip.applicable(
                system, "DIRECTED_SET_PARTITION", measure, Direction.both()
            )
        with config.override({"iit.mechanism_partition_scheme": "JOINT_BIPARTITION"}):
            assert not _mechanism_mip.applicable(
                system, direction, (0, 1), (1, 2), measure
            )
        # A partitioned system is not described by the factor tables.
        cut = next(iter(directed_set_partitions(units)))
        assert not _kernels.supports(system.apply_partition(cut))


def test_another_partition_scheme_runs_the_general_search(monkeypatch):
    spy = Spy(monkeypatch, _mechanism_mip, "find_mip")
    with (
        config.override(**_settings("iit4_2023", True)),
        config.override({"iit.mechanism_partition_scheme": "JOINT_BIPARTITION"}),
    ):
        mip = build("binary").find_mip(Direction.EFFECT, (0, 1), (1, 2))
    assert spy.calls == 0
    assert mip.partition is not None


# ---- the tables hold PyPhi's partitions, in PyPhi's order ----


@pytest.mark.parametrize("n_units", [2, 3, 4, 5])
def test_system_table_is_pyphis_enumeration(n_units):
    table = _system_mip.partition_table(n_units)
    reference = list(directed_set_partitions(tuple(range(n_units))))
    assert len(table) == len(reference)
    for row, partition in enumerate(reference):
        cut_matrix = _system_mip.cut_matrix(table.severed[row], n_units)
        assert np.array_equal(cut_matrix, partition.cut_matrix(n_units)), row
        blocks = table.set_partitions[table.owner[row]]
        assert [list(block) for block in blocks] == [
            list(block) for block in partition.set_partition
        ], row


@pytest.mark.parametrize(
    ("n_mechanism", "n_purview"),
    [(m, z) for m in range(1, 5) for z in range(1, 5) if m + z <= 7],
)
def test_mechanism_table_is_pyphis_enumeration(n_mechanism, n_purview):
    mechanism = tuple(range(10, 10 + n_mechanism))
    purview = tuple(range(20, 20 + n_purview))
    table = _mechanism_mip.joint_partition_table(n_mechanism, n_purview)
    reference = list(all_joint_partitions(mechanism, purview))
    assert len(table) == len(reference)
    assert not table.inv_binary_max_phi.flags.writeable
    for row, partition in enumerate(reference):
        assert table.inv_binary_max_phi[row] == 1.0 / partition.num_connections_cut()
        built = _mechanism_mip._materialize(
            table.partition(row), mechanism, purview, None
        )
        assert built == partition
        assert built.parts == partition.parts


def test_cut_weights_agree_for_severed_and_retained_inputs():
    import math

    sizes = (2, 3, 5, 2, 3, 7)
    n = len(sizes)
    masks = np.arange(1 << n, dtype=np.uint32)
    # The same sources are cut at three targets, with no other cuts.
    severed = np.zeros((len(masks), n), dtype=np.uint32)
    severed[:, :3] = masks[:, None]
    retained = ((1 << n) - 1) ^ severed[:, :3]
    factors = np.full((3, len(masks)), 0.5)
    values = _kernels.MechanismFactors(factors, 0.125, 0.125, sizes)

    expected = []
    for mask in masks.tolist():
        cut = [size for i, size in enumerate(sizes) if mask & (1 << i)]
        expected.append(math.fsum(3 * cut.count(k) * math.log2(k) for k in set(sizes)))
    actual = _system_mip.maximum_possible_phi(severed, sizes)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(values.maximum_possible_phi(retained), expected)

    # Reduced costs accumulate weights in source order.
    inside = np.zeros(len(masks))
    for unit, size in enumerate(sizes):
        inside[(masks & (1 << unit)) != 0] += math.log2(size)
    total = math.fsum(map(math.log2, sizes))
    np.testing.assert_array_equal(values.source_weights(), total - inside)


def test_single_mechanism_table_skips_subset_enumeration():
    # There is only the complete cut, even for a purview whose subsets
    # cannot be indexed by a machine integer.
    table = _mechanism_mip.joint_partition_table(1, 65)
    assert len(table) == 1
    assert table.partition(0) == (((0,), ()), ((), tuple(range(65))))
    assert table.inv_binary_max_phi[0] == 1.0 / 65


def _search(direction, n_mechanism, n_purview, seed):
    """A search over random positive factors for a pair of the given sizes."""
    rng = np.random.default_rng(seed)
    n_sources, n_targets = (
        (n_mechanism, n_purview)
        if direction == Direction.EFFECT
        else (n_purview, n_mechanism)
    )
    values = _kernels.MechanismFactors(
        factors=rng.uniform(0.1, 0.9, size=(n_targets, 2**n_sources)),
        selectivity=0.3,
        probability=0.2,
        source_sizes=None,
    )
    return _separable_mip.Search(values, direction, n_mechanism, n_purview, 1e-13)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize(
    ("n_mechanism", "n_purview"),
    [(m, z) for m in range(1, 5) for z in range(1, 5) if m + z <= 7],
)
def test_search_enumerates_pyphis_partitions_in_order(
    direction, n_mechanism, n_purview, monkeypatch
):
    """With no threshold the search finds every partition PyPhi yields, once,
    and orders them as PyPhi does."""
    monkeypatch.setattr(_separable_mip, "_BATCH_ROWS", 2)
    monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 10**6)
    table = _mechanism_mip.joint_partition_table(n_mechanism, n_purview)
    reference = [table.partition(row) for row in range(len(table))]
    search = _search(direction, n_mechanism, n_purview, SEED)
    found = search._ordered(search.collect(0.0, 1e9), complete=True)
    assert list(found.partitions) == reference
    shared = table.mechanism_of if direction == Direction.EFFECT else table.purview_of
    assert np.array_equal(found.shared, shared)
    assert _separable_mip.last_partition(n_mechanism, n_purview) == reference[-1]
    values = search.values
    if _few_targets_mip.supports(direction, values.n_sources, values.n_targets):
        subset = _few_targets_mip.candidates(values, direction, 1e9)
        assert subset is not None
        assert list(subset.partitions) == reference
        assert np.array_equal(subset.shared, shared)


def test_fixed_size_partition_key_matches_knuth():
    from pyphi.partition import _k_partition_key
    from pyphi.partition import k_partitions

    for n in range(1, 9):
        for k in range(1, n + 1):
            previous = ()
            for parts in k_partitions(range(n), k):
                key = _k_partition_key(tuple(map(tuple, parts)), n)
                assert previous < key
                previous = key


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_ordering_skips_target_partition_tables(direction, monkeypatch):
    from pyphi import partition

    def unexpected_enumeration(*args, **kwargs):
        pytest.fail("Ordering a candidate must not enumerate target partitions")

    sizes = (3, 10) if direction == Direction.EFFECT else (10, 3)
    search = _search(direction, *sizes, SEED)
    monkeypatch.setattr(_separable_mip, "_set_partitions", unexpected_enumeration)
    monkeypatch.setattr(partition, "_visit", unexpected_enumeration)
    slots = (1, 2, 3) + (0,) * 7
    row = search.sources.blocks.index(((0,), (1,), (2,)))
    _, parts = search._locate(row, slots)
    assert parts[:3] == (((0,), (0,)), ((1,), (1,)), ((2,), (2,)))
    remainder = tuple(range(3, 10))
    if direction == Direction.EFFECT:
        assert parts[3:] == (((), remainder),)
    else:
        assert parts[3:] == ((remainder, ()), ((), ()))
    assert len(_separable_mip.last_partition(*sizes)) == min(sizes[0], sizes[1] + 1) + 1


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("n", [10, 11])
def test_noisy_parity_search_keeps_the_exact_margin(monkeypatch, direction, n):
    """Noisy parity with a stronger self-connection at each unit."""
    from pyphi.formalism import queries

    def no_scalar(*args, **kwargs):
        pytest.fail("Noisy parity must stay in the exact search.")

    monkeypatch.setattr(queries, "_find_mip_single_state", no_scalar)
    units = tuple(range(n))
    states = np.arange(2**n)[:, None] >> np.arange(n) & 1
    parity = states.sum(axis=1, keepdims=True) % 2
    off = 0.875 * 0.25**states * 0.5**parity
    with IIT_4_CONFIG, config.override(parallel=False, precision=13):
        from pyphi import estimate_analysis

        sub = Substrate(1 - off)
        estimate_analysis(sub, (0,) * n, compute="ces")
        system = System(sub, (0,) * n)
        mip = system.find_mip(direction, units, units)
        assert _mechanism_mip._may_search(direction, n, n)
        assert _mechanism_mip._may_search(direction, 11, 11, binary=False)
        assert not _mechanism_mip._may_search(direction, 17, 11, binary=False)

    # With a proper subset of inputs the OFF factor retains 3/4 of its
    # intact value if the self-link survives, at most (3/4)**2 otherwise.
    # Losing a self-link thus adds at least one more log loss for at most
    # one more cut. A whole source block in the cause direction requires
    # at least one orphan, each losing log2(32/15) for ten cuts.
    # Singletons keeping their own links win. Merging two is next.
    selectivity = 0.875**n
    if direction == Direction.CAUSE:
        selectivity /= off.prod(axis=1).sum()
    phi = selectivity * n * np.log2(4 / 3)
    k = n * (n - 1)
    assert tuple(mip.specified_state.state) == (0,) * n
    assert len(mip.partition_ties) == 1
    assert mip.partition.num_connections_cut() == k
    assert mip.phi == pytest.approx(phi, abs=1e-13)
    assert mip.partition_margin == pytest.approx(phi / (k - 2) - phi / k, abs=1e-14)


@pytest.mark.parametrize(
    ("direction", "s", "t"),
    [
        (d, s, t)
        for d in Direction.both()
        for s, t in [(2, 11), (2, 16), (11, 2), (16, 2), (11, 3)]
    ]
    + [(Direction.EFFECT, 16, 1)],
)
def test_asymmetric_exact_search_preserves_winner_and_margin(
    direction, s, t, monkeypatch
):
    from pyphi.formalism import queries

    def no_scalar(*args, **kwargs):
        pytest.fail("The asymmetric search fell back to exhaustive enumeration")

    monkeypatch.setattr(queries, "_find_mip_single_state", no_scalar)
    n = max(s, t)
    sources, targets = tuple(range(s)), tuple(range(t))
    if s > 2:
        monkeypatch.setattr(_separable_mip, "_set_partitions", no_scalar)
    # Only the last input is weak for one target. Otherwise same-parity
    # links are strong. At all OFF, a cut multiplies the probability by
    # 7/8 per weak link, 5/8 per strong one.
    responses = []
    for target in targets:
        off = np.array(0.875)
        for source in sources:
            weak = source == s - 1 if t == 1 else source % 2 != target % 2
            off = np.multiply.outer(off, [1.0, 0.75 if weak else 0.25])
        responses.append(off)
    shape = (2,) * s + (1,) * (n - s) + (2,)
    factors = [np.stack((p, 1 - p), axis=-1).reshape(shape) for p in responses]
    factors.extend(np.full((1,) * n + (2,), 0.5) for _ in range(n - t))
    cm = np.zeros((n, n), dtype=int)
    cm[:s, :t] = 1
    cause = direction == Direction.CAUSE
    mechanism, purview = (targets, sources) if cause else (sources, targets)
    with IIT_4_CONFIG, config.override(parallel=False, precision=13):
        larger = (4, n) if cause else (n, 4)
        assert _mechanism_mip._may_search(direction, *larger)
        assert _mechanism_mip._may_search(direction, *larger, binary=False)
        assert not _mechanism_mip._may_search(direction, 17, 4, binary=False)
        assert not _mechanism_mip._may_search(direction, 17, 2)
        assert not _mechanism_mip._may_search(direction, 2, 17)
        sub = Substrate.from_factored(FactoredTPM(factors=factors), cm=cm)
        system = System(sub, (0,) * n)
        mip = system.find_mip(direction, mechanism, purview)
        winner = (system.mic if cause else system.mie)(mechanism, purviews=[purview])

    # Cutting only weak links wins. Cutting one extra strong link dilutes
    # its penalty over k + 1 links, closer than swapping one link.
    k = 1 if t == 1 else sum(i % 2 != j % 2 for i in sources for j in targets)
    selectivity = 0.875**t
    if cause:
        selectivity /= np.prod(responses, axis=0).sum()
    phi = selectivity * k * np.log2(8 / 7)
    margin = selectivity * np.log2(7 / 5) / (k + 1)
    assert tuple(mip.specified_state.state) == (0,) * len(purview)
    assert len(mip.partition_ties) == 1
    assert mip.partition.num_connections_cut() == k
    assert mip.phi == pytest.approx(phi, abs=1e-13)
    assert mip.normalized_phi == pytest.approx(phi / k, abs=1e-14)
    assert mip.partition_margin == pytest.approx(margin, abs=1e-14)
    assert winner.partition == mip.partition
    assert winner.phi == mip.phi


@pytest.mark.parametrize("direction", Direction.both())
def test_three_target_prefixes_match_all_cuts(monkeypatch, direction):
    """Check pruning across batches, including two winners with a shared prefix."""
    monkeypatch.setattr(_few_targets_mip, "_BATCH_BITS", 2)
    effect = direction == Direction.EFFECT
    m, z = (4, 3) if effect else (3, 4)
    table = _mechanism_mip.joint_partition_table(m, z)
    masks = table.mechanism_of if effect else table.purview_of
    # A target keeps a source block, its complement or neither.
    two_blocks = [any(set(row) <= {0, a, 15 ^ a} for a in range(8)) for row in masks]
    rng = np.random.default_rng(SEED)
    for i in range(8):
        costs = rng.integers(-4, 9, size=(3, 16)).astype(float)
        if i == 0:
            costs[:2] = 1
            costs[:2, 0] = 0
            costs[2] = 0
        if effect:
            costs[:, -1] = np.inf
        totals = costs[np.arange(3), masks].sum(axis=1)
        best = _few_targets_mip._cheapest(costs, effect)
        assert not np.array_equal(best[0], best[1])
        np.testing.assert_array_equal(
            np.sort(costs[np.arange(3), best].sum(axis=1)), np.sort(totals)[:2]
        )
        found = _few_targets_mip._collect(costs, effect)
        assert sorted(found) == sorted(map(tuple, masks[totals <= 0]))

        trial = _few_targets_mip._two_block_trial(costs, direction)[0]
        assert np.any(np.all(masks == trial, axis=1))
        assert costs[np.arange(3), trial].sum() == min(totals[two_blocks])


@pytest.mark.parametrize("direction", Direction.both())
def test_three_target_cutoff_uses_a_legal_trial(direction, monkeypatch):
    """Only a legal cut can discard a losing purview."""
    n = 10
    shape = (n, 3) if direction == Direction.EFFECT else (3, n)
    # A full block alone has no loss. Every legal cut loses exactly
    # one bit per severed link, with selectivity 1/2.
    weights = _kernels.binary_source_weights(n)
    factors = np.tile(np.exp2(-weights), (3, 1))
    values = _kernels.MechanismFactors(factors, 0.5, 1.0, None)

    def unexpected(*args, **kwargs):
        pytest.fail("A cutoff should never require every source partition")

    with IIT_4_CONFIG, config.override(precision=13):
        monkeypatch.setattr(_separable_mip, "_set_partitions", unexpected)
        monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 1)
        # Every normalized score is 0.5, giving an upper bound of 15.
        with pytest.raises(_separable_mip.BelowCutoff):
            _mechanism_mip._searched(values, direction, *shape, False, phi_cutoff=16)
        # Below that bound even a trial with every target preferring
        # the full source set must continue on to collect ties.
        with pytest.raises(_separable_mip.TooManyPartitions):
            _mechanism_mip._searched(values, direction, *shape, False, phi_cutoff=14)


def test_purview_cutoff_continues_past_a_small_positive_partition():
    # At precision 6, each total cut has K = 42 and φ close to 62.7e-6.
    # The next cut isolates unit 0, with K = 2 and φ = 0.995e-6.
    # Both losses are positive. The ordinary sweep must continue to
    # the strictly smaller ratio obtained by cutting just the weak inputs.
    sizes = (2, 4, 4, 4, 4, 8, 8, 8, 8)
    factors = []
    parents = []
    for total in (62.6, 62.7, 62.8):
        for inputs in ((0, 1, 3, 5, 7), (0, 2, 4, 6, 8)):
            p = np.array(0.75)
            losses = (0.4975, (total - 0.995) / 2 - 0.009, 0.003, 0.003, 0.003)
            for source, loss in zip(inputs, losses, strict=True):
                k = sizes[source]
                rate = (k * 2 ** (-loss * 1e-6 / 0.75**2) - 1) / (k - 1)
                p = np.multiply.outer(p, [1.0] + [rate] * (k - 1))
            table = np.zeros((*p.shape, sizes[len(factors)]))
            table[..., 0], table[..., 1] = p, 1 - p
            factors.append(table)
            parents.append(inputs)
    for size in sizes[len(factors) :]:
        factors.append(np.full(size, 1 / size))
        parents.append(())
    substrate = Substrate.from_factors(factors, parents=parents)
    mechanism = tuple(range(len(sizes)))
    purviews = ((0, 1), (2, 3), (4, 5))

    def search():
        system = System(substrate, first_state(substrate))
        return system.mie(mechanism, purviews=purviews)

    with (
        IIT_4_CONFIG,
        config.override(
            parallel=False,
            mip_search="EXACT",
            precision=6,
            shortcircuit_sia=True,
        ),
    ):
        with _kernels.disabled():
            reference = search()
        actual = search()
    assert tuple(x.purview for x in reference.purview_ties) == purviews
    assert tuple(x.purview for x in actual.purview_ties) == purviews
    assert actual.purview == reference.purview == purviews[0]
    assert actual.phi == reference.phi
    assert actual.purview_margin == reference.purview_margin == 0.0
    assert actual.phi == pytest.approx(12e-9, abs=1e-14, rel=0)


@pytest.mark.parametrize("targets", [2, 3, 4])
def test_shortcircuit_at_complete_cut_needs_no_search(targets, monkeypatch):
    def unexpected_search(*args, **kwargs):
        pytest.fail("The complete cut already stops the sweep")

    # All rows tie. The first is the same in both search methods.
    factors = np.full((targets, 1 << 10), 0.5)
    probability = 0.5**targets
    values = _kernels.MechanismFactors(factors, probability, probability, None)
    monkeypatch.setattr(_few_targets_mip, "candidates", unexpected_search)
    monkeypatch.setattr(_separable_mip, "_set_partitions", unexpected_search)
    with IIT_4_CONFIG:
        result = _mechanism_mip._searched(values, Direction.EFFECT, 10, targets, True)
    assert result is not None
    shared, signed, partition, complete, _, _ = result
    np.testing.assert_array_equal(shared, np.zeros((1, targets), dtype=int))
    np.testing.assert_array_equal(signed, [0.0])
    assert partition(0) == ((tuple(range(10)), ()), ((), tuple(range(targets))))
    assert not complete


def _separable_cause_cases():
    # Each pair gives the observed unit's ON likelihood at (1, 1) and
    # everywhere else. Rescaling a pair leaves the posterior and all
    # cut ratios unchanged. Only the first two units are weak.
    eps = 2.0**-53
    weak = (0.5, 0.5 - eps)
    other = (0.75 - 96 * eps, 0.75 - 114 * eps)
    strong = [(0.5, 2.0**-11)] * 7
    yield 15, True, [weak, other, *strong], 0
    # A large negative log at one unit can hide the stopping point.
    yield 15, True, [weak, np.ldexp(other, -900), *strong], 0
    # Nine smaller shifts can discard the winner even without stopping.
    yield 16, False, np.ldexp([other, weak, *strong], -100), 1
    # The rounded products coincide even though the first unit's own
    # log ratio exceeds the configured tolerance.
    yield 17, True, [(0.75 - eps, 0.75 - 2 * eps), (0.6675, 2.0**-11), *strong], 0


@pytest.mark.parametrize(
    ("precision", "stop", "cells", "detached"), list(_separable_cause_cases())
)
def test_separable_search_keeps_the_winning_cause(
    monkeypatch, precision, stop, cells, detached
):
    mechanism = tuple(range(9))
    purview = (0, 1)
    factors = []
    for intact, other in cells:
        p = np.full((2, 2), other)
        p[1, 1] = intact
        factors.append(np.stack((1 - p, p), axis=-1))
    substrate = Substrate.from_factors(factors, parents=[purview] * 9)
    with IIT_4_CONFIG, config.override(precision=precision, shortcircuit_sia=stop):
        spy = Spy(monkeypatch, _separable_mip.Search, "candidates")
        system = System(substrate, (1,) * 9)
        result = system.find_mip(Direction.CAUSE, mechanism, purview)
    assert spy.calls == 1 and spy.declined == 0
    assert result.partition.num_connections_cut() == 2
    assert any(p.mechanism == (detached,) and not p.purview for p in result.partition)
    # Uniformly noising two inputs replaces a with (a + 3b) / 4.
    # Form the relative difference before rounding either product.
    a, b = (Fraction(float(x)) for x in cells[detached])
    expected = (
        result.selectivity * np.log1p(float(3 * (a - b) / (a + 3 * b))) / np.log(2)
    )
    assert result.phi == pytest.approx(expected, abs=0, rel=1e-14)
    assert result.partition_margin > 0


def test_single_cause_receiver_can_only_take_the_complete_cut():
    # OFF probabilities 3/4, 1/2, 1/2, 1/4. Both singleton blocks
    # beat the empty slot, but neither splits the mechanism.
    factors = np.array([[0.5, 0.625, 0.625, 0.75]])
    values = _kernels.MechanismFactors(factors, 0.375, 0.75, None)
    search = _separable_mip.Search(values, Direction.CAUSE, 1, 2, 1e-13)
    with IIT_4_CONFIG:
        assert search.minimum_ratio() == search.complete_ratio
        found = search.candidates(shortcircuit=False)
    assert found is not None
    np.testing.assert_array_equal(found.shared, [[0]])


def test_cause_rival_can_change_which_receiver_loses_the_best_block():
    # OFF columns (48,16,44,12) and (49,15,45,11) in units of 1/64.
    # Both receivers prefer source 0. The two cheapest legal cuts keep
    # it at opposite receivers. Each cuts three links, selectivity 1/2.
    factors = np.array([[30, 46, 32, 48], [30, 47, 32, 49]]) / 64
    values = _kernels.MechanismFactors(factors, 0.5, 48 * 49 / 64**2, None)
    search = _separable_mip.Search(values, Direction.CAUSE, 2, 2, 1e-13)
    with IIT_4_CONFIG:
        found = search.candidates(shortcircuit=False)
        step = search._next_step_hint(search.floor)
        rivals = search.beyond()
    assert found is not None and rivals is not None
    np.testing.assert_array_equal(found.shared, [[0, 1]])
    assert 0 < step / 2 <= np.log2(47 / 46) / 6
    assert [1, 0] in rivals.shared.tolist()


def test_tied_detour_changes_the_shared_mask(monkeypatch):
    """Swapping equal keys must still take one receiver off the common block."""
    # Masks 14 and 16 tie at reduced cost zero but cut different numbers
    # of links. A legal assignment uses both. Keeping 14 twice yields zero.
    factors = np.full((2, 32), 5 / 32)
    factors[:, [14, 16, 31]] = [0.5, 0.25, 0.5]
    values = _kernels.MechanismFactors(factors, 0.5, 0.25, None)
    search = _separable_mip.Search(values, Direction.CAUSE, 2, 5, 1e-13)
    masks = np.array([[0, 1, 14, 16]])

    def reverse_ties(a, axis):
        # A permissible ordering with mask 16 first and argmin's mask 14 second.
        return a.shape[axis] - 1 - np.flip(a, axis).argsort(axis=axis, kind="stable")

    with IIT_4_CONFIG, monkeypatch.context() as patch:
        patch.setattr(np, "argsort", reverse_ties)
        ratio, _ = search._dinkelbach_step(masks, 0.25, np.arange(2))
    assert ratio == 0.5 / 6


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_tied_cause_detour_cannot_prune_the_winning_purview(preset):
    # Averaging out unit 9 restores the same column for both receivers.
    # At one search step the two receivers are indifferent between
    # masks 224 and 256. Taking 224 twice gives an illegal cutoff.
    x = np.arange(512)
    a, b, c = (x & 31) != 0, (x & 224) != 0, (x & 256) != 0
    base = np.select(
        [x == 0, b & c, a, b],
        [0.5, 0.5195702585808119, 0.5000169222522188, 0.5673508572891564],
        default=0.53142560498733,
    )
    tpm = np.tile(base[:, None], (2, 10))
    bias = 2 - 2 * (((x >> 5) & 1) + ((x >> 6) & 1))
    tpm[:512, 1] = 1 - (0.496 + bias / 65536)
    tpm[512:, 1] = 2 * base - tpm[:512, 1]
    purviews = ((5, 9), (6, 9), tuple(range(9)))
    with config.override(**getattr(presets, preset), parallel=False, precision=13):
        system = System(Substrate(tpm), (0,) * 10)
        winner = system.mic((0, 1), purviews=purviews)
    # Of 3**9 legal assignments, only (224, 256) and its reverse minimize.
    assert winner.purview == purviews[2]
    assert len(winner.purview_ties) == 1
    assert tuple(winner.specified_state.state) == (0,) * 9
    assert winner.partition.num_connections_cut() == 14
    assert winner.phi == pytest.approx(1.386856558045867e-5, abs=1e-13)
    assert winner.purview_margin == pytest.approx(2.61761087859493e-6, abs=1e-13)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_block_bounds_keep_every_competitive_partition(direction):
    """Two groups prefer complementary masks, then one preference ties."""
    n = 8
    factors = np.full((n, 1 << n), 0.375)
    factors[:, -1] = 0.875
    factors[:4, 3] = factors[4:, -4] = 0.8125
    factors[0, -4] = 0.8125
    values = _kernels.MechanismFactors(factors, 0.37, 0.875**n, None)
    with IIT_4_CONFIG:
        search = _separable_mip.Search(values, direction, n, n, 1e-13)
        ratio = search.minimum_ratio()
        assert ratio is not None
        costs = search._reduced(ratio)
        masks = search.sources.masks
        exact = search._batch_bounds(costs, masks)
        relaxed = search._block_bounds(costs)
        for column in masks[:, 1:].T:
            assert np.all(relaxed[column] <= exact)
        refined = search._row_bounds(costs, masks)
        near = exact + search.offset <= 1e-13
        assert near.any()
        np.testing.assert_array_equal(refined[near], exact[near])
        assert np.all(refined[~near] + search.offset > 0)
        assert np.count_nonzero(refined < exact) > len(masks) // 2


def test_complete_cut_uses_only_one_source_partition(monkeypatch):
    # Noisy parity loses exactly the same amount at every proper subset
    # of inputs. The complete cut wins on its denominator. Every source
    # partition admits the all-empty assignment. Only one is legal.
    n = 6
    factors = np.full((n, 1 << n), 0.5)
    factors[:, -1] = 0.75
    values = _kernels.MechanismFactors(factors, 0.75**n, 0.75**n, None)
    search = _separable_mip.Search(values, Direction.EFFECT, n, n, 1e-13)
    gather = search._terms

    def bounded(costs, masks):
        assert len(masks) <= 17
        return gather(costs, masks)

    monkeypatch.setattr(_separable_mip, "_BATCH_ROWS", 17)
    monkeypatch.setattr(search, "_terms", bounded)
    visits = Spy(monkeypatch, search, "_descend")
    with IIT_4_CONFIG:
        found = search.candidates(shortcircuit=False)
    assert found is not None and found.complete
    np.testing.assert_array_equal(found.shared, np.zeros((1, n), dtype=int))
    assert visits.calls == 1


def test_search_gives_up_rather_than_gather_too_many(monkeypatch):
    monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 10)
    search = _search(Direction.EFFECT, 3, 3, SEED)
    with pytest.raises(_separable_mip.TooManyPartitions):
        search.collect(0.0, 1e9)
    with pytest.raises(_separable_mip.TooManyPartitions):
        _few_targets_mip.candidates(search.values, Direction.EFFECT, 1e9)


def _crowded(monkeypatch):
    """Trigger the overflow path on a small pair that can be checked exhaustively."""
    monkeypatch.setattr(_mechanism_mip, "SEARCH_ABOVE_PARTITIONS", 0)
    monkeypatch.setattr(_mechanism_mip, "MAX_TABULATED_PARTITIONS", 0)

    def overflow(*args, **kwargs):
        raise _separable_mip.TooManyPartitions

    monkeypatch.setattr(_separable_mip.Search, "candidates", overflow)
    monkeypatch.setattr(_few_targets_mip, "candidates", overflow)
    return Spy(monkeypatch, _mechanism_sweep, "repeated_scores")


@pytest.mark.parametrize("shortcircuit", [False, True])
@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_crowded_sweep_matches_scalar(monkeypatch, direction, shortcircuit):
    replay = _crowded(monkeypatch)
    pair = direction, (0, 1, 2), (0, 1, 2)
    with IIT_4_CONFIG, config.override(shortcircuit_sia=shortcircuit, parallel=False):
        with _kernels.disabled():
            reference = build("binary").find_mip(*pair)
        actual = build("binary").find_mip(*pair)
    assert replay.calls == 1 and not replay.declined
    assert mip_summary(actual) == mip_summary(reference)
    if direction == Direction.CAUSE:
        assert (actual.partition_margin is None) == shortcircuit
    else:
        assert actual.partition_margin > 0


@pytest.mark.parametrize(
    ("name", "strategy"),
    [("mixed_233", ["NORMALIZED_PHI", "NEGATIVE_PHI"]), ("binary", ["NORMALIZED_PHI"])],
)
def test_crowded_sweep_respects_scope(monkeypatch, name, strategy):
    replay = _crowded(monkeypatch)
    pair = Direction.EFFECT, (0, 2), (0, 1, 2)
    with IIT_4_CONFIG, config.override(mip_tie_resolution=strategy, parallel=False):
        with _kernels.disabled():
            reference = build(name).find_mip(*pair)
        actual = build(name).find_mip(*pair)
    assert not replay.calls
    assert mip_summary(actual) == mip_summary(reference)


@pytest.mark.parametrize(
    ("limit", "cap"), [("_MAX_SIDE", 2), ("_MAX_PROBABILITIES", 1), ("_MAX_TIES", 0)]
)
def test_crowded_sweep_declines_at_its_limits(monkeypatch, limit, cap):
    replay = _crowded(monkeypatch)
    monkeypatch.setattr(_mechanism_sweep, limit, cap)
    pair = Direction.EFFECT, (0, 1, 2), (0, 1, 2)
    with IIT_4_CONFIG, config.override(parallel=False):
        with _kernels.disabled():
            reference = build("binary").find_mip(*pair)
        actual = build("binary").find_mip(*pair)
    assert replay.calls == replay.declined == 1
    assert mip_summary(actual) == mip_summary(reference)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("swap", [True, False])
def test_crowded_sweep_stops_on_last_or_penultimate_cut(monkeypatch, direction, swap):
    # Noisy cross-COPY reaches zero on the last row, self-COPY one row earlier.
    x = np.arange(8)
    columns = (2, 1, 0) if swap else (0, 1, 2)
    on = np.stack([(x >> i) & 1 for i in columns], axis=1)
    sub = Substrate(0.125 + 0.75 * on)
    pair = direction, (0, 2), (2,)
    replay = _crowded(monkeypatch)
    with IIT_4_CONFIG, config.override(shortcircuit_sia=True, parallel=False):
        with _kernels.disabled():
            ref = System(sub, (1, 0, 1), subset=(0, 2)).find_mip(*pair)
        got = System(sub, (1, 0, 1), subset=(0, 2)).find_mip(*pair)
    assert replay.calls == 1 and not replay.declined
    assert mip_summary(got) == mip_summary(ref)
    assert tuple(got.specified_state.state) == (1,)
    if swap:
        assert got.partition_margin > 0
    else:
        assert got.partition_margin is None


def test_crowded_sweep_uses_the_direct_purview_selectivity(monkeypatch):
    # The marginal of the union rounds differently from the direct repertoire.
    # Keep the scalar fallback's specification, selectivity and margins.
    on = (
        np.array(
            [
                [7, 9, 8, 5],
                [9, 9, 9, 1],
                [5, 6, 3, 4],
                [6, 8, 6, 2],
                [7, 8, 2, 5],
                [4, 9, 1, 5],
                [9, 4, 2, 8],
                [9, 9, 9, 4],
                [7, 9, 6, 9],
                [6, 2, 5, 6],
                [3, 7, 4, 9],
                [2, 6, 1, 2],
                [5, 5, 5, 5],
                [8, 5, 4, 9],
                [8, 4, 2, 3],
                [2, 5, 6, 6],
            ]
        )
        / 10
    )
    sub = Substrate(on)

    def analyze():
        system = System(sub, (1, 0, 1, 0), subset=(0, 2, 3))
        return system.find_mice(
            Direction.EFFECT, (0, 2), purviews=[(0, 3), (2, 3), (0, 2, 3)]
        )

    replay = _crowded(monkeypatch)
    with IIT_4_CONFIG, config.override(parallel=False, precision=13):
        with _kernels.disabled():
            ref = analyze()
        got = analyze()
    assert replay.calls and not replay.declined
    assert got.purview == ref.purview == (2, 3)
    assert got.selectivity == ref.selectivity
    assert mip_summary(got) == mip_summary(ref)
    assert got.purview_margin == ref.purview_margin


def test_crowded_sweep_handles_a_real_overflow(monkeypatch):
    # The detector gives all 245,523 cuts the same normalized effect.
    # The complete cut is the unique largest raw loss.
    from pyphi.formalism import queries

    on = np.ones((64, 6))
    on[0] = 0.25
    m, z = tuple(range(6)), tuple(range(5))
    replay = Spy(monkeypatch, _mechanism_sweep, "repeated_scores")

    def no_scalar(*args, **kwargs):
        pytest.fail("The 6 by 5 detector must fit the repeated-score sweep.")

    monkeypatch.setattr(queries, "_find_mip_single_state", no_scalar)
    with IIT_4_CONFIG, config.override(parallel=False):
        mip = System(Substrate(on), (0,) * 6).effect_mip(m, z)
    assert replay.calls == 1 and not replay.declined
    assert mip.partition.num_connections_cut() == 30
    assert len(mip.partition_ties) == 1 and mip.partition_margin == 0
    assert mip.phi == 30 * 0.75**5


# ---- the search for large pairs against the table ----


def _assert_search_matches_table(system, chosen, monkeypatch, shortcircuit):
    spy = Spy(monkeypatch, _mechanism_mip, "_searched")
    with config.override(**_settings("iit4_2023", shortcircuit)):
        # Every pair from the table alone, then every pair from the search.
        monkeypatch.setattr(_mechanism_mip, "SEARCH_ABOVE_PARTITIONS", 10**12)
        tabulated = [mip_summary(system.find_mip(*pair)) for pair in chosen]
        assert spy.calls == 0
        monkeypatch.setattr(_mechanism_mip, "SEARCH_ABOVE_PARTITIONS", 0)
        for pair, expected in zip(chosen, tabulated, strict=True):
            assert mip_summary(system.find_mip(*pair)) == expected, pair
    # The search ran for every pair and decided nearly all of them itself.
    assert spy.calls >= len(chosen)
    assert spy.declined <= spy.calls // 10


def _sample(candidates, count, seed):
    rng = np.random.default_rng(seed)
    if len(candidates) <= count:
        return candidates
    chosen = rng.choice(len(candidates), size=count, replace=False)
    return [candidates[index] for index in sorted(chosen)]


@pytest.mark.parametrize("shortcircuit", [True, False])
def test_search_matches_the_table_on_small_pairs(shortcircuit, monkeypatch):
    system = build("binary4")
    _assert_search_matches_table(
        system,
        _sample(list(pairs(system, largest=500)), 120, SEED),
        monkeypatch,
        shortcircuit,
    )


@pytest.mark.parametrize("shortcircuit", [True, False])
def test_search_matches_the_table_on_mixed_alphabets(shortcircuit, monkeypatch):
    monkeypatch.setattr(_separable_mip, "_BATCH_ROWS", 2)
    system = build("mixed_233")
    _assert_search_matches_table(system, list(pairs(system)), monkeypatch, shortcircuit)


@pytest.mark.parametrize("shortcircuit", [True, False])
def test_search_matches_the_table_from_three_to_five_units(shortcircuit, monkeypatch):
    """Pairs from 3 over 3 to 5 over 5 of a 5-unit substrate."""
    substrate = random_substrate(SEED, (2,) * 5, 0.6)
    system = System(substrate, first_state(substrate))
    large = [pair for pair in pairs(system) if len(pair[1]) >= 3 and len(pair[2]) >= 3]
    _assert_search_matches_table(
        system, _sample(large, 40, SEED), monkeypatch, shortcircuit
    )


@pytest.mark.parametrize("shortcircuit", [True, False])
def test_search_matches_the_table_on_fig6d(shortcircuit, monkeypatch):
    system = examples.iit4_2023_fig6d_system()
    _assert_search_matches_table(
        system,
        _sample(list(pairs(system, largest=10_000)), 60, SEED),
        monkeypatch,
        shortcircuit,
    )


@pytest.mark.slow
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_search_matches_the_table_on_every_pair_of_five_units(shortcircuit, monkeypatch):
    substrate = random_substrate(SEED + 1, (2,) * 5, 0.6)
    system = System(substrate, first_state(substrate))
    _assert_search_matches_table(system, list(pairs(system)), monkeypatch, shortcircuit)


def test_search_matches_the_general_search_on_a_pair_too_large_to_tabulate(monkeypatch):
    """Five mechanism units over six purview units: 245,491 partitions."""
    spy = Spy(monkeypatch, _mechanism_mip, "_searched")
    system = examples.iit4_2023_fig6d_system()
    pair = (Direction.CAUSE, (0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5))
    with config.override(**_settings("iit4_2023", True)):
        fast = mip_summary(system.find_mip(*pair))
        with _kernels.disabled():
            general = mip_summary(examples.iit4_2023_fig6d_system().find_mip(*pair))
    assert spy.calls >= 1
    assert spy.declined == 0
    assert fast == general


# ---- deferred purview materialization in find_mice ----


@pytest.mark.parametrize(
    "name",
    [
        "basic",
        "rule110",
        "binary",
        "binary4",
        "near_tied_rivals",
        "mixed_233",
        "binary_with_background",
        "mixed_with_background",
    ],
)
@pytest.mark.parametrize(
    "purview_strategy",
    ["PHI", ["PHI", "PURVIEW_SIZE"], "NORMALIZED_PHI"],
)
def test_deferred_find_mice_matches_exhaustive(name, purview_strategy, monkeypatch):
    """Deferred losing-purview materialization matches exhaustive find_mice."""
    spy = Spy(monkeypatch, _mechanism_mip, "find_mice_from_tables")
    settings = _settings("iit4_2026", True, purview_tie_resolution=purview_strategy)
    system = build(name)
    pairs_list = [
        (direction, mech)
        for mech in powerset(system.unit_indices, nonempty=True)
        for direction in Direction.both()
    ]
    with config.override(**settings):
        fast_results = [
            system.find_mice(direction, mech) for direction, mech in pairs_list
        ]
        assert spy.calls >= 1
        assert spy.declined == 0
        with _kernels.disabled():
            general_results = [
                system.find_mice(direction, mech) for direction, mech in pairs_list
            ]
    for pair, fast, general in zip(
        pairs_list, fast_results, general_results, strict=True
    ):
        if general.phi == 0.0 and _dependence.candidate_purviews(system, *pair)[1]:
            # The fast search leaves out some of the purviews tied at φ = 0.
            assert fast.phi == 0.0
            assert fast.purview in ((), *(t.purview for t in general.purview_ties))
            continue
        assert fast.purview == general.purview
        assert fast.phi == pytest.approx(general.phi, rel=1e-12, abs=1e-12)
        assert fast.partition == general.partition
        if general.partition_margin is None:
            assert fast.partition_margin is None
        else:
            assert fast.partition_margin == pytest.approx(
                general.partition_margin, rel=1e-12, abs=1e-12
            )
        if general.purview_margin is None:
            assert fast.purview_margin is None
        else:
            assert fast.purview_margin == pytest.approx(
                general.purview_margin, rel=1e-12, abs=1e-12
            )
        assert len(fast.purview_ties or ()) == len(general.purview_ties or ())


# ---- the streamed system search against the tabulated one ----


def _disable_system_dp(monkeypatch):
    """Force the streamed fallback path by having the DP search decline."""
    monkeypatch.setattr(_system_dp, "search_rows", lambda *_a, **_kw: None)


@pytest.mark.parametrize("name", ["binary", "binary4", "mixed_233", "rule110"])
@pytest.mark.parametrize(("preset", "shortcircuit", "total"), SIA_VARIANTS)
def test_streamed_search_matches_the_tabulated_search(
    name, preset, shortcircuit, total, monkeypatch
):
    spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
    settings = _settings(preset, shortcircuit, system_partition_include_total=total)
    with config.override(**settings):
        tabulated = sia_summary(build(name).sia())
        assert spy.calls == 0
        # Small blocks, so that the sweep crosses many block boundaries.
        _disable_system_dp(monkeypatch)
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        monkeypatch.setattr(_system_mip, "_SET_PARTITIONS_PER_BLOCK", 3)
        streamed = sia_summary(build(name).sia())
    assert spy.calls == 1
    assert spy.declined == 0
    assert streamed == tabulated


@pytest.mark.parametrize("n_units", [5, 6])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_streamed_search_matches_on_larger_systems(n_units, shortcircuit, monkeypatch):
    substrate = random_substrate(SEED + n_units, (2,) * n_units, 0.6)
    state = first_state(substrate)
    with config.override(**_settings("iit4_2023", shortcircuit)):
        tabulated = sia_summary(System(substrate, state).sia())
        _disable_system_dp(monkeypatch)
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        monkeypatch.setattr(_system_mip, "_SET_PARTITIONS_PER_BLOCK", 17)
        spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
        streamed = sia_summary(System(substrate, state).sia())
    assert spy.calls == 1 and spy.declined == 0
    assert streamed == tabulated


@pytest.mark.parametrize("path", ["table", "stream", "dp"])
def test_runner_up_uses_the_configured_precision(path, monkeypatch):
    # The nearest two eligible scores are about 4.7e-5 apart. The second
    # has the smaller partition key and wins their tie at precision four.
    from test.conftest import IIT_4_CONFIG

    substrate = random_substrate(3, (2, 2, 2))
    with IIT_4_CONFIG, config.override(precision=4, shortcircuit_sia=False):
        with _kernels.disabled():
            expected = System(substrate, (0, 0, 0)).sia()
        if path != "table":
            monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        if path == "stream":
            _disable_system_dp(monkeypatch)
            monkeypatch.setattr(_system_mip, "_MAX_ROWS_PER_BLOCK", 5)
        spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
        actual = System(substrate, (0, 0, 0)).sia()
    assert spy.calls == (path == "stream")
    assert actual.partition == expected.partition
    assert actual.partition_margin == expected.partition_margin
    assert actual.runner_up == expected.runner_up


def test_streamed_search_gives_up_rather_than_keep_too_many(monkeypatch):
    """Under a strategy with no tie-breaking order, every partition of a
    reducible system ties and none can be dropped."""
    _disable_system_dp(monkeypatch)
    monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
    monkeypatch.setattr(_system_mip, "MAX_KEPT_ROWS", 2)
    spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
    with config.override(**_settings("iit4_2023", False)):
        streamed = sia_summary(build("binary").sia())
        with _kernels.disabled():
            general = sia_summary(build("binary").sia())
    assert spy.declined == spy.calls == 1
    assert streamed == general


# ---- the O(4^n) Dinkelbach-DP system search against the tabulated one ----


@pytest.mark.parametrize("n_units", [2, 3, 4, 5])
def test_dp_canonical_order_matches_pyphi_enumeration(n_units):
    """The linear set-partition order key and last-partition check match PyPhi."""
    table = _system_mip.partition_table(n_units)
    last_row = len(table) - 1
    prev_key = None
    for row in range(len(table)):
        blocks = table.set_partitions[table.owner[row]]
        masks = [sum(1 << u for u in block) for block in blocks]
        part_key, ordered = _system_dp._canonical_partition(
            list(reversed(masks)), n_units
        )
        assert ordered == blocks
        sev = table.severed[row]
        full = (1 << n_units) - 1
        # Recover direction code per block from severed bitmasks.
        dirs = []
        for block in blocks:
            bmask = sum(1 << u for u in block)
            cut = int(sev[block[0]])
            if cut == (full ^ bmask):
                dirs.append(0)
            else:
                dirs.append(1)
        # Note: canonical all-cut has all 0s; genuinely directed may have BOTH (2)
        # which has cut == full ^ bmask when some other block has EFFECT (1).
        if any(d == 1 for d in dirs):
            eff_block = next(blk for blk, d in zip(blocks, dirs, strict=True) if d == 1)
            e_mask = int(sev[eff_block[0]]) | sum(1 << u for u in eff_block)
            dirs = [
                1 if d == 1 else (2 if (sum(1 << u for u in blk) & e_mask) else 0)
                for blk, d in zip(blocks, dirs, strict=True)
            ]
        key = (part_key, tuple(dirs))
        if prev_key is not None:
            assert key > prev_key, row
        prev_key = key
        assert _system_dp._is_last_directed_partition(key, n_units) is (row == last_row)


@pytest.mark.parametrize(
    "name",
    [
        "binary",
        "binary4",
        "near_tied_rivals",
        "mixed_233",
        "rule110",
        "binary_with_background",
        "mixed_with_background",
    ],
)
@pytest.mark.parametrize(("preset", "shortcircuit", "total"), SIA_VARIANTS)
def test_dp_search_matches_the_tabulated_search(
    name, preset, shortcircuit, total, monkeypatch
):
    spy = Spy(monkeypatch, _system_dp, "search_rows")
    settings = _settings(preset, shortcircuit, system_partition_include_total=total)
    with config.override(**settings):
        tabulated = sia_summary(build(name).sia())
        assert spy.calls == 0
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        dp_result = sia_summary(build(name).sia())
    assert spy.calls >= 1
    assert dp_result == tabulated


def test_dp_search_on_the_fly_batching(monkeypatch):
    """Small E-batch slices and factored high-bit splits match the tabulated search."""
    spy = Spy(monkeypatch, _system_dp, "search_rows")
    with config.override(**_settings("iit4_2026", False)):
        tabulated = sia_summary(build("binary4").sia())
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        monkeypatch.setattr(_system_dp, "_E_BATCH_FLOATS", 4)
        dp_result = sia_summary(build("binary4").sia())
    assert spy.calls == 1
    assert spy.declined == 0
    assert dp_result == tabulated


@pytest.mark.parametrize("name", ["binary4", "mixed_233"])
@pytest.mark.parametrize("max_split_bits", [1, 2])
def test_dp_factored_splits_match_tabulated(name, max_split_bits, monkeypatch):
    """Factoring masks wider than _MAX_CACHED_SPLIT_BITS matches tabulated SIA."""
    spy = Spy(monkeypatch, _system_dp, "search_rows")
    with config.override(**_settings("iit4_2026", False)):
        tabulated = sia_summary(build(name).sia())
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        monkeypatch.setattr(_system_dp, "_MAX_CACHED_SPLIT_BITS", max_split_bits)
        dp_result = sia_summary(build(name).sia())
    assert spy.calls == 1
    assert spy.declined == 0
    assert dp_result == tabulated


@pytest.mark.parametrize("name", ["binary4", "mixed_233"])
def test_dp_e_lower_bound_is_sound(name):
    """Every certified E-subset lower bound is <= the exact E-side DP value."""
    with config.override(**_settings("iit4_2026", False)):
        system = build(name)
        sia = system.sia()
        specified = {
            Direction.CAUSE: sia.cause.specified_state.state,
            Direction.EFFECT: sia.effect.specified_state.state,
        }
        evaluator = _system_mip._Evaluator(system, specified)
        search = _system_dp.Search(evaluator, len(system), 1e-6)
        min_res = search.minimum_ratio()
        assert min_res is not None
        for ratio in (-0.1, 0.0, min_res[0], min_res[0] * 1.5 + 0.05):
            for di in range(len(search._a)):
                wc, _ = search._solve_cause_dp(di, ratio)
                e_lb = search._e_lower_bounds(di, ratio)
                tol = search._lb_tol(di, ratio)
                for r in range(1, search.n_units):
                    e_all = search._e_by_r[r]
                    gmask, k_eff, w_eff_num = search._prepare_e_slice(di, e_all, r)
                    _, _, dp_e = search._solve_e_batch(
                        r, ratio, wc, gmask, k_eff, w_eff_num
                    )
                    assert np.all(e_lb[e_all] <= dp_e[:, -1] + tol)


def test_dp_search_declines_to_streamed_on_overflow(monkeypatch):
    """Exceeding MAX_COLLECTED cleanly falls back to the streamed sweep."""
    dp_spy = Spy(monkeypatch, _system_dp, "search_rows")
    stream_spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
    with config.override(**_settings("iit4_2023", False)):
        tabulated = sia_summary(build("binary4").sia())
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        monkeypatch.setattr(_system_dp, "MAX_COLLECTED", 1)
        result = sia_summary(build("binary4").sia())
    assert dp_spy.calls == 1
    assert dp_spy.declined == 1
    assert stream_spy.calls == 1
    assert stream_spy.declined == 0
    assert result == tabulated


@pytest.mark.parametrize("n_units", [5, 6])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_dp_search_matches_on_larger_systems(n_units, shortcircuit, monkeypatch):
    substrate = random_substrate(SEED + n_units, (2,) * n_units, 0.6)
    state = first_state(substrate)
    with config.override(**_settings("iit4_2023", shortcircuit)):
        tabulated = sia_summary(System(substrate, state).sia())
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        spy = Spy(monkeypatch, _system_dp, "search_rows")
        dp_result = sia_summary(System(substrate, state).sia())
    assert spy.calls == 1 and spy.declined == 0
    assert dp_result == tabulated


def _noisy_maximizer_substrate(n_units: int, *, perturb: float = 0.0) -> Substrate:
    """Noisy complement-permutation family that crowds normalized MIP ties."""
    g = float(bounds.intrinsic_information_upper_bound(n_units).value)
    a = 2.0 ** (-g / n_units)
    full = (1 << n_units) - 1
    images = [0, *(full ^ x for x in range(1, full)), full]
    targets = np.array(
        [[(img >> j) & 1 for j in range(n_units)] for img in images], dtype=bool
    )
    accuracies = np.full(n_units, a, dtype=np.float64)
    accuracies[0] += perturb
    tpm = np.where(targets, accuracies[None, :], 1.0 - accuracies[None, :])
    return Substrate(tpm)


@pytest.mark.parametrize("n_units", [5, 6])
@pytest.mark.parametrize(("preset", "shortcircuit", "total"), SIA_VARIANTS)
def test_dp_search_matches_noisy_maximizer(
    n_units, preset, shortcircuit, total, monkeypatch
):
    """Feasible runner-up bracketing matches tabulation across all SIA variants."""
    substrate = _noisy_maximizer_substrate(n_units)
    state = (0,) * n_units
    settings = _settings(preset, shortcircuit, system_partition_include_total=total)
    with config.override(**settings):
        tabulated = sia_summary(System(substrate, state).sia())
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        spy = Spy(monkeypatch, _system_dp, "search_rows")
        dp_result = sia_summary(System(substrate, state).sia())
    assert spy.calls == 1
    assert spy.declined == 0
    assert dp_result == tabulated


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("total", [False, True])
def test_dp_search_matches_perturbed_noisy_maximizer(preset, total, monkeypatch):
    """A slightly perturbed maximizer where the feasible hint exceeds the true
    runner-up still matches tabulation exactly."""
    substrate = _noisy_maximizer_substrate(5, perturb=2.0**-34)
    state = (0,) * 5
    settings = _settings(preset, False, system_partition_include_total=total)
    with config.override(**settings):
        tabulated = sia_summary(System(substrate, state).sia())
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        spy = Spy(monkeypatch, _system_dp, "search_rows")
        dp_result = sia_summary(System(substrate, state).sia())
    assert spy.calls == 1
    assert spy.declined == 0
    assert dp_result == tabulated


def test_dp_search_adaptive_budget_growth(monkeypatch):
    """Adaptive collection doubles up to hard_limit, declines above it, and
    validates explicit limits."""
    substrate = _noisy_maximizer_substrate(5)
    state = (0,) * 5
    original_search = _system_dp.Search
    with config.override(**_settings("iit4_2026", False)):
        tabulated = sia_summary(System(substrate, state).sia())
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)

        # Validate negative and inconsistent explicit limits directly.
        sys_obj = System(substrate, state)
        sia_ref = sys_obj.sia()
        specified = {
            Direction.CAUSE: sia_ref.cause.specified_state.state,
            Direction.EFFECT: sia_ref.effect.specified_state.state,
        }
        evaluator = _system_mip._Evaluator(sys_obj, specified)
        with pytest.raises(ValueError, match="non-negative"):
            original_search(evaluator, 5, 1e-13, max_collected=-1)
        with pytest.raises(ValueError, match="non-negative"):
            original_search(evaluator, 5, 1e-13, hard_limit=-1)
        with pytest.raises(ValueError, match="hard_limit must be >= max_collected"):
            original_search(evaluator, 5, 1e-13, max_collected=64, hard_limit=32)

        # 31 normalized winners + 20 second-tier cuts = 51 rows: soft=32 grows
        # to hard=64 and succeeds inside DP.
        monkeypatch.setattr(
            _system_dp,
            "Search",
            lambda ev, n, tol: original_search(
                ev, n, tol, max_collected=32, hard_limit=64
            ),
        )
        grow_spy = Spy(monkeypatch, _system_dp, "search_rows")
        grown = sia_summary(System(substrate, state).sia())
        assert grow_spy.calls == 1
        assert grow_spy.declined == 0
        assert grown == tabulated

        # With hard_limit=40 < 51 (with soft=32, soft=None, or soft=0), DP
        # cleanly declines to streamed sweep without stalling on 0 doubling.
        for kwargs in (
            {"max_collected": 32, "hard_limit": 40},
            {"hard_limit": 40},
            {"max_collected": 0, "hard_limit": 40},
        ):
            monkeypatch.setattr(
                _system_dp,
                "Search",
                lambda ev, n, tol, _kw=kwargs: original_search(ev, n, tol, **_kw),
            )
            decline_spy = Spy(monkeypatch, _system_dp, "search_rows")
            stream_spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
            declined = sia_summary(System(substrate, state).sia())
            assert decline_spy.calls == 1
            assert decline_spy.declined == 1
            assert stream_spy.calls == 1
            assert declined == tabulated


def test_dp_packed_candidates_roundtrip():
    """Packed candidates preserve severed masks, order keys, and decoded blocks."""
    for n_units in (4, 6):
        full = (1 << n_units) - 1
        raw_cands = [
            _system_dp._make_candidate([1, full ^ 1], (), 0, n_units),
            _system_dp._make_candidate(
                [1], [(full ^ 1, _system_dp._EFFECT)], full ^ 1, n_units
            ),
            _system_dp._make_candidate([1 << i for i in range(n_units)], (), 0, n_units),
            _system_dp._make_candidate(
                [1],
                [(2, _system_dp._EFFECT), (full ^ 3, _system_dp._BOTH)],
                full ^ 1,
                n_units,
            ),
        ]
        seen = {
            c.severed.tobytes(): bytes(c.order_key[0]) + bytes(c.order_key[1])
            for c in raw_cands
        }
        packed = _system_dp._PackedCandidates(seen, n_units)
        expected = sorted(raw_cands, key=lambda c: c.order_key)
        assert len(packed) == len(expected)
        for idx, want in enumerate(expected):
            got = packed[idx]
            assert np.array_equal(got.severed, want.severed)
            assert got.blocks == want.blocks
            assert got.order_key == want.order_key
            assert _system_dp._decode_blocks(packed.keys[idx], n_units) == want.blocks


@pytest.mark.parametrize("n", [3, 4, 5, 6])
@pytest.mark.parametrize("total", [False, True])
def test_receiver_cuts_match_filtered_table(n, total):
    """Compare every mask, block and score in ordinary partition order."""
    state = (0,) * n
    settings = _settings("iit4_2026", False, system_partition_include_total=total)
    with config.override(**settings):
        system = System(_noisy_maximizer_substrate(n), state)
        evaluator = _system_mip._Evaluator(system, {Direction.EFFECT: state})
        table = _system_mip._tabulated_rows(evaluator, n)
        rows = _system_dp._receiver_cut_rows(evaluator, n, total)
    incoming = (2**n - 1) ^ (1 << np.arange(n, dtype=np.uint32))
    whole = ((table.severed == 0) | (table.severed == incoming)).all(axis=1)
    spared = np.bitwise_count(incoming ^ table.severed).sum(axis=1) == 1
    keep = whole | spared
    if total:
        keep[0] = True
    np.testing.assert_array_equal(rows.severed, table.severed[keep])
    np.testing.assert_array_equal(rows.signed_phi, table.signed_phi[keep])
    for i, j in enumerate(np.flatnonzero(keep)):
        assert rows.blocks(i) == table.blocks(int(j))


def test_receiver_cuts_decline_when_one_direction_has_a_cheaper_partial_cut():
    """All probes tie, but a cut outside both families beats them."""
    n = 5
    state = (0,) * n
    with config.override(**_settings("iit4_2026", False)):
        system = System(_noisy_maximizer_substrate(n), state)
        states = {Direction.CAUSE: state, Direction.EFFECT: state}
        evaluator = _system_mip._Evaluator(system, states)
        search = _system_dp.Search(evaluator, n, 1e-13)
        rows = _system_dp._try_receiver_cuts(search, False, False)
        assert rows is not None
        # Give receiver 0 its intact factor when losing only input 1.
        # This mask occurs in neither the probes nor the direct table.
        p, q, factors = evaluator._directions[1]
        altered = factors.copy()
        altered[0, 2] = altered[0, 0]
        evaluator._directions[1] = p, q, altered
        table = _system_mip._tabulated_rows(evaluator, n)

        def minimum(result):
            scores = evaluator.signed_normalized_phi(result.signed_phi, result.severed)
            return scores.min()

        assert minimum(table) < minimum(rows)
        search = _system_dp.Search(evaluator, n, 1e-13)
        assert _system_dp._try_receiver_cuts(search, False, False) is None
        assert minimum(_system_dp.search_rows(evaluator, n)) == minimum(table)


@pytest.mark.parametrize("n", [9, 14])
def test_dp_search_completes_crowded_noisy_maximizer(n, monkeypatch):
    """At 14 units the 16,565 relevant rows exceed the DP collection cap."""
    import math

    def unexpected_search(*args, **kwargs):
        pytest.fail("Receiver cuts suffice for every winner and runner-up")

    monkeypatch.setattr(_system_dp.Search, "minimum_ratio", unexpected_search)
    monkeypatch.setattr(_system_mip, "_streamed_rows", unexpected_search)
    monkeypatch.setattr(iit4, "_find_mip_for_fixed_state", unexpected_search)
    substrate = _noisy_maximizer_substrate(n)
    state = (0,) * n
    spy = Spy(monkeypatch, _system_dp, "search_rows")
    with config.override(**_settings("iit4_2026", False)):
        sia = System(substrate, state).sia()
    assert spy.calls == 1
    assert spy.declined == 0
    assert len(sia.ties) == 1
    assert sia.partition_margin == 0.0
    assert len(sia.partition.removed_edges()) == n * (n - 1)
    assert sia.runner_up is not None
    severed = set(sia.partition.removed_edges())
    assert severed - set(sia.runner_up.partition.removed_edges()) == {(0, 1)}
    g = float(bounds.intrinsic_information_upper_bound(n).value)
    a = 2.0 ** (-g / n)
    p = a**n
    # Single-spared-edge second tier: N=n-1 units lose N inputs, 1 loses N-1.
    other = n - 1
    loss_full = p * math.log2(a / (1.0 - a + (2.0 * a - 1.0) * 2.0 ** (-other)))
    loss_spared = p * math.log2(a / (1.0 - a + (2.0 * a - 1.0) * 2.0 ** (-(other - 1))))
    expected_runner = (other * loss_full + loss_spared) / (n * other - 1)
    assert float(sia.runner_up.normalized_phi) == pytest.approx(
        expected_runner, rel=0.0, abs=1e-13
    )
    assert float(sia.phi) == pytest.approx(g, abs=1e-12)


def test_part_directions_chunked_matches_product(monkeypatch):
    """Base-3 chunked direction generation matches itertools.product in order."""
    for n_parts in range(2, 7):
        raw = np.array(list(itertools.product((0, 1, 2), repeat=n_parts)), dtype=np.int8)
        keep = (raw == 0).any(axis=1) & (raw == 1).any(axis=1)
        keep[0] = True
        expected = raw[keep]
        assert _system_mip._part_directions_count(n_parts) == len(expected)
        actual = _system_mip._part_directions(n_parts)
        assert np.array_equal(actual, expected)

    # Exercise both cached and uncached base-3 streaming with prime chunk sizes,
    # including raw chunks where every assignment is filtered out.
    monkeypatch.setattr(_system_mip, "_MAX_CACHED_PART_DIRECTIONS", 2)
    for n_parts in range(2, 6):
        expected = _system_mip._part_directions(n_parts)
        for max_rows in (1, 7, 13, 50):
            chunks = list(_system_mip._iter_part_direction_chunks(n_parts, max_rows))
            assert all(0 < len(chunk) <= max_rows for chunk in chunks)
            rebuilt = np.concatenate(chunks, axis=0)
            assert np.array_equal(rebuilt, expected)


@pytest.mark.parametrize("n_units", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("include_total", [False, True])
def test_directed_set_partition_count_matches_tabulated(n_units, include_total):
    expected = len(_system_mip.partition_table(n_units)) + int(include_total)
    assert _system_mip._directed_set_partition_count(n_units, include_total) == expected
    if not include_total:
        streamed_total = sum(
            len(severed) for severed, _, _ in _system_mip._iter_directed_blocks(n_units)
        )
        assert streamed_total == expected


@pytest.mark.parametrize("name", ["binary", "binary4", "mixed_233", "rule110"])
@pytest.mark.parametrize(("preset", "shortcircuit", "total"), SIA_VARIANTS)
def test_streamed_search_row_budgeted_mid_partition_chunking(
    name, preset, shortcircuit, total, monkeypatch
):
    """Splitting a single set partition across multiple row-budgeted chunks
    and uncached base-3 direction blocks matches the tabulated search."""
    spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
    settings = _settings(preset, shortcircuit, system_partition_include_total=total)
    with config.override(**settings):
        tabulated = sia_summary(build(name).sia())
        assert spy.calls == 0
        _disable_system_dp(monkeypatch)
        monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
        monkeypatch.setattr(_system_mip, "_MAX_ROWS_PER_BLOCK", 7)
        monkeypatch.setattr(_system_mip, "_MAX_CACHED_PART_DIRECTIONS", 2)
        streamed = sia_summary(build(name).sia())
    assert spy.calls == 1
    assert spy.declined == 0
    assert streamed == tabulated


def test_streamed_search_single_row_blocks_and_progress_bar(monkeypatch):
    """Row budget of 1 (every row is a block boundary) and progress_bars=True."""
    _disable_system_dp(monkeypatch)
    monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
    monkeypatch.setattr(_system_mip, "_MAX_ROWS_PER_BLOCK", 1)
    monkeypatch.setattr(_system_mip, "_MAX_CACHED_PART_DIRECTIONS", 2)
    for name in ("basic", "rule110"):
        for shortcircuit in (True, False):
            settings = _settings("iit4_2023", shortcircuit)
            settings["progress_bars"] = True
            with config.override(**settings):
                streamed = sia_summary(build(name).sia())
                with _kernels.disabled():
                    general = sia_summary(build(name).sia())
            assert streamed == general


def _sparse_reducible_ring(n_units: int) -> Substrate:
    """Strongly connected binary ring with unique specs and φ_e = 0 at all-zero.

    Each unit depends on ``(prev, self)`` with ``p(1 | *, 0) = 0.1``,
    ``p(1 | 0, 1) = 0.6``, ``p(1 | 1, 1) = 0.9``. Every edge is causally
    effective, state ``(0, ..., 0)`` has a strictly unique cause and effect
    state ``(0, ..., 0)``, and every edge into a unit in state 0 has zero
    effect on its conditional, so the first directed partition gives φ = 0.
    """
    factors = []
    cm = np.zeros((n_units, n_units), dtype=int)
    for unit in range(n_units):
        prev = (unit - 1) % n_units
        cm[prev, unit] = 1
        cm[unit, unit] = 1
        shape = [1] * n_units + [2]
        shape[prev] = 2
        shape[unit] = 2
        table = np.zeros(shape, dtype=float)
        for prev_s in (0, 1):
            for self_s in (0, 1):
                idx = [0] * n_units
                idx[prev] = prev_s
                idx[unit] = self_s
                if self_s == 0:
                    p_one = 0.1
                else:
                    p_one = 0.9 if prev_s else 0.6
                table[(*idx, 0)] = 1.0 - p_one
                table[(*idx, 1)] = p_one
        factors.append(table)
    return Substrate.from_factored(FactoredTPM(factors=factors), cm=cm)


def test_fallback_limit_includes_the_total_and_allows_an_exact_early_stop(monkeypatch):
    # The total cut is irreducible here. The next cut establishes zero.
    _disable_system_dp(monkeypatch)
    monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
    sub = _sparse_reducible_ring(3)

    def solve():
        return System(sub, (0, 0, 0)).sia()

    with config.override(
        **_settings("iit4_2026", True, system_partition_include_total=True)
    ):
        expected = sia_summary(solve())
        with (
            _system_mip.fallback_limit(1),
            pytest.raises(_system_mip.FallbackLimitReached),
        ):
            solve()
        with _system_mip.fallback_limit(2):
            assert sia_summary(solve()) == expected
            with pytest.raises(_system_mip.FallbackLimitReached):
                solve()
        assert sia_summary(solve()) == expected


def test_streamed_search_accepts_up_to_max_streamed_units(monkeypatch):
    """Fast system MIP applies through MAX_STREAMED_UNITS (uint32) and rejects above."""
    measure = generalized_intrinsic_difference
    cap = _system_mip.MAX_STREAMED_UNITS
    with config.override(**_settings("iit4_2026", True)):
        for n_units, expected in ((11, True), (17, True), (cap, True), (cap + 1, False)):
            sub = _sparse_reducible_ring(n_units)
            sys = System(sub, (0,) * n_units)
            assert (
                _system_mip.applicable(
                    sys, "DIRECTED_SET_PARTITION", measure, Direction.both()
                )
                is expected
            )

        # Exercise the streamed search end-to-end at 11 units and at 17 units
        # (past the former 16-bit uint16 ceiling), including the reference
        # evaluate_partition cross-check of the winning partition.
        _disable_system_dp(monkeypatch)
        for n_units in (11, 17):
            spy = Spy(monkeypatch, _system_mip, "_streamed_rows")
            sub = _sparse_reducible_ring(n_units)
            sia = System(sub, (0,) * n_units).sia()
            assert spy.calls == 1
            assert spy.declined == 0
            assert sia.phi == 0.0
            assert sia.partition is not None


# ---- MacroSystem fast kernels, total-cut bounds, and resolve_congruence ----


def test_macro_system_exact_kernels_match_general(monkeypatch):
    """Exact factor-table kernels match the general route on MacroSystem SIA and CES."""
    from pyphi.macro import MacroSystem
    from pyphi.macro import MacroUnit
    from pyphi.macro import blackbox
    from pyphi.macro import coarse_grain

    sub6 = random_substrate(SEED + 7, (2,) * 6, 0.7)
    cg2 = coarse_grain(2, {1, 2})
    bb2 = blackbox(2, 2, (0,))
    cg_units = tuple(MacroUnit((2 * i, 2 * i + 1), 1, cg2) for i in range(3))
    bb_units = (
        MacroUnit((0, 1), 2, bb2),
        MacroUnit((2, 3), 2, bb2),
        MacroUnit((4, 5), 2, bb2),
    )
    state6 = first_state(sub6)
    with config.override(**_settings("iit4_2026", True)):
        for units, history in ((cg_units, (state6,)), (bb_units, (state6, state6))):
            ms = MacroSystem.from_micro(sub6, units, history)
            sia_spy = Spy(monkeypatch, _system_mip, "find_minimum_partition")
            mice_spy = Spy(monkeypatch, _mechanism_mip, "find_mice_from_tables")
            fast_sia = sia_summary(ms.sia())
            fast_ces = ms.ces()
            assert sia_spy.calls >= 1 and sia_spy.declined == 0
            assert mice_spy.calls >= 1 and mice_spy.declined == 0
            with _kernels.disabled():
                gen_sia = sia_summary(ms.sia())
                gen_ces = ms.ces()
            assert fast_sia == gen_sia
            assert len(fast_ces.distinctions) == len(gen_ces.distinctions)
            for fd, gd in zip(fast_ces.distinctions, gen_ces.distinctions, strict=True):
                assert fd.mechanism == gd.mechanism
                assert fd.phi == pytest.approx(gd.phi, rel=1e-12, abs=1e-12)
                assert fd.cause_purview == gd.cause_purview
                assert fd.effect_purview == gd.effect_purview


@pytest.mark.parametrize("name", ["binary4", "mixed_233", "binary_with_background"])
def test_total_cut_phi_upper_bound_is_sound(name):
    """Exact total-cut φ upper bound matches column-0 factors and bounds MIP φ."""
    import math

    from pyphi.core import repertoire_algebra as ra

    system = build(name)
    tables = _kernels.factor_tables(system)
    all_sizes = tables.alphabet_sizes
    with config.override(**_settings("iit4_2026", False)):
        tolerance = 10.0 ** -int(config.numerics.precision)
        for direction, mechanism, purview in pairs(system):
            rep = ra.repertoire(system, direction, mechanism, purview)
            if direction == Direction.CAUSE and np.all(rep == 0):
                continue
            spec = system.intrinsic_specification(
                direction,
                mechanism,
                purview,
                specification_measure=generalized_intrinsic_difference,
            )
            mip = system.find_mip(direction, mechanism, purview)
            sources = mechanism if direction == Direction.EFFECT else purview
            n_targets = len(purview) if direction == Direction.EFFECT else len(mechanism)
            k_max = float(
                n_targets * math.fsum(math.log2(all_sizes[u]) for u in sources)
            )
            ub = 0.0
            max_k = 0.0
            for st in spec.ties:
                state = tuple(st.state)
                vals = _mechanism_mip.mechanism_factors(
                    system, direction, mechanism, purview, state, rep
                )
                p_total = (
                    math.prod(tables.unconstrained_cause(m) for m in mechanism)
                    if direction == Direction.CAUSE
                    else math.prod(
                        float(tables.unconstrained_effect(u)[s])
                        for u, s in zip(purview, state, strict=True)
                    )
                )
                assert math.isclose(
                    p_total,
                    float(np.prod(vals.factors[:, 0])),
                    rel_tol=1e-14,
                    abs_tol=0.0,
                )
                phi_tot, state_k = _mechanism_mip._total_cut_phi_upper_bound(
                    vals.selectivity, vals.probability, p_total, k_max
                )
                ub = max(ub, phi_tot)
                max_k = max(max_k, state_k)
            pad = max((10.0 + max_k) * tolerance, 1e-9) * max(1.0, abs(ub))
            assert float(mip.phi) <= ub + pad


def test_resolve_congruence_direct_matches_analytical():
    """Direct atom-level congruence scoring matches AnalyticalRelations identically."""
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.models.distinctions import UnresolvedDistinctions
    from pyphi.models.distinctions import _congruent_reading_options
    from pyphi.models.distinctions import _resolve_congruence_jointly
    from pyphi.relations import AnalyticalRelations

    # Build a symmetric 3-unit majority ring (2,187 tied reading combinations).
    n = 3
    idx = np.arange(1 << n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(float)
    spins = 2.0 * bits - 1.0
    total = np.roll(spins, 1, axis=1) + spins + np.roll(spins, -1, axis=1)
    tpm = 1.0 / (1.0 + np.exp(-4.0 * total))
    sub = Substrate(tpm, cm=np.ones((n, n), dtype=int))
    sys = System(sub, (0, 0, 0))

    with config.override(**_settings("iit4_2026", True)):
        sia = sys.sia()
        raw = sys.distinctions()
        direct = raw.resolve_congruence(sia.system_state)
        assert float(AnalyticalRelations(ResolvedDistinctions(direct)).sum_phi()) > 0.0

        # Exhaustively compare direct scoring vs AnalyticalRelations on a 4-distinction
        # subset with tied readings.
        sub_raw = UnresolvedDistinctions(list(raw)[:4])
        direct_sub = _resolve_congruence_jointly(list(sub_raw), sia.system_state)
        entries = [
            (d, [(c, e) for c in cs for e in es])
            for d in sub_raw
            if (opt := _congruent_reading_options(d, sia.system_state)) is not None
            for cs, es in (opt,)
        ]
        ref_scores = []
        for combo in itertools.product(*(pairs for _, pairs in entries)):
            built = [
                type(entries[i][0])(
                    mechanism=entries[i][0].mechanism,
                    cause=combo[i][0],
                    effect=combo[i][1],
                )
                for i in range(len(entries))
            ]
            ref_scores.append(
                float(AnalyticalRelations(ResolvedDistinctions(built)).sum_phi())
            )
        chosen_phi = float(
            AnalyticalRelations(ResolvedDistinctions(direct_sub)).sum_phi()
        )
        assert chosen_phi == pytest.approx(max(ref_scores), rel=1e-12, abs=1e-12)


def test_reading_equivalence_restores_exact_joint_optimum():
    """10,077,696 tuples on this ring reduce to 1,280 different score inputs."""
    with config.override(**_settings("iit4_2026", True)):
        system = System(majority_ring_substrate(4, beta=0.3), (0,) * 4)
        result = system.ces()
        # Confirmed by an independent integer branch-and-bound calculation
        # and by enumeration after reducing equivalent choices.
        assert float(result.relations.sum_phi()) == pytest.approx(
            40.76703905787193, rel=1e-12
        )


def test_incremental_greedy_congruence_matches_analytical(monkeypatch):
    """Incremental greedy congruence matches full AnalyticalRelations scoring."""
    from pyphi.models import _composition
    from pyphi.models import distinctions
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.models.distinctions import _congruent_reading_options
    from pyphi.models.distinctions import _reading_key
    from pyphi.models.distinctions import _resolve_congruence_jointly
    from pyphi.relations import AnalyticalRelations
    from pyphi.resolve_ties import _tied_with_extremum

    # Force the fallback on a ring with several distinct score inputs.
    monkeypatch.setattr(distinctions, "_JOINT_READING_BOUND", 1)
    monkeypatch.setattr(_composition, "_MAX_NODES", 0)
    sys = System(majority_ring_substrate(4, beta=0.3), (0,) * 4)

    with config.override(**_settings("iit4_2026", True)):
        sia = sys.sia()
        raw = sys.distinctions()
        with pytest.warns(UserWarning, match="resolving greedily"):
            inc = _resolve_congruence_jointly(list(raw), sia.system_state)

        # Reference greedy using full AnalyticalRelations.sum_phi().
        entries = [
            (d, [(c, e) for c in cs for e in es])
            for d in raw
            if (opt := _congruent_reading_options(d, sia.system_state)) is not None
            for cs, es in (opt,)
        ]
        canonical = sorted(
            range(len(entries)),
            key=lambda i: (
                len(entries[i][0].mechanism),
                tuple(entries[i][0].mechanism),
                i,
            ),
        )
        choices = [pairs[0] for _, pairs in entries]
        for i in [k for k in canonical if len(entries[k][1]) > 1]:
            pairs = entries[i][1]
            vals = []
            for pair in pairs:
                cand = list(choices)
                cand[i] = pair
                built = [
                    type(entries[k][0])(
                        mechanism=entries[k][0].mechanism,
                        cause=cand[k][0],
                        effect=cand[k][1],
                    )
                    for k in canonical
                ]
                vals.append(
                    float(AnalyticalRelations(ResolvedDistinctions(built)).sum_phi())
                )
            tied = _tied_with_extremum(pairs, vals, max(vals))
            choices[i] = min(
                tied, key=lambda p: (_reading_key(p[0]), _reading_key(p[1]))
            )
        ref = [
            type(entries[k][0])(
                mechanism=entries[k][0].mechanism,
                cause=choices[k][0],
                effect=choices[k][1],
            )
            for k in range(len(entries))
        ]
        assert len(inc) == len(ref)
        for d_inc, d_ref in zip(inc, ref, strict=True):
            assert d_inc.mechanism == d_ref.mechanism
            assert d_inc.cause == d_ref.cause
            assert d_inc.effect == d_ref.effect
        assert float(
            AnalyticalRelations(ResolvedDistinctions(inc)).sum_phi()
        ) == pytest.approx(
            float(AnalyticalRelations(ResolvedDistinctions(ref)).sum_phi()),
            rel=1e-12,
            abs=1e-12,
        )


@pytest.mark.parametrize("name", ["binary4", "mixed_233"])
def test_separable_search_cutoff_is_sound(name):
    """2-block warm-start and BelowCutoff agree exactly with full Search."""
    from pyphi.core import repertoire_algebra as ra

    system = build(name)
    with config.override(**_settings("iit4_2026", True)):
        tol = 10.0 ** -int(config.numerics.precision)
        for direction, mechanism, purview in _sample(list(pairs(system)), 40, SEED):
            rep = ra.repertoire(system, direction, mechanism, purview)
            if direction == Direction.CAUSE and np.all(rep == 0):
                continue
            spec = system.intrinsic_specification(
                direction,
                mechanism,
                purview,
                specification_measure=generalized_intrinsic_difference,
            )
            state = tuple(spec.ties[0].state)
            vals = _mechanism_mip.mechanism_factors(
                system, direction, mechanism, purview, state, rep
            )
            if not (
                np.all(vals.factors > 0)
                and vals.selectivity > 0
                and vals.probability > 0
            ):
                continue
            s_ref = _separable_mip.Search(
                vals, direction, len(mechanism), len(purview), tol
            )
            least = s_ref.minimum_ratio()
            assert least is not None
            c_ref = s_ref.candidates(shortcircuit=True)

            # Cutoff strictly above least must raise BelowCutoff.
            s_hi = _separable_mip.Search(
                vals, direction, len(mechanism), len(purview), tol
            )
            with pytest.raises(_separable_mip.BelowCutoff):
                s_hi.candidates(shortcircuit=True, cutoff_ratio=least + 1e-6)

            # Cutoff strictly below least must return identical candidates.
            s_lo = _separable_mip.Search(
                vals, direction, len(mechanism), len(purview), tol
            )
            c_lo = s_lo.candidates(shortcircuit=True, cutoff_ratio=least - 1e-6)
            assert (c_ref is None) == (c_lo is None)
            if c_ref is not None and c_lo is not None:
                assert c_lo.partitions == c_ref.partitions
                assert c_lo.complete == c_ref.complete
                assert np.array_equal(c_lo.shared, c_ref.shared)


@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize(
    "reverse, early, raises",
    [(False, False, True), (False, True, False), (True, False, False)],
)
def test_cut_at_normal_boundary_follows_part_order(
    monkeypatch, search, reverse, early, raises
):
    # In the cut separating receiver 0, (u*b)*c and u*(b*c) straddle
    # the smallest normal float. Only the latter follows part order.
    if reverse:
        u = float.fromhex("0x1.8b4eb38b5fb4dp-341")
        b = float.fromhex("0x1.7d1e13be65268p-341")
        c = float.fromhex("0x1.bd6fce2f2cb71p-342")
    else:
        u = float.fromhex("0x1.8b4eb38b5fb75p-341")
        b = float.fromhex("0x1.7d1e13be65241p-341")
        c = float.fromhex("0x1.bd6fce2f2cb72p-342")
    tiny = np.finfo(float).tiny
    assert ((u * b) * c < tiny) == reverse
    assert (u * (b * c) >= tiny) == reverse
    a = (1.25 if early else 1.625) * u
    values = np.array([[2 * u - a, a], [1.25 * b, b], [1.25 * c, c]])
    substrate = Substrate.from_factors(
        [np.stack([1 - row, row], axis=1) for row in values], parents=[(0,)] * 3
    )
    if search:
        monkeypatch.setattr(_mechanism_mip, "SEARCH_ABOVE_PARTITIONS", 0)
    with IIT_4_CONFIG, config.override(mip_search="EXACT", shortcircuit_sia=True):
        system = System(substrate, (1, 1, 1))
        args = Direction.CAUSE, (0, 1, 2), (0,)
        if raises:
            with pytest.raises(FloatingPointError, match="smallest normal"):
                system.find_mip(*args)
        else:
            # An earlier complete cut can stop the sweep before the tiny cut.
            # In that case both intact likelihoods are normal. A speculative
            # multiplication must not trigger even a caller's underflow trap.
            with np.errstate(under="raise" if early else "ignore"):
                result = system.find_mip(*args)
            with _kernels.disabled():
                expected = system.find_mip(*args)
            assert mip_summary(result) == mip_summary(expected)


def test_purview_pruning_cannot_hide_an_underflowing_cut():
    # Purview (0,) has normal intact and complete probabilities but
    # a positive subnormal cut. The other candidates score higher.
    base = np.ldexp([1.25, 1.0, 1.0], [-340, -341, -341])
    gains = [[9 / 16, -3 / 16, -3 / 16], [0.375] * 3, [0.5] * 3]
    tpm = np.tile(base, (8, 1))
    for unit, gain in enumerate(gains):
        sign = 2 * ((np.arange(8) >> unit) & 1) - 1
        tpm *= 1 + sign[:, None] * gain
    with IIT_4_CONFIG, config.override(mip_search="EXACT"):
        system = System(Substrate(tpm), (1, 1, 1))
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.mic((0, 1, 2), purviews=[(0,), (1,), (2,)])


def test_impossible_intact_event_can_have_a_positive_cut_rounded_to_zero():
    # At (1, 1) the first receiver has a true zero. Noising just
    # its first input instead averages the least subnormal with zero.
    eps = 2.0**-49
    x = np.array([[eps, np.nextafter(0.0, 1.0)], [eps, 0.0]])
    y = np.array([[0.5 - eps, 0.5], [0.5, 0.5 + eps]])
    pair = (0, 1)
    substrate = Substrate.from_factors(
        [np.stack([1 - p, p], axis=-1) for p in (x, y)], parents=[pair, pair]
    )
    with (
        IIT_4_CONFIG,
        config.override(
            mip_search="EXACT",
            precision=13,
            shortcircuit_sia=False,
            mip_tie_resolution=["NORMALIZED_PHI", "PARTITION_LEX"],
        ),
    ):
        system = System(substrate, (1, 1))
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.mie(pair, purviews=[pair])


@pytest.mark.parametrize("first", ["NORMALIZED_PHI", "PHI"])
def test_crowded_system_matches_scalar_replay(first, monkeypatch):
    """Compare exact selection, margin and runner-up after regrouping rows."""
    sub, state = noisy_copy_ring(5, 1e-13)
    spy = Spy(monkeypatch, _system_mip.scores.GroupedReplay, "peer")
    with (
        IIT_4_CONFIG,
        config.override(
            shortcircuit_sia=False, sia_tie_resolution=[first, "PARTITION_LEX"]
        ),
    ):
        grouped = System(sub, state).sia()
        assert spy.calls > 0
        monkeypatch.setattr(
            _system_mip._Evaluator,
            "crowded_losses",
            lambda _self, _severed, _rows, fallback: fallback,
        )
        scalar = System(sub, state).sia()
        assert sia_summary(grouped) == sia_summary(scalar)


@pytest.mark.parametrize("inputs", [7, 8])
def test_cause_table_key_with_ternary_input_and_background(inputs):
    """Letters zero and one agree, but the third letter changes the output."""
    shapes = (3,) + (2,) * inputs
    law = np.full((*shapes, 2), 0.5)
    law[2, ..., 0] = 0.25
    law[2, ..., 1] = 0.75
    sub = Substrate.from_factors(
        [np.full(3, 1 / 3), law, *[np.full(2, 0.5) for _ in range(inputs - 1)]],
        parents=[(), tuple(range(inputs + 1)), *[() for _ in range(inputs - 1)]],
    )
    with (
        IIT_4_CONFIG,
        config.override(background_conditioning="CONDITION_CURRENT_STATE"),
    ):
        system = System(sub, (0,) * (inputs + 1), subset=tuple(range(inputs)))
        tables = _kernels.factor_tables(system)
        assert len(tables.cause_inputs[1]) == inputs
        a = tables.cause_table(1, (0,) * inputs)
        b = tables.cause_table(1, (2,) + (0,) * (inputs - 1))
        assert (a[0], b[0]) == (0.5, 0.25)
        assert a[-1] == b[-1]


def test_cause_tables_share_only_bitwise_invariant_inputs():
    """Declared edges remain in the masks even when a column ignores them."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    on = np.where(bits[:, 0] ^ bits[:, 4], 0.75, 0.25)
    table = np.broadcast_to(on[:, None], (256, 8)).copy()
    table[-1, 1] = np.nextafter(table[-1, 1], 1.0)
    with IIT_4_CONFIG:
        system = System(Substrate(table), (1,) * 8)
        tables = _kernels.factor_tables(system)
        assert tables.cause_inputs[0] == tuple(range(8))
        seen = set()
        for state in map(tuple, bits.tolist()):
            actual = tables.cause_table(0, state)
            expected = _kernels.subset_table(tables.cause_likelihood(0), state)
            np.testing.assert_array_equal(actual, expected)
            seen.add(id(actual))
        assert len(seen) == 4
        first = tables.cause_table(1, (1,) * 8)
        second = tables.cause_table(1, (1,) * 7 + (0,))
        assert first[0] != second[0]


@pytest.mark.parametrize("bounds", [True, False])
def test_deferred_cause_ties_preserve_unequal_likelihoods(monkeypatch, bounds):
    """A tolerance tie need not be an exact tie for the pruning bound."""
    tpm = np.full((16, 4), 0.5)
    tpm[:, 0] += np.arange(16) * 1e-10
    purview = tuple(range(4))
    gid = generalized_intrinsic_difference
    spy = Spy(monkeypatch, _mechanism_mip.ra, "_build_state_specification")
    with IIT_4_CONFIG, config.override(precision=6):
        system = System(Substrate(tpm, unit_labels=list("ABCD")), (1,) * 4)

        def prepare():
            return _mechanism_mip._prepare_purviews(
                system, Direction.CAUSE, (0,), [purview], gid, gid, compute_bounds=bounds
            )[0]

        row = prepare()
        assert spy.calls == 0
        assert isinstance(row.states, _mechanism_mip._DeferredCauseStates)
        states = row.states.materialize(purview, system.unit_labels)
        assert len({s.probability for s in states}) == 16
        monkeypatch.setattr(_mechanism_mip, "_DEFER_CAUSE_TIES", 17)
        eager = prepare()
        assert (row.upper_bound, row.max_k) == (eager.upper_bound, eager.max_k)
        for s, t in zip(states, eager.states, strict=True):
            assert (s.selectivity, s.probability) == (t.selectivity, t.probability)
            assert s.specified_state.state == t.specified_state.state
            assert s.specified_state.unit_labels is system.unit_labels
            assert s.specified_state.runner_up_state == t.specified_state.runner_up_state


@pytest.mark.parametrize("shape", [(2,) * 12, (3, 3)])
@pytest.mark.parametrize("count, tiny", [(7, None), (8, None), (8, 0.0), (8, 5e-324)])
def test_deferred_state_storage_and_tiny_product_boundary(shape, count, tiny):
    """Delay only normal ties and retain no view into the score batch."""
    purview = tuple(range(len(shape)))
    batch = np.zeros((4, *shape), order="F")
    values = batch[2]
    values[np.unravel_index(np.arange(count), shape, order="F")] = 1.0
    fwd = np.full(shape, 0.5)
    if tiny is not None:
        fwd.flat[0] = tiny
    with IIT_4_CONFIG:
        states = _mechanism_mip._gid_states(
            Direction.CAUSE, purview, fwd / fwd.sum(), fwd, np.full(shape, 0.5), values
        )
        assert len(states) == count
        if count < 8 or tiny is not None:
            assert isinstance(states, tuple)
        else:
            assert isinstance(states, _mechanism_mip._DeferredCauseStates)
            assert states.maxima.scores.shape == (count,)
            assert not np.shares_memory(states.maxima.scores, batch)
            restored = states.materialize(purview, None)
            assert restored[0].specified_state.runner_up_state == (1,) + (0,) * (
                len(shape) - 1
            )


def test_deferred_cause_public_mic_matches_eager(monkeypatch):
    parity = np.bitwise_count(np.arange(16)) % 2
    tpm = np.broadcast_to(np.where(parity, 0.75, 0.25)[:, None], (16, 4))
    sub = Substrate(tpm, unit_labels=list("ABCD"))

    def mic():
        return System(sub, (0,) * 4).mic((0,), purviews=[(0, 1, 2, 3)])

    with IIT_4_CONFIG, config.override(shortcircuit_sia=False):
        spy = Spy(monkeypatch, _mechanism_mip._DeferredCauseStates, "materialize")
        deferred = mic()
        assert spy.calls == 1
        monkeypatch.setattr(_mechanism_mip, "_DEFER_CAUSE_TIES", 9)
        eager = mic()
        assert spy.calls == 1
        assert deferred.phi == eager.phi > 0
        assert deferred.partition == eager.partition
        assert deferred.partition_margin == eager.partition_margin
        assert deferred.purview_margin == eager.purview_margin
        assert deferred.state_margin == eager.state_margin
        assert len(deferred.state_ties) == 8
        for a, b in zip(deferred.state_ties, eager.state_ties, strict=True):
            assert a.specified_state.state == b.specified_state.state
            assert a.specified_state.unit_labels is sub.unit_labels
            assert a.partition_ties == b.partition_ties


def test_tied_states_share_one_family():
    """A family of k states stores k references to its members, once."""
    sub = Substrate(np.full((256, 8), 0.5))
    with IIT_4_CONFIG:
        state = System(sub, (0,) * 8).intrinsic_specification(
            Direction.CAUSE,
            (0,),
            tuple(range(8)),
            specification_measure=generalized_intrinsic_difference,
        )
    assert len(state.ties) == 256
    assert all(tie.ties is state.ties for tie in state.ties)
    assert state.runner_up_state == (1,) + (0,) * 7


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("seed", [None, SEED])
def test_batched_specifications_preserve_states_and_runners_up(
    direction, seed, monkeypatch
):
    """Keep ties and little-endian state order across unequal row sizes."""
    if seed is None:
        parity = np.bitwise_count(np.arange(32)) % 2
        sub = Substrate(np.broadcast_to((0.1 + 0.8 * parity)[:, None], (32, 5)))
    else:
        sub = random_substrate(seed, (3, 2, 2, 3, 2))
    purviews = list(powerset(range(5), nonempty=True))[::-1]
    # Skip an inapplicable candidate in the middle of the first group.
    purviews.insert(4, ())
    gid = generalized_intrinsic_difference
    batches = []
    score = _mechanism_mip._gid_specifications

    def counted(direction, rows):
        batches.append(len(rows))
        yield from score(direction, rows)

    def prepare():
        return _mechanism_mip._prepare_purviews(
            System(sub, (0,) * 5),
            direction,
            (0, 1),
            purviews,
            gid,
            gid,
            compute_bounds=True,
        )

    with IIT_4_CONFIG:
        monkeypatch.setattr(_mechanism_mip, "_gid_specifications", counted)
        actual = prepare()
        assert batches == [16, 15]
        batches.clear()
        monkeypatch.setattr(_mechanism_mip, "_GID_ROW_STATES", 8)
        mixed = prepare()
        assert 0 < sum(batches) < 31
        batches.clear()
        monkeypatch.setattr(_mechanism_mip, "_GID_ROW_STATES", 0)
        monkeypatch.setattr(_mechanism_mip, "_DEFER_CAUSE_TIES", 10_000)
        expected = prepare()
        assert not batches
        if seed is None and direction == Direction.CAUSE:
            assert any(
                isinstance(row.states, _mechanism_mip._DeferredCauseStates)
                for row in actual
            )

    def signature(row):
        states = row.states
        if isinstance(states, _mechanism_mip._DeferredCauseStates):
            states = states.materialize(row.purview, sub.unit_labels)
        return (
            row.orig_idx,
            row.purview,
            row.upper_bound,
            row.max_k,
            None
            if states is None
            else tuple(
                (
                    s.selectivity,
                    s.probability,
                    s.specified_state.state,
                    s.specified_state.intrinsic_specification,
                    s.specified_state.runner_up_state,
                    s.specified_state.runner_up_intrinsic_specification,
                )
                for s in states
            ),
        )

    reference = list(map(signature, expected))
    assert list(map(signature, actual)) == reference
    assert list(map(signature, mixed)) == reference
    if seed is None:
        assert any(row.states and len(row.states) > 1 for row in actual)


def test_tiny_intact_probability_is_checked_before_selection():
    """An underflowed likelihood must not enter tie resolution or pruning."""
    pair = (0, 1)
    state = (1, 1)
    tpm = np.full((4, 2), 2.0**-700)
    tpm[-1] *= 2
    cause = Direction.CAUSE
    gid = generalized_intrinsic_difference
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), state)
        rep = system.cause_repertoire(pair, pair)
        with pytest.raises(FloatingPointError, match="smallest normal"):
            _mechanism_mip.mechanism_factors(system, cause, pair, pair, state, rep)
        with pytest.raises(FloatingPointError, match="smallest normal"):
            _mechanism_mip._prepare_purviews(
                system, cause, pair, [(0,), (1,), pair], gid, gid, compute_bounds=True
            )


@pytest.mark.parametrize("k", [511, 700, 1074])
def test_tiny_system_likelihoods_keep_the_table_search(k):
    # At k=511 the intact product is normal but a single cut makes
    # it subnormal. At k=1074 even a single mean would round to zero.
    tpm = np.zeros((4, 2))
    tpm[-1] = 2.0**-k
    state = (1, 1)
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), state)
        specified = {Direction.CAUSE: state}
        evaluator = _system_mip._Evaluator(system, specified)
        assert _system_mip.find_minimum_partition(system, specified) is not None
        cuts = np.array([[0, 0], [1, 0], [3, 3]], dtype=np.uint32)
        np.testing.assert_array_equal(evaluator.signed_phi(cuts), [0.0, 1.0, 4.0])


def test_extreme_dynamic_range_still_uses_the_ordered_sweep():
    # The only possible intact state uses two tiny factors. Each row
    # also has a unit entry, so no common scaling in [0, 1] suffices.
    tpm = np.zeros((4, 2))
    tpm[0, 0] = tpm[1, 1] = 1.0
    tpm[-1] = 2.0**-1074
    state = (1, 1)
    with IIT_4_CONFIG, config.override(system_partition_include_total=True):
        system = System(Substrate(tpm), state)
        specified = {Direction.CAUSE: state}
        assert _system_mip.find_minimum_partition(system, specified) is None
        result = system.sia(directions=[Direction.CAUSE])
    # The total cut averages each peak over four input states. Its
    # signed value distinguishes this loss from a false zero.
    assert result.cause.signed_phi == 2 * (2 - 1074)


def test_shared_cause_likelihoods_match_direct_repertoires():
    """Keep every binary mean and product in direct arithmetic order."""
    from pyphi.core import repertoire_algebra as ra

    system = System(random_substrate(SEED, (2,) * 4), (1, 0, 1, 0))
    purviews = tuple(powerset(system.unit_indices, nonempty=True))
    with ra.transient_repertoires():
        for mechanism in purviews:
            forward = _cause_purviews.by_purview(system, mechanism, purviews)
            assert forward is not None
            for p in purviews:
                actual = forward(p)
                expected = ra.forward_cause_repertoire(system, mechanism, p)
                assert actual.flags.owndata and not actual.flags.writeable
                np.testing.assert_array_equal(actual, expected, strict=True)
                assert actual.sum() == expected.sum()
                assert actual.mean() == expected.mean()


def test_shared_cause_scope():
    """Decline unsupported alphabets, omitted inputs and sparse requests."""
    units = (0, 1, 2)
    purviews = tuple(powerset(units, nonempty=True))
    by_purview = _cause_purviews.by_purview
    assert by_purview(build("mixed_233"), units, purviews) is None
    partial = _three_targets(partial=True)
    assert by_purview(partial, units, [(0,), (1,), (0, 1)]) is None
    whole = (0, 1, 2, 3)
    assert by_purview(build("binary4"), whole, [(0,), whole]) is None


def test_shared_cause_budget_preserves_selection(monkeypatch):
    """Check the public result at the exact allocation limit and just below."""
    units = (0, 1, 2)
    sub = random_substrate(SEED, (2,) * 3)
    purviews = tuple(powerset(units, nonempty=True))
    spy = Spy(monkeypatch, _cause_purviews, "by_purview")

    def run(limit):
        monkeypatch.setattr(_cause_purviews, "_MAX_ENTRIES", limit)
        cause = System(sub, (0, 1, 1)).mic(units, purviews=purviews)
        return (
            cause.purview,
            cause.phi,
            cause.purview_margin,
            tuple((t.purview, t.partition) for t in cause.purview_ties),
        )

    with IIT_4_CONFIG, config.override(precision=13, parallel=False):
        shared = run(3**3)
        assert spy.calls == 1 and spy.declined == 0
        assert run(3**3 - 1) == shared
        assert spy.calls == 2 and spy.declined == 1


@pytest.mark.parametrize("name", ["binary4", "mixed_233", "binary_with_background"])
def test_shared_effect_factors_match_direct_repertoires(name):
    """State selection needs both repertoires in direct arithmetic order."""
    from pyphi.core import repertoire_algebra as ra

    system = build(name)
    all_purviews = tuple(powerset(system.unit_indices, nonempty=True))
    for mechanism in all_purviews:
        pair = _effect_purviews.by_purview(system, mechanism, all_purviews)
        for purview in all_purviews:
            rep, ue = pair(purview)
            assert not rep.flags.writeable and not ue.flags.writeable
            np.testing.assert_array_equal(
                rep, ra.effect_repertoire(system, mechanism, purview)
            )
            np.testing.assert_array_equal(
                ue,
                ra.unconstrained_forward_effect_repertoire(system, mechanism, purview),
            )


@pytest.mark.parametrize("limit", [256, 432])
def test_dense_binary_effect_product_in_slices(monkeypatch, limit):
    """Fix two or one output coordinates of a 16 × 81 entry product."""
    from pyphi.core import repertoire_algebra as ra

    units = tuple(range(4))
    system = System(random_substrate(SEED, (2,) * 4), (1, 0, 1, 0))
    purviews = tuple(powerset(units, nonempty=True))
    monkeypatch.setattr(_effect_purviews, "_MAX_PRODUCT_ENTRIES", limit)
    padded = Spy(monkeypatch, _effect_purviews, "_padded")
    pair = _effect_purviews.by_purview(system, units, purviews)
    assert padded.calls == 1 and not padded.declined
    for p in purviews:
        _, ue = pair(p)
        ref = ra.unconstrained_forward_effect_repertoire(system, units, p)
        assert not ue.flags.writeable
        np.testing.assert_array_equal(ue, ref)


def _three_targets(*, partial):
    # Input 0 feeds every target. Inputs 1 and 2 are private unless 1 also
    # feeds target 2, in which case the shared inputs depend on the purview.
    cm = np.array([[1, 1, 1], [1, 0, int(partial)], [0, 1, 0]])
    x = (np.arange(8)[:, None] >> np.arange(3)) & 1
    return System(Substrate(0.1 + (x @ cm) * 0.2, cm=cm), (1, 0, 1))


@pytest.mark.parametrize("partial", [False, True])
def test_effect_factor_scope_and_budget(monkeypatch, partial):
    from pyphi.core import repertoire_algebra as ra

    units = (0, 1, 2)
    purviews = tuple(powerset(units, nonempty=True))
    system = _three_targets(partial=partial)
    # The padded table has 2 × 3³ entries. Binary alignment uses 2⁶.
    cap = 64 if partial else 54
    padded = Spy(monkeypatch, _effect_purviews, "_padded")
    aligned = Spy(monkeypatch, _effect_purviews, "_aligned_binary")
    factors = Spy(monkeypatch, ra, "_marginalized_effect_factor")
    monkeypatch.setattr(_effect_purviews, "_MAX_PRODUCT_ENTRIES", cap - 1)
    fallback = _effect_purviews.by_purview(system, units, purviews)
    assert padded.declined == aligned.declined == 1
    assert not factors.calls

    monkeypatch.setattr(_effect_purviews, "_MAX_PRODUCT_ENTRIES", cap)
    pair = _effect_purviews.by_purview(system, units, purviews)
    assert padded.calls == 2 and padded.declined == 1 + int(partial)
    assert aligned.calls == 1 + int(partial) and aligned.declined == 1
    for p in purviews:
        rep, ue = pair(p)
        ref, uref = fallback(p)
        np.testing.assert_array_equal(rep, ref)
        np.testing.assert_array_equal(ue, uref)
        np.testing.assert_array_equal(
            ue, ra.unconstrained_forward_effect_repertoire(system, units, p)
        )


@pytest.mark.parametrize("size", [63, 64])
def test_effect_tie_at_compact_boundary(size):
    # One shared parent and two targets. The compact and full-rank paths
    # must both keep the unique second singleton at precision 13.
    probabilities = (0.49994, 0.4999400000001)
    factors = [np.array([[1 - p, p], [1.0, 0.0]]) for p in probabilities]
    factors.extend(np.array([0.5, 0.5]) for _ in range(size - 2))
    sub = Substrate.from_factors(factors, parents=[(0,), (0,)] + [()] * (size - 2))
    with IIT_4_CONFIG, config.override(precision=13, parallel=False):
        system = System(sub, (0,) * size, subset=(0, 1))
        effect = system.mie((0,), purviews=[(0,), (1,)])
    assert tuple(t.purview for t in effect.purview_ties) == ((1,),)
    assert effect.selectivity == probabilities[1]
    assert effect.purview_margin == probabilities[1] - probabilities[0]


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize(
    ("a", "b", "low", "precision", "expected", "big_phi"),
    [
        (0.4972, 0.49720000000199993, 0.0, 12, ((0,), (1,)), 1.0083243331593592),
        (0.49988, 0.49988000000020005, 0.0, 13, ((1,),), 0.5004161179312404),
        (0.42000000000000004, 0.420000000000203, 0.07, 13, None, None),
    ],
)
def test_effect_purview_boundary_preserves_composition(
    preset, a, b, low, precision, expected, big_phi
):
    # Summing out a second target can add or remove a purview tie.
    # The effect of unit 0 then changes a self-relation.
    from pyphi import analyze

    sub = Substrate(np.array([[low, low], [a, b], [low, low], [0.5, 0.5]]))
    state = (1, 1)

    def run():
        effect = System(sub, state).mie((0,))
        result = analyze(sub, state)
        return (
            tuple(t.purview for t in effect.purview_ties),
            effect.purview_margin,
            tuple(
                (d.mechanism, d.cause.purview, d.effect.purview)
                for d in result.distinctions
            ),
            result.phi,
            result.ces.sum_phi_relations,
            result.big_phi,
        )

    with config.override(
        **getattr(presets, preset),
        precision=precision,
        parallel=False,
        relation_computation="ANALYTICAL",
    ):
        with _kernels.disabled():
            ref = run()
        actual = run()
    assert len(ref[2]) == 3
    # The first two cases have exactly log2(2) for each singleton.
    # In the third, the last bit of log2 can vary between platforms.
    if expected is not None:
        assert ref[0] == expected
        assert ref[-1] == pytest.approx(big_phi, abs=1e-13, rel=0)
    assert actual == ref


@pytest.mark.parametrize("b", [0.10000000000010074, 0.10000000000010076])
def test_unconstrained_effect_boundary_preserves_state_ties(b):
    # Even with direct selectivity, marginalizing the unconstrained
    # repertoire alone can reverse which states tie.
    sub = Substrate(np.array([[0.1, b, 0.4], [0.01, 0.01, 0.4]] * 4))

    def effect():
        return System(sub, (0, 0, 0)).mie((0,), purviews=[(0, 1), (0, 2)])

    with IIT_4_CONFIG, config.override(precision=13, parallel=False):
        with _kernels.disabled():
            ref = effect()
        got = effect()
    assert ref.purview == got.purview == (0, 1)
    assert tuple(t.specified_state.state for t in got.state_ties) == tuple(
        t.specified_state.state for t in ref.state_ties
    )
    assert got.phi == ref.phi
    np.testing.assert_array_equal(
        got.specified_state.unconstrained_repertoire,
        ref.specified_state.unconstrained_repertoire,
    )


# ---- provenance is captured for the selected partitions only ----


@pytest.mark.parametrize("fast", [True, False])
def test_provenance_is_attached_to_the_selected_partitions_only(fast, monkeypatch):
    attached = []
    original = iit4._attach_provenance

    def counting(analysis):
        attached.append(analysis)
        original(analysis)

    monkeypatch.setattr(iit4, "_attach_provenance", counting)
    with config.override(**_settings("iit4_2023", False)):
        if fast:
            sia = build("binary").sia()
        else:
            with _kernels.disabled():
                sia = build("binary").sia()
    n_partitions = len(_system_mip.partition_table(3))
    assert len(attached) < n_partitions
    for tie in sia.ties:
        assert tie.provenance is not None
        assert tie.config is not None


def test_dp_initial_ratio_captures_asymmetric_one_way_bridge():
    """``_system_dp.Search._initial_ratio`` evaluates one-way bipartitions as
    well as two-way ones, hitting the exact optimum on iteration zero when the
    MIP is a directed strong-bridge cut."""
    from itertools import product

    n = 6
    parents = []
    factors = []
    for u in range(n):
        if u < 3:
            # Dense return edges B -> A (u+3 -> u) plus intra-A cycle.
            ps = sorted({u, (u - 1) % 3, u + 3})
        elif u == 3:
            # Single strong bridge A -> B (2 -> 3) plus intra-B cycle.
            ps = sorted({2, 3, 5})
        else:
            ps = sorted({u, 3 + (u - 4) % 3})
        parents.append(tuple(ps))
        k = len(ps)
        arr = np.empty((2,) * k + (2,), dtype=float)
        for bits in product(range(2), repeat=k):
            p_on = 0.05 + 0.85 * (sum(bits) / k)
            arr[bits] = (1.0 - p_on, p_on)
        factors.append(arr)

    substrate = Substrate.from_factors(factors, parents=parents)
    with config.override(**_settings("iit4_2023", False)):
        system = System(substrate, (0,) * n)
        spec = iit4.system_intrinsic_specification(
            system,
            specification_measure=iit4.resolve_system_measure(
                config.formalism.iit.system_phi_measure
            ),
        )
        evaluator = _system_mip._Evaluator(
            system,
            {Direction.CAUSE: spec.cause.state, Direction.EFFECT: spec.effect.state},
        )
        search = _system_dp.Search(evaluator, n, 1e-13)
        init_ratio, _ = search._initial_ratio()
        dp_calls = 0
        orig_dp_min = search._dp_min

        def counting_dp_min(ratio):
            nonlocal dp_calls
            dp_calls += 1
            return orig_dp_min(ratio)

        search._dp_min = counting_dp_min
        min_ratio = search.minimum_ratio()
        assert min_ratio is not None
        assert init_ratio == pytest.approx(min_ratio[0], rel=1e-13, abs=1e-13)
        assert dp_calls == 1
        # Exact parity with tabulated search.
        tabulated = _system_mip.find_minimum_partition(
            system,
            {Direction.CAUSE: spec.cause.state, Direction.EFFECT: spec.effect.state},
        )
        assert tabulated.ties[0].num_connections_cut() == 9
