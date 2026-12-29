"""The purview filter skips only pairs with φ = 0 and changes no positive result.

``pyphi.formalism.iit4._dependence`` leaves out purviews over which the
transition probabilities make φ zero in every specified state. The tests compare
its decisions with averages computed in rational arithmetic, and complete
searches with the same searches when the filter is off.
"""

from __future__ import annotations

import itertools
import math
import tracemalloc
from collections import Counter
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from pyphi import Direction
from pyphi import FactoredTPM
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import serialize
from pyphi.conf import presets
from pyphi.core import repertoire_algebra as ra
from pyphi.core.tpm import _dyadic
from pyphi.formalism import _queries
from pyphi.formalism.iit4 import _dependence
from pyphi.formalism.iit4 import _purview_search
from pyphi.formalism.iit4 import _tables
from pyphi.macro import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.models.explanation import NullResultReason
from pyphi.models.state_specification import SystemStateSpecification
from pyphi.parallel import _workers
from pyphi.relations import relations
from pyphi.utils import powerset
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.example_substrates import noisy_copy_ring
from test.formalism.search_results import assert_same_mice

CAUSE, EFFECT = Direction.CAUSE, Direction.EFFECT
QUIET = {"progress_bars": False, "parallel": False}


# ---- systems ----


def xor_ring(n):
    """Each unit is the noisy parity of itself and its two neighbors (#161)."""
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    parity = bits ^ np.roll(bits, 1, axis=1) ^ np.roll(bits, -1, axis=1)
    return Substrate(np.where(parity, 0.9, 0.1))


def rule_substrate(seed, sizes):
    """Noisy sums, thresholds and maxima of one to three inputs.

    Sums modulo the alphabet lose every dependence once an input is averaged.
    """
    rng = np.random.default_rng(seed)
    n = len(sizes)
    grid = np.indices(sizes)
    factors = []
    for size in sizes:
        inputs = rng.choice(n, int(rng.integers(1, 4)), replace=False)
        total = grid[inputs].sum(axis=0)
        level = [
            total % size,
            np.minimum(total, size - 1),
            grid[inputs].max(axis=0) % size,
        ][int(rng.integers(3))]
        noise = (0.125, 0.1)[int(rng.integers(2))]
        factor = np.where(
            np.arange(size) == level[..., None], 1 - noise * (size - 1), noise
        )
        factors.append(factor)
    return Substrate(FactoredTPM(factors=factors))


def with_background(likelihood, observed=0.5):
    """Unit 0 reads unit 1 and a background unit. Unit 1 copies unit 0."""
    rows = [
        [likelihood(b, k), 0.9 if a else 0.1, observed]
        for k, b, a in itertools.product((0, 1), repeat=3)
    ]
    return Substrate(np.array(rows))


def mechanisms(system):
    return list(powerset(system.unit_indices, nonempty=True))


def masks(system, purviews):
    slot = {u: i for i, u in enumerate(system.unit_indices)}
    return np.array([sum(1 << slot[u] for u in z) for z in purviews], dtype=np.int64)


# ---- the rule, against rational arithmetic ----


def exact_links(system, direction, mechanism, purview):
    """Which sources change each target's mean, from the substrate's own rows."""
    tpm = system.substrate.tpm
    sources, targets = (
        (mechanism, purview) if direction == EFFECT else (purview, mechanism)
    )
    sizes = tpm.alphabet_sizes
    links = {}
    for target in targets:
        factor = np.broadcast_to(tpm.factor(target), (*sizes, sizes[target]))
        letters = range(sizes[target]) if direction == EFFECT else [system.state[target]]
        found = set()
        for letter in letters:
            means = defaultdict(Fraction)
            for row in np.ndindex(sizes):
                kept = tuple(row[u] for u in sources)
                means[kept] += Fraction(float(factor[(*row, letter)]))
            for axis, source in enumerate(sources):
                groups = {}
                for kept, total in means.items():
                    rest = kept[:axis] + kept[axis + 1 :]
                    groups.setdefault(rest, set()).add(total)
                if any(len(totals) > 1 for totals in groups.values()):
                    found.add(source)
        links[target] = found
    return links


def exactly_reducible(direction, mechanism, links):
    """An unlinked mechanism unit, or links in two or more separate groups."""
    if direction == EFFECT:
        linked = set().union(*links.values())
        if linked != set(mechanism):
            return True
    elif not all(links.values()):
        return True
    groups = []
    for target, sources in links.items():
        if not sources:
            continue
        group = {("target", target)} | {("source", s) for s in sources}
        joined = [g for g in groups if g & group]
        groups = [g for g in groups if not g & group]
        groups.append(group.union(*joined))
    return len(groups) > 1


@pytest.mark.parametrize(
    ("seed", "sizes"),
    [(0, (2,) * 4), (1, (2,) * 4), (2, (3, 2, 3)), (3, (3, 3, 2)), (4, (2, 3, 2, 2))],
)
def test_rule_matches_exact_averages(seed, sizes):
    with IIT_4_CONFIG:
        system = System(rule_substrate(seed, sizes), (0,) * len(sizes))
        assert _dependence.applies(system)
        purviews = mechanisms(system)
        decided = set()
        for direction, mechanism in itertools.product(Direction.both(), purviews):
            actual = _dependence.certain_zeros(
                system, direction, mechanism, masks(system, purviews)
            )
            expected = [
                exactly_reducible(
                    direction,
                    mechanism,
                    exact_links(system, direction, mechanism, purview),
                )
                for purview in purviews
            ]
            assert actual.tolist() == expected
            decided.update(expected)
        assert decided == {False, True}


def test_exact_integers_are_not_needed_for_random_probabilities(monkeypatch):
    """Floats show that every input matters, and every purview is a candidate."""

    def unexpected(*args):
        raise AssertionError("converted probabilities that floats can tell apart")

    dense = np.random.default_rng(0).uniform(0.1, 0.9, size=(2**5, 5))
    monkeypatch.setattr(_dyadic, "integers", unexpected)
    with IIT_4_CONFIG:
        for subset in (None, (0, 1, 2)):
            system = System(Substrate(dense), (0,) * 5, subset=subset)
            every = mechanisms(system)
            for direction, mechanism in itertools.product(Direction.both(), every):
                assert not _dependence.certain_zeros(
                    system, direction, mechanism, masks(system, every)
                ).any()


def test_a_difference_by_rounding_is_no_dependence():
    """Unit 0 changes only in which order four numbers are averaged over the others."""
    on = np.array([[[0.1, 0.2], [0.3, 0.6]], [[0.1, 0.2], [0.6, 0.3]]])
    table = np.stack((1 - on, on), axis=-1)
    others = [np.array([[0.8, 0.2], [0.3, 0.7]])] * 2
    substrate = Substrate.from_factors([table, *others], [(0, 1, 2), (0,), (0,)])
    with IIT_4_CONFIG:
        system = System(substrate, (0, 0, 0))
        tables = system._unit_tables(EFFECT)
        average, _ = tables.average(0, (0,))
        assert average[0, 1] != average[1, 1]
        zero = _dependence.certain_zeros(system, EFFECT, (0,), masks(system, [(0,)]))
        assert zero.tolist() == [True]
        assert system.find_mip(EFFECT, (0,), (0,)).phi == 0


def test_a_dependence_in_any_letter_counts():
    """Unit 1 is in state 0 half of the time whatever unit 0 does."""
    copy = np.array([[0.5, 0.4, 0.1], [0.5, 0.1, 0.4]])
    back = np.array([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])
    substrate = Substrate.from_factors([back, copy], parents=[(1,), (0,)])
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(substrate, (0, 0))
        zero = _dependence.certain_zeros(system, EFFECT, (0,), masks(system, [(1,)]))
        assert zero.tolist() == [False]
        assert system.mie((0,)).phi > 0


@pytest.mark.parametrize(
    ("seed", "sizes", "subset"),
    [
        (5, (2,) * 4, None),
        (6, (3, 2, 3), None),
        (7, (2,) * 5, (0, 2, 3)),
        (8, (2, 3, 2, 3), (0, 1, 3)),
    ],
)
def test_skipped_pairs_have_no_phi_in_any_state(seed, sizes, subset):
    """The general partition search gives φ = 0 for every specified state."""
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(rule_substrate(seed, sizes), (0,) * len(sizes), subset=subset)
        skipped = 0
        for direction, mechanism in itertools.product(
            Direction.both(), mechanisms(system)
        ):
            every = ra.potential_purviews(system, direction, mechanism)
            kept, left_out = _dependence.candidate_purviews(system, direction, mechanism)
            assert [z for z in every if z in kept] == list(kept)
            assert left_out == (len(kept) < len(every))
            for purview in set(every) - set(kept):
                skipped += 1
                with _tables.disabled():
                    ria = system.find_mip(direction, mechanism, purview)
                    assert ria.phi == 0.0
                    for state in itertools.product(*(range(sizes[u]) for u in purview)):
                        given = replace(ria.specified_state, state=state)
                        ria = system.find_mip(direction, mechanism, purview, state=given)
                        assert ria.phi == 0.0
                        assert ria.specified_state.state == state
        if seed == 5:
            assert skipped > 10


def test_skipped_xor_ring_pairs_have_no_phi_in_any_state():
    """Connected purviews whose averaged likelihoods cancel have φ = 0 in every state."""
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(xor_ring(4), (0,) * 4)
        skipped = 0
        for direction, mechanism in itertools.product(
            Direction.both(), mechanisms(system)
        ):
            every = ra.potential_purviews(system, direction, mechanism)
            kept, left_out = _dependence.candidate_purviews(system, direction, mechanism)
            assert [z for z in every if z in kept] == list(kept)
            assert left_out == (len(kept) < len(every))
            for purview in set(every) - set(kept):
                skipped += 1
                with _tables.disabled():
                    ria = system.find_mip(direction, mechanism, purview)
                    assert ria.phi == 0.0
        assert skipped > 20


def test_an_unlinked_purview_unit_is_not_a_reason_to_skip():
    """No disintegrating partition severs just that unit (Eq. 38)."""
    # Unit 2 is a noisy AND of units 0 and 1. Unit 3 reads only itself.
    rows = [
        [0.8 if c else 0.2] * 2 + [0.9 if a and b else 0.1, 0.8 if d else 0.2]
        for d, c, b, a in itertools.product((0, 1), repeat=4)
    ]
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(Substrate(np.array(rows)), (1, 1, 0, 0))
        zero = _dependence.certain_zeros(
            system, EFFECT, (0, 1), masks(system, [(2,), (3,), (2, 3)])
        )
        assert zero.tolist() == [False, True, False]
        assert system.find_mip(EFFECT, (0, 1), (2, 3)).phi == pytest.approx(
            0.38159860794972755, abs=1e-15
        )


# ---- dependences that rounding hides ----


@pytest.fixture
def causal_marginalization():
    with (
        IIT_4_CONFIG,
        config.override(**QUIET, background_conditioning="CAUSAL_MARGINALIZATION"),
    ):
        yield


@pytest.mark.usefixtures("causal_marginalization")
def test_dependence_smaller_than_the_rounding_of_an_average():
    substrate = with_background(lambda b, k: 0.75 if k else 0.25 + b * 2.0**-54)
    system = System(substrate, (1, 0, 0), subset=(0, 1))
    averages = system.cause_marginal.compact_factor(0)[..., 1]
    assert len(np.unique(averages)) == 1
    kept, _ = _dependence.candidate_purviews(system, CAUSE, (0,))
    assert kept == ((1,),)
    # Storing the probabilities can explain such a difference, so φ doesn't count it.
    assert system.mic((0,)).phi == 0


@pytest.mark.usefixtures("causal_marginalization")
def test_dependence_between_probabilities_too_small_for_a_float():
    """The states of the background have weights 3 and 4, and the averages 11/7 and 2.

    Both round to twice the smallest float.
    """
    least = 2.0**-1074
    substrate = with_background(lambda b, k: least * (1 if (b, k) == (0, 0) else 2))
    system = System(substrate, (1, 0, 0), subset=(0, 1))
    averages = system.cause_marginal.compact_factor(0)[..., 1]
    assert np.unique(averages).tolist() == [2 * least]
    zeros = _dependence.certain_zeros(
        system, CAUSE, (0,), masks(system, [(0,), (1,), (0, 1)])
    )
    assert zeros.tolist() == [True, False, False]
    cause = system.mic((0,))
    assert cause.purview == (1,)
    assert cause.specified_state.state == (1,)
    assert cause.phi == pytest.approx(14 / 25 * math.log2(28 / 25), rel=1e-12)


def test_oversize_table_does_not_allocate_integer_likelihoods(monkeypatch):
    def unexpected(*args):
        raise AssertionError("converted a table larger than the working limit")

    with IIT_4_CONFIG:
        system = System(xor_ring(4), (0,) * 4)
        monkeypatch.setattr(_dependence, "MAX_CELLS", 4)
        monkeypatch.setattr(_dyadic, "integers", unexpected)
        for direction in Direction.both():
            assert not _dependence.certain_zeros(
                system, direction, (0,), masks(system, [(0,), (1,)])
            ).any()


def test_inputs_outside_the_system_count_for_the_working_limit(monkeypatch):
    """A cause is averaged over them, so the exact sum needs the whole table."""

    def unexpected(*args):
        raise AssertionError("converted a table larger than the working limit")

    dense = np.random.default_rng(0).uniform(0.1, 0.9, size=(2**6, 6))
    with IIT_4_CONFIG:
        system = System(Substrate(dense), (0,) * 6, subset=(0, 1, 2))
        monkeypatch.setattr(_dependence, "MAX_CELLS", 2**5)
        monkeypatch.setattr(_dyadic, "integers", unexpected)
        purviews = masks(system, [(0,), (1, 2)])
        assert not _dependence.certain_zeros(system, CAUSE, (0,), purviews).any()


def test_a_table_too_large_to_transform_depends_on_every_active_input(monkeypatch):
    with IIT_4_CONFIG:
        substrate = xor_ring(4)
        exact = System(substrate, (0,) * 4)
        every = masks(exact, mechanisms(exact))
        monkeypatch.setattr(_dependence, "MAX_CELLS", 4)
        capped = System(substrate, (0,) * 4)
        fewer = 0
        for direction, mechanism in itertools.product(
            Direction.both(), mechanisms(exact)
        ):
            certain = _dependence.certain_zeros(capped, direction, mechanism, every)
            with monkeypatch.context() as patch:
                patch.setattr(_dependence, "MAX_CELLS", 1 << 16)
                known = _dependence.certain_zeros(exact, direction, mechanism, every)
            assert not np.any(certain & ~known)
            fewer += int(known.sum() - certain.sum())
        assert fewer > 0


# ---- complete searches with and without the filter ----


def assert_same_report(found, expected):
    """Compare all that a cause or effect reports."""
    assert found.reasons == expected.reasons
    if not expected.purview:
        assert serialize.dumps(found) == serialize.dumps(expected)
        return
    assert_same_mice(found, expected)
    for name in ("repertoire", "partitioned_repertoire"):
        np.testing.assert_array_equal(getattr(found, name), getattr(expected, name))


def assert_filter_changes_no_positive_result(build, monkeypatch, choose=None, **kwargs):
    """Compare every mechanism's searches with those of an unfiltered system."""
    filtered, plain = build(), build()
    assert _dependence.applies(filtered)
    chosen = [m for m in mechanisms(filtered) if choose is None or choose(m)]
    seen = Counter()
    for direction, mechanism in itertools.product(Direction.both(), chosen):
        found = _queries.find_mice(filtered, direction, mechanism, **kwargs)
        kept, left_out = _dependence.candidate_purviews(filtered, direction, mechanism)
        with monkeypatch.context() as patch:
            patch.setattr(_dependence, "applies", lambda _: False)
            expected = _queries.find_mice(plain, direction, mechanism, **kwargs)
        assert bool(found) == bool(expected)
        seen["zero" if not expected else "positive"] += 1
        seen["skipped"] += left_out
        if expected:
            assert_same_report(found, expected)
            seen["margins"] += expected.purview_margin is not None
        elif not kept:
            assert found.phi == 0.0
            assert found.purview == ()
    assert seen["positive"] > 0
    assert seen["skipped"] > 0
    return seen


SYSTEMS = {
    "binary": lambda: System(rule_substrate(44, (2,) * 4), (0,) * 4),
    "three-state": lambda: System(rule_substrate(55, (3, 2, 3)), (0, 0, 0)),
    "binary-background": lambda: System(
        rule_substrate(44, (2,) * 5), (0,) * 5, subset=(0, 1, 3, 4)
    ),
    "three-state-background": lambda: System(
        rule_substrate(39, (2, 3, 3, 2)), (0,) * 4, subset=(0, 1, 2)
    ),
    "ring": lambda: System(xor_ring(5), (0,) * 5),
}
# The ring looks the same from every unit.
RING_MECHANISMS = [(0,), (0, 1), (0, 2), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4)]


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("name", list(SYSTEMS))
def test_positive_results_are_unchanged(name, preset, monkeypatch):
    with config.override(**getattr(presets, preset), **QUIET):
        seen = assert_filter_changes_no_positive_result(
            SYSTEMS[name],
            monkeypatch,
            choose=RING_MECHANISMS.__contains__ if name == "ring" else None,
        )
    assert seen["margins"] > 0


def test_positive_macro_results_are_unchanged(monkeypatch):
    units = (
        micro_unit(0),
        micro_unit(1),
        micro_unit(2),
        MacroUnit((3, 4), 1, coarse_grain(2, on_counts={2})),
    )
    with IIT_4_CONFIG, config.override(**QUIET):
        assert_filter_changes_no_positive_result(
            lambda: MacroSystem.from_micro(xor_ring(5), units, ((0,) * 5,)),
            monkeypatch,
        )


@pytest.mark.parametrize("backend", ["local", "thread"])
def test_positive_results_are_unchanged_in_parallel(backend, monkeypatch):
    search = _purview_search.find_mice
    direct = []

    def recording(system, direction, mechanism, purviews, **kwargs):
        if len(purviews) > 1 and not _workers.in_worker.get():
            direct.append(purviews)
        return search(system, direction, mechanism, purviews, **kwargs)

    monkeypatch.setattr(_purview_search, "find_mice", recording)
    options = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
    with (
        IIT_4_CONFIG,
        config.override(
            progress_bars=False,
            parallel=True,
            parallel_backend=backend,
            parallel_workers=2,
            parallel_purview_evaluation={
                **config.infrastructure.parallel_purview_evaluation,
                **options,
            },
        ),
    ):
        assert_filter_changes_no_positive_result(
            lambda: System(xor_ring(4), (0,) * 4),
            monkeypatch,
            choose=lambda m: m in ((0,), (0, 1, 2), (0, 1, 2, 3)),
        )
    assert not direct, "purviews were evaluated without workers"


# ---- margins and reasons ----


def copy_ring():
    """Three units, each a noisy copy of the one before it."""
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    return Substrate(np.where(np.roll(bits, 1, axis=1), 0.9, 0.1))


def test_purviews_ruled_out_by_connectivity_are_not_rivals():
    """Only the whole purview connects, so nothing was left out of the search."""
    # Unit 3 is a noisy AND of units 0 and 1, and unit 4 of units 1 and 2.
    cm = np.zeros((5, 5), dtype=int)
    cm[[0, 1], 3] = cm[[1, 2], 4] = 1
    rows = [
        [0.5] * 3 + [0.9 if a and b else 0.1, 0.9 if b and c else 0.1]
        for _, _, c, b, a in itertools.product((0, 1), repeat=5)
    ]
    substrate = Substrate(np.array(rows), cm=cm)
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(substrate, (1, 1, 1, 0, 0))
        zero = _dependence.certain_zeros(
            system, EFFECT, (0, 1, 2), masks(system, [(3,), (4,), (3, 4)])
        )
        assert zero.tolist() == [True, True, False]
        found = _dependence.candidate_purviews(system, EFFECT, (0, 1, 2))
        assert found == (((3, 4),), False)
        mice = system.mie((0, 1, 2))
        assert mice.phi > 0
        assert mice.purview_margin is None


@pytest.mark.parametrize("parallel", [False, True])
def test_margin_when_one_purview_remains(parallel):
    """A skipped purview is a rival with φ = 0. An unconnected one is none."""
    options = {
        **QUIET,
        "parallel": parallel,
        "parallel_workers": 2,
        "parallel_backend": "thread",
        "parallel_purview_evaluation": {
            **config.infrastructure.parallel_purview_evaluation,
            "parallel": parallel,
            "sequential_threshold": 1,
        },
    }
    with IIT_4_CONFIG, config.override(**options):
        only = System(copy_ring(), (0, 0, 0)).mie((0,))
        assert only.purview == (1,)
        assert only.purview_margin is None

        # Unit 1 copies unit 0; unit 2 is the noisy XOR of units 0 and 2, so
        # 0->2 is an effective edge that averages out when unit 2 is outside
        # the mechanism (0,), making (2,) a skipped zero rival for (1,).
        rows = [
            [
                0.9 if a else 0.1,
                0.9 if a else 0.1,
                0.9 if (a ^ c) else 0.1,
            ]
            for c, _b, a in itertools.product((0, 1), repeat=3)
        ]
        sys_xor = System(Substrate(np.array(rows)), (0, 0, 0))
        among = sys_xor.mie((0,), purviews=[(1,), (2,)])
        assert among.purview == (1,)
        assert among.phi > 0
        assert among.purview_margin == among.phi
        assert sys_xor.mie((0,), purviews=[(1,)]).purview_margin is None


@pytest.mark.parametrize("threshold", [1, 2, 4])
def test_same_result_below_and_above_the_parallel_threshold(threshold, monkeypatch):
    """Skipping zeros can move a search across the parallel threshold."""
    with (
        IIT_4_CONFIG,
        config.override(
            parallel=True,
            parallel_workers=2,
            parallel_backend="thread",
            parallel_purview_evaluation={
                **config.infrastructure.parallel_purview_evaluation,
                "parallel": True,
                "sequential_threshold": threshold,
            },
            progress_bars=False,
        ),
    ):
        # Units 0 and 1 copy unit 0, and unit 2 is the parity of units 0 and 1.
        bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
        on = np.where(bits[:, [0, 0, 0]], 0.9, 0.1)
        on[:, 2] = np.where(bits[:, 0] ^ bits[:, 1], 0.9, 0.1)
        purviews = [(0,), (1,), (2,), (1, 2)]
        mice = System(Substrate(on), (0, 0, 0)).mie((0,), purviews=purviews)
        assert mice.phi > 0
        assert mice.purview_margin is not None
        monkeypatch.setattr(_dependence, "applies", lambda _: False)
        plain = System(Substrate(on), (0, 0, 0)).mie((0,), purviews=purviews)
        assert_same_report(mice, plain)


def test_a_reducible_purview_can_win_under_another_rule():
    """φ over the second purview is positive, but its rank ties with the first."""
    # Unit 0 is XOR(0, 1) so 0->0 is an effective edge whose marginal over 1 is
    # flat (φ = 0); unit 1 shifts by 1e-8 with unit 0.
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    table = np.full((8, 3), 0.5)
    table[:, 0] = np.where(bits[:, 0] ^ bits[:, 1], 0.9, 0.1)
    table[1::2, 1] += 1e-8
    with (
        IIT_4_CONFIG,
        config.override(
            **QUIET, precision=6, purview_tie_resolution="SIGNED_NORMALIZED_PHI"
        ),
    ):
        system = System(Substrate(table), (1, 1, 1))
        assert not _dependence.applies(system)
        found = system.mie((0,), purviews=[(0,), (1,)])
        assert found.purview == (0,)
        assert found.phi == 0.0 < system.mie((0,), purviews=[(1,)]).phi < 1e-6


def test_reasons_for_an_empty_purview():
    with IIT_4_CONFIG, config.override(**QUIET):
        copies = System(copy_ring(), (0, 0, 0))
        xor = System(xor_ring(3), (0, 0, 0))

        def reason(system, mechanism, **kwargs):
            mice = system.mie(mechanism, **kwargs)
            assert (mice.phi, mice.purview, mice.purview_margin) == (0.0, (), None)
            return mice.reasons

        assert reason(copies, (0, 1)) == (NullResultReason.CONNECTIVITY_REDUCIBLE,)
        assert reason(copies, (0,), purviews=[(2,)]) == (
            NullResultReason.CONNECTIVITY_REDUCIBLE,
        )
        # Connected edges whose averaged likelihood cancels report TPM_REDUCIBLE.
        assert reason(xor, (0,)) == (NullResultReason.TPM_REDUCIBLE,)
        assert reason(copies, (0,), purviews=[]) == (NullResultReason.NO_PURVIEWS,)
        assert reason(copies, ()) == (NullResultReason.NO_PURVIEWS,)


@pytest.mark.parametrize("shortcircuit", [True, False])
def test_distinction_without_an_effect_purview(shortcircuit):
    """By default the cause is not searched. Turning that off reports it."""
    # Unit 0 copies unit 1; unit 2 is noisy XOR(0, 1), so 0->2 is an effective
    # edge that averages out when unit 1 is outside mechanism (0,).
    rows = [
        [0.9 if b else 0.1, 0.9 if c else 0.1, 0.9 if (a ^ b) else 0.1]
        for c, b, a in itertools.product((0, 1), repeat=3)
    ]
    with (
        IIT_4_CONFIG,
        config.override(**QUIET, shortcircuit_distinctions=shortcircuit),
    ):
        distinction = System(Substrate(np.array(rows)), (0, 0, 0)).distinction((0,))
        assert distinction.phi == 0.0
        assert distinction.effect.reasons == (NullResultReason.TPM_REDUCIBLE,)
        if shortcircuit:
            assert distinction.cause.reasons == (
                NullResultReason.OTHER_DIRECTION_REDUCIBLE,
            )
        else:
            assert distinction.cause.purview == (1,)
            assert distinction.cause.phi > 0


# ---- when the filter does not apply ----


@pytest.mark.parametrize(
    "options",
    [
        {"iit.mechanism_partition_scheme": "JOINT_BIPARTITION"},
        {"distinction_phi_normalization": "NONE"},
        {"purview_tie_resolution": ["PURVIEW_SIZE", "PHI"]},
        {"purview_tie_resolution": ["NEGATIVE_PHI"]},
        {"purview_tie_resolution": ["SIGNED_NORMALIZED_PHI"]},
    ],
    ids=lambda options: "-".join(options),
)
def test_filter_is_off_for_other_settings(options):
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(copy_ring(), (0, 0, 0))
        assert _dependence.applies(system)
        with config.override(**options):
            assert not _dependence.applies(system)
            found = _queries._candidate_purviews(system, EFFECT, (0, 1))
            assert found.purviews == ra.potential_purviews(system, EFFECT, (0, 1))
            assert not found.skipped_zeros


def test_filter_is_off_outside_the_factor_tables():
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(xor_ring(3), (0, 0, 0))
        every = ra.potential_purviews(system, EFFECT, (0,)), False
        assert every[0]
        assert _queries._candidate_purviews(system, EFFECT, (0,))[:2] == ((), True)
        with _tables.disabled():
            assert not _dependence.applies(system)
            assert _queries._candidate_purviews(system, EFFECT, (0,))[:2] == every
        with IIT_3_CONFIG:
            assert _queries._candidate_purviews(system, EFFECT, (0,))[:2] == every


@pytest.mark.parametrize(("n", "applies"), [(62, True), (63, False)])
def test_largest_system_that_fits_a_mask(n, applies, monkeypatch):
    """A larger system is searched as if there were no filter."""
    substrate, state = noisy_copy_ring(n)
    with IIT_4_CONFIG, config.override(**QUIET):
        system, plain = System(substrate, state), System(substrate, state)
        assert _dependence.applies(system) is applies
        for direction in Direction.both():
            found = _queries.find_mice(system, direction, (n - 2, n - 1))
            with monkeypatch.context() as patch:
                patch.setattr(_dependence, "applies", lambda _: False)
                expected = _queries.find_mice(plain, direction, (n - 2, n - 1))
            assert expected.phi > 0
            assert_same_report(found, expected)


# ---- cost ----


def test_dependence_tables_are_computed_once_per_unit(monkeypatch):
    built = Counter()
    listed = Counter()
    compute, every = _dependence._compute_reads, _dependence._all_candidates

    def counted_reads(system, direction, unit):
        built[direction, unit] += 1
        return compute(system, direction, unit)

    def counted_candidates(system, direction, mechanism):
        listed[direction, mechanism] += 1
        return every(system, direction, mechanism)

    monkeypatch.setattr(_dependence, "_compute_reads", counted_reads)
    monkeypatch.setattr(_dependence, "_all_candidates", counted_candidates)
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(xor_ring(4), (0,) * 4)
        for mechanism in mechanisms(system):
            system.distinction(mechanism)
    assert set(built) == set(itertools.product(Direction.both(), range(4)))
    assert set(built.values()) == {1}
    # The shortcut in ``distinction`` and the effect search share one listing.
    assert set(listed.values()) == {1}


def test_inputs_without_an_effect_are_left_out_of_the_exact_arithmetic(monkeypatch):
    """A ring needs small tables of integers although its table lists every state."""
    sizes = []
    integers = _dyadic.integers

    def recorded(cells):
        sizes.append(cells.size)
        return integers(cells)

    monkeypatch.setattr(_dyadic, "integers", recorded)
    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(xor_ring(8), (0,) * 8)
        for direction in Direction.both():
            _queries._candidate_purviews(system, direction, (0, 1))
    assert max(sizes) == 2**3


@pytest.mark.parametrize("direction", Direction.both())
def test_reducible_mechanism_needs_no_search(direction, monkeypatch):
    """Every one of 1,023 connected purviews is skipped in a few megabytes."""

    def unexpected(*_args, **_kwargs):
        raise AssertionError("a purview was evaluated")

    # Ten system units plus one uniform background unit: every unit in 0..9 is
    # the noisy parity of all 11 units, so every edge in 0..9 is effective in
    # infer_cm() (1,023 connected purviews), yet marginalizing the background
    # cancels every dependence for both CAUSE and EFFECT.
    n = 10
    bits = (np.arange(1 << (n + 1))[:, None] >> np.arange(n + 1)) & 1
    parity = np.bitwise_xor.reduce(bits, axis=1, keepdims=True)
    tpm = np.hstack(
        [
            np.where(np.repeat(parity, n, axis=1), 0.9, 0.1),
            np.full((1 << (n + 1), 1), 0.5),
        ]
    )
    all_xor = Substrate(tpm)

    with IIT_4_CONFIG, config.override(**QUIET):
        system = System(all_xor, (0,) * (n + 1), subset=tuple(range(n)))
        monkeypatch.setattr(_purview_search, "find_mice", unexpected)
        monkeypatch.setattr(_queries, "map_reduce", unexpected)
        tracemalloc.start()
        try:
            mice = _queries.find_mice(system, direction, (0, 3))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert mice.reasons == (NullResultReason.TPM_REDUCIBLE,)
    assert peak < 32 * 2**20


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_unused_cm_edge_to_constant_unit_does_not_change_phi_issue_164(preset):
    """GitHub #164 Example 2: declaring an unused edge to a constant unit (or
    omitting ``cm``) must not introduce a tied effect purview or change Φ."""
    import pyphi

    rows = [tuple((i >> k) & 1 for k in range(3)) for i in range(8)]
    tpm = np.array([[int((not b) or c), 1 - a, 0] for a, b, c in rows], dtype=float)
    true_cm = np.array([[0, 1, 0], [1, 0, 0], [1, 0, 0]])

    def with_extra(i, j):
        cm = true_cm.copy()
        cm[i, j] = 1
        return cm

    variants = (true_cm, None, with_extra(1, 2), with_extra(0, 2))
    with config.override(**getattr(presets, preset), **QUIET):
        for cm in variants:
            analysis = pyphi.analyze(Substrate(tpm, cm=cm), (0, 0, 0))
            assert float(analysis.phi) == 0.0
            assert float(analysis.big_phi) == pytest.approx(2.330075, abs=1e-6)
            d = next(d for d in analysis.distinctions if tuple(d.mechanism) == (0,))
            assert tuple(d.effect.purview) == (1,)
            assert [tuple(t.purview) for t in d.effect.purview_ties] == [(1,)]
        # So does the general search.
        with _tables.disabled():
            analysis = pyphi.analyze(Substrate(tpm, cm=None), (0, 0, 0))
            assert float(analysis.big_phi) == pytest.approx(2.330075, abs=1e-6)


def test_a_tie_between_states_with_zero_phi_s_is_explained():
    """``compute="sia"`` leaves the choice between the states open, because it takes
    their Φ. The full analysis is for the state with the largest Φ."""
    import pyphi

    tpm = np.array([[0.1, 0.9], [0.9, 0.9], [0.1, 0.9], [0.1, 0.1]])
    substrate = Substrate(tpm)
    with config.override(**presets.iit4_2026, **QUIET):
        analysis = pyphi.analyze(substrate, (1, 0))
        sia_only = pyphi.analyze(substrate, (1, 0), compute="sia")

    assert analysis.phi == sia_only.phi == 0
    assert sia_only.state_tie.status == "inapplicable"
    # The structure for the other cause state, (1, 0), has Φ = 3.571449.
    assert analysis.big_phi == pytest.approx(4.071461, abs=1e-6)
    assert analysis.sia.system_state.cause.state == (1, 1)
    assert analysis.sia in sia_only.ties
    assert "2 states tie; this one gives the largest Φ" in str(analysis)
    assert "2 states tie; this one gives the largest Φ" in str(analysis.ces)
    by_kind = {f.kind: f for f in analysis.explain().findings}
    assert dict(by_kind["state_tie"].detail) == {
        "n_tied_states": 2,
        "n_with_largest_big_phi": 1,
        "state_tie_status": "resolved",
    }


@pytest.mark.parametrize(
    ("tpm", "state", "reason", "n_causes", "n_effects"),
    [
        (
            [
                [1, 1, 1],
                [1, 1, 1],
                [1, 1, 1],
                [1, 0, 1],
                [1, 0, 1],
                [1, 0, 1],
                [1, 0, 0],
                [1, 1, 0],
            ],
            (1, 0, 1),
            NullResultReason.NO_STRONG_CONNECTIVITY,
            3,
            1,
        ),
        (
            [[1, 0.25], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            (1, 1),
            NullResultReason.NO_CAUSE,
            4,
            2,
        ),
    ],
)
def test_tied_states_are_recorded_without_a_partition_search(
    tpm, state, reason, n_causes, n_effects, monkeypatch
):
    """φₛ is 0 without a search, and the structure is that with the largest Φ."""
    with config.override(**presets.iit4_2023, **QUIET):
        system = System(Substrate(tpm), state)
        ces = system.ces()
        cause, effect = (
            system.intrinsic_specification(
                direction, system.unit_indices, system.unit_indices
            )
            for direction in Direction.both()
        )
        pairs = list(itertools.product(cause.ties, effect.ties))
        big_phis = {}
        for pair in pairs:
            distinctions = system.all_distinctions().resolve_congruence(
                SystemStateSpecification(*pair)
            )
            big_phi = distinctions.sum_phi() + relations(distinctions).sum_phi()
            big_phis[tuple(spec.state for spec in pair)] = float(big_phi)
        monkeypatch.setattr("pyphi.formalism.iit4.MAX_RECORDED_STATE_PAIRS", 2)
        assert system.ces().sia.state_tie is None
    assert ces.sia.reasons == [reason]
    assert len(pairs) == n_causes * n_effects
    tie = ces.sia.state_tie
    assert tie.status == "extrinsic"
    assert set(tie.alternatives) == set(big_phis)
    largest = pytest.approx(max(big_phis.values()), abs=1e-12)
    assert ces.big_phi == largest
    assert set(tie.maximizers) == {
        pair for pair in big_phis if big_phis[pair] == largest
    }
    assert max(big_phis.values()) - min(big_phis.values()) > 0.1
    states = (ces.sia.system_state[direction].state for direction in Direction.both())
    assert tie.selected == tuple(states)
    note = f"{len(pairs)} states tie; several give the largest Φ, with equivalent"
    assert note in str(ces)
