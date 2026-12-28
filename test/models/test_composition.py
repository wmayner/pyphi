"""The choice among tied causes and effects that gives the largest Φ."""

import itertools
import math
import random

import numpy as np
import pytest
from hypothesis import example
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

import pyphi
from pyphi import _work
from pyphi import config
from pyphi.conf import presets
from pyphi.exceptions import WorkLimitExceeded
from pyphi.models import _composition
from test.conftest import IIT_4_CONFIG
from test.example_substrates import majority_ring_substrate
from test.hypothesis_utils import example_budget


def _enumerate(rows, tolerance):
    """Enumerate the combinations and their relations directly."""
    scores = {}
    for choice in itertools.product(*(range(len(row)) for row in rows)):
        selected = [row[j] for row, j in zip(rows, choice, strict=True)]
        parts = [s for _, _, s in selected]
        for size in range(2, len(rows) + 1):
            for subset in itertools.combinations(selected, size):
                shared = frozenset.intersection(*(a for a, _, _ in subset))
                parts.extend([min(d for _, d, _ in subset)] * len(shared))
        scores[choice] = math.fsum(parts)
    maximum = max(scores.values())
    return [
        choice
        for choice, score in scores.items()
        if math.isclose(score, maximum, rel_tol=tolerance, abs_tol=tolerance)
    ]


def _search(rows, max_work=None):
    """Use the search, however few combinations there are."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_composition, "_MAX_COMBINATIONS", 0)
        if max_work is not None:
            patch.setattr(_composition, "_MAX_WORK", max_work)
        return _composition.choose(rows)


def _check(rows, precision):
    with IIT_4_CONFIG, config.override(precision=precision):
        tied = _enumerate(rows, 10.0**-precision)
        assert _composition.choose(rows).maximizers == tied
        found = _search(rows)
        assert found.method == "exact"
        assert found.maximizers == [found.choice] == tied[:1]


@pytest.mark.parametrize("precision", [1, 13])
def test_matches_direct_enumeration(precision):
    rng = random.Random(3927)

    def option():
        atoms = frozenset(rng.sample(range(5), rng.randint(1, 4)))
        density = rng.choice([0.0, 2.5e-14, 0.1, 0.125, 1 / 3, 1.0])
        return atoms, density, rng.randint(0, len(atoms)) * density

    for trial in range(48):
        rows = [
            list(dict.fromkeys(option() for _ in range(rng.randint(1, 3))))
            for _ in range(rng.randint(2, 5))
        ]
        if trial % 3 == 0:
            rows[-1] = rows[0][::-1]
        _check(rows, precision)


@st.composite
def _reading(draw):
    atoms = draw(st.frozensets(st.integers(0, 3), min_size=1))
    density = draw(
        st.one_of(
            st.sampled_from([0.0, 1 / 3, 0.5, 1.0]),
            st.integers(-1074, 500).map(lambda e: 2.0**e),
        )
    )
    overlap = draw(st.integers(0, len(atoms)))
    return atoms, density, overlap * density


A, B = frozenset({0}), frozenset({1})
TIE = [(A, 1.0, 1.0), (B, 1.0, 1.0)]
# Either row can have its first reading at a cost of 0.8 of the tolerance, but not both.
SMALL = [(A | B, 8e-14, 0.0), (A | B, 8e-14, 8e-14)]
# The first reading ties with a sum of 1, but not with the next larger number.
NEARLY = 1 - 901 * 2.0**-53
TINY = math.nextafter(2.0**-54, math.inf)


@settings(max_examples=example_budget(25), deadline=None)
@given(
    rows=st.lists(st.lists(_reading(), min_size=1, max_size=3), min_size=2, max_size=4),
    precision=st.integers(1, 15),
)
@example(rows=[SMALL, SMALL], precision=13)
@example(rows=[TIE, TIE], precision=13)
@example(rows=[TIE, TIE[1:]], precision=13)
@example(rows=[[(A, NEARLY, NEARLY), (A, 1.0, 1.0)], [(B, TINY, TINY)]], precision=13)
def test_matches_enumeration_across_exponents(rows, precision):
    _check(rows, precision)


def test_the_last_bit_of_a_sum_can_decide():
    def option(units, phi, overlap):
        density = phi / len(units)
        return frozenset(units), density, overlap * density

    # The first combination has a sum of 111 plus half a unit in the last place plus a
    # tiny term. With this term, the sum is rounded up and ties with the largest one.
    # Without it, the sum is rounded to 111 and does not.
    for tail in (2.0**-241, 2.0**-250, math.ulp(0.0), 0.0):
        rows = [
            [option("bce", 4, 1), option("bcde", 4, 1)],
            [option("abd", 3, 1), option("ade", 3, 3)],
            [option("abd", 1, 3), option("bc", 1, 2)],
            [option("bde", 4, 1), option("abc", 4, 3)],
            [option("a", 3, 1), option("d", 3, 1)],
            [option("fghijklmnopq"[:i], 1, 1) for i in range(1, 13)],
            [(frozenset({i}), 271 / 3, 271 / 3) for i in range(3)],
            [(frozenset({i}), 223 * 2.0**-54, 223 * 2.0**-54) for i in range(3, 5)],
            [(frozenset({i}), tail, tail) for i in range(6, 8)],
        ]
        with IIT_4_CONFIG, config.override(precision=1):
            table, denominator = _composition._integers(rows)
            first = _composition._score(table, (0,) * 9) / denominator
            assert first == (math.nextafter(111.0, math.inf) if tail else 111.0)
            result = _composition.choose(rows)
        assert result.method == "exact"
        assert result.choice == (0, 0, 0, 0, 0 if tail else 1, 0, 0, 0, 0)


def test_many_distinctions_share_a_unit():
    # Only one distinction has a choice. With the shared unit, it is related to each
    # nonempty set of the others.
    fixed = [[(A, k / 1024, 0.0)] for k in range(1, 501)]
    free = [(B, 1 / 1024, 0.0), (A, 1 / 1024, 0.0)]
    with IIT_4_CONFIG:
        assert _search([*fixed, free]).choice == (0,) * 500 + (1,)
        assert _search([free, *fixed]).choice == (1,) + (0,) * 500


def test_interchangeable_distinctions():
    with IIT_4_CONFIG:
        # Either unit is best if all share it. The first distinction chooses which one.
        assert _search([TIE, TIE[::-1]] * 20).choice == (0, 1) * 20
        # Both readings give each set of distinctions the same φ, and only the second
        # adds a relation of each distinction with itself. With 63 distinctions, these
        # terms are too small to make a difference.
        row = [(frozenset(range(4)), 0.25, 0.0), (frozenset(range(2)), 0.5, 1.0)]
        assert _search([row] * 31).choice == (1,) * 31
        assert _search([row] * 63).choice == (0,) * 63


def test_sums_can_be_too_large_for_a_float():
    big = 1.4e308
    units = [frozenset({i}) for i in range(6)]
    with IIT_4_CONFIG:
        for overlap in (0.0, big):
            rows = [[(A, big, big), (B, big, big)], [(units[2], big, overlap)]]
            assert _search(rows).choice == (0, 0)
            assert _composition.choose(rows).choice == (0, 0)
        # The bound on the sums is too large as well.
        rows = [[(units[i], big, 0.0), (units[i + 1], big, 0.0)] for i in (0, 2, 4)]
        assert _search(rows, max_work=0).gap is None


def test_a_search_that_stops_reports_what_is_still_possible():
    rng = random.Random(11)
    rows = [
        [
            (frozenset(rng.sample(range(6), 3)), density, rng.randint(0, 3) * density)
            for density in rng.choices([0.5, 0.75, 1.0], k=3)
        ]
        for _ in range(8)
    ]
    with IIT_4_CONFIG:
        table, denominator = _composition._integers(rows)

        def score(result):
            return _composition._score(table, result.choice) / denominator

        exact = _search(rows)
        assert exact.gap is None
        assert exact.nodes > 10
        for limit in [*range(0, exact.work, exact.work // 40), exact.work - 1]:
            stopped = _search(rows, max_work=limit)
            assert stopped.method == "greedy"
            assert stopped.maximizers == []
            assert stopped.nodes < exact.nodes
            assert stopped.work <= limit
            assert score(stopped) <= score(exact) <= score(stopped) + stopped.gap
        assert _search(rows, max_work=exact.work) == exact


def test_searches_share_the_limit_of_a_request():
    rows = [TIE, TIE]
    with IIT_4_CONFIG:
        work = _search(rows).work
        with _work.using(_work.Budget({"Composition work units": 2 * work})):
            for _ in range(2):
                _search(rows)
            with pytest.raises(WorkLimitExceeded, match="Composition work units"):
                _search(rows)


@pytest.mark.slow
def test_ring_of_seven_units():
    # Choosing for one distinction after another gives relations with a sum of 7.17e13.
    with config.override(
        **presets.iit4_2026,
        precision=13,
        parallel=False,
        progress_bars=False,
        relation_computation="ANALYTICAL",
    ):
        system = pyphi.System(majority_ring_substrate(7, beta=0.3), (0,) * 7)
        result = system.ces()
        assert len(result.distinctions) == 113
        assert result.distinctions.resolution_method == "exact"
        assert result.sum_phi_relations == pytest.approx(91369120003055.25, rel=1e-13)
        assert result.relations.num_relations() == 8532208115782912
        assert result.relations.num_faces() == 632346122705408026479296992


@pytest.mark.slow
def test_ring_of_seven_units_with_inputs_from_one_side():
    # Each unit has inputs from the three units before it. Choosing for one distinction
    # after another gives a Φ of 3.69e23.
    with config.override(
        **presets.iit4_2026,
        precision=13,
        parallel=False,
        progress_bars=False,
        relation_computation="ANALYTICAL",
    ):
        tpm = majority_ring_substrate(7, beta=0.3).tpm
        sources = [(i - 2) % 7 for i in range(7)]
        sub = pyphi.Substrate.from_factors(
            [tpm.compact_factor(i) for i in sources],
            parents=[tpm.parents(i) for i in sources],
        )
        (whole,) = sub.complexes((0,) * 7)
        assert whole.unit_indices == tuple(range(7))
        assert whole.phi == pytest.approx(0.11157260510959462, abs=1e-13)
        assert whole.exclusion_margin > 0.03

        result = pyphi.System(sub, (0,) * 7).ces(sia=whole.sia)
        assert len(result.distinctions) == 113
        assert result.distinctions.resolution_method == "exact"
        assert result.big_phi == pytest.approx(4.558943778569905e23, rel=1e-13)
        # Fourteen combinations are equally good: seven rotations, each with two readings
        # of the whole. The first in order is chosen.
        full = next(d for d in result.distinctions if len(d.mechanism) == 7)
        assert full.cause.purview == (0, 1, 3, 5)
        assert full.effect.purview == (0, 2, 4, 5)
        assert result.relations.num_relations() == 58_064_737_729_964_591_086_845_362
        assert result.relations.num_faces() == 831_934_392_047_904_217_775_838_778_876


def test_equal_relation_strengths_can_have_different_faces():
    # Relabel both inputs and outputs. The same physical mechanism
    # still has two tied effects. Each is contained in its cause.
    off = np.array([[12, 12], [2, 2], [1, 6], [11, 6]]) / 16
    results = []
    with (
        IIT_4_CONFIG,
        config.override(
            precision=13,
            parallel=False,
            progress_bars=False,
            relation_computation="CONCRETE",
        ),
    ):
        for b, table in [(1, off), (0, off[[0, 2, 1, 3], ::-1])]:
            result = pyphi.Substrate(1 - table).ces((0, 0))
            assert result.distinctions.resolution_method == "equivalent"
            evidence = result.distinctions.composition
            assert evidence.status == "indeterminate"
            assert (
                result.distinctions.resolve_congruence(
                    result.sia.system_state
                ).composition
                == evidence
            )
            assert evidence.complete and evidence.distinct_witness
            assert evidence.options[0].mechanism == (b,)
            assert len(evidence.options[0].groups[0]) == 2
            for fmt in ("json", "msgpack"):
                data = pyphi.serialize.dumps(result, format=fmt)
                restored = pyphi.serialize.loads(data, format=fmt)
                assert restored.distinctions.composition == evidence
            tied = next(d for d in result.distinctions if d.mechanism == (b,))
            assert {r.purview for r in tied.effect.purview_ties} == {(0,), (1,)}
            assert result.relations.num_relations() == 7
            results.append(result)
        left, right = results
        assert left.big_phi == right.big_phi
        assert sorted(r.phi for r in left.relations) == sorted(
            r.phi for r in right.relations
        )
        assert {r.relations.num_faces() for r in results} == {41, 57}


def test_same_choice_below_and_above_the_enumeration_limit(monkeypatch):
    with config.override(
        **presets.iit4_2026, precision=13, progress_bars=False, parallel=False
    ):
        system = pyphi.System(majority_ring_substrate(4, beta=0.3), (0,) * 4)
        state = system.sia().system_state
        raw = system.all_distinctions()
        monkeypatch.setattr(_composition, "_MAX_COMBINATIONS", 1280)
        compared = raw.resolve_congruence(state)
        assert compared.resolution_method == "exhaustive"
        monkeypatch.setattr(_composition, "_MAX_COMBINATIONS", 1279)
        searched = raw.resolve_congruence(state)
        assert searched.resolution_method == "exact"
        assert searched == compared


def _repeated_and(noise, swap):
    """Four copies of AND(A,B) feed an OR gate Z. B also drives U."""
    order = (1, 0, *range(2, 8)) if swap else tuple(range(8))
    states = (np.arange(256)[:, None] >> np.arange(8)) % 2
    a, b, z, *copies, u = states[:, order].T
    update = np.stack(
        [z, z | u, np.maximum.reduce([a, b, *copies]), *([a & b] * 4), b], axis=1
    )
    tpm = np.where(update, 1 - noise, noise)[:, order]
    cm = np.array(
        [(tpm != tpm[np.arange(256) ^ (1 << i)]).any(axis=0) for i in range(8)]
    )
    return pyphi.Substrate(tpm, cm=cm)


@pytest.mark.parametrize(
    "noise,expected", [(0.0, 9794.691666666668), (0.01, 8605.91358081793)]
)
def test_relabeling_recovers_the_joint_maximum(noise, expected):
    # The deterministic circuit has 65,536 combinations. Choosing for one distinction
    # after another gives 6124.816666666667 in one order of the units. The noisy circuit
    # has 32,768 combinations.
    preset = IIT_4_CONFIG if noise == 0 else config.override(**presets.iit4_2026)
    with (
        preset,
        config.override(
            parallel=False,
            progress_bars=False,
            precision=13,
            relation_computation="ANALYTICAL",
        ),
    ):
        for swap in (False, True):
            result = pyphi.analyze(_repeated_and(noise, swap), (0,) * 8)
            assert result.distinctions.resolution_method == "exact"
            assert result.big_phi == pytest.approx(expected, rel=1e-13)
            # Every nonempty subset of the copies must choose B.
            copies = [d for d in result.distinctions if set(d.mechanism) <= {3, 4, 5, 6}]
            assert len(copies) == 15
            assert all(d.cause.purview == (int(not swap),) for d in copies)


def test_ring_with_ten_million_combinations():
    """Only 1,280 of the 10,077,696 combinations differ in what decides Φ.

    An independent search over integers found the same maximum, and so did a comparison
    of all combinations that differ.
    """
    with config.override(**presets.iit4_2026, progress_bars=False):
        system = pyphi.System(majority_ring_substrate(4, beta=0.3), (0,) * 4)
        relations = system.ces().relations
    assert float(relations.sum_phi()) == pytest.approx(40.76703905787193, rel=1e-12)
