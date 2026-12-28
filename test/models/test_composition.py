"""Exact joint selection above the exhaustive reading limit."""

import itertools
import math
import random
import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

import pyphi
from pyphi import config
from pyphi.conf import presets
from pyphi.models import _composition
from pyphi.models import distinctions
from pyphi.warnings import PyPhiWarning
from test.conftest import IIT_4_CONFIG
from test.example_substrates import majority_ring_substrate
from test.hypothesis_utils import example_budget


def _enumerate(rows, tolerance):
    """Enumerate both readings and relations directly, including self-relations."""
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


@pytest.mark.parametrize("precision", [1, 13])
def test_matches_direct_enumeration(precision):
    rng = random.Random(3927)

    def option():
        atoms = frozenset(rng.sample(range(5), rng.randint(1, 4)))
        density = rng.choice([0.0, 2.5e-14, 0.1, 0.125, 1 / 3, 1.0])
        return atoms, density, rng.randint(0, len(atoms)) * density

    with IIT_4_CONFIG, config.override(precision=precision):
        for trial in range(48):
            rows = [
                list(dict.fromkeys(option() for _ in range(rng.randint(1, 3))))
                for _ in range(rng.randint(2, 5))
            ]
            if trial % 3 == 0:
                rows[-1] = rows[0][::-1]
            tied = _enumerate(rows, 10.0**-precision)
            assert _composition.maximizers(rows) == tied
            assert _composition.select(rows) == tied[0]
            table, denominator = _composition._integers(rows)
            search = _composition._Search(table)
            if search.terms:
                counts = _composition._CountSearch(search)
                assert counts.select(denominator) == tied[0]
            # Going through the rows once makes the best choice for each, given the
            # choices for the rows before it and the first options of those after it.
            choice, _ = _composition.one_at_a_time(rows)
            for i, row in enumerate(rows):
                fixed = [[r[j]] for r, j in zip(rows[:i], choice, strict=False)]
                fixed += [row, *([r[0]] for r in rows[i + 1 :])]
                assert _enumerate(fixed, 10.0**-precision)[0][i] == choice[i]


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


@settings(max_examples=example_budget(25), deadline=None)
@given(
    rows=st.lists(st.lists(_reading(), min_size=1, max_size=3), min_size=2, max_size=4),
    precision=st.integers(1, 15),
)
def test_joint_readings_match_enumeration_across_exponents(rows, precision):
    with IIT_4_CONFIG, config.override(precision=precision):
        tied = _enumerate(rows, 10.0**-precision)
        assert _composition.maximizers(rows) == tied
        assert _composition.select(rows) == tied[0]
        table, denominator = _composition._integers(rows)
        search = _composition._Search(table)
        if search.terms:
            assert _composition._CountSearch(search).select(denominator) == tied[0]


def test_full_budget_for_one_node(monkeypatch):
    # The two scores are 6.8 and 5.75. Neither option dominates on
    # density and support alone. Context settles the choice at the root.
    rows = [
        [(frozenset(range(4)), 0.75, 3.0)],
        [(frozenset(range(5)), 0.8, 0.8), (frozenset({3, 4}), 2.0, 2.0)],
    ]
    monkeypatch.setattr(_composition, "_MAX_NODES", 1)
    monkeypatch.setattr(_composition, "_MAX_WORK", 22)
    with IIT_4_CONFIG, config.override(precision=13):
        assert _composition.select(rows) == _enumerate(rows, 1e-13)[0] == (0, 0)


def _count_rows():
    def option(units, phi, overlap):
        density = phi / len(units)
        return frozenset(map(ord, units)), density, overlap * density

    # The sixth row has twelve nested supports disjoint from the rest.
    # Its first option wins on self-relations. Projecting that row
    # saves enough work to split counts after the row search stalls.
    return [
        [option("bce", 4, 1), option("bcde", 4, 1)],
        [option("abd", 3, 1), option("ade", 3, 3)],
        [option("abd", 1, 3), option("bc", 1, 2)],
        [option("bde", 4, 1), option("abc", 4, 3)],
        [option("a", 3, 1), option("d", 3, 1)],
        [option("fghijklmnopq"[:i], 1, 1) for i in range(1, 13)],
    ]


@pytest.mark.parametrize(("precision", "second"), [(1, 0), (13, 1)])
def test_counts_can_certify_a_choice_within_the_row_budget(
    monkeypatch, precision, second
):
    rows = _count_rows()
    monkeypatch.setattr(_composition, "_MAX_WORK", 6000)
    with IIT_4_CONFIG, config.override(precision=precision):
        expected = _enumerate(rows, 10.0**-precision)[0]
        assert expected == (1, second, 0, 0, 1, 0)
        assert _composition.select(rows) == expected
        # Nine row nodes and three count nodes settle the maximum.
        # The canonical choice still has to fit in the same budget.
        for limit, cap in (("_MAX_NODES", 12), ("_MAX_WORK", 2800)):
            with monkeypatch.context() as limited:
                limited.setattr(_composition, limit, cap)
                assert _composition.select(rows) is None


def test_counts_certify_the_first_tie_even_for_a_subnormal_term(monkeypatch):
    # Three disjoint self-terms place the first score just above the
    # midpoint between 111 and its successor. With the smallest term
    # discarded, rounding to even breaks its tie with the maximum.
    def native_score(rows, choice):
        by_atom = {}
        total = pyphi.combinatorics.ScaledSum()
        for row, index in zip(rows, choice, strict=True):
            atoms, density, self_phi = row[index]
            total.add([self_phi])
            for atom in atoms:
                by_atom.setdefault(atom, []).append(density)
        for densities in by_atom.values():
            pyphi.combinatorics.accumulate_minimum_among_subsets(total, densities)
        return pyphi.combinatorics.scaled_to_float(*total.result())

    first = (0,) * 9
    with IIT_4_CONFIG, config.override(precision=1):
        for tail in (2.0**-241, 2.0**-250, math.ulp(0.0), 0.0):
            rows = _count_rows() + [
                [(frozenset({3 * i + j}), v, v) for j in range(3 if i == 0 else 2)]
                for i, v in enumerate([271 / 3, 223 * 2.0**-54, tail])
            ]
            table, denominator = _composition._integers(rows)
            exact = _composition._score(table, first) / denominator
            maximum = native_score(rows, (1, 1, 0, 0, 1, 0, 0, 0, 0))
            assert native_score(rows, first) == exact
            if tail:
                assert exact == math.nextafter(111.0, math.inf)
                assert pyphi.numerics.eq(exact, maximum)
                with monkeypatch.context() as limited:
                    limited.setattr(_composition, "_MAX_WORK", 6000)
                    assert _composition.select(rows) == first
            else:
                # The zero input leaves a true halfway case.
                assert exact == 111.0
                assert not pyphi.numerics.eq(exact, maximum)
                # Exhaustive enumeration of all 4,608 choices moves to row 5.
                assert _composition.select(rows) == (0, 0, 0, 0, 1, 0, 0, 0, 0)


@pytest.mark.slow
def test_majority_ring_counts_certify_the_full_candidate():
    # Check the fixed candidate before Exclusion. Greedy selection on
    # this menu gives only 7.17e13 bits of relations.
    with (
        config.override(
            **presets.iit4_2026,
            precision=13,
            parallel=False,
            progress_bars=False,
            relation_computation="ANALYTICAL",
        ),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("error", ".*resolving greedily", PyPhiWarning)
        sub = majority_ring_substrate(7, beta=0.3)
        state = (0,) * 7
        pyphi.estimate_analysis(sub, state, compute="ces")
        system = pyphi.System(sub, state)
        result = system.ces(sia=system.sia())
        assert len(result.distinctions) == 113
        assert result.distinctions.resolution_method == "exact"
        assert result.sum_phi_relations == pytest.approx(91369120003055.25, rel=1e-13)
        assert result.relations.num_relations() == 8532208115782912
        assert result.relations.num_faces() == 632346122705408026479296992


@pytest.mark.slow
def test_shifted_majority_ring_certifies_the_selected_complex(monkeypatch):
    # Shift the outputs two places. Each unit receives from its three
    # predecessors. The whole wins Exclusion strictly. Greedy selection
    # then gives 3.69e23 instead of the maximum of 4.56e23.
    with (
        config.override(
            **presets.iit4_2026,
            precision=13,
            parallel=False,
            progress_bars=False,
            relation_computation="ANALYTICAL",
        ),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("error", ".*resolving greedily", PyPhiWarning)
        tpm = majority_ring_substrate(7, beta=0.3).tpm
        sources = [(i - 2) % 7 for i in range(7)]
        sub = pyphi.Substrate.from_factors(
            [tpm.compact_factor(i) for i in sources],
            parents=[tpm.parents(i) for i in sources],
        )
        state = (0,) * 7
        pyphi.estimate_analysis(sub, state, compute="ces")
        (whole,) = sub.complexes(state)
        assert whole.unit_indices == tuple(range(7))
        assert whole.phi == pytest.approx(0.11157260510959462, abs=1e-13)
        assert whole.exclusion_margin > 0.03

        system = pyphi.System(sub, state)
        raw = system.distinctions()
        result = system.ces(sia=whole.sia, distinctions=raw)
        assert len(result.distinctions) == 113
        assert result.distinctions.resolution_method == "exact"
        assert result.big_phi == pytest.approx(4.558943778569905e23, rel=1e-13)
        # Each relation count occurs with seven rotations and both
        # orientations of the full mechanism. Check the direction too.
        full = next(d for d in result.distinctions if len(d.mechanism) == 7)
        assert full.cause.purview == (0, 1, 3, 5)
        assert full.effect.purview == (0, 2, 4, 5)
        assert result.relations.num_relations() == 58_064_737_729_964_591_086_845_362
        assert result.relations.num_faces() == 831_934_392_047_904_217_775_838_778_876

        # Exhaust the shared budget after finding the maximum but before
        # proving which tied reading comes first. Do not silently accept
        # the incumbent as an exact answer.
        eligible = _composition._CountSearch._eligible

        def exhaust(counts, gap):
            counts.search.remaining = 0
            return eligible(counts, gap)

        monkeypatch.setattr(_composition._CountSearch, "_eligible", exhaust)
        with (
            config.override(allow_greedy_composition=True),
            pytest.warns(PyPhiWarning, match="resolving greedily"),
        ):
            fallback = system.ces(sia=whole.sia, distinctions=raw)
        assert fallback.distinctions.resolution_method == "greedy"
        exact = result.distinctions.composition
        evidence = fallback.distinctions.composition
        assert 0 < evidence.search_nodes < exact.search_nodes
        assert 0 < evidence.search_work < exact.search_work
        assert exact.gap_upper_bound is None
        gap = result.relations.sum_phi() - fallback.relations.sum_phi()
        assert gap > 0
        assert evidence.gap_upper_bound == math.nextafter(gap, math.inf)
        assert fallback.sia.phi == result.sia.phi
        assert fallback.big_phi == pytest.approx(3.686801013590745e23, rel=1e-13)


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


@pytest.mark.parametrize("size", [499, 500])
def test_many_fixed_readings_share_an_atom(size):
    # Only the last reading can move. Choosing a adds one positive
    # contribution for each nonempty subset of the fixed readings.
    # At 500 fixed readings a full rescan needs 501 * 500 comparisons.
    a, b = frozenset({0}), frozenset({1})
    fixed = [[(a, k / 1024, 0.0)] for k in range(1, size + 1)]
    free = [(b, 1 / 1024, 0.0), (a, 1 / 1024, 0.0)]
    with IIT_4_CONFIG, config.override(precision=13):
        assert _composition.select([*fixed, free]) == (0,) * size + (1,)
        assert _composition.select([free, *fixed]) == (1,) + (0,) * size


def test_fixed_hits_expire_after_their_own_threshold(monkeypatch):
    a = frozenset({0})
    table = [[(a, d, 0)] for d in [1, 1, 3]]
    table.append([(a, 2, 0), (a, 4, 0)])
    # Three fixed entries and two variable entries at four levels.
    monkeypatch.setattr(_composition, "_MAX_EXPANSION", 11)
    assert _composition._thresholds(table) == {
        (4, ()): 1,
        (2, ()): 1,
        (1, ((3, (1,)),)): 1,
        (0, ((3, (1,)),)): 1,
    }
    monkeypatch.setattr(_composition, "_MAX_EXPANSION", 10)
    with pytest.raises(_composition._Uncertified):
        _composition._thresholds(table)


def test_global_tolerance_can_split_identical_dominated_rows(monkeypatch):
    # Each earlier choice costs 0.8 epsilon. Either one can change, never
    # both. Reanchoring on a prefix or choosing both rows together fails.
    atoms = frozenset({0, 1})
    d = 8e-14
    row = [(atoms, d, 0.0), (atoms, d, d)]
    rows = [row, row]
    with IIT_4_CONFIG, config.override(precision=13):
        assert _enumerate(rows, 1e-13)[0] == (0, 1)
        assert _composition.select(rows) == (0, 1)
        # A proof of the maximum alone cannot certify the canonical choice.
        monkeypatch.setattr(_composition, "_MAX_NODES", 1)
        assert _composition.select(rows) is None


def test_identical_free_rows_in_opposite_option_orders(monkeypatch):
    # Either atom alone is optimal. The first row chooses which one.
    row = [(frozenset({i}), 1.0, 1.0) for i in range(2)]
    monkeypatch.setattr(_composition, "_MAX_NODES", 64)
    with IIT_4_CONFIG, config.override(precision=13):
        assert _composition.select([row, row[::-1]] * 20) == (0, 1) * 20


@pytest.mark.parametrize(("copies", "index"), [(31, 1), (63, 0)])
def test_common_union_uses_global_tolerance(monkeypatch, copies, index):
    # Both common choices maximize every nonself subset. Only the second
    # has self-relations. At 63 rows these terms vanish on rounding.
    row = [(frozenset(range(4)), 0.25, 0.0), (frozenset(range(2)), 0.5, 1.0)]
    monkeypatch.setattr(_composition, "_MAX_NODES", 0)
    with IIT_4_CONFIG, config.override(precision=13):
        assert _composition.select([row] * copies) == (index,) * copies


def test_member_bound_checks_both_adjacent_maxima():
    # The first option ties with 1.0 but not its immediate successor.
    # The latter bounds the score if the tiny term could overlap.
    a, b = frozenset({0}), frozenset({1})
    f = 1.0 - 901 * 2.0**-53
    t = math.nextafter(2.0**-54, math.inf)
    rows = [[(a, f, f), (a, 1.0, 1.0)], [(b, t, t)]]
    with IIT_4_CONFIG, config.override(precision=13):
        assert pyphi.numerics.eq(f + t, 1.0)
        assert not pyphi.numerics.eq(f + t, 1.0 + 2 * t)
        assert _composition._least_member(*_composition._integers(rows)) is None
        assert _composition.select(rows) == _enumerate(rows, 1e-13)[0] == (0, 0)


def test_member_bound_cannot_break_a_self_tie():
    a, b = frozenset({0}), frozenset({1})
    row = [(a, 1.0, 1.0), (b, 1.0, 1.0)]
    with IIT_4_CONFIG, config.override(precision=13):
        # Two maximizers. Choose the first, even if their unions differ.
        assert _composition.select([row, row]) == (0, 0)
        # The first assignment now misses the overlap. The self terms
        # alone cannot prove the canonical winner.
        rows = [row, [row[1]]]
        assert _composition._least_member(*_composition._integers(rows)) is None
        assert _composition.select(rows) == (1, 0)


def test_member_bound_may_overflow_with_finite_maximum():
    a, b, c = (frozenset({i}) for i in range(3))
    big = 1.4e308
    rows = [[(a, big, big), (b, big, big)], [(c, big, 0.0)]]
    with IIT_4_CONFIG:
        assert _composition._least_member(*_composition._integers(rows)) is None
        assert _composition.select(rows) == (0, 0)
        assert _composition.select([rows[0], [(c, big, big)]]) == (0, 0)


def test_wide_exponent_range_and_rounding_ambiguity():
    def single(i, value):
        return [(frozenset({i}), value, value)]

    with IIT_4_CONFIG:
        # The small term breaks a rounding tie in the second example.
        small = single(1, 2.0**-300)
        assert _composition.select([single(0, 1.0), small]) == (0, 0)
        assert _composition.select([single(0, 1.0), small, single(2, 2.0**-53)]) == (
            0,
            0,
            0,
        )
        assert _composition.select([single(0, 1e308), single(1, 1e308)]) == (0, 0)


def test_same_choice_below_and_above_the_enumeration_limit(monkeypatch):
    with config.override(
        **presets.iit4_2026, precision=13, progress_bars=False, parallel=False
    ):
        system = pyphi.System(majority_ring_substrate(4, beta=0.3), (0,) * 4)
        state = system.sia().system_state
        raw = system.distinctions()
        monkeypatch.setattr(distinctions, "_JOINT_READING_BOUND", 1280)
        compared = raw.resolve_congruence(state)
        assert compared.resolution_method == "exhaustive"
        monkeypatch.setattr(distinctions, "_JOINT_READING_BOUND", 1279)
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
    # The 2023 circuit has 65,536 combinations. A greedy pass gives
    # 6124.816666666667 in one order. The 2026 noisy variant has 32,768.
    preset = IIT_4_CONFIG if noise == 0 else config.override(**presets.iit4_2026)
    with (
        preset,
        config.override(
            parallel=False,
            progress_bars=False,
            precision=13,
            relation_computation="ANALYTICAL",
        ),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("error", ".*resolving greedily", PyPhiWarning)
        for swap in (False, True):
            result = pyphi.analyze(_repeated_and(noise, swap), (0,) * 8)
            assert result.distinctions.resolution_method == "exact"
            assert result.big_phi == pytest.approx(expected, rel=1e-13)
            # Every nonempty subset of the copies must choose B.
            copies = [d for d in result.distinctions if set(d.mechanism) <= {3, 4, 5, 6}]
            assert len(copies) == 15
            assert all(d.cause.purview == (int(not swap),) for d in copies)


def test_search_stats_bound_a_stopped_search_and_survive_overflow(monkeypatch):
    row = [(frozenset({0}), 1.0, 0.0), (frozenset({1}), 2.0, 0.0)]
    rows = [row, row[::-1]]
    with IIT_4_CONFIG:
        monkeypatch.setattr(_composition, "_MAX_NODES", 0)
        stats = _composition.SearchStats()
        assert _composition.select(rows, stats=stats) is None
        assert stats.nodes == 0
        assert stats.upper == 2.0
        assert stats.gap(0.0) >= 2.0
        assert stats.gap(2.0) == 0.0
        stats = _composition.SearchStats()
        stats.tighten(1 << 1026, 1)
        assert stats.gap(1.0) is None


def test_composition_work_budget_is_shared_across_searches():
    from pyphi import _work
    from pyphi.exceptions import WorkLimitExceeded

    budget = _work.Budget({"Composition work units": 4})
    with _work.using(budget):
        for _ in range(2):
            _composition._Search([[(frozenset(), 0, 0)]]).debit(2)
        with pytest.raises(WorkLimitExceeded, match="Composition work units"):
            _composition._Search([[(frozenset(), 0, 0)]]).debit(1)
    assert _work.current() is None
