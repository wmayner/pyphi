"""Ties in α and 𝒜: which analyses tie, and which of them is used."""

from itertools import permutations
from types import SimpleNamespace

import pytest

import pyphi
from pyphi import actual
from pyphi import numerics
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.examples import actual_causation_substrate
from pyphi.formalism.actual_causation import compute
from pyphi.formalism.actual_causation._ties import AlphaTies
from pyphi.models import AcSystemIrreducibilityAnalysis
from test.conftest import IIT_4_CONFIG

NOISE = 5.6e-16


class TestAlphaTies:
    @pytest.mark.parametrize(
        ("alphas", "smallest", "largest"),
        [
            ([], [], []),
            ([0.2], [0], [0]),
            ([0.5, 0.2, 0.2 + NOISE, 0.5 - NOISE], [1, 2], [0, 3]),
            # α keeps its sign: a negative value is smaller than a positive one that
            # is closer to zero, and values of opposite sign do not tie.
            ([0.1, -0.3], [1], [0]),
            ([0.2, -0.2, 0.0], [1], [0]),
            ([-0.2, 0.1, -0.2 + NOISE], [0, 2], [1]),
            # With allow_neg, α can be infinite.
            ([float("inf"), 0.2, float("-inf"), float("inf")], [2], [0, 3]),
        ],
    )
    def test_values_that_tie(self, alphas, smallest, largest):
        analyses = [SimpleNamespace(alpha=alpha) for alpha in alphas]
        assert AlphaTies()(analyses) == tuple(analyses[i] for i in smallest)
        assert AlphaTies(maximize=True)(analyses) == tuple(analyses[i] for i in largest)

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize("chunk_size", [1, 2, 3])
    def test_ties_are_measured_from_the_exact_extremum(self, sign, chunk_size):
        # Neighbors tie, but the first and the last differ by more than the
        # tolerance. The result must not depend on the order or on the chunks.
        step = 0.75e-13
        analyses = [SimpleNamespace(alpha=sign * (0.2 + i * step)) for i in range(3)]
        fold = AlphaTies(maximize=sign < 0)
        with pyphi.config.override(precision=13):
            for order in permutations(analyses):
                expected = tuple(a for a in order if a is not analyses[2])
                assert fold(order) == expected
                main = fold.create()
                for start in range(0, len(order), chunk_size):
                    worker = fold.create()
                    for item in order[start : start + chunk_size]:
                        worker.add(item)
                    main.merge(worker.summary())
                assert main.finish(complete=True, evaluated=3) == expected

    def test_values_that_no_longer_tie_are_dropped_at_once(self):
        ties = AlphaTies().create()
        with pyphi.config.override(precision=6):
            for i in range(40):
                ties.add(SimpleNamespace(alpha=1.0 - i * 5e-7))
                assert len(ties.summary()) <= 4


def _or_and_transition():
    substrate = actual_causation_substrate()
    return pyphi.actual.Transition(substrate, (1, 0), (1, 0), (0, 1), (0, 1))


def _sia_with_alphas(monkeypatch, make_alphas):
    """Run the real ``_sia`` with per-partition α values injected.

    ``make_alphas(n_cuts)`` returns the α assigned to each evaluated
    partition, in evaluation order.
    """
    with pyphi.config.override(presets.iit3):
        transition = _or_and_transition()
        cuts = list(compute._get_partitions(transition, Direction.BIDIRECTIONAL))
        alphas = make_alphas(len(cuts))
        assert len(alphas) == len(cuts)
        it = iter(alphas)

        def fake_evaluate(partition, **kwargs):
            return AcSystemIrreducibilityAnalysis(
                alpha=next(it),
                partition=partition,
                size=len(transition),
                cause_indices=transition.cause_indices,
                effect_indices=transition.effect_indices,
            )

        monkeypatch.setattr(compute, "_evaluate_partition", fake_evaluate)
        return compute._sia(transition, Direction.BIDIRECTIONAL), alphas


class TestSiaTiesAreAlphaCluster:
    def test_unique_minimum_yields_singleton_ties(self, monkeypatch):
        sia, _ = _sia_with_alphas(
            monkeypatch, lambda n: [0.2] + [0.3 + 0.1 * i for i in range(n - 1)]
        )
        assert sia.alpha == 0.2
        # No false tie: every non-winning candidate had a distinct α.
        assert sia.ties == (sia,)

    def test_tied_minimum_yields_exact_alpha_cluster(self, monkeypatch):
        sia, alphas = _sia_with_alphas(
            monkeypatch,
            lambda n: [0.2, 0.2 + NOISE] + [0.9 + 0.1 * i for i in range(n - 2)],
        )
        assert len(alphas) > 2  # cluster must be a strict subset of candidates
        assert len(sia.ties) == 2
        assert sorted(t.alpha for t in sia.ties) == [0.2, 0.2 + NOISE]
        assert sia in sia.ties


class _StubAlphaMeasure:
    """DistributionMeasure stub yielding preset α values per partition."""

    name = "stub"
    asymmetric = True

    def __init__(self, alphas):
        self._it = iter(alphas)

    def __call__(self, p, q):  # noqa: ARG002
        return next(self._it)


def _find_mip_with_alphas(monkeypatch, make_alphas):
    """Run the real ``find_mip`` with per-partition α values injected."""
    with pyphi.config.override(presets.iit3):
        transition = _or_and_transition()
        mechanism = purview = (0, 1)
        partitions = compute._configured_partition_scheme()(
            mechanism, purview, transition.unit_labels
        )
        n = len(list(partitions))
        alphas = make_alphas(n)
        assert len(alphas) == n
        monkeypatch.setitem(compute.measures.store, "PMI", _StubAlphaMeasure(alphas))
        return transition.find_mip(Direction.CAUSE, mechanism, purview), alphas


class TestFindMipPartitionTies:
    def test_unique_minimum_ties_only_with_itself(self, monkeypatch):
        ria, _ = _find_mip_with_alphas(
            monkeypatch, lambda n: [0.2] + [0.3 + 0.1 * i for i in range(n - 1)]
        )
        assert ria.alpha == 0.2
        assert ria.ties == ria.partition_ties == (ria,)

    def test_tied_minimum_yields_exact_alpha_cluster(self, monkeypatch):
        # The tied minimum is placed on the last two distinct cuts.
        ria, alphas = _find_mip_with_alphas(
            monkeypatch, lambda n: [0.9 + 0.1 * i for i in range(n - 2)] + [0.2, 0.2]
        )
        assert len(alphas) > 2  # cluster must be a strict subset of candidates
        assert len(ria.partition_ties) == 2
        assert all(t.alpha == 0.2 for t in ria.partition_ties)
        assert ria in ria.partition_ties


def test_nexus_ties_prefer_more_units_and_then_the_first_indices(monkeypatch):
    def analysis(alpha, *units):
        return AcSystemIrreducibilityAnalysis(
            alpha=alpha,
            partition=None,
            size=2 * len(units),
            cause_indices=units,
            effect_indices=units,
        )

    small, late, first = (
        analysis(0.3, 0),
        analysis(0.3, 1, 2),
        analysis(0.3 + NOISE, 0, 2),
    )
    other = analysis(0.2, 0, 1, 2)
    monkeypatch.setattr(
        actual, "_nexus_candidates", lambda *_args: iter([small, other, late, first])
    )
    nexus = actual.causal_nexus(actual_causation_substrate(), (1, 0), (1, 0))
    assert nexus is first
    assert {id(tied) for tied in nexus.nexus_ties} == {id(small), id(late), id(first)}


def _reducible_transition():
    """A transition with causal links and four partitions that make no difference."""
    substrate = pyphi.Substrate(
        [[0.75, 0.25], [0.25, 0.75], [0.875, 0.75], [0.5, 0.875]]
    )
    return actual.Transition(substrate, (0, 0), (1, 1), (0, 1), (0, 1))


class TestAcSiaEndToEnd:
    def test_zero_minimum_keeps_every_cut_regardless_of_enumeration(self, monkeypatch):
        t = _reducible_transition()
        with (
            IIT_4_CONFIG,
            pyphi.config.override(
                precision=13, parallel=False, shortcircuit_partitions=False
            ),
        ):
            cuts = list(compute._get_partitions(t, Direction.BIDIRECTIONAL))
            assert len(cuts) == 11
            intact = sum(link.alpha for link in actual.account(t))
            assert intact > 0
            minima = {
                c.lex_key()
                for c in cuts
                if numerics.eq(
                    intact,
                    sum(link.alpha for link in actual.account(t.apply_partition(c))),
                )
            }
            assert len(minima) == 4
            for ordered in (cuts, cuts[::-1]):
                monkeypatch.setattr(
                    compute, "_get_partitions", lambda *_args, order=ordered: iter(order)
                )
                result = actual.sia(t)
                assert result.alpha == 0
                assert result.ties is result.partition_ties
                assert {r.partition.lex_key() for r in result.partition_ties} == minima
                assert result.partition.lex_key() == min(minima)

    def test_the_search_stops_at_the_first_zero(self, monkeypatch):
        t = _reducible_transition()
        with IIT_4_CONFIG, pyphi.config.override(precision=13, parallel=False):
            cuts = list(compute._get_partitions(t, Direction.BIDIRECTIONAL))
            with pyphi.config.override(shortcircuit_partitions=False):
                minima = [tied.partition for tied in actual.sia(t).partition_ties]
            evaluate, evaluated = compute._evaluate_partition, []

            def recorded(partition, **kwargs):
                evaluated.append(partition)
                return evaluate(partition, **kwargs)

            monkeypatch.setattr(compute, "_evaluate_partition", recorded)
            for ordered in (cuts, cuts[::-1]):
                monkeypatch.setattr(
                    compute, "_get_partitions", lambda *_args, order=ordered: iter(order)
                )
                evaluated.clear()
                result = actual.sia(t)
                first = next(i for i, cut in enumerate(ordered) if cut in minima)
                assert evaluated == ordered[: first + 1]
                assert result.alpha == 0
                assert result.partition == ordered[first]
                assert result.partition_ties == (result,)

    @pytest.mark.parametrize("stops", [True, False])
    def test_worker_processes_find_the_same_ties(self, forced_dispatch, stops):
        t = _reducible_transition()
        with IIT_4_CONFIG, pyphi.config.override(shortcircuit_partitions=stops):
            with pyphi.config.override(parallel=False):
                expected = actual.sia(t)
            with forced_dispatch():
                result = actual.sia(t)
        assert result == expected
        assert len(expected.partition_ties) == (1 if stops else 4)
        assert [r.partition for r in result.partition_ties] == [
            r.partition for r in expected.partition_ties
        ]

    def test_sia_populates_ties(self):
        # The canonical OR-AND example; ties may or may not exist, but the
        # attribute must be populated and consistent.
        with pyphi.config.override(presets.iit3):
            sia = pyphi.actual.sia(_or_and_transition())
        assert isinstance(sia.ties, tuple)
        assert sia in sia.ties or sia.ties == (sia,)
        # Every recorded tie is at the winning α, within tolerance.
        assert all(numerics.eq(t.alpha, sia.alpha) for t in sia.ties)

    def test_causal_nexus_deterministic(self):
        substrate = actual_causation_substrate()
        with pyphi.config.override(presets.iit3):
            a = pyphi.actual.causal_nexus(substrate, (1, 0), (1, 0))
            b = pyphi.actual.causal_nexus(substrate, (1, 0), (1, 0))
        # The same transition (cause/effect index sets) must win both times.
        assert (a.cause_indices, a.effect_indices) == (
            b.cause_indices,
            b.effect_indices,
        )
        assert a.alpha == b.alpha
        assert a == b
        # Every recorded tie is at the winning α, within tolerance.
        assert all(numerics.eq(t.alpha, a.alpha) for t in a.ties)
