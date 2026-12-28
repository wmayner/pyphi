"""Tests for bounded-memory streaming folds, selection accumulators, and cycle-free ties."""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import resolve_ties
from pyphi._selection import AcSiaSelectionFold
from pyphi._selection import ExactSelectionFold
from pyphi._selection import ReplaySpec
from pyphi._selection import TolerantSelectionFold
from pyphi._selection import iit3_system_partition_fold
from pyphi._selection import purview_selection_fold
from pyphi._selection import state_selection_fold
from pyphi.campaign.merge import _pin_key
from pyphi.campaign.runner import _build_stride_summary
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.formalism import iit4
from pyphi.formalism import queries
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _partition_scores as scores
from pyphi.models import IIT3SystemIrreducibilityAnalysis
from pyphi.models import NullCut
from pyphi.models import RepertoireIrreducibilityAnalysis
from pyphi.models.explanation import runner_up_from_candidates
from pyphi.models.explanation import sia_runner_up_key
from pyphi.parallel import Fold
from pyphi.partition import mechanism_partitions
from test.hypothesis_utils import example_budget

# ---------------------------------------------------------------------------
# Picklable test doubles and helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakePartition:
    key: bytes

    def lex_key(self) -> bytes:
        return self.key


@dataclass(frozen=True)
class _FakeCand:
    phi: float
    normalized_phi: float | None
    signed_normalized_phi: float | None
    partition: _FakePartition
    purview: tuple[int, ...] = (0,)
    alpha: float = 0.0
    size: int = 1


# ---------------------------------------------------------------------------
# 1. Cycle-free untied RIA / SIA
# ---------------------------------------------------------------------------


def test_untied_ria_has_no_reference_cycle() -> None:
    """An untied RIA is reclaimed immediately by refcounting without gc.collect()."""
    gc.collect()
    gc.disable()
    try:
        ria = RepertoireIrreducibilityAnalysis(
            signed_phi=0.5,
            direction=Direction.CAUSE,
            mechanism=(0,),
            purview=(0,),
            partition=None,
            repertoire=np.array([0.5, 0.5]),
            partitioned_repertoire=np.array([0.5, 0.5]),
        )
        assert ria.partition_ties == (ria,)
        assert ria.state_ties == (ria,)
        assert ria.num_partition_ties == 0
        assert ria.num_state_ties == 0
        ria.set_partition_ties((ria,))
        ria.set_state_ties((ria,))
        assert ria._partition_ties is None
        assert ria._state_ties is None
        ref = weakref.ref(ria)
        del ria
        assert ref() is None, "untied RIA leaked a reference cycle"
    finally:
        gc.enable()


def test_untied_sias_have_no_reference_cycle() -> None:
    """Untied IIT 4.0 and IIT 3.0 SIAs are reclaimed immediately without gc.collect()."""
    gc.collect()
    gc.disable()
    try:
        s3 = IIT3SystemIrreducibilityAnalysis(phi=0.25)
        assert s3.ties == [s3]
        assert getattr(s3, "_ties", ()) == ()
        s3.set_ties([s3])
        assert s3._ties == ()
        ref3 = weakref.ref(s3)
        del s3
        assert ref3() is None, "untied IIT 3.0 SIA leaked a reference cycle"

        s4 = iit4.SystemIrreducibilityAnalysis(phi=0.25, partition=NullCut((0,)))
        assert s4.ties == [s4]
        assert getattr(s4, "_ties", ()) == ()
        s4.set_ties([s4])
        assert s4._ties == ()
        ref4 = weakref.ref(s4)
        del s4
        assert ref4() is None, "untied IIT 4.0 SIA leaked a reference cycle"
    finally:
        gc.enable()


# ---------------------------------------------------------------------------
# 3. Exact & Tolerant SelectionFold parity vs full-list reference
# ---------------------------------------------------------------------------


def _run_chunked_fold(fold: Fold[Any, Any, Any], items: list[Any], chunk_size: int):
    """Simulate parallel worker chunk reduction followed by parent merge."""
    worker_fold = fold.worker_fold()
    parent = fold.create()
    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        if worker_fold is not None:
            wacc = worker_fold.create()
            for offset, item in enumerate(chunk):
                wacc.add(item, start + offset)
            parent.merge(wacc.summary())
        else:
            for offset, item in enumerate(chunk):
                parent.add(item, start + offset)
    return parent.finish(complete=True, evaluated=len(items))


_exact_cand_st = st.builds(
    _FakeCand,
    phi=st.sampled_from(
        [0.0, 0.0, 1e-14, 0.1, 0.1 + 5e-16, 0.1 + 1e-15, 0.1 + 2e-15, 0.25, 0.5]
    ),
    normalized_phi=st.sampled_from(
        [0.0, 0.0, 1e-14, 0.05, 0.05 + 2e-16, 0.05 + 1e-15, 0.125, 0.25]
    ),
    signed_normalized_phi=st.sampled_from(
        [-0.2, -0.2 + 1e-15, -0.05, 0.0, 0.05, 0.125, None]
    ),
    partition=st.sampled_from([_FakePartition(bytes([i])) for i in range(8)]),
    purview=st.sampled_from([(0,), (1,), (0, 1), (0, 1, 2)]),
)


@settings(max_examples=example_budget(80), deadline=None)
@given(
    items=st.lists(_exact_cand_st, min_size=1, max_size=25),
    strategy=st.sampled_from(
        [
            ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"),
            ("NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"),
            ("PHI",),
            ("NORMALIZED_PHI",),
            ("NONE",),
            ("NONE", "NORMALIZED_PHI"),
            ("PHI", "PARTITION_LEX"),
        ]
    ),
    chunk_size=st.integers(min_value=1, max_value=7),
)
def test_exact_selection_fold_matches_reference(
    items: list[_FakeCand],
    strategy: tuple[str, ...],
    chunk_size: int,
) -> None:
    """ExactSelectionFold matches full-list resolve_ties, margin, and runner_up."""
    with config.override(**presets.iit4_2026):
        strat_arg: Any = "NONE" if strategy == ("NONE",) else list(strategy)
        ref_ties = tuple(
            resolve_ties.resolve(items, strat_arg, operation=min, exact_partition=True)
        )
        ref_winner = ref_ties[0]
        others = [c for c in items if c is not ref_winner]
        ref_margin: float | None = None
        if (
            others
            and ref_winner.normalized_phi is not None
            and all(c.normalized_phi is not None for c in others)
        ):
            min_other = min(float(c.normalized_phi) for c in others)
            w = float(ref_winner.normalized_phi)
            ref_margin = (
                0.0
                if (min_other <= w or scores.float_ties_minimum(min_other, w))
                else min_other - w
            )
        rkey, rnorm = sia_runner_up_key(strategy)
        ref_ru = runner_up_from_candidates(
            items, float(rkey(ref_winner)), key=rkey, normalized=rnorm
        )

        fold = ExactSelectionFold(strategy, track_margin=True, track_runner_up=True)
        seq_res = fold(items)
        chunk_res = _run_chunked_fold(fold, items, chunk_size)

        for res in (seq_res, chunk_res):
            assert res.ties == ref_ties
            assert res.margin == ref_margin
            assert res.runner_up == ref_ru


def test_exact_selection_fold_replay_decimal_ties_and_runner_up() -> None:
    """Chunked Replay fold preserves relative ties, zero margin, and runner-up."""
    from pyphi.partition import system_partitions

    # 2-unit 0.3/0.7 copy at (1, 0): all 6 cuts tie within REL_TIE_TOL.
    q = 0.3
    tpm2 = np.array([[q, q], [q, 1 - q], [1 - q, q], [1 - q, 1 - q]])
    # 3-unit decimal network with u0/u1 opposite-polarity symmetry at (1, 0, 0):
    # three cuts tie within ~1.6e-17 (inside REL_TIE_TOL) at the positive
    # minimum, while the next distinct cut gives a genuine positive runner-up.
    tpm3 = np.empty((8, 3))
    for s in range(8):
        b0, b1, b2 = s & 1, (s >> 1) & 1, (s >> 2) & 1
        tpm3[s, 0] = 1 - q if (b1 ^ b2) else q
        tpm3[s, 1] = q if (b0 ^ b2) else 1 - q
        tpm3[s, 2] = 0.9 if (b0 ^ b1) else 0.1

    with config.override(**presets.iit4_2023, progress_bars=False, parallel=False):
        for tpm, state, expect_runner_up in (
            (tpm2, (1, 0), False),
            (tpm3, (1, 0, 0), True),
        ):
            system = System(Substrate(tpm), state)
            ref = system.sia()
            state_pair = {
                Direction.CAUSE: ref.system_state.cause.state,
                Direction.EFFECT: ref.system_state.effect.state,
            }
            replay = scores.Replay(system, state_pair)
            replay_spec = ReplaySpec(system=system, states=state_pair)
            cuts = list(system_partitions(system.unit_indices, system.unit_labels))
            _, pairs = iit4.sia_stride_search(system, cuts, return_candidates=True)
            target_pair = (
                ref.system_state.cause.state,
                ref.system_state.effect.state,
            )
            cands = next(cs for pair, _, cs in pairs if pair == target_pair)
            strategy = tuple(config.formalism.iit.sia_tie_resolution)
            fold_live = ExactSelectionFold(
                strategy,
                replay=replay,
                track_margin=True,
                track_runner_up=True,
            )
            assert fold_live.combine_in_worker is False
            fold_spec = ExactSelectionFold(
                strategy,
                replay_spec=replay_spec,
                track_margin=True,
                track_runner_up=True,
            )
            assert fold_spec.combine_in_worker is True
            for fold in (fold_live, fold_spec):
                for ordered in (cands, list(reversed(cands))):
                    for chunk_size in (1, 2, 5):
                        res = _run_chunked_fold(fold, ordered, chunk_size)
                        assert res.ties[0].partition == ref.partition
                        assert res.ties[0].phi == ref.phi
                        assert res.margin == ref.partition_margin
                        assert res.runner_up == ref.runner_up
            if not expect_runner_up:
                assert ref.partition.num_connections_cut() == 2
                assert ref.partition_margin == 0.0
                assert ref.runner_up is None
            else:
                assert ref.phi > 0.0
                assert ref.partition_margin == 0.0
                assert ref.runner_up is not None
                assert ref.runner_up.gap > 0.0


_tolerant_cand_st = st.builds(
    _FakeCand,
    phi=st.sampled_from(
        [-0.2, -1e-7, 0.0, 1e-8, 1e-7, 1e-6, 0.1, 0.1 + 1e-8, 0.1 + 1e-5, 0.3]
    ),
    normalized_phi=st.sampled_from([0.0, 1e-8, 0.05, 0.05 + 1e-8, 0.15]),
    signed_normalized_phi=st.none(),
    partition=st.sampled_from([_FakePartition(bytes([i])) for i in range(6)]),
    purview=st.sampled_from([(0,), (1,), (0, 1), (0, 1, 2)]),
)


@settings(max_examples=example_budget(80), deadline=None)
@given(
    items=st.lists(_tolerant_cand_st, min_size=1, max_size=25),
    maximize=st.booleans(),
    strategy=st.sampled_from(
        [
            ("PHI",),
            ("PHI", "PURVIEW_SIZE"),
            ("NORMALIZED_PHI", "NEGATIVE_PHI"),
            ("PURVIEW_SIZE", "PHI"),
            ("NONE",),
        ]
    ),
    chunk_size=st.integers(min_value=1, max_value=7),
)
def test_tolerant_selection_fold_matches_reference(
    items: list[_FakeCand],
    maximize: bool,
    strategy: tuple[str, ...],
    chunk_size: int,
) -> None:
    """TolerantSelectionFold matches full-list resolve_ties and margins."""
    with config.override(**presets.iit4_2026):
        op = max if maximize else min
        strat_arg: Any = "NONE" if strategy == ("NONE",) else list(strategy)
        ref_ties = tuple(
            resolve_ties.resolve(items, strat_arg, operation=op, exact_partition=False)
        )
        ref_winner = ref_ties[0]
        others = [c for c in items if c is not ref_winner]
        margin_kind: Any = "phi" if maximize else "normalized_phi"
        ref_margin: float | None = None
        if others:
            if margin_kind == "phi":
                ref_margin = max(
                    0.0, float(ref_winner.phi) - max(float(c.phi) for c in others)
                )
            elif ref_winner.normalized_phi is not None and all(
                c.normalized_phi is not None for c in others
            ):
                ref_margin = max(
                    0.0,
                    min(float(c.normalized_phi) for c in others)
                    - float(ref_winner.normalized_phi),
                )

        fold = TolerantSelectionFold(
            strategy,
            maximize=maximize,
            margin_kind=margin_kind,
            positive_beats_zero=maximize,
            sort_by_index=True,
        )
        seq_res = fold(items)
        chunk_res = _run_chunked_fold(fold, items, chunk_size)

        for res in (seq_res, chunk_res):
            assert res.ties == ref_ties
            assert res.margin == ref_margin


@settings(max_examples=example_budget(80), deadline=None)
@given(
    items=st.lists(_tolerant_cand_st, min_size=1, max_size=25),
    chunk_size=st.integers(min_value=1, max_value=7),
)
def test_iit3_system_partition_fold_matches_reference(
    items: list[_FakeCand],
    chunk_size: int,
) -> None:
    """IIT 3.0 ``|Φ|`` selection fold matches ``resolve_ties.iit3_sias`` and runner-up."""
    with config.override(**presets.iit3):
        strategy = tuple(config.formalism.iit.sia_tie_resolution)
        ref_ties = tuple(resolve_ties.iit3_sias(items, strategy=list(strategy)))
        ref_winner = ref_ties[0]
        ref_ru = runner_up_from_candidates(
            items,
            abs(float(ref_winner.phi)),
            key=lambda c: abs(float(c.phi)),
            normalized=False,
        )
        fold = iit3_system_partition_fold(strategy=strategy)
        seq_res = fold(items)
        chunk_res = _run_chunked_fold(fold, items, chunk_size)
        for res in (seq_res, chunk_res):
            assert res.ties == ref_ties
            assert res.runner_up == ref_ru


def test_purview_fold_out_of_order_matches_canonical_index() -> None:
    """Out-of-order purview arrivals still resolve ties in canonical index order."""
    with config.override(**presets.iit4_2026):
        cands = [
            _FakeCand(0.25, 0.25, None, _FakePartition(b"a"), purview=(0,)),
            _FakeCand(0.25, 0.25, None, _FakePartition(b"b"), purview=(1,)),
            _FakeCand(0.10, 0.10, None, _FakePartition(b"c"), purview=(0, 1)),
        ]
        fold = purview_selection_fold(
            strategy=("PHI",), positive_beats_zero=True, sort_by_index=True
        )
        acc = fold.create()
        for idx, cand in reversed(list(enumerate(cands))):
            acc.add(cand, idx)
        res = acc.finish(complete=True, evaluated=len(cands))
        assert res.ties == (cands[0], cands[1])
        assert res.margin == 0.0


def test_state_fold_prunes_dominated_states_before_final_selection() -> None:
    with config.override(**presets.iit4_2026):
        acc = state_selection_fold(strategy=("PHI",)).create()
        for i, phi in enumerate((0.25, 0.5, 0.125, 0.5)):
            acc.add(_FakeCand(phi, phi, None, _FakePartition(bytes([i]))), i)
        assert [i for i, _ in acc.indexed_survivors()] == [1, 3]


def test_state_fold_positive_beats_zero_within_tolerance() -> None:
    """Under IIT 4.0, tiny positive φ beats exact 0 even within ``numerics.eq``."""
    with config.override(**presets.iit4_2026):
        zero = _FakeCand(0.0, 0.0, None, _FakePartition(b"a"))
        tiny = _FakeCand(1e-9, 1e-9, None, _FakePartition(b"b"))
        fold = state_selection_fold(strategy=("PHI",), positive_beats_zero=True)
        for order in ([zero, tiny], [tiny, zero]):
            res = fold(order)
            assert res.ties == (tiny,)


def test_ac_alpha_ties_prunes_staircase_and_fold_matches_reference() -> None:
    """Slow monotonic α drift prunes stale contenders while matching full-list AC tie."""
    with config.override(precision=6):
        # Monotonic descending staircase of steps 5e-7 (< 1e-6 tolerance).
        cands = [
            _FakeCand(
                phi=0.0,
                normalized_phi=None,
                signed_normalized_phi=None,
                partition=_FakePartition(bytes([i])),
                alpha=1.0 - i * 5e-7,
            )
            for i in range(40)
        ]
        ref = resolve_ties._resolve_ac_search(cands, resolve_ties.resolve_ac_sia_tie)
        fold = AcSiaSelectionFold()
        seq = fold(cands)
        chunked = _run_chunked_fold(fold, cands, chunk_size=5)
        assert ref is not None and seq is not None and chunked is not None
        assert seq.resolved == ref.resolved
        assert seq.tied_set == ref.tied_set
        assert chunked.resolved == ref.resolved
        assert chunked.tied_set == ref.tied_set
        # Verify incremental pruning kept contenders small during the staircase.
        acc = fold.create()
        max_contenders = 0
        for i, c in enumerate(cands):
            acc.add(c, i)
            max_contenders = max(max_contenders, len(acc._contenders))
        assert max_contenders <= 4


# ---------------------------------------------------------------------------
# 4. StrideSummaryFold parity with full-list summarize_stride
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shortcircuit_sia", [False, True])
def test_stride_summary_fold_matches_full_list_summary(
    shortcircuit_sia: bool,
) -> None:
    """Streaming stride summaries match full-list ``summarize_stride`` bit-for-bit."""
    rng = np.random.default_rng(123)
    tpm = rng.uniform(0.05, 0.95, size=(8, 3))
    sys = System(Substrate(tpm), (0, 0, 0))
    with config.override(
        **presets.iit4_2026,
        shortcircuit_sia=shortcircuit_sia,
        progress_bars=False,
    ):
        parts = list(mechanism_partitions((0, 1, 2), (0, 1, 2)))
        indices = list(range(len(parts)))
        pin = queries.find_mip(
            sys, Direction.CAUSE, (0, 1, 2), (0, 1, 2)
        ).specified_state

        win_full, eval_idx, cands = queries.evaluate_mechanism_partition_stride(
            sys, Direction.CAUSE, (0, 1, 2), (0, 1, 2), parts, indices, state=pin
        )
        part_index_map = dict(zip(parts, indices, strict=True))
        sum_full = _build_stride_summary(
            win_full,
            win_full.partition_ties,
            (0, 1),
            len(parts),
            part_index_map,
            eval_idx,
            cands,
            config.formalism.iit.mip_tie_resolution,
            scheme=config.formalism.iit.mechanism_partition_scheme,
            pin_key=_pin_key(win_full),
        )
        win_stream, sum_stream = queries.evaluate_mechanism_partition_stride_summary(
            sys,
            Direction.CAUSE,
            (0, 1, 2),
            (0, 1, 2),
            parts,
            indices,
            scheme=config.formalism.iit.mechanism_partition_scheme,
            stride=(0, 1),
            state=pin,
        )
        assert win_stream == win_full
        assert win_stream.partition_margin == win_full.partition_margin
        assert sum_stream.tie_indices == sum_full.tie_indices
        assert sum_stream.evaluated_count == sum_full.evaluated_count
        assert sum_stream.min_scores == sum_full.min_scores
        assert sum_stream.stop_index == sum_full.stop_index
        assert [i for i, _ in sum_stream.extra_candidates] == [
            i for i, _ in sum_full.extra_candidates
        ]


def test_custom_tie_strategy_disables_worker_combine_and_matches_reference() -> None:
    """User-registered custom strategies fold cleanly on parent without worker combine."""
    name = "_TEST_CUSTOM_BOUNDED_FOLD_KEY"
    resolve_ties.phi_object_tie_resolution_strategies.register(name)(
        lambda m: (round(float(m.phi), 3), m.partition.lex_key())
    )
    try:
        items = [
            _FakeCand(0.2001, 0.1, None, _FakePartition(b"b")),
            _FakeCand(0.2002, 0.1, None, _FakePartition(b"a")),
            _FakeCand(0.3000, 0.2, None, _FakePartition(b"c")),
        ]
        exact_fold = ExactSelectionFold((name,))
        assert exact_fold.combine_in_worker is False
        assert exact_fold.worker_fold() is None
        res_exact = exact_fold(items)
        ref_exact = tuple(
            resolve_ties.resolve(items, [name], operation=min, exact_partition=True)
        )
        assert res_exact.ties == ref_exact

        tol_fold = TolerantSelectionFold((name,), maximize=False)
        assert tol_fold.combine_in_worker is False
        assert tol_fold.worker_fold() is None
        res_tol = tol_fold(items)
        ref_tol = tuple(
            resolve_ties.resolve(items, [name], operation=min, exact_partition=False)
        )
        assert res_tol.ties == ref_tol
    finally:
        resolve_ties.phi_object_tie_resolution_strategies.store.pop(name, None)


@pytest.mark.parametrize("shortcircuit_sia", [False, True])
def test_sia_stride_summary_fold_matches_full_list_summary(
    shortcircuit_sia: bool,
) -> None:
    """Streaming system-level SIA stride summaries match full-list summaries."""
    from pyphi.campaign.shards import enumerate_system_partition_stride

    rng = np.random.default_rng(99)
    sys = System(Substrate(rng.uniform(0.05, 0.95, size=(8, 3))), (0, 0, 0))
    with config.override(
        **presets.iit4_2026,
        shortcircuit_sia=shortcircuit_sia,
        progress_bars=False,
    ):
        scheme = config.formalism.iit.system_partition_scheme
        parts, indices = enumerate_system_partition_stride(sys, scheme, 0, 1)
        kind_raw, raw_entries = iit4.sia_stride_search(
            sys, parts, return_candidates=True
        )
        kind_stream, stream_entries = iit4.sia_stride_search(
            sys,
            parts,
            stride_summary_spec={
                "indices": indices,
                "stride": (0, 1),
                "partition_count": len(parts),
                "scheme": scheme,
            },
        )
        assert kind_raw == "pairs" and kind_stream == "pairs"
        part_index_map = dict(zip(parts, indices, strict=True))
        assert len(raw_entries) == len(stream_entries)
        for (pair_key, win_raw, cands), (
            pair_key_s,
            win_s,
            sum_s,
        ) in zip(raw_entries, stream_entries, strict=True):
            assert pair_key_s == pair_key
            assert win_s == win_raw
            assert win_s.partition_margin == win_raw.partition_margin
            assert win_s.runner_up == win_raw.runner_up
            eval_idx = [part_index_map[c.partition] for c in cands]
            sum_full = _build_stride_summary(
                win_raw,
                win_raw.ties,
                (0, 1),
                len(parts),
                part_index_map,
                eval_idx,
                cands,
                config.formalism.iit.sia_tie_resolution,
                scheme=scheme,
                pair_key=pair_key,
                system_level=True,
            )
            assert sum_s.tie_indices == sum_full.tie_indices
            assert sum_s.evaluated_count == sum_full.evaluated_count
            assert sum_s.min_scores == sum_full.min_scores
            assert sum_s.stop_index == sum_full.stop_index
            assert sum_s.runner_candidates == sum_full.runner_candidates
            assert [i for i, _ in sum_s.extra_candidates] == [
                i for i, _ in sum_full.extra_candidates
            ]


# ---------------------------------------------------------------------------
# 5. End-to-end bounded memory regression tests on exact fallbacks
# ---------------------------------------------------------------------------


def test_mechanism_exact_fallback_memory_stays_bounded() -> None:
    """Mechanism fallback memory stays flat across ~9x more partitions."""
    rng = np.random.default_rng(42)
    tpm = rng.uniform(0.05, 0.95, size=(2**5, 5))
    sys = System(Substrate(tpm), (0,) * 5)

    with (
        config.override(
            **presets.iit4_2026,
            cache_repertoires=False,
            parallel=False,
            progress_bars=False,
            shortcircuit_sia=False,
        ),
        _kernels.disabled(),
    ):
        # Warm up one-time imports and caches.
        queries.find_mip(sys, Direction.CAUSE, (0, 1, 2), (0, 1, 2))

        peaks: list[int] = []
        retained: list[int] = []
        results = []
        for purview in ((0, 1, 2, 3), (0, 1, 2, 3, 4)):
            gc.collect()
            tracemalloc.start()
            ria = queries.find_mip(sys, Direction.CAUSE, (0, 1, 2, 3), purview)
            _, peak = tracemalloc.get_traced_memory()
            results.append((ria.phi, ria.partition_margin, ria.num_partition_ties))
            del ria
            gc.collect()
            cur_after, _ = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peaks.append(peak)
            retained.append(cur_after)

        # 4x5 has ~8.7x as many partitions as 4x4 (9,195 vs 1,055), yet peak
        # memory stays nearly identical and post-sweep retained memory is tiny.
        assert peaks[1] < peaks[0] * 1.5 + 256 * 1024
        assert retained[1] < 256 * 1024

        # Verify parallel thread fallback matches sequential exact values.
        with config.override(
            parallel=True,
            parallel_mechanism_partition_evaluation={"parallel": True},
            parallel_backend="thread",
            parallel_workers=2,
        ):
            ria_par = queries.find_mip(sys, Direction.CAUSE, (0, 1, 2, 3), (0, 1, 2, 3))
        assert (
            ria_par.phi,
            ria_par.partition_margin,
            ria_par.num_partition_ties,
        ) == results[0]


def test_system_exact_fallback_memory_stays_bounded() -> None:
    """System SIA exact fallback stays bounded across n=4 -> n=5."""
    rng = np.random.default_rng(7)
    s3 = System(Substrate(rng.uniform(0.05, 0.95, size=(8, 3))), (0, 0, 0))
    s4 = System(Substrate(rng.uniform(0.05, 0.95, size=(16, 4))), (0, 0, 0, 0))
    s5 = System(Substrate(rng.uniform(0.05, 0.95, size=(32, 5))), (0, 0, 0, 0, 0))

    with (
        config.override(
            **presets.iit4_2026,
            cache_repertoires=False,
            parallel=False,
            progress_bars=False,
            shortcircuit_sia=False,
        ),
        _kernels.disabled(),
    ):
        s3.sia()
        gc.collect()
        tracemalloc.start()
        res5 = s5.sia()
        _, peak5 = tracemalloc.get_traced_memory()
        sig5 = (res5.phi, res5.partition_margin, res5.runner_up)
        del res5
        gc.collect()
        after5, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert peak5 < 4 * 1024 * 1024
        assert after5 < 256 * 1024

        # Confirm exact parity with parallel thread fallback and n=4 warm run.
        _ = s4.sia()
        with config.override(
            parallel=True,
            parallel_partition_evaluation={"parallel": True},
            parallel_backend="thread",
            parallel_workers=2,
        ):
            res5_par = s5.sia()
        assert (res5_par.phi, res5_par.partition_margin, res5_par.runner_up) == sig5
