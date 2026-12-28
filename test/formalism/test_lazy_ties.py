"""Tests for compact, ordered, lazily iterable partition_ties and zero-tie certification."""

from __future__ import annotations

import gc
import sys
import warnings
import weakref
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import combinatorics
from pyphi import config
from pyphi import estimate_analysis
from pyphi import relabel
from pyphi import serialize
from pyphi.conf import presets
from pyphi.formalism.iit4 import _dependence
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _mechanism_mip as mip
from pyphi.formalism.iit4 import _product_bounds as pb
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models._lazy_ties import AllJointPartitionsFamily
from pyphi.models._lazy_ties import ComponentPreservingFamily
from pyphi.models._lazy_ties import MappedMiceTieSequence
from pyphi.models._lazy_ties import PartitionTieSequence
from pyphi.models._lazy_ties import _PinnedKPartitionCodec
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import all_joint_partitions
from pyphi.warnings import MechanismFallbackWarning
from test.conftest import IIT_4_CONFIG


def _keeps_components(
    part: JointPartition,
    components: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
) -> bool:
    if len(part) == 2 and not part[0].purview and not part[1].mechanism:
        return False
    m_own = {u: idx for idx, p in enumerate(part) for u in p.mechanism}
    p_own = {v: idx for idx, p in enumerate(part) for v in p.purview}
    for mc, pc in components:
        slot = m_own[mc[0]]
        if any(m_own[u] != slot for u in mc) or any(p_own[v] != slot for v in pc):
            return False
    return True


def _driver_substrate(s: int, t: int) -> tuple[Substrate, tuple[int, ...]]:
    n = max(s, t)
    now = (0,) * n
    table = np.full((1 << n, n), 0.5)
    x = (np.arange(1 << n)[:, None] >> (np.arange(t)[None, :] % s)) & 1
    table[:, :t] = np.where(x, 0.625, 0.125)
    return Substrate(table), now


def _flat_substrate(n: int, p_on: float = 0.25) -> tuple[Substrate, tuple[int, ...]]:
    now = (0,) * n
    table = np.full((1 << n, n), p_on)
    return Substrate(table), now


# ---- 1. Pure combinatorial parity for PartitionFamily subclasses ----


@pytest.mark.parametrize(("m", "p"), [(1, 1), (1, 3), (2, 2), (3, 2), (3, 3), (4, 3)])
def test_all_joint_partitions_family_exact_order_and_codec(m: int, p: int) -> None:
    mech = tuple(range(10, 10 + 2 * m, 2))
    purv = tuple(range(1, 1 + 3 * p, 3))
    expected = list(all_joint_partitions(mech, purv))
    family = AllJointPartitionsFamily(mech, purv)

    assert family.size == len(expected) == len(family)
    assert list(family) == expected
    assert family[-1] == expected[-1]
    assert (
        list(family[1 : min(len(expected), 9) : 2])
        == expected[1 : min(len(expected), 9) : 2]
    )
    assert list(family[::-1][:5]) == expected[::-1][:5]

    for i, part in enumerate(expected):
        assert family[i] == part
        assert family.rank(part) == i
        assert family.index(part) == i
        assert part in family
        assert family.count(part) == 1
        assert family.contains_cut(part)

    # Reordered parts represent the same cut (contains_cut=True) but not the
    # exact canonical tuple when parts are reversed (for non-trivial partitions).
    if len(expected) > 1:
        sample = expected[-1]
        reordered = JointPartition(*reversed(sample.parts))
        assert family.contains_cut(reordered)
        assert reordered not in family


@pytest.mark.parametrize(
    ("mech", "purv", "components"),
    [
        # Effect-style: free mechanism units before, between, and after drivers.
        ((0, 1, 2, 3), (0, 1), (((0,), (0,)), ((1,), (1,)))),
        ((0, 1, 2, 3), (0, 1), (((2,), (0,)), ((3,), (1,)))),
        ((0, 1, 2, 3), (0, 1), (((0,), (0,)), ((2,), (1,)))),
        ((0, 1, 2, 3, 4), (0, 1, 2), (((0, 3), (0,)), ((1,), (1, 2)))),
        ((0, 1, 2, 3, 4), (0, 1, 2), (((1, 4), (1,)), ((2,), (0, 2)))),
        # Cause-style fast path (free purview units after all driver minima).
        ((0, 1), (0, 1, 2, 3), (((0,), (0,)), ((1,), (1,)))),
        ((0, 1, 2), (0, 1, 2, 3, 4), (((0,), (0,)), ((1,), (1,)), ((2,), (2,)))),
        ((0, 1, 2), (0, 1, 2, 3), (((0, 2), (0,)), ((1,), (1,)))),
        # Cause-style interleaved (free purview units before/between drivers).
        ((0, 1), (0, 1, 2, 3), (((0,), (1,)), ((1,), (2,)))),
        ((0, 1), (0, 1, 2, 3), (((0,), (2,)), ((1,), (3,)))),
        ((0, 1, 2), (0, 1, 2, 3, 4), (((0,), (1,)), ((1,), (3,)), ((2,), (4,)))),
        ((0, 1, 2), (0, 1, 2, 3, 4), (((0, 2), (1, 4)), ((1,), (2,)))),
        ((0, 1, 2), (0, 1, 2, 3, 4), (((0,), (0, 3)), ((1,), (1,)), ((2,), (4,)))),
        # Repeated drivers (t > s) and single-component edge cases.
        ((0, 1, 2, 3), (0, 1), (((0, 2), (0,)), ((1, 3), (1,)))),
        ((0, 1), (0, 1), (((0, 1), (0, 1)),)),
        ((0, 1, 2), (0, 1), (((0, 1), (0, 1)),)),
        # Empty components delegates cleanly to AllJointPartitionsFamily.
        ((0, 1, 2), (0, 1), ()),
    ],
)
def test_component_preserving_family_exact_order_and_codec(
    mech: tuple[int, ...],
    purv: tuple[int, ...],
    components: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
) -> None:
    all_parts = list(all_joint_partitions(mech, purv))
    expected = (
        all_parts
        if not components
        else [pt for pt in all_parts if _keeps_components(pt, components)]
    )
    family = ComponentPreservingFamily(mech, purv, components)

    assert family.size == len(expected) == len(family)
    assert list(family) == expected
    for i, part in enumerate(expected):
        assert family[i] == part
        assert family.rank(part) == i
        assert part in family
        assert family.contains_cut(part)
    for part in all_parts:
        if part not in expected:
            assert part not in family
            assert not family.contains_cut(part)
            with pytest.raises(ValueError, match="not in"):
                family.rank(part)


def test_billion_scale_and_above_sys_maxsize_cardinality() -> None:
    comps = tuple(((i,), (i,)) for i in range(8))
    cause_fam = ComponentPreservingFamily(tuple(range(8)), tuple(range(16)), comps)
    eff_fam = ComponentPreservingFamily(tuple(range(16)), tuple(range(8)), comps)
    assert cause_fam.size == 4_538_436_783
    assert eff_fam.size == 4_538_437_038
    for fam in (cause_fam, eff_fam):
        for idx in (0, 1, 2, 1000, fam.size // 2, fam.size - 2, fam.size - 1):
            part = fam[idx]
            assert part in fam
            assert fam.rank(part) == idx

    # 16x16 all_joint_partitions exceeds sys.maxsize (2**63 - 1).
    huge = AllJointPartitionsFamily(tuple(range(16)), tuple(range(16)))
    assert huge.size == combinatorics.joint_partition_count(16, 16)
    assert huge.size > sys.maxsize
    with pytest.raises(OverflowError, match="\\.size"):
        len(huge)
    for idx in (0, 1, huge.size // 2, huge.size - 1):
        part = huge[idx]
        assert part in huge
        assert huge.rank(part) == idx
    assert huge and not huge[0:0]
    assert next(iter(huge[:-1])) == huge[0]
    assert next(reversed(huge)) == huge[-1]
    assert huge.index(huge[-1]) == huge.size - 1
    assert huge[::-1].index(huge[0]) == huge.size - 1
    assert huge[1:][::-1][:2].index(huge[-2]) == 1
    with pytest.raises(ValueError):
        huge.index(huge[-1], 0, sys.maxsize)
    with pytest.raises(ValueError):
        huge[:-1].index(huge[-1])
    head = list(huge[:3])
    assert len(head) == 3
    assert head[0] == huge[0]


@pytest.mark.parametrize("positions", [range(8), range(8, 16), range(1, 16, 2)])
def test_single_rank_path_counts_only_immediate_branches(positions, monkeypatch):
    """Every position needs at most one count per available label plus one."""
    calls = 0
    original = _PinnedKPartitionCodec._count_prefix

    def count(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(_PinnedKPartitionCodec, "_count_prefix", count)
    components = tuple(((i,), (j,)) for i, j in enumerate(positions))
    family = ComponentPreservingFamily(tuple(range(8)), tuple(range(16)), components)
    for i in (0, 1, family.size // 2, family.size - 1):
        calls = 0
        part = family[i]
        assert family.rank(part) == i
        assert 0 < calls <= 2 * 16 * (8 + 2)


# ---- 2. Exhaustive small-table parity & guard tests for certify_zero_tie_family ----


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("kind", ["flat", "drivers"])
@pytest.mark.parametrize("shortcircuit", [False, True])
def test_zero_tie_certification_matches_exhaustive_small_tables(
    direction: Direction, kind: str, shortcircuit: bool
) -> None:
    s, t = 4, 3
    sub, now = _flat_substrate(max(s, t)) if kind == "flat" else _driver_substrate(s, t)
    m, z = (
        (tuple(range(t)), tuple(range(s)))
        if direction == Direction.CAUSE
        else (tuple(range(s)), tuple(range(t)))
    )
    with (
        IIT_4_CONFIG,
        config.override(
            precision=13,
            shortcircuit_sia=shortcircuit,
            parallel=False,
            progress_bars=False,
        ),
    ):
        sys_obj = System(sub, now)
        spec = sys_obj.intrinsic_specification(
            direction, m, z, specification_measure=generalized_intrinsic_difference
        )
        first = next(a for a in spec.ties if sum(a.state) == 0)
        rep = sys_obj.repertoire(direction, m, z)
        values = mip.mechanism_factors(sys_obj, direction, m, z, tuple(first.state), rep)
        cert = pb.certify_zero_tie_family(
            values, direction, m, z, mip._strategy(), shortcircuit=shortcircuit
        )
        assert cert is not None

        with _kernels.disabled():
            ref = sys_obj.find_mip(direction, m, z, state=first)

        pending = mip._pending_from_zero_cert(cert, m, z, sys_obj.unit_labels)
        sel = pending.to_selection()
        assert sel is not None
        got = mip._evaluate_selection(
            sys_obj,
            first,
            direction,
            m,
            z,
            rep,
            generalized_intrinsic_difference,
            sel,
        )
        assert got is not None
        assert got.phi == ref.phi == 0.0
        assert got.signed_phi == ref.signed_phi == 0.0
        assert got.normalized_phi == ref.normalized_phi == 0.0
        assert got.partition == ref.partition
        assert got.partition_margin == ref.partition_margin
        assert got.num_partition_ties == ref.num_partition_ties
        assert [t.partition for t in got.partition_ties] == [
            t.partition for t in ref.partition_ties
        ]
        if not shortcircuit:
            assert isinstance(got.partition_ties, PartitionTieSequence)
            assert got.partition_ties[0] is got
            for g_tie, r_tie in zip(got.partition_ties, ref.partition_ties, strict=True):
                assert g_tie.partition_margin == r_tie.partition_margin
                assert g_tie.phi == r_tie.phi == 0.0
                assert g_tie.signed_phi == r_tie.signed_phi == 0.0
                assert g_tie.normalized_phi == r_tie.normalized_phi == 0.0
                assert np.array_equal(
                    g_tie.partitioned_repertoire, r_tie.partitioned_repertoire
                )


def test_zero_tie_certification_is_independent_of_precision() -> None:
    # CE4. Even a positive exterior loss smaller than 1e-6 cannot tie zero.
    sub, now = _driver_substrate(16, 4)
    with IIT_4_CONFIG, config.override(parallel=False, progress_bars=False):
        estimate_analysis(sub, now, compute="ces")
        sys_obj = System(sub, now)
        m, z = tuple(range(4)), tuple(range(16))
        spec = sys_obj.intrinsic_specification(
            Direction.CAUSE,
            m,
            z,
            specification_measure=generalized_intrinsic_difference,
        )
        first = next(a for a in spec.ties if sum(a.state) == 0)
        rep = sys_obj.repertoire(Direction.CAUSE, m, z)
        values = mip.mechanism_factors(
            sys_obj, Direction.CAUSE, m, z, tuple(first.state), rep
        )
        for stop in (True, False):
            with (
                config.override(precision=6, shortcircuit_sia=stop),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("error", MechanismFallbackWarning)
                result = sys_obj.find_mip(Direction.CAUSE, m, z, state=first)
            assert result.phi == result.signed_phi == 0
            assert len(result.partition_ties) == (1 if stop else 348_524_008)
            assert result.partition_margin == (None if stop else 0.0)
        # At precision=13, PARTITION_LEX must decline for shortcircuit=False
        # (it breaks exact-zero ties) but succeeds for shortcircuit=True
        # (exterior separation proves a unique first-zero survivor).
        assert (
            pb.certify_zero_tie_family(
                values,
                Direction.CAUSE,
                m,
                z,
                ("NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"),
                shortcircuit=False,
            )
            is None
        )
        assert (
            pb.certify_zero_tie_family(
                values,
                Direction.CAUSE,
                m,
                z,
                ("NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"),
                shortcircuit=True,
            )
            is not None
        )


# ---- 3. Public end-to-end, model surfaces, diff, relabel & serialization ----


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("kind", ["flat", "drivers"])
def test_public_11x4_lazy_ties_no_fallback_and_full_model_surface(
    direction: Direction, kind: str
) -> None:
    s, t = 11, 4
    sub, now = _flat_substrate(s) if kind == "flat" else _driver_substrate(s, t)
    m, z = (
        (tuple(range(t)), tuple(range(s)))
        if direction == Direction.CAUSE
        else (tuple(range(s)), tuple(range(t)))
    )
    expected_count = (
        combinatorics.joint_partition_count(len(m), len(z))
        if kind == "flat"
        else (191_738 if direction == Direction.CAUSE else 191_865)
    )
    with (
        warnings.catch_warnings(),
        config.override(
            **(
                dict(presets.iit4_2026)
                | {
                    "precision": 13,
                    "shortcircuit_sia": False,
                    "parallel": False,
                    "progress_bars": False,
                }
            )
        ),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        estimate_analysis(sub, now, compute="ces")
        sys_obj = System(sub, now)
        spec = sys_obj.intrinsic_specification(
            direction, m, z, specification_measure=generalized_intrinsic_difference
        )
        first = next(a for a in spec.ties if sum(a.state) == 0)
        ria = sys_obj.find_mip(direction, m, z, state=first)

    assert ria.phi == 0.0
    assert ria.partition_margin == 0.0
    assert isinstance(ria.partition_ties, PartitionTieSequence)
    assert ria.partition_ties.size == expected_count
    assert ria.num_partition_ties == expected_count - 1
    assert ria.partition_ties[0] is ria
    assert "PartitionTieSequence" in repr(ria.partition_ties)
    assert str(ria)

    # Dynamic state_ties update without materializing partition ties.
    peer = ria.partition_ties[17]
    assert peer in ria.partition_ties
    assert peer.partition == ria.partition_ties.partitions[17]
    assert ria.partition_ties.index(peer) == 17
    assert ria.partition_ties.count(peer) == 1
    assert ria.partition_ties[::-1].index(peer) == expected_count - 18
    assert peer not in ria.partition_ties[:17]
    with pytest.raises(ValueError):
        ria.partition_ties.index(object())

    # Arrays are owned by the materialized analysis, as in ordinary evaluation.
    for name in ("repertoire", "partitioned_repertoire"):
        before = getattr(ria, name).copy()
        assert float(before) > 0
        getattr(peer, name)[...] = 0.0
        assert np.array_equal(getattr(ria, name), before)
        assert np.array_equal(getattr(ria.partition_ties[1], name), before)
    peer = ria.partition_ties[17]
    ria.set_state_ties((ria, peer))
    assert peer.state_ties == (ria, peer)
    ria.set_state_ties((ria,))
    assert peer.state_ties == (ria,)

    # diff._mip_changed runs in O(m + p): co-optimal member => False; outside => True.
    assert not ria.diff(peer).mip_changed
    if kind == "drivers":
        outside_part = JointPartition(
            Part(m, (), unit_labels=ria.unit_labels),
            Part((), z, unit_labels=ria.unit_labels),
            unit_labels=ria.unit_labels,
        )
        outside_ria = pyphi.models.RepertoireIrreducibilityAnalysis(
            phi=0.1,
            direction=direction,
            mechanism=m,
            purview=z,
            partition=outside_part,
            repertoire=ria.repertoire,
            partitioned_repertoire=ria.partitioned_repertoire,
            specified_state=ria.specified_state,
            unit_labels=ria.unit_labels,
        )
        assert ria.diff(outside_ria).mip_changed

    # MICE wrapper stays lazy across partition_ties, set_purview_ties, _owned_copy.
    mice_cls = (
        MaximallyIrreducibleCause
        if direction == Direction.CAUSE
        else MaximallyIrreducibleEffect
    )
    mice = mice_cls(ria)
    assert isinstance(mice.partition_ties, MappedMiceTieSequence)
    assert mice.partition_ties.size == expected_count
    assert mice.partition_ties[0] is mice
    m_peer = mice.partition_ties[17]
    assert m_peer in mice.partition_ties
    assert mice.partition_ties.index(m_peer) == 17
    assert mice.partition_ties[1::2].index(m_peer) == 8
    assert mice.partition_ties.count(m_peer) == 1
    mice.set_purview_ties((mice,))
    assert m_peer.purview_ties == (mice,)
    copied = mice._owned_copy(0.0)
    assert isinstance(copied._partition_ties, MappedMiceTieSequence)
    assert copied.partition_ties[0] is copied
    assert copied.num_partition_ties == expected_count - 1
    assert not mice.diff(m_peer).mip_changed

    # Relabeling drops ties in O(1) without materializing.
    mapping = {i: i for i in range(s)}
    relabeled = relabel.relabel_ria(ria, mapping)
    assert relabeled.partition == ria.partition
    assert relabeled.num_partition_ties == 0

    # Serialization round-trip (JSON + msgpack) for RIA, non-winner peer, and MICE.
    for fmt in ("json", "msgpack"):
        raw_ria = serialize.dumps(ria, format=fmt)
        loaded_ria = serialize.loads(raw_ria, format=fmt)
        assert isinstance(loaded_ria.partition_ties, PartitionTieSequence)
        assert loaded_ria.num_partition_ties == expected_count - 1
        assert loaded_ria.partition_ties[0] is loaded_ria
        assert loaded_ria.partition_ties[17].partition == peer.partition
        assert (
            loaded_ria.partition_ties[-1].partition == ria.partition_ties[-1].partition
        )
        assert not loaded_ria.diff(ria).mip_changed

        # Non-winner peer round-trip preserves both its own partition and winner [0].
        raw_peer = serialize.dumps(peer, format=fmt)
        loaded_peer = serialize.loads(raw_peer, format=fmt)
        assert loaded_peer.partition == peer.partition
        assert isinstance(loaded_peer.partition_ties, PartitionTieSequence)
        assert loaded_peer.partition_ties[0].partition == ria.partition
        assert loaded_peer.partition_ties[17].partition == peer.partition

        # MICE round-trip keeps symbolic partition ties lazy and compact.
        raw_mice = serialize.dumps(mice, format=fmt)
        loaded_mice = serialize.loads(raw_mice, format=fmt)
        assert isinstance(loaded_mice.partition_ties, MappedMiceTieSequence)
        assert loaded_mice.num_partition_ties == expected_count - 1
        assert loaded_mice.partition_ties[17].partition == peer.partition


@pytest.mark.parametrize(("s", "t"), [(11, 12), (15, 16)])
@pytest.mark.parametrize("preset_name", ["iit4_2026", "iit4_2023"])
def test_repeated_driver_stop_certifies_exact_first_zero_without_fallback(
    s: int, t: int, preset_name: str
) -> None:
    sub, now = _driver_substrate(s, t)
    m, z = tuple(range(t)), tuple(range(s))
    with (
        warnings.catch_warnings(),
        config.override(
            **(
                dict(getattr(presets, preset_name))
                | {
                    "precision": 13,
                    "shortcircuit_sia": True,
                    "parallel": False,
                    "progress_bars": False,
                }
            )
        ),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        estimate_analysis(sub, now, compute="ces")
        sys_obj = System(sub, now)
        spec = sys_obj.intrinsic_specification(
            Direction.CAUSE,
            m,
            z,
            specification_measure=generalized_intrinsic_difference,
        )
        first = next(a for a in spec.ties if sum(a.state) == 0)
        ria = sys_obj.find_mip(Direction.CAUSE, m, z, state=first)

    assert ria.phi == 0.0
    assert ria.partition_margin is None
    assert len(ria.partition_ties) == 1
    # First permissible split isolates target b = t - s with its unique driver.
    b = t - s
    assert ria.partition[0].mechanism == (b,)
    assert ria.partition[0].purview == (b,)


def test_public_11x4_multi_state_tie_serialization_roundtrip(monkeypatch) -> None:
    """One proof serves 128 states, each with its own 191,738 partition ties."""
    searches = 0
    original = mip.find_minimum_partition

    def counted(*args, **kwargs):
        nonlocal searches
        searches += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mip, "find_minimum_partition", counted)
    sub, now = _driver_substrate(11, 4)
    m, z = tuple(range(4)), tuple(range(11))
    with (
        warnings.catch_warnings(),
        config.override(
            **(
                dict(presets.iit4_2026)
                | {
                    "precision": 13,
                    "shortcircuit_sia": False,
                    "parallel": False,
                    "progress_bars": False,
                }
            )
        ),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        estimate_analysis(sub, now, compute="ces")
        sys_obj = System(sub, now)
        ria = sys_obj.find_mip(Direction.CAUSE, m, z)
        assert searches == 1
        assert len({id(t.partition_ties) for t in ria.state_ties}) == 128
        for peer in (ria.state_ties[0], ria.state_ties[-1]):
            single = sys_obj.find_mip(Direction.CAUSE, m, z, state=peer.specified_state)
            assert single.partition == peer.partition
            assert single.specified_state == peer.specified_state
            assert single.phi == peer.phi
            assert single.partition_margin == peer.partition_margin
            assert single.num_partition_ties == peer.num_partition_ties
            assert peer.partition_ties.winner is peer
        assert searches == 3

    assert len(ria.state_ties) == 128
    assert isinstance(ria.partition_ties, PartitionTieSequence)
    assert ria.partition_ties.size == 191_738
    assert all(
        isinstance(st.partition_ties, PartitionTieSequence)
        and st.partition_ties.size == 191_738
        for st in ria.state_ties
    )
    raw = serialize.dumps(ria, format="msgpack")
    loaded = serialize.loads(raw, format="msgpack")
    assert len(loaded.state_ties) == 128
    assert isinstance(loaded.partition_ties, PartitionTieSequence)
    assert loaded.partition_ties.size == 191_738
    assert loaded.state_ties[-1].partition_ties.size == 191_738


@pytest.mark.parametrize("stop", [True, False])
def test_mice_scores_identical_driver_states_once(monkeypatch, stop):
    """Purview search shares the proof while preserving all state witnesses."""
    searches = 0
    original = mip._select_pending

    def counted(*args, **kwargs):
        nonlocal searches
        searches += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mip, "_select_pending", counted)
    # The transition probabilities settle this pair without a search.
    monkeypatch.setattr(_dependence, "applies", lambda _: False)
    with (
        IIT_4_CONFIG,
        config.override(
            precision=13, shortcircuit_sia=stop, parallel=False, progress_bars=False
        ),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        # Gate cross-connections on a deterministic background copy unit 11
        # (state 1): the substrate TPM genuinely connects 0..10 -> 0..3, while
        # causal marginalization given background state 0 places weight 1 on
        # u11=0 and yields the exact 4-driver + 7-unlinked system on subset 0..10.
        n = 12
        now = (0,) * n
        states = np.arange(1 << n)
        table = np.full((1 << n, n), 0.5)
        x = (states[:, None] >> np.arange(4)[None, :]) & 1
        table[:, :4] = np.where(x, 0.625, 0.125)
        bg = (states >> 11) & 1
        table[:, 11] = bg.astype(float)
        parity = np.zeros(1 << n, dtype=np.int64)
        for bit in range(11):
            parity ^= (states >> bit) & 1
        table[:, :4] += np.where((bg == 1) & (parity == 1), 0.0625, 0.0)[:, None]
        sub = Substrate(table)
        estimate_analysis(sub, now, subset=tuple(range(11)), compute="ces")
        m, z = tuple(range(4)), tuple(range(11))
        system = System(sub, now, subset=tuple(range(11)))
        result = system.find_mice(Direction.CAUSE, m, purviews=[z])
        assert searches == 1
        assert len(result.state_ties) == 128
        reference = system.find_mip(Direction.CAUSE, m, z)
        assert searches == 2
        for peer, expected in zip(
            result.ria.state_ties, reference.state_ties, strict=True
        ):
            assert peer.specified_state == expected.specified_state
            assert peer.partition == expected.partition
            assert peer.phi == expected.phi == 0.0
            assert peer.partition_margin == expected.partition_margin
            assert peer.partition_ties[0] is peer
            assert peer.num_partition_ties == (0 if stop else 191_737)


def test_combined_ties_release_streamed_partitions():
    """The finite state group is the only deduplication set needed."""
    from pathlib import Path

    saved = Path(__file__).parents[1] / "data/serialize/v5_symbolic_peer.json.gz"
    ria = serialize.load(saved).ria
    stream = ria.ties
    assert list(islice(stream, 128)) == list(ria.state_ties)
    first = next(stream)
    assert first.partition == ria.partition_ties.partitions[1]
    ref = weakref.ref(first)
    del first
    for _ in range(50):
        next(stream)
    gc.collect()
    assert ref() is None


def test_shared_selection_requires_identical_inputs_and_scalars(monkeypatch):
    sub, now = _driver_substrate(11, 4)
    m, z = tuple(range(4)), tuple(range(11))
    direction = Direction.CAUSE
    with (
        IIT_4_CONFIG,
        config.override(
            precision=13, shortcircuit_sia=False, parallel=False, progress_bars=False
        ),
    ):
        estimate_analysis(sub, now, compute="ces")
        system = System(sub, now)
        spec = system.intrinsic_specification(
            direction, m, z, specification_measure=generalized_intrinsic_difference
        )
        states = spec.ties[:2]
        rep = system.repertoire(direction, m, z)

        def shared(repertoire):
            return mip.shared_zero_selection(system, direction, m, z, states, repertoire)

        assert shared(rep) is not None
        changed = rep.copy()
        index = tuple(states[1].state)
        changed.squeeze()[index] = np.nextafter(changed.squeeze()[index], 1.0)
        assert shared(changed) is None

        original = mip.ra.checked_forward_probability

        def adjusted(*args):
            value = original(*args)
            return float(np.nextafter(value, 1.0)) if args[-1] == index else value

        with monkeypatch.context() as patch:
            patch.setattr(mip.ra, "checked_forward_probability", adjusted)
            assert shared(rep) is None

        # A changed input can affect a single counterfactual entry while
        # the two specified states retain identical unpartitioned values.
        source = next(i for i in z if states[0].state[i] != states[1].state[i])
        tables = _kernels.factor_tables(system)
        likelihood = tables.cause_likelihood(0).copy()
        idx = [1] * likelihood.ndim
        idx[tables.cause_inputs[0].index(source)] = 0
        likelihood[tuple(idx)] = np.nextafter(likelihood[tuple(idx)], 1.0)
        read = tables.cause_likelihood
        monkeypatch.setattr(
            tables, "cause_likelihood", lambda u: likelihood if u == 0 else read(u)
        )
        assert shared(rep) is None


@pytest.mark.parametrize("change", ["score", "product"])
def test_symbolic_self_check_rejects_a_single_nonzero_bit(monkeypatch, change):
    with IIT_4_CONFIG:
        units = (0, 1)
        cert = pb.ZeroTieCertificate(components=None, single_prefix_stop=False)
        selection = mip._pending_from_zero_cert(cert, units, units, None).to_selection()
        last = selection.symbolic_ties[-1]

        def evaluate(_system, _direction, _m, _z, part, **kwargs):
            altered = part == last
            return SimpleNamespace(
                partition=part,
                signed_phi=np.nextafter(0.0, 1.0)
                if altered and change == "score"
                else 0.0,
                repertoire=0.5,
                partitioned_repertoire=np.nextafter(0.5, 1.0)
                if altered and change == "product"
                else 0.5,
            )

        monkeypatch.setattr(mip, "evaluate_partition", evaluate)
        with pytest.warns(RuntimeWarning, match="unchanged probability"):
            result = mip._evaluate_selection(
                None, None, Direction.CAUSE, units, units, None, None, selection
            )
        assert result is None
