"""Tests for compact, ordered, lazily iterable partition_ties and zero-tie certification."""

from __future__ import annotations

import sys
import warnings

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
    head = list(huge[:3])
    assert len(head) == 3
    assert head[0] == huge[0]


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
            values, direction, m, z, 13, mip._strategy(), shortcircuit=shortcircuit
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
                assert g_tie.phi == r_tie.phi == 0.0
                assert g_tie.signed_phi == r_tie.signed_phi == 0.0
                assert g_tie.normalized_phi == r_tie.normalized_phi == 0.0
                assert np.array_equal(
                    g_tie.partitioned_repertoire, r_tie.partitioned_repertoire
                )


def test_zero_tie_certification_respects_precision_and_strategy_guards() -> None:
    # CE4: 16x4 cause drivers at precision=6 has exterior cuts tying zero
    # (normalized_phi ~ 6.77e-7 <= 1e-6), so certification MUST decline!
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
        assert (
            pb.certify_zero_tie_family(
                values,
                Direction.CAUSE,
                m,
                z,
                6,
                ("NORMALIZED_PHI", "NEGATIVE_PHI"),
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
                6,
                ("NORMALIZED_PHI", "NEGATIVE_PHI"),
                shortcircuit=True,
            )
            is None
        )
        # At precision=13, PARTITION_LEX must decline for shortcircuit=False
        # (it breaks exact-zero ties) but succeeds for shortcircuit=True
        # (exterior separation proves a unique first-zero survivor).
        assert (
            pb.certify_zero_tie_family(
                values,
                Direction.CAUSE,
                m,
                z,
                13,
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
                13,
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


def test_public_11x4_multi_state_tie_serialization_roundtrip() -> None:
    """Multi-state-tie RIA where every tied state carries 191,738 symbolic partition ties."""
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
