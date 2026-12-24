"""Check certified zero ties and the first component-preserving partition."""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _mechanism_mip as mip
from pyphi.formalism.iit4 import _product_bounds as pb
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models._lazy_ties import ComponentPreservingFamily
from pyphi.models._lazy_ties import PartitionTieSequence
from pyphi.models._lazy_ties import first_component_preserving_partition
from pyphi.partition import all_joint_partitions
from test.conftest import IIT_4_CONFIG

# ---- helpers ----


def _xor_ring_substrate(
    n: int, *, eps: float = 0.1, sparse_cm: bool = False
) -> Substrate:
    """Build the n-unit 3-input noisy XOR ring from GitHub issue #161."""
    states = np.arange(1 << n, dtype=np.intp)
    bits = (states[:, None] >> np.arange(n, dtype=np.intp)[None, :]) & 1
    tpm = np.empty((1 << n, n), dtype=np.float64)
    cm = np.zeros((n, n), dtype=int) if sparse_cm else np.ones((n, n), dtype=int)
    for i in range(n):
        prev_u, next_u = (i - 1) % n, (i + 1) % n
        parity = bits[:, prev_u] ^ bits[:, i] ^ bits[:, next_u]
        tpm[:, i] = np.where(parity == 1, 1.0 - eps, eps)
        if sparse_cm:
            cm[prev_u, i] = cm[i, i] = cm[next_u, i] = 1
    return Substrate(tpm, cm=cm)


@pytest.mark.parametrize(
    ("m", "p", "components"),
    [
        (4, 4, [((1,), (2,))]),
        (4, 4, [((0, 2), (1, 3))]),
        (4, 5, [((1,), (0,)), ((3,), (2, 4))]),
        (5, 4, [((0, 3), (1,)), ((2,), (3,))]),
        (4, 4, [((2,), (0,)), ((3,), (1,))]),
    ],
)
def test_first_component_preserving_partition_matches_exhaustive_mixed_free(
    m: int, p: int, components: list[tuple[tuple[int, ...], tuple[int, ...]]]
) -> None:
    """Mixed free-mechanism and free-purview geometries match all_joint_partitions."""
    mech = tuple(range(m))
    purv = tuple(range(p))
    expected = None
    for part in all_joint_partitions(mech, purv):
        ok = True
        for mc, pc in components:
            mc_set, pc_set = set(mc), set(pc)
            if not any(
                mc_set <= set(pt.mechanism) and pc_set <= set(pt.purview) for pt in part
            ):
                ok = False
                break
        if ok:
            expected = part
            break
    got = first_component_preserving_partition(mech, purv, components)
    assert got == expected


def test_zero_tie_certificate_with_rounded_intact_product() -> None:
    """Verify the complete effect family when the intact product rounds."""
    # Here the intact product of three binary64 factors rounds.
    # On a 7-unit XOR ring, mechanism (0..6) -> purview (0, 1, 2) uses sources
    # {6, 0, 1, 2, 3}, leaving 2 free mechanism units {4, 5}: 2^2 - 1 = 3 exact
    # zero ties in a single component with no free purview.
    sub = _xor_ring_substrate(7, eps=0.1, sparse_cm=True)
    state = (0,) * 7
    with (
        IIT_4_CONFIG,
        config.override(precision=13, parallel=False, progress_bars=False),
    ):
        sys_obj = System(sub, state)
        m, z = tuple(range(7)), (0, 1, 2)
        spec = sys_obj.intrinsic_specification(
            Direction.EFFECT,
            m,
            z,
            specification_measure=generalized_intrinsic_difference,
        )
        st = spec.ties[0]
        rep = sys_obj.repertoire(Direction.EFFECT, m, z)
        vals = mip.mechanism_factors(
            sys_obj, Direction.EFFECT, m, z, tuple(st.state), rep
        )
        replay = mip.scores.Replay(
            sys_obj,
            {Direction.EFFECT: tuple(st.state)},
            pair=(m, z),
            selectivity=vals.selectivity,
        )
        counts = replay.laws[0].binary_counts
        assert not pb._exact_intact_product(vals.factors[:, -1], float(vals.probability))
        # Without counts, certification declines.
        assert (
            pb.certify_zero_tie_family(
                vals, Direction.EFFECT, m, z, mip._strategy(), shortcircuit=False
            )
            is None
        )
        # The exact counts certify every component-preserving partition.
        cert = pb.certify_zero_tie_family(
            vals,
            Direction.EFFECT,
            m,
            z,
            mip._strategy(),
            shortcircuit=False,
            counts=counts,
        )
        assert cert is not None and not cert.single_prefix_stop
        assert cert.components is not None and len(cert.components) == 1

        # Exact parity against disabled kernels!
        with config.override(shortcircuit_sia=False):
            with _kernels.disabled():
                ref = sys_obj.find_mip(Direction.EFFECT, m, z, state=st)
            pending = mip._pending_from_zero_cert(cert, m, z, sys_obj.unit_labels)
            sel = pending.to_selection()
            assert sel is not None
            got = mip._evaluate_selection(
                sys_obj,
                st,
                Direction.EFFECT,
                m,
                z,
                rep,
                generalized_intrinsic_difference,
                sel,
            )
            assert got is not None
            assert got.phi == ref.phi == 0.0
            assert got.partition == ref.partition
            assert got.partition_margin == ref.partition_margin == 0.0
            assert isinstance(got.partition_ties, PartitionTieSequence)
            assert isinstance(got.partition_ties.partitions, ComponentPreservingFamily)
            assert got.partition_ties.size == len(ref.partition_ties)
            assert [x.partition for x in got.partition_ties] == [
                x.partition for x in ref.partition_ties
            ]
