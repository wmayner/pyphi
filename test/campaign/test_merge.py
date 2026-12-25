import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import examples
from pyphi import serialize
from pyphi.campaign import CampaignTaskOutput
from pyphi.campaign.merge import build_distinction
from pyphi.campaign.merge import merge_purview_rias
from pyphi.campaign.merge import merge_sia_strides
from pyphi.campaign.merge import merge_stride_rias
from pyphi.campaign.runner import partition_stride_entries
from pyphi.campaign.runner import sia_stride_entries
from pyphi.campaign.shards import enumerate_partition_stride
from pyphi.campaign.shards import enumerate_system_partition_stride
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism.queries import find_mice
from pyphi.formalism.queries import find_mip
from pyphi.system import System
from test.formalism.search_results import mip_summary
from test.hypothesis_utils import POSITIVE_LEVELS
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import mechanism_purview_pair
from test.hypothesis_utils import small_system

PIN = {"parallel": False, "progress_bars": False, "shortcircuit_sia": False}


def _system():
    return System(examples.basic_substrate(), (1, 0, 0))


def _round_trip(cells):
    output = CampaignTaskOutput(task_id=0, pyphi_version="test", entries=tuple(cells))
    return serialize.loads(serialize.dumps(output)).entries


def _stride_entries(system, direction, mechanism, purview, k):
    """Build the per-stride payloads exactly as the shard runner does."""
    scheme = config.formalism.iit.mechanism_partition_scheme
    entries = []
    for i in range(k):
        parts, indices = enumerate_partition_stride(
            mechanism, purview, system.unit_labels, i, k
        )
        for cell in _round_trip(
            partition_stride_entries(
                system,
                direction,
                mechanism,
                purview,
                parts,
                indices,
                scheme,
                stride=(i, k),
            )
        ):
            assert cell.summary is not None
            assert len(cell.summary.min_scores) <= 2
            entries.append((cell.result, cell.summary))
    return entries


# The rule110 combinations are the confirmed divergence cases: pins that
# lose their own stride's local selection hold the globally minimizing
# partitions, so a merge that only sees stride-local winners inflates φ
# (reporting a reducible distinction as real) or flips the specified state.
_STRIDE_CASES = [
    ("basic", (1, 0, 0), (0, 1), Direction.EFFECT, (0, 2), 3),
    ("basic", (1, 0, 0), (0, 1), Direction.CAUSE, (0, 1), 2),
    ("xor", (0, 0, 0), (0, 1, 2), Direction.EFFECT, (0, 1, 2), 3),
    ("rule110", (0, 0, 0), (0, 1), Direction.CAUSE, (0, 2), 3),
    ("rule110", (0, 0, 0), (0, 1), Direction.EFFECT, (0, 1, 2), 3),
    ("rule110", (0, 0, 0), (0, 2), Direction.CAUSE, (1, 2), 3),
    ("rule110", (0, 0, 0), (1, 2), Direction.CAUSE, (0, 1), 3),
    ("rule110", (0, 0, 0), (0, 1), Direction.CAUSE, (0, 2), 2),
]


@pytest.mark.parametrize(
    ("example", "state", "mechanism", "direction", "purview", "k"), _STRIDE_CASES
)
def test_stride_merge_equals_full_find_mip(
    example, state, mechanism, direction, purview, k
):
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        substrate = getattr(examples, f"{example}_substrate")()
        system = System(substrate, state)
        full = find_mip(system, direction, mechanism, purview)
        entries = _stride_entries(system, direction, mechanism, purview, k)
        merged = merge_stride_rias(entries)
    assert float(merged.phi) == float(full.phi)
    assert str(merged.partition) == str(full.partition)
    assert repr(merged.specified_state.state) == repr(full.specified_state.state)
    assert [tie.partition for tie in merged.partition_ties] == [
        tie.partition for tie in full.partition_ties
    ]
    assert merged.partition_margin == full.partition_margin


@settings(max_examples=example_budget(12), deadline=None)
@given(
    data=st.data(),
    k=st.integers(2, 4),
    direction=st.sampled_from([Direction.CAUSE, Direction.EFFECT]),
)
def test_generated_stride_merge_matches_monolithic_search(data, k, direction):
    """Striding and transporting partial results preserve every winner."""
    with config.override(**presets.iit4_2026, **PIN):
        system = data.draw(small_system(levels=POSITIVE_LEVELS))
        mechanism, purview = data.draw(mechanism_purview_pair(system))
        full = find_mip(system, direction, mechanism, purview)
        entries = _stride_entries(system, direction, mechanism, purview, k)
        actual = merge_stride_rias(entries, system=system)
        assert mip_summary(actual) == mip_summary(full)


def test_purview_merge_equals_full_find_mice():
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        system = _system()
        mechanism, direction = (0, 1), Direction.EFFECT
        purviews = system.potential_purviews(direction, mechanism)
        full = find_mice(system, direction, mechanism)
        rias = [find_mip(system, direction, mechanism, p) for p in purviews]
        merged = merge_purview_rias(
            direction, rias, list(purviews), system=system, mechanism=mechanism
        )
    assert float(merged.phi) == float(full.phi)
    assert merged.purview == full.purview
    assert merged.purview_margin == full.purview_margin


def test_distinction_assembly_matches_direct():
    from pyphi.formalism.queries import distinction as _distinction

    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        system = _system()
        mechanism = (0, 1)
        direct = _distinction(system, mechanism)
        mic = find_mice(system, Direction.CAUSE, mechanism)
        mie = find_mice(system, Direction.EFFECT, mechanism)
        built = build_distinction(mechanism, mic, mie)
    assert float(built.phi) == float(direct.phi)
    assert built.mechanism == direct.mechanism


_SIA_CASES = [
    ("basic", (1, 0, 0), 2),
    ("xor", (0, 0, 0), 2),
    ("xor", (0, 0, 0), 3),
    ("rule110", (0, 0, 0), 2),
    ("rule110", (0, 0, 0), 3),
    ("iit3_2014_fig5a", (0, 0, 0), 3),
]


@pytest.mark.parametrize(("example", "state", "k"), _SIA_CASES)
@pytest.mark.parametrize("shortcircuit", [False, True])
def test_sia_stride_merge_equals_full(example, state, k, shortcircuit):
    """The merged SIA must match the unsharded sia() exactly: φ_s, the MIP,
    and — because congruence resolution consumes it — the specified system
    state. The xor and rule110 cases have (cause, effect) state ties whose
    per-pair minima span strides, the class of case a stride-local state
    cascade gets wrong."""
    with config.override(
        **presets.by_name["IIT_4_0_2026"], **{**PIN, "shortcircuit_sia": shortcircuit}
    ):
        substrate = getattr(examples, f"{example}_substrate")()
        system = System(substrate, state)
        full = system.sia()
        scheme = config.formalism.iit.system_partition_scheme
        entries = []
        for i in range(k):
            parts, indices = enumerate_system_partition_stride(system, scheme, i, k)
            for cell in _round_trip(
                sia_stride_entries(system, parts, indices, scheme, stride=(i, k))
            ):
                assert cell.summary is not None
                assert len(cell.summary.min_scores) <= 2
                entries.append((cell.result, cell.summary))
        merged = merge_sia_strides(entries, system=system)
    assert float(merged.phi) == float(full.phi)
    assert str(merged.partition) == str(full.partition)
    assert str(merged.system_state) == str(full.system_state)
    assert [tie.partition for tie in merged.ties] == [tie.partition for tie in full.ties]
    assert merged.partition_margin == full.partition_margin
    assert merged.runner_up == full.runner_up


def test_iit3_sia_keeps_peers_before_lex_tiebreak():
    with config.override(**presets.by_name["IIT_3_0"], **PIN):
        system = System(examples.xor_substrate(), (0, 0, 0))
        full = system.sia()
        cells = _round_trip(
            sia_stride_entries(system, [], [], "DIRECTED_BIPARTITION", whole=True)
        )
        merged = merge_sia_strides([(cell.result, cell.summary) for cell in cells])
    assert len(full.ties) > 1
    assert merged.partition == full.partition
    assert [tie.partition for tie in merged.ties] == [tie.partition for tie in full.ties]
    assert merged.runner_up == full.runner_up
