"""A result with φ = 0 has one minimum partition, whichever search finds it.

A single partition that makes no difference shows that a mechanism or a system
is reducible. If φ > 0, every tied partition is kept.
"""

import itertools
from contextlib import nullcontext

import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import numerics
from pyphi.conf import presets
from pyphi.formalism.iit4 import _tables
from pyphi.partition import mechanism_partitions
from pyphi.utils import all_states

GROUPS = [(0, 1), (1, 2), (0, 1, 2)]


def _search(name):
    """Use the tables of the fast searches, or evaluate partitions one by one."""
    return _tables.disabled() if name == "one_by_one" else nullcontext()


@pytest.mark.parametrize("stop", [True, False], ids=["stop", "complete"])
@pytest.mark.parametrize("search", ["tables", "one_by_one"])
@pytest.mark.parametrize(
    ("preset", "rule"),
    [
        ("iit3", ("PHI",)),
        ("iit4_2023", ("NORMALIZED_PHI", "NEGATIVE_PHI")),
        ("iit4_2026", ("NORMALIZED_PHI", "NEGATIVE_PHI")),
    ],
)
def test_ties_of_a_mechanism(preset, rule, search, stop):
    settings = dict(getattr(presets, preset)) | {
        "mechanism_partition_tie_resolution": rule,
        "shortcircuit_partitions": stop,
        "parallel": False,
    }

    def score(ria):
        return (ria.phi,) if preset == "iit3" else (ria.normalized_phi, -ria.phi)

    seen = set()
    with config.override(**settings), _search(search):
        system = examples.basic_system()
        for pair in itertools.product(Direction.both(), GROUPS, GROUPS):
            for ria in system.find_mip(*pair).state_ties:
                alone = [
                    system.find_mip(*pair, partitions=[part], state=ria.specified_state)
                    for part in mechanism_partitions(*pair[1:])
                ]
                best = min(map(score, alone))
                tied = [
                    other.partition
                    for other in alone
                    if all(map(numerics.eq, score(other), best))
                ]
                seen.add((bool(ria), len(tied) > 1))
                expected = tied if ria else tied[:1]
                assert [tie.partition for tie in ria.partition_ties] == expected
                assert ria.partition_ties[0] is ria
    # The pairs include ties both at φ = 0 and at φ > 0.
    assert {(False, True), (True, True)} <= seen


@pytest.mark.parametrize("search", ["tables", "one_by_one"])
def test_ties_of_a_system(search):
    # A and B copy each other and C copies itself. A and C also depend on each other,
    # but only if what they copy is ON. When all are OFF, severing either group from
    # the other makes no difference in either direction.
    tpm = [
        (
            0.75 + 0.05 * c if b else 0.25,
            0.75 if a else 0.25,
            0.75 + 0.05 * a if c else 0.25,
        )
        for a, b, c in all_states(3)
    ]
    with (
        config.override(
            presets.iit4_2026,
            system_partition_tie_resolution=("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI"),
            shortcircuit_partitions=False,
            parallel=False,
        ),
        _search(search),
    ):
        sia = System(Substrate(tpm), (0, 0, 0)).sia()
    assert sia.phi == 0
    assert list(sia.ties) == [sia]
    assert sia.partition_margin == 0
