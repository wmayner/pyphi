from types import SimpleNamespace

import pytest

from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi.conf import presets
from pyphi.models import DirectedBipartition
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models import _null_ria
from pyphi.numerics import eq

from . import example_substrates

# Static expected data {{{
# ========================

directions = (Direction.CAUSE, Direction.EFFECT)
mice_classes = {
    Direction.CAUSE: MaximallyIrreducibleCause,
    Direction.EFFECT: MaximallyIrreducibleEffect,
}
cuts = (None, DirectedBipartition(Direction.EFFECT, (1, 2), (0,)))

expected_purview_indices = {
    cuts[0]: {
        Direction.CAUSE: {
            (1,): (2,),
            (2,): (0, 1),
            (0, 1): (2,),
            # φ = 0 over every purview. The transition probabilities rule out
            # all but this one before the search.
            (0, 1, 2): (0, 1, 2),
        },
        Direction.EFFECT: {
            (1,): (0,),
            (2,): (1,),
            (0, 1): (2,),
            (0, 1, 2): (0, 2),
        },
    },
    cuts[1]: {
        Direction.CAUSE: {
            (1,): (2,),
            (2,): (0, 1),
            (0, 1): (),
            (0, 1, 2): (),
        },
        Direction.EFFECT: {
            # φ = 0 over the only purview that is still connected.
            (1,): (),
            (2,): (1,),
            (0, 1): (2,),
            (0, 1, 2): (),
        },
    },
}


def _pin():
    """Complete formalism pin for every φ computation in this module.

    The expected purviews above were derived under the IIT 4.0 (2026)
    formalism, so both the expected-value computation (in the module
    fixture) and each test's own computation run under the same complete
    preset.
    """
    return config.override(**presets.iit4_2026)


@pytest.fixture(scope="module")
def computed():
    """Systems and expected MIPs/MICE, computed once when the module runs.

    Computed here rather than at module level so that importing this module
    (e.g. during collection of an unrelated test selection) does not compute
    φ and warm the caches that the perf-counter pins depend on.
    """
    with _pin():
        s = example_substrates.s()
        system = {
            cut: System(s.substrate, s.state, subset=s.unit_indices, partition=cut)
            for cut in cuts
        }
        mips = {
            cut: {
                direction: {
                    mechanism: system[cut].find_mip(direction, mechanism, purview)
                    for mechanism, purview in expected_purview_indices[cut][
                        direction
                    ].items()
                }
                for direction in directions
            }
            for cut in cuts
        }
        mice = {
            cut: {
                direction: {
                    mechanism: mice_classes[direction].from_analysis(mip)
                    for mechanism, mip in mips[cut][direction].items()
                }
                for direction in directions
            }
            for cut in cuts
        }
    return SimpleNamespace(system=system, mips=mips, mice=mice)


# }}}
# `find_mice` tests {{{
# =====================

mice_scenarios = [
    (cut, direction, mechanism)
    for cut in cuts
    for direction in directions
    for mechanism in expected_purview_indices[cut][direction]
]


mice_parameter_string = "cut,direction,mechanism"


@pytest.mark.parametrize(mice_parameter_string, mice_scenarios)
def test_find_mice(computed, cut, direction, mechanism):
    expected = computed.mice[cut][direction][mechanism]
    with _pin():
        result = computed.system[cut].find_mice(direction, mechanism)
    print("Expected:\n", expected)
    print("Result:\n", result)
    assert result == expected


def test_find_mice_empty(s):
    expected = [
        mice_classes[direction].from_analysis(
            _null_ria(direction, (), (), mechanism_state=())
        )
        for direction in directions
    ]
    with _pin():
        assert all(
            s.find_mice(mice.direction, mice.mechanism) == mice for mice in expected
        )


# }}}
# Causes, effects and distinctions {{{
# ====================================


@pytest.mark.parametrize(mice_parameter_string, mice_scenarios)
def test_mic_or_mie(computed, cut, direction, mechanism):
    expected = computed.mice[cut][direction][mechanism]
    with _pin():
        if direction == Direction.CAUSE:
            result = computed.system[cut].mic(mechanism)
        else:
            result = computed.system[cut].mie(mechanism)
    assert result == expected


distinction_scenarios = [
    (cut, mechanism)
    for cut in cuts
    for mechanism in expected_purview_indices[cut][Direction.CAUSE]
]


@pytest.mark.parametrize("cut,mechanism", distinction_scenarios)
def test_phi_of_a_distinction_is_the_smaller_one(computed, cut, mechanism):
    expected = min(
        computed.mice[cut][Direction.CAUSE][mechanism].phi,
        computed.mice[cut][Direction.EFFECT][mechanism].phi,
    )
    with _pin():
        assert eq(computed.system[cut].distinction(mechanism).phi, expected)


# }}}


# vim: set foldmarker={{{,}}} foldlevel=0  foldmethod=marker :


@pytest.mark.parametrize("direction", Direction.both())
def test_explicit_purviews_skip_the_powerset(s, direction, monkeypatch):
    """An explicit list has the same order as the full search."""
    from pyphi.core import repertoire_algebra as ra

    # Unit 0 is an input to unit 2 and has inputs from units 1 and 2. It has no
    # connection with itself, but φ over (0, 2) can still be positive.
    mechanism = (0,)
    given = [(2,), (1,), (0, 2), (1,), (), (0, 1, 2)]
    expected = ((1,), (2,), (0, 2)) if direction == Direction.CAUSE else ((2,), (0, 2))

    def unexpected_walk(*args, **kwargs):
        pytest.fail("explicit purviews should not enumerate subsets")

    monkeypatch.setattr(ra._utils, "powerset", unexpected_walk)
    result = s.potential_purviews(direction, mechanism, purviews=given, max_order=2)
    assert result == expected


def test_distinction_considers_only_the_named_purviews():
    from pyphi import examples
    from test.conftest import IIT_4_CONFIG

    with IIT_4_CONFIG:
        system = System(examples.basic_substrate(), (1, 1, 0))
        found = system.distinction((1,), purviews=(("C",), ("A",)))
        assert found.cause.purview == (2,)
        assert found.effect.purview == (0,)
