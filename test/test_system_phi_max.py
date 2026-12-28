from types import SimpleNamespace

import pytest

from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi.conf import presets
from pyphi.formalism import find_mice
from pyphi.formalism import find_mip
from pyphi.formalism import mic
from pyphi.formalism import mie
from pyphi.formalism import phi_max
from pyphi.models import DirectedBipartition
from pyphi.models import MaximallyIrreducibleCauseOrEffect
from pyphi.models import _null_ria
from pyphi.numerics import eq

from . import example_substrates

# Static expected data {{{
# ========================

directions = (Direction.CAUSE, Direction.EFFECT)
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
            (1,): (2,),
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
                    mechanism: find_mip(system[cut], direction, mechanism, purview)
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
                    mechanism: MaximallyIrreducibleCauseOrEffect(mip)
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
        result = find_mice(computed.system[cut], direction, mechanism)
    print("Expected:\n", expected)
    print("Result:\n", result)
    assert result == expected


def test_find_mice_empty(s):
    expected = [
        MaximallyIrreducibleCauseOrEffect(_null_ria(direction, (), ()))
        for direction in directions
    ]
    with _pin():
        assert all(
            find_mice(s, mice.direction, mice.mechanism) == mice for mice in expected
        )


# }}}
# `phi_max` tests {{{
# ===================


@pytest.mark.parametrize(mice_parameter_string, mice_scenarios)
def test_mic_or_mie(computed, cut, direction, mechanism):
    expected = computed.mice[cut][direction][mechanism]
    with _pin():
        if direction == Direction.CAUSE:
            result = mic(computed.system[cut], mechanism)
        else:
            result = mie(computed.system[cut], mechanism)
    assert result == expected


phi_max_scenarios = [
    (cut, mechanism)
    for cut in cuts
    for mechanism in expected_purview_indices[cut][Direction.CAUSE]
]


@pytest.mark.parametrize("cut,mechanism", phi_max_scenarios)
def test_phi_max(computed, cut, mechanism):
    expected_phi_max = min(
        computed.mice[cut][Direction.CAUSE][mechanism].phi,
        computed.mice[cut][Direction.EFFECT][mechanism].phi,
    )
    with _pin():
        assert eq(phi_max(computed.system[cut], mechanism), expected_phi_max)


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


@pytest.mark.parametrize("argument", ["mechanism", "purview", "partitions"])
def test_phi_reuses_inputs_in_both_directions(argument):
    from pyphi import examples
    from pyphi.formalism import phi
    from pyphi.partition import mechanism_partitions
    from test.conftest import IIT_4_CONFIG

    with IIT_4_CONFIG:
        system = System(examples.basic_substrate(), (1, 1, 0))
        args = {
            "mechanism": ("B",),
            "purview": ("C", "A"),
            "partitions": tuple(mechanism_partitions((1,), (0, 2))),
        }
        expected = phi(system, (1,), (0, 2))
        assert expected > 0
        args[argument] = iter(args[argument])
        assert phi(system, **args) == expected


def test_mechanism_and_purview_can_share_an_iterator():
    from pyphi import examples
    from test.conftest import IIT_4_CONFIG

    with IIT_4_CONFIG:
        system = System(examples.xor_substrate(), (0, 0, 0))
        units = (0, 1, 2)
        for direction in Direction.both():
            expected = system.find_mip(direction, units, units)
            assert expected.phi > 0
            shared = iter(units)
            assert system.find_mip(direction, shared, shared) == expected


def test_phi_max_reuses_the_mechanism_in_both_directions():
    from pyphi import examples
    from test.conftest import IIT_3_CONFIG

    with IIT_3_CONFIG:
        system = System(examples.basic_substrate(), (1, 1, 0))
        expected = system.distinction((1,)).phi
        assert expected > 0
        assert phi_max(system, iter(("B",))) == expected


def test_explicit_purviews_accepts_one_shot_iterable(s):
    """A generator of purviews gives the same result as the equivalent list.

    The one-shot iterable must be consumed only once.
    """
    from pyphi.core import repertoire_algebra as ra

    mechanism = (0,)
    given = ra.potential_purviews(s, Direction.CAUSE, mechanism)
    assert given  # control: candidates exist
    from_list = ra.potential_purviews(
        s, Direction.CAUSE, mechanism, purviews=list(given)
    )
    from_iter = ra.potential_purviews(
        s, Direction.CAUSE, mechanism, purviews=iter(list(given))
    )
    assert from_iter == from_list == given


def test_mic_accepts_one_shot_purviews_iterable(s):
    """``System.mic`` with a generator of purviews matches the list result."""
    from test.conftest import IIT_4_CONFIG

    mechanism = (0,)
    with IIT_4_CONFIG:
        given = list(s.potential_purviews(Direction.CAUSE, mechanism))
        assert given  # control: candidates exist
        from_list = s.mic(mechanism, purviews=given)
        from_iter = s.mic(mechanism, purviews=iter(given))
    assert from_iter.purview == from_list.purview
    assert from_iter.phi == from_list.phi
    assert from_iter.purview != ()


def test_distinction_reuses_a_shared_purview_iterator():
    from pyphi import examples
    from pyphi.formalism import distinction
    from test.conftest import IIT_4_CONFIG

    with IIT_4_CONFIG:
        system = System(examples.basic_substrate(), (1, 1, 0))
        candidates = (("C",), ("A",))
        expected = distinction(system, (1,), purviews=candidates)
        assert expected.cause.purview == (2,)
        assert expected.effect.purview == (0,)
        assert distinction(system, (1,), purviews=iter(candidates)) == expected


def test_ces_reuses_purviews_across_mechanisms():
    from pyphi import examples
    from pyphi.formalism import iit3
    from test.conftest import IIT_3_CONFIG

    with IIT_3_CONFIG:
        system = System(examples.basic_substrate(), (1, 1, 0))
        candidates = ((0,), (1,), (2,), (0, 1))
        expected = iit3.ces(system, distinctions_kwargs={"purviews": candidates})
        actual = iit3.ces(
            system, sia=expected.sia, distinctions_kwargs={"purviews": iter(candidates)}
        )
        assert len(expected.distinctions) >= 2
        assert actual.distinctions == expected.distinctions
