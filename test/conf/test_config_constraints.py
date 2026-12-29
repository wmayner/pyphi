"""The options of ``pyphi.config`` that have to agree with one another.

Every way of changing the configuration checks that the version of IIT accepts the
measures, partitions and rules, so that a computation can rely on the settings.
``validate_config=False`` turns off every such check, also the ones for measures and
conventions that a call or a system brings with it.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pytest

import pyphi
from pyphi import System
from pyphi import examples
from pyphi import resolve_ties
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf.registered import REGISTRIES
from pyphi.conf.registered import load_registry
from pyphi.direction import Direction
from pyphi.exceptions import ConfigurationError
from pyphi.exceptions import MeasureNotCompatibleError
from pyphi.exceptions import UnregisteredValueError
from pyphi.formalism import iit3

_GID = "GENERALIZED_INTRINSIC_DIFFERENCE"
_FIRST_RULES = {"NORMALIZED_PHI", "PHI", "SIGNED_NORMALIZED_PHI"}

# What each version accepts. An option that is not listed can have any value.
ACCEPTED = {
    "iit3": {
        "mechanism_phi_measure": {
            *("AID", "EMD", "ENTROPY_DIFFERENCE", "ID"),
            *("KLD", "L1", "MP2Q", "PSQ2"),
        },
        "ces_measure": {"EMD", "SUM_SMALL_PHI"},
        "system_partition_scheme": {
            "DIRECTED_BIPARTITION",
            "DIRECTED_BIPARTITION_CUT_ONE",
        },
        "mechanism_partition_tie_resolution": _FIRST_RULES,
        "system_partition_tie_resolution": {"PHI"},
        "background_conditioning": {"CONDITION_CURRENT_STATE"},
        "mip_search": {"EXACT"},
    },
    "iit4_2023": {
        "mechanism_phi_measure": {_GID},
        "system_phi_measure": {_GID},
        "specification_measure": {
            *(_GID, "INTRINSIC_INFORMATION", "INTRINSIC_SPECIFICATION"),
        },
        "ces_measure": {"SUM_SMALL_PHI"},
        "mechanism_partition_tie_resolution": _FIRST_RULES,
        "system_partition_tie_resolution": _FIRST_RULES,
    },
    "iit4_2026": {
        "mechanism_phi_measure": {_GID},
        "system_phi_measure": {"INTRINSIC_INFORMATION"},
        "specification_measure": {
            *(_GID, "INTRINSIC_INFORMATION", "INTRINSIC_SPECIFICATION"),
        },
        "ces_measure": {"SUM_SMALL_PHI"},
        "mechanism_partition_tie_resolution": _FIRST_RULES,
        "system_partition_tie_resolution": _FIRST_RULES,
    },
}

VALUES = {
    option: {name for registry in registries for name in load_registry(*registry)}
    for option, registries in REGISTRIES["iit"].items()
    if option != "version"
} | {
    "background_conditioning": {"CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"},
    "mip_search": {"EXACT", "UPPER_BOUND"},
}


@pytest.mark.parametrize("option", sorted(VALUES))
@pytest.mark.parametrize("preset", sorted(ACCEPTED))
def test_each_version_accepts_only_its_own_values(preset, option):
    version = presets.canonical(preset)
    accepted = ACCEPTED[preset].get(option, VALUES[option])
    with config.override(**getattr(presets, preset)):
        for value in sorted(VALUES[option]):
            path = f"iit.{option}"
            if value in accepted:
                with config.override({path: value}):
                    assert config[path] == value
                continue
            before = config.snapshot()
            with pytest.raises(ConfigurationError) as raised:
                config[path] = value
            assert not isinstance(raised.value, UnregisteredValueError)
            message = str(raised.value)
            for part in (f"formalism.iit.{option}={value!r}", repr(version)):
                assert part in message
            assert config.snapshot() == before


@pytest.fixture
def own_rule():
    """Register a rule for ties, as a user can."""
    strategies = resolve_ties.phi_object_tie_resolution_strategies
    strategies.register("OWN")(lambda analysis: analysis.partition.num_connections_cut())
    yield "OWN"
    del strategies.store["OWN"]


@pytest.mark.parametrize("preset", sorted(ACCEPTED))
@pytest.mark.parametrize(
    "option", ["mechanism_partition_tie_resolution", "system_partition_tie_resolution"]
)
def test_a_rule_of_a_user_decides_between_partitions_that_tie(preset, option, own_rule):
    """It can't choose the minimum partition, whose φ is the smallest."""
    with config.override(**getattr(presets, preset)):
        config[f"iit.{option}"] = ["PHI", own_rule]
        for rules in (own_rule, [own_rule, "PHI"]):
            with pytest.raises(ConfigurationError, match="first rule has to be one of"):
                config[f"iit.{option}"] = rules


@pytest.mark.parametrize(
    ("preset", "rule"),
    [
        *product(sorted(ACCEPTED), ["PURVIEW_SIZE", "NEGATIVE_PURVIEW_SIZE"]),
        ("iit3", "NEGATIVE_PHI"),
    ],
)
def test_a_rule_that_cannot_decide_between_partitions_of_a_system(preset, rule):
    """They have no purview. Under IIT 3.0, those that tie also have the same Φ."""
    with (
        config.override(**getattr(presets, preset)),
        pytest.raises(ConfigurationError, match=f"{rule}.* is not compatible"),
    ):
        config["iit.system_partition_tie_resolution"] = ["PHI", rule]


def test_the_message_says_what_a_version_accepts():
    with pytest.raises(ConfigurationError) as raised:
        config.mechanism_phi_measure = "INTRINSIC_INFORMATION"
    message = str(raised.value)
    assert f"which accepts ['{_GID}']" in message
    assert "'INTRINSIC_INFORMATION' only as system_phi_measure and specif" in message


@pytest.mark.parametrize("preset", sorted(ACCEPTED))
@pytest.mark.parametrize("option", ["system_phi_measure", "specification_measure"])
def test_a_misspelt_measure_is_found_also_if_the_version_does_not_use_it(preset, option):
    with (
        config.override(**getattr(presets, preset)),
        pytest.raises(UnregisteredValueError, match="Did you mean 'INTRINSIC_INFORMA"),
    ):
        config[f"iit.{option}"] = "INTRINSIC_INFORMATIO"


@pytest.mark.parametrize("version", ["IIT_4_0_2023", "IIT_3_0"])
def test_a_version_needs_its_other_options(version):
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(ConfigurationError, match=f"override.*{version}|{version}"),
    ):
        config["iit.version"] = version


def test_an_installed_snapshot_is_checked():
    before = config.snapshot()
    iit = replace(before.formalism.iit, mechanism_phi_measure="EMD")
    mixed = replace(before, formalism=replace(before.formalism, iit=iit))
    with pytest.raises(ConfigurationError, match="mechanism_phi_measure='EMD'"):
        config.install_snapshot(mixed)
    assert config.snapshot() == before


# Settings that no version of IIT has, and the Φ that they give for the basic system.
UNSUPPORTED = [
    ("iit3", {"system_partition_scheme": "DIRECTED_SET_PARTITION"}, 2.3125),
    ("iit3", {"background_conditioning": "CAUSAL_MARGINALIZATION"}, 2.3125),
    ("iit4_2026", {"specification_measure": "EMD"}, 1.75),
    ("iit4_2026", {"mechanism_phi_measure": "INTRINSIC_INFORMATION"}, 0.5),
]


@pytest.mark.parametrize(("preset", "options", "big_phi"), UNSUPPORTED)
def test_unsupported_settings_can_be_computed(preset, options, big_phi):
    with config.override(**getattr(presets, preset)):
        with pytest.raises(ConfigurationError), config.override(options):
            pass
        with config.override(options, validate_config=False):
            ces = examples.basic_system().ces()
    result = ces.sia.phi if preset == "iit3" else ces.big_phi
    assert float(result) == pytest.approx(big_phi, abs=1e-6)


@pytest.mark.parametrize(
    ("preset", "given"),
    [
        ("iit3", {"mechanism_measure": _GID}),
        ("iit4_2026", {"mechanism_measure": "INTRINSIC_INFORMATION"}),
        ("iit4_2026", {"specification_measure": "EMD"}),
    ],
)
def test_a_measure_given_to_a_call_is_checked(preset, given):
    units = (0, 1, 2)
    system = examples.basic_system()
    ((argument, name),) = given.items()
    with (
        config.override(**getattr(presets, preset)),
        pytest.raises(MeasureNotCompatibleError, match=f"{argument}='{name}'"),
    ):
        system.find_mip(Direction.CAUSE, units, units, **given)
    if preset == "iit4_2026":
        with config.override(**presets.iit4_2026, validate_config=False):
            system.find_mip(Direction.CAUSE, units, units, **given)


@pytest.mark.parametrize(
    "query",
    [
        System.sia,
        System.ces,
        lambda system: iit3.concept(system, (0,)),
        lambda system: system.find_mip(Direction.CAUSE, (0,), (0,)),
    ],
    ids=["sia", "ces", "concept", "find_mip"],
)
def test_a_background_convention_given_to_a_system_is_checked(query):
    system = System(
        examples.basic_substrate(),
        (1, 0, 0),
        subset=(0, 2),
        background_conditioning="CAUSAL_MARGINALIZATION",
    )
    with config.override(**pyphi.iit3):
        with pytest.raises(ConfigurationError, match="CAUSAL_MARGINALIZATION"):
            query(system)
        with config.override(validate_config=False):
            query(system)
