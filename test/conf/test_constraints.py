"""Options that name a measure, a scheme or a rule, and that have to agree.

Every way of changing the configuration checks that the names are registered and that
the version of IIT accepts them, so that a computation can rely on the settings.
``validate_config=False`` turns off every such check, also the ones for measures and
conventions that a call or a system brings with it.
"""

import sys
from dataclasses import replace
from itertools import product

import pytest

import pyphi
from pyphi import System
from pyphi import examples
from pyphi import resolve_ties
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf.constraints import CHECKED_OPTIONS
from pyphi.conf.registered import REGISTRIES
from pyphi.conf.registered import load_registry
from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings
from pyphi.direction import Direction
from pyphi.exceptions import ConfigurationError
from pyphi.exceptions import MeasureNotCompatibleError
from pyphi.exceptions import UnregisteredValueError
from pyphi.formalism import iit3
from pyphi.models import state_specification
from pyphi.registry import _Registry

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
    for option, registries in REGISTRIES.items()
} | {
    "background_conditioning": {"CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"},
    "mip_search": {"EXACT", "UPPER_BOUND"},
}


# ---- What each version of IIT accepts


@pytest.mark.parametrize("option", sorted(VALUES.keys() - {"iit_version"}))
@pytest.mark.parametrize("preset", sorted(ACCEPTED))
def test_each_version_accepts_only_its_own_values(preset, option):
    accepted = ACCEPTED[preset].get(option, VALUES[option])
    with config.override(getattr(presets, preset)):
        for value in sorted(VALUES[option]):
            if value in accepted:
                with config.override({option: value}):
                    assert getattr(config, option) == value
                continue
            with pytest.raises(ConfigurationError) as raised:
                setattr(config, option, value)
            assert not isinstance(raised.value, UnregisteredValueError)
            message = str(raised.value)
            assert f"{option}={value!r}" in message
            assert f"iit_version={config.iit_version!r}" in message


def test_the_message_says_what_a_version_accepts():
    with pytest.raises(ConfigurationError) as raised:
        config.mechanism_phi_measure = "INTRINSIC_INFORMATION"
    message = str(raised.value)
    assert f"which accepts ['{_GID}']" in message
    assert "'INTRINSIC_INFORMATION' only as system_phi_measure and specif" in message


@pytest.fixture
def own_rule(monkeypatch):
    """Register a rule for ties, as a user can."""
    strategies = resolve_ties.phi_object_tie_resolution_strategies
    monkeypatch.setattr(strategies, "store", {**strategies.store})
    strategies.register("OWN")(lambda analysis: analysis.partition.num_connections_cut())
    return "OWN"


@pytest.mark.parametrize("preset", sorted(ACCEPTED))
@pytest.mark.parametrize(
    "option", ["mechanism_partition_tie_resolution", "system_partition_tie_resolution"]
)
def test_a_rule_of_a_user_decides_between_partitions_that_tie(preset, option, own_rule):
    """It can't choose the minimum partition, whose φ is the smallest."""
    with config.override(getattr(presets, preset)):
        setattr(config, option, ["PHI", own_rule])
        for rules in (own_rule, [own_rule, "PHI"]):
            with pytest.raises(ConfigurationError, match="first rule has to be one of"):
                setattr(config, option, rules)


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
        config.override(getattr(presets, preset)),
        pytest.raises(ConfigurationError, match=f"{rule}.* is not compatible"),
    ):
        config.system_partition_tie_resolution = ["PHI", rule]


# Settings that no version of IIT has, and the Φ that they give for the basic system.
UNSUPPORTED = [
    ("iit3", {"system_partition_scheme": "DIRECTED_SET_PARTITION"}, 2.3125),
    ("iit3", {"background_conditioning": "CAUSAL_MARGINALIZATION"}, 2.3125),
    ("iit4_2026", {"specification_measure": "EMD"}, 1.75),
    ("iit4_2026", {"mechanism_phi_measure": "INTRINSIC_INFORMATION"}, 0.5),
]


@pytest.mark.parametrize(("preset", "options", "big_phi"), UNSUPPORTED)
def test_unsupported_settings_can_be_computed(preset, options, big_phi):
    with config.override(getattr(presets, preset)):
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
        config.override(getattr(presets, preset)),
        pytest.raises(MeasureNotCompatibleError, match=f"{argument}='{name}'"),
    ):
        system.find_mip(Direction.CAUSE, units, units, **given)
    if preset == "iit4_2026":
        with config.override(presets.iit4_2026, validate_config=False):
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
    with config.override(pyphi.iit3):
        with pytest.raises(ConfigurationError, match="CAUSAL_MARGINALIZATION"):
            query(system)
        with config.override(validate_config=False):
            query(system)


# ---- When the check runs


@pytest.fixture
def checks(monkeypatch):
    """Record each check, which imports every module that has a registry."""
    from pyphi.conf import _config

    checked = []
    check = _config.check_settings
    monkeypatch.setattr(
        _config, "check_settings", lambda s: checked.append(s) or check(s)
    )
    return checked


def test_only_changes_of_options_that_have_to_agree_are_checked(checks):
    with config.override(pyphi.iit4_2026):
        del checks[:]
        same = {option: getattr(config, option) for option in CHECKED_OPTIONS}
        with config.override(same, precision=6, repr_verbosity=0):
            assert not checks
            config.purview_tie_resolution = ["PHI", "PURVIEW_SIZE"]
            assert len(checks) == 1


def test_no_check_if_it_is_turned_off(checks):
    with config.override(relation_computation="BOGUS", validate_config=False):
        assert config.relation_computation == "BOGUS"
        assert not checks
        with pytest.raises(UnregisteredValueError, match="BOGUS"):
            config.validate_config = True
        assert len(checks) == 1


# ---- Names

NAMES = {
    name: option
    for name, option in OPTIONS.items()
    if isinstance(option.default, (str, tuple))
}
"""Every option whose value is a name or several names."""


def test_every_name_is_checked():
    """A new option of this kind needs a registry or a list of names."""
    assert NAMES.keys() == VALUES.keys() | {"parallel_backend"}


def test_the_registries_are_those_that_have_the_defaults():
    registries = {
        id(value)
        for name, module in list(sys.modules.items())
        if name.startswith("pyphi.")
        for value in vars(module).values()
        if isinstance(value, _Registry) and value is not resolve_ties
    }
    assert registries >= {
        id(load_registry(*r)) for rs in REGISTRIES.values() for r in rs
    }
    for name, option in NAMES.items():
        default = option.default
        for value in (default,) if isinstance(default, str) else default:
            assert value in VALUES.get(name, option.metadata["limits"].get("one_of"))


def _with_a_bogus_name(option):
    """Yield values with a name that does not exist, in each position."""
    yield "BOGUS"
    if option.endswith("_tie_resolution"):
        yield ["BOGUS"]
        for position in range(3):
            names = ["NORMALIZED_PHI", "PHI"]
            names.insert(position, "BOGUS")
            yield names


@pytest.mark.parametrize("option", NAMES)
def test_a_name_that_does_not_exist_is_refused(option):
    before = config.snapshot()
    for value in _with_a_bogus_name(option):
        with pytest.raises(ConfigurationError) as raised:
            setattr(config, option, value)
        message = str(raised.value)
        assert message.startswith(option)
        assert "'BOGUS'" in message
        # The message lists the names that do.
        current = getattr(config, option)
        assert repr(current if isinstance(current, str) else current[0]) in message
        assert config.snapshot() == before


@pytest.mark.parametrize("option", NAMES)
def test_a_value_that_is_not_a_name_is_refused(option):
    """Also one that cannot be looked up, such as a dictionary."""
    values = [None, 5, 1.5, True, [], {}, {"PHI": 1}, [None], [["PHI"]], ["PHI", 3]]
    before = config.snapshot()
    for value in values:
        with pytest.raises(ConfigurationError, match=option):
            setattr(config, option, value)
        assert config.snapshot() == before, value


def test_the_message_corrects_a_misspelled_name():
    for value in ("NUM_CONNECTION_CUT", "num_connections_cut"):
        with pytest.raises(UnregisteredValueError) as raised:
            config.distinction_phi_normalization = value
        assert "Did you mean 'NUM_CONNECTIONS_CUT'?" in str(raised.value)
    for preset in sorted(ACCEPTED):
        with (
            config.override(getattr(presets, preset)),
            pytest.raises(UnregisteredValueError, match="Did you mean 'INTRINSIC_INF"),
        ):
            config.system_phi_measure = "INTRINSIC_INFORMATIO"


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("mechanism_phi_measure", "KLM"),  # not KLD, which gives other values of φ
        ("mechanism_phi_measure", "ABSOLUTE_INTRINSIC_DIFFERENCE"),
        ("system_partition_scheme", "DIRECTED_BI_SIMPLE"),
    ],
)
def test_the_message_does_not_suggest_another_measure_or_scheme(option, value):
    with pytest.raises(UnregisteredValueError) as raised:
        setattr(config, option, value)
    assert "Did you mean" not in str(raised.value)
    assert "Registered: [" in str(raised.value)


@pytest.mark.parametrize("option", REGISTRIES)
def test_what_a_user_registers_can_be_selected(option, monkeypatch):
    registry = load_registry(*REGISTRIES[option][0])
    monkeypatch.setitem(registry.store, "MINE", registry[sorted(registry)[0]])
    with config.override(validate_config=False):
        settings = replace(Settings(), **{option: "MINE"})
    try:
        config.update(settings)
    except UnregisteredValueError:
        pytest.fail("the name was not found")
    except ConfigurationError:
        pass  # A version of IIT can refuse it.


def test_a_normalization_of_a_user_is_used(monkeypatch):
    registry = state_specification.distinction_phi_normalizations
    with pytest.raises(UnregisteredValueError, match="MINE"):
        config.distinction_phi_normalization = "MINE"
    monkeypatch.setattr(registry, "store", {**registry.store})
    registry.register("MINE")(lambda *_: 0.5)
    with config.override(distinction_phi_normalization="MINE"):
        assert state_specification.normalization_factor(None) == 0.5


def test_a_system_has_no_results_of_another_normalization():
    """Neither inside an override nor after it."""

    def values(system):
        ces = system.ces()
        phis = [float(ces.sia.phi), float(ces.big_phi)]
        return [round(phi, 8) for phi in [*phis, *map(float, ces.distinctions.phis)]]

    with config.override(pyphi.iit4_2026, progress_bars=False):
        system = examples.xor_system()
        before = values(system)
        with config.override(distinction_phi_normalization="NONE"):
            inside = values(examples.xor_system())
            assert values(system) == inside != before
        assert values(system) == before
