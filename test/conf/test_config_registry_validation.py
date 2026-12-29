"""An option that names a registry entry is checked when it is written.

A name that nothing is registered under raises ``ConfigurationError`` at the
write, whichever way the option is written, and leaves the configuration
unchanged. The registries are read at the time of the write, so an entry a
user registers after import can be selected.
"""

from __future__ import annotations

import sys
from dataclasses import MISSING
from dataclasses import fields

import pytest
import yaml

from pyphi.conf import ActualCausationConfig
from pyphi.conf import IITConfig
from pyphi.conf import InfrastructureConfig
from pyphi.conf import config
from pyphi.conf._field_routing import FIELD_TO_LAYER
from pyphi.conf.registered import REGISTRIES
from pyphi.exceptions import ConfigurationError
from pyphi.exceptions import UnregisteredValueError
from pyphi.registry import _Registry

# (option path as written to ``config[...]``, a value nothing is registered
# under). Sequence-valued options are tried with the unregistered name in
# each position.
UNREGISTERED = [
    ("iit.version", "IIT_9_9"),
    ("iit.mechanism_phi_measure", "BOGUS"),
    ("iit.system_phi_measure", "BOGUS"),
    ("iit.specification_measure", "BOGUS"),
    ("iit.ces_measure", "BOGUS"),
    ("iit.mechanism_partition_scheme", "BOGUS"),
    ("iit.system_partition_scheme", "BOGUS"),
    ("iit.mip_search", "BOGUS"),
    ("iit.distinction_phi_normalization", "BOGUS"),
    ("iit.relation_computation", "BOGUS"),
    ("iit.background_conditioning", "BOGUS"),
    ("iit.purview_state_tie_resolution", "BOGUS"),
    ("iit.purview_state_tie_resolution", ["BOGUS", "PHI"]),
    ("iit.purview_state_tie_resolution", ["PHI", "BOGUS"]),
    ("iit.mechanism_partition_tie_resolution", "BOGUS"),
    ("iit.mechanism_partition_tie_resolution", ["BOGUS", "NEGATIVE_PHI"]),
    ("iit.mechanism_partition_tie_resolution", ["NORMALIZED_PHI", "BOGUS"]),
    ("iit.purview_tie_resolution", "BOGUS"),
    ("iit.purview_tie_resolution", ["BOGUS", "PURVIEW_SIZE"]),
    ("iit.purview_tie_resolution", ["PHI", "BOGUS"]),
    ("iit.system_partition_tie_resolution", "BOGUS"),
    ("iit.system_partition_tie_resolution", ["BOGUS", "PARTITION_LEX"]),
    (
        "iit.system_partition_tie_resolution",
        ["NORMALIZED_PHI", "BOGUS", "PARTITION_LEX"],
    ),
    ("iit.system_partition_tie_resolution", ["NORMALIZED_PHI", "NEGATIVE_PHI", "BOGUS"]),
    ("actual_causation.actual_causation_measure", "BOGUS"),
    ("actual_causation.mechanism_partition_scheme", "BOGUS"),
    ("actual_causation.partitioned_repertoire_scheme", "BOGUS"),
    ("infrastructure.parallel_backend", "BOGUS"),
]


def _full_path(path: str) -> str:
    """The dotted path an error message names for the option at ``path``."""
    head = path.partition(".")[0]
    return f"formalism.{path}" if head in ("iit", "actual_causation") else path


def _yaml_document(path: str, value: object) -> str:
    """A nested-format config file that sets only the option at ``path``."""
    *sections, leaf = _full_path(path).split(".")
    document: dict = {leaf: value}
    for section in reversed(sections):
        document = {section: document}
    return yaml.safe_dump(document)


def _assert_rejected(write, path: str, value: object) -> None:
    before = config.snapshot()
    with pytest.raises(ConfigurationError) as raised:
        write()
    message = str(raised.value)
    assert _full_path(path) in message
    bogus = value if isinstance(value, str) else next(v for v in value if "BOGUS" in v)  # type: ignore[union-attr]
    assert repr(bogus) in message
    assert config.snapshot() == before


@pytest.mark.parametrize(("path", "value"), UNREGISTERED)
class TestAnUnregisteredNameIsRejectedAtTheWrite:
    def test_override_by_path(self, path, value):
        def write():
            with config.override({path: value}):
                pytest.fail("the override was entered")

        _assert_rejected(write, path, value)

    def test_item_assignment(self, path, value):
        def write():
            config[path] = value

        _assert_rejected(write, path, value)

    def test_yaml_load(self, path, value, tmp_path):
        file = tmp_path / "config.yml"
        file.write_text(_yaml_document(path, value))
        _assert_rejected(lambda: config.load_yaml(file), path, value)


# The options whose bare name belongs to one layer, and so can be written by
# attribute assignment and as a keyword of ``config.override``.
# ``mechanism_partition_scheme`` is in both formalism sub-namespaces.
UNREGISTERED_BY_FLAT_NAME = [
    (path, value)
    for path, value in UNREGISTERED
    if path.rpartition(".")[2] in FIELD_TO_LAYER
]


def test_only_the_shared_option_has_no_flat_name():
    without = {path for path, _ in UNREGISTERED} - {
        path for path, _ in UNREGISTERED_BY_FLAT_NAME
    }
    assert without == {
        "iit.mechanism_partition_scheme",
        "actual_causation.mechanism_partition_scheme",
    }


@pytest.mark.parametrize(("path", "value"), UNREGISTERED_BY_FLAT_NAME)
class TestAnUnregisteredNameIsRejectedByFlatName:
    def test_attribute_assignment(self, path, value):
        leaf = path.rpartition(".")[2]
        _assert_rejected(lambda: setattr(config, leaf, value), path, value)

    def test_keyword_override(self, path, value):
        leaf = path.rpartition(".")[2]

        def write():
            with config.override(**{leaf: value}):
                pytest.fail("the override was entered")

        _assert_rejected(write, path, value)


def _string_options() -> list[str]:
    """Every option whose default is a string or a sequence of strings."""
    paths = []
    for cls, prefix in (
        (IITConfig, "iit"),
        (ActualCausationConfig, "actual_causation"),
        (InfrastructureConfig, "infrastructure"),
    ):
        for field in fields(cls):
            default = (
                field.default
                if field.default is not MISSING
                else field.default_factory()  # type: ignore[misc]
            )
            if isinstance(default, str) or (
                isinstance(default, tuple)
                and default
                and all(isinstance(entry, str) for entry in default)
            ):
                paths.append(f"{prefix}.{field.name}")
    return paths


# String options that are free text, not names of registered things.
FREE_TEXT_OPTIONS = {"infrastructure.label_separator"}


def test_every_option_that_names_something_is_in_the_table():
    """A new string-valued option must either be checked against what is
    registered, and so be listed in ``UNREGISTERED``, or be declared free
    text."""
    tested = {path for path, _ in UNREGISTERED}
    assert set(_string_options()) - FREE_TEXT_OPTIONS == tested


@pytest.mark.parametrize("path", sorted(set(_string_options()) - FREE_TEXT_OPTIONS))
def test_the_error_is_a_configuration_error_naming_the_registered_values(path):
    with pytest.raises(ConfigurationError) as raised:
        config[path] = "BOGUS"
    current = config[path]
    registered = current if isinstance(current, str) else current[0]
    assert repr(registered) in str(raised.value)


# Values that are not names. A configuration file can supply any of them,
# and the unhashable ones cannot be looked up in a set of registered names.
NOT_NAMES = [
    None,
    5,
    1.5,
    True,
    [],
    {},
    ["BOGUS"],
    {"BOGUS": 1},
    [None],
    [["PHI"]],
    ["PHI", 3],
]


def _assert_not_a_name(write, path: str, value: object) -> None:
    before = config.snapshot()
    with pytest.raises(ConfigurationError) as raised:
        write()
    assert _full_path(path) in str(raised.value), value
    assert config.snapshot() == before, value


@pytest.mark.parametrize("path", sorted(set(_string_options()) - FREE_TEXT_OPTIONS))
class TestAValueThatIsNotANameIsRejected:
    """A list, a mapping or a number where a name belongs is a
    ``ConfigurationError`` like any other unregistered value, not a
    ``TypeError`` from looking it up."""

    def test_item_assignment(self, path):
        for value in NOT_NAMES:

            def write(value=value):
                config[path] = value

            _assert_not_a_name(write, path, value)

    def test_override_by_path(self, path):
        for value in NOT_NAMES:

            def write(value=value):
                with config.override({path: value}):
                    pytest.fail("the override was entered")

            _assert_not_a_name(write, path, value)

    def test_yaml_load(self, path, tmp_path):
        file = tmp_path / "config.yml"
        for value in NOT_NAMES:
            file.write_text(_yaml_document(path, value))
            _assert_not_a_name(lambda: config.load_yaml(file), path, value)


class TestARegisteredEntryCanBeSelected:
    """The registries, not a fixed list, define the accepted values."""

    def test_distinction_phi_normalization(self):
        from pyphi.models import state_specification

        registry = state_specification.distinction_phi_normalizations

        with (
            pytest.raises(UnregisteredValueError, match="not a registered"),
            config.override(distinction_phi_normalization="MY_NORM"),
        ):
            pass

        @registry.register("MY_NORM")
        def half(partition, alphabet_sizes, direction):
            return 0.5

        try:
            assert "MY_NORM" in registry
            with config.override(distinction_phi_normalization="MY_NORM"):
                assert config.formalism.iit.distinction_phi_normalization == "MY_NORM"
                assert state_specification.normalization_factor(None) == 0.5
            config["iit.distinction_phi_normalization"] = "MY_NORM"
            assert config.distinction_phi_normalization == "MY_NORM"
        finally:
            config["iit.distinction_phi_normalization"] = "NUM_CONNECTIONS_CUT"
            registry.store.pop("MY_NORM", None)
        assert set(registry) == {"NONE", "NUM_CONNECTIONS_CUT"}

    def test_distinction_phi_normalization_from_a_file(self, tmp_path):
        from pyphi.models.state_specification import distinction_phi_normalizations

        file = tmp_path / "config.yml"
        file.write_text(_yaml_document("iit.distinction_phi_normalization", "MY_NORM"))
        before = config.snapshot()
        distinction_phi_normalizations.register("MY_NORM")(lambda *_: 0.5)
        try:
            config.load_yaml(file)
            assert config.distinction_phi_normalization == "MY_NORM"
        finally:
            config.install_snapshot(before)
            distinction_phi_normalizations.store.pop("MY_NORM", None)

    def test_relation_computation(self):
        from pyphi.relations import relation_computations

        relation_computations.register("MY_RELATIONS")(lambda *_args, **_kwargs: None)
        try:
            with config.override(relation_computation="MY_RELATIONS"):
                assert config.formalism.iit.relation_computation == "MY_RELATIONS"
        finally:
            relation_computations.store.pop("MY_RELATIONS", None)
        with (
            pytest.raises(UnregisteredValueError, match="relation_computation"),
            config.override(relation_computation="MY_RELATIONS"),
        ):
            pass

    def test_partitioned_repertoire_scheme(self):
        from pyphi.formalism.actual_causation.compute import (
            partitioned_repertoire_schemes,
        )

        path = "actual_causation.partitioned_repertoire_scheme"
        partitioned_repertoire_schemes.register("MY_SCHEME")(lambda *_args: None)
        try:
            with config.override({path: "MY_SCHEME"}):
                assert config[path] == "MY_SCHEME"
        finally:
            partitioned_repertoire_schemes.store.pop("MY_SCHEME", None)
        with (
            pytest.raises(UnregisteredValueError, match="partitioned_repertoire_scheme"),
            config.override({path: "MY_SCHEME"}),
        ):
            pass

    def test_the_message_suggests_the_closest_registered_name(self):
        with pytest.raises(UnregisteredValueError) as raised:
            config.distinction_phi_normalization = "NUM_CONNECTION_CUT"
        message = str(raised.value)
        assert "formalism.iit.distinction_phi_normalization" in message
        assert "Did you mean 'NUM_CONNECTIONS_CUT'?" in message
        assert "'NONE'" in message

    def test_validate_config_false_skips_the_registry_check(self):
        """As for every registry-keyed option, the check is part of
        ``validate_config``."""
        with config.override(relation_computation="BOGUS", validate_config=False):
            assert config.formalism.iit.relation_computation == "BOGUS"


@pytest.mark.parametrize("section", ["iit", "actual_causation"])
def test_the_table_of_registries_lists_every_option_that_names_an_entry(section):
    registries = [
        value
        for name, module in list(sys.modules.items())
        if name.startswith("pyphi.")
        for value in vars(module).values()
        if isinstance(value, _Registry)
    ]
    options = getattr(config.formalism, section)
    naming_an_entry = set()
    for field in fields(options):
        value = getattr(options, field.name)
        names = (value,) if isinstance(value, str) else value
        if isinstance(names, tuple) and any(
            name in registry for name in names for registry in registries
        ):
            naming_an_entry.add(field.name)
    assert naming_an_entry == set(REGISTRIES[section])
