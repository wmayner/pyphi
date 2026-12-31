"""The options themselves: their defaults and the values that they accept."""

import pickle
from dataclasses import FrozenInstanceError
from dataclasses import replace
from enum import IntEnum
from enum import StrEnum

import numpy as np
import pytest
import yaml

from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings
from pyphi.exceptions import ConfigurationError

LEVELS = [name for name in OPTIONS if name.endswith("_evaluation")]


def test_the_default_is_iit_4_2026():
    """This is the only test of the default version, so it applies no preset."""
    settings = Settings()
    assert settings.iit_version == "IIT_4_0_2026"
    assert settings.system_phi_measure == "INTRINSIC_INFORMATION"
    assert settings.mechanism_phi_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"
    assert settings.specification_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"
    assert settings.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
    assert settings.system_partition_scheme == "DIRECTED_SET_PARTITION"
    assert settings.relation_computation == "ANALYTICAL"
    assert settings.precision == 13


def test_the_default_of_actual_causation_is_the_published_definition():
    settings = Settings()
    assert settings.actual_causation_measure == "PMI"
    assert settings.actual_causation_partition_scheme == "JOINT_PARTITION_ALL"
    assert settings.actual_causation_partitioned_repertoire_scheme == "PRODUCT"


def test_nothing_runs_in_parallel_unless_asked():
    settings = Settings()
    assert settings.parallel is False
    off = {name for name in LEVELS if not getattr(settings, name)["parallel"]}
    assert off == {"parallel_mechanism_partition_evaluation"}


def test_settings_cannot_be_changed():
    settings = Settings()
    with pytest.raises(FrozenInstanceError):
        settings.precision = 6
    with pytest.raises(TypeError):
        settings.parallel_purview_evaluation["parallel"] = False
    assert settings == Settings()


@pytest.mark.parametrize(
    "option", [name for name in OPTIONS if name.endswith("_tie_resolution")]
)
def test_a_list_is_copied(option):
    rules = ["PHI", "PARTITION_LEX"]
    settings = Settings(**{option: rules})
    rules.append("PURVIEW_SIZE")
    assert getattr(settings, option) == ("PHI", "PARTITION_LEX")


def test_equal_settings_are_the_same_key():
    settings = Settings(precision=6, parallel_purview_evaluation={"chunksize": 2})
    copy = pickle.loads(pickle.dumps(settings))
    assert copy == settings
    assert {settings: "found"}[copy] == "found"
    assert settings != Settings(precision=6)


def test_settings_print_as_a_configuration_file():
    settings = Settings(iit_version="IIT_3_0", purview_tie_resolution=["PHI", "OTHER"])
    assert Settings(**yaml.safe_load(repr(settings))) == settings


def test_settings_that_can_change_a_result():
    settings = Settings(precision=6, parallel=True)
    other = replace(settings, repr_verbosity=0, parallel_workers=2)
    assert settings.affecting_results() == other.affecting_results()
    assert settings.affecting_results()["precision"] == 6
    assert "parallel" not in settings.affecting_results()
    assert settings.diff(other) == {
        "repr_verbosity": (2, 0),
        "parallel_workers": (-1, 2),
    }


@pytest.mark.parametrize("name", LEVELS)
def test_a_level_keeps_the_defaults_of_what_is_left_out(name):
    level = getattr(Settings(**{name: {"chunksize": 7}}), name)
    assert level == {**OPTIONS[name].default, "chunksize": 7}


def test_members_of_an_enumeration_become_their_values():
    class Rule(StrEnum):
        PHI = "PHI"

    class Verbosity(IntEnum):
        LOW = 1

    settings = Settings(
        repr_verbosity=Verbosity.LOW,
        purview_tie_resolution=Rule.PHI,
        system_partition_tie_resolution=[Rule.PHI, "PARTITION_LEX"],
    )
    assert yaml.safe_load(repr(settings)) == {
        **yaml.safe_load(repr(Settings())),
        "repr_verbosity": 1,
        "purview_tie_resolution": "PHI",
        "system_partition_tie_resolution": ["PHI", "PARTITION_LEX"],
    }


def test_numpy_numbers_become_numbers_of_python():
    settings = Settings(
        parallel=np.True_,
        precision=np.int64(6),
        parallel_purview_evaluation={"parallel": np.False_, "chunksize": np.int64(4)},
    )
    assert settings.parallel is True
    assert type(settings.precision) is int
    assert settings.parallel_purview_evaluation["parallel"] is False
    assert type(settings.parallel_purview_evaluation["chunksize"]) is int


@pytest.mark.parametrize(
    ("option", "values"),
    [
        ("repr_verbosity", [0, 1, 2, 3, 4]),
        ("precision", [0, 13, 20]),
        ("parallel_workers", [-2, -1, 1, 8]),
        # Tasks of a campaign that are allowed too little memory to cache get 0.
        ("maximum_cache_memory_bytes", [None, 0, 10**9]),
        ("maximum_cache_memory_percentage", [0, 100]),
        ("label_separator", [None, "", ", "]),
    ],
)
def test_accepted_values(option, values):
    for value in values:
        assert getattr(Settings(**{option: value}), option) == value


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("precision", "six", "must be int; got str"),
        ("precision", 6.0, "must be int; got float"),
        ("precision", -1, "at least 0"),
        ("parallel", 1, "must be bool; got int"),
        ("parallel", "no", "must be bool; got str"),
        ("parallel_workers", 0, "must not be 0"),
        ("parallel_workers", None, "must be int; got NoneType"),
        ("parallel_backend", "nope", "is not one of"),
        ("mip_search", ["EXACT"], "must be str; got tuple"),
        ("repr_verbosity", True, "must be int; got bool"),
        ("repr_verbosity", 5, "at least 0 and at most 4"),
        ("repr_max_table_rows", -1, "at least 0"),
        ("maximum_cache_memory_percentage", 200, "at least 0 and at most 100"),
        ("maximum_cache_memory_bytes", -5, "at least 0"),
        ("label_separator", 3, "must be str | None"),
        ("parallel_purview_evaluation", False, "mapping, such as {'parallel': False}"),
        ("parallel_purview_evaluation", {"parallel": "no"}, "['parallel'] must be bool"),
        ("parallel_purview_evaluation", {"chunksize": 0}, "['chunksize'] must be at"),
        ("parallel_purview_evaluation", {"chunksiz": 4}, "unknown key(s) ['chunksiz']"),
    ],
)
def test_refused_values(option, value, message):
    with pytest.raises(ConfigurationError) as raised:
        Settings(**{option: value})
    assert str(raised.value).startswith(option)
    assert message in str(raised.value)
