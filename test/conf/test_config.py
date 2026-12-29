"""Reading and changing options with ``pyphi.config``."""

import contextvars
import inspect
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

import pyphi
from pyphi import examples
from pyphi.conf import _config
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._former_names import REMOVED
from pyphi.conf._former_names import RENAMED
from pyphi.conf._former_names import advice
from pyphi.conf._helpers import PARALLEL_KWARGS
from pyphi.conf._helpers import parallel_kwargs
from pyphi.conf._helpers import parallel_overrides
from pyphi.conf._helpers import reject_unknown_kwargs
from pyphi.conf.settings import OPTIONS
from pyphi.exceptions import ConfigurationError
from pyphi.exceptions import UnregisteredValueError
from pyphi.parallel import map_fold


def assign(name, value):
    setattr(config, name, value)


def update(name, value):
    config.update({name: value})


def override(name, value):
    with config.override({name: value}):
        pytest.fail("the block was entered")


WAYS = pytest.mark.parametrize("change", [assign, update, override])


# ---- Changing options


@pytest.mark.parametrize("option", OPTIONS)
def test_each_option_can_be_read_and_set(option):
    value = getattr(config, option)
    assert value == getattr(config.snapshot(), option)
    setattr(config, option, value)
    assert getattr(config, option) == value


def test_an_override_ends_with_its_block():
    before = config.snapshot()
    with config.override({"precision": 6, "parallel": True}, precision=7):
        assert (config.precision, config.parallel) == (7, True)
        with config.override(precision=8):
            assert (config.precision, config.parallel) == (8, True)
        config.precision = 9
        config.update(repr_verbosity=0)
        assert (config.precision, config.repr_verbosity) == (9, 0)
    assert config.snapshot() == before


def test_an_override_with_the_present_values_keeps_the_settings():
    """Analyses open such blocks often, and results then share their settings."""
    settings = config.snapshot()
    with config.override(settings, precision=settings.precision):
        assert config.snapshot() is settings


def test_an_override_can_be_used_again_and_inside_itself():
    @config.override(precision=6)
    def count_down(n):
        assert config.precision == 6
        return count_down(n - 1) if n else config.precision

    before = config.precision
    assert count_down(2) == 6
    block = config.override(precision=7)
    with block, block:
        assert config.precision == 7
    assert config.precision == before


@pytest.mark.parametrize("settings", ["iit3", "", ["precision"], 6, config])
@pytest.mark.parametrize("change", [config.override, config.update])
def test_settings_that_are_not_options_with_values_are_refused(change, settings):
    message = r"such as pyphi\.iit3, or settings from pyphi\.config\.snapshot\(\)"
    with pytest.raises(TypeError, match=message):
        change(settings)


def test_the_settings_of_a_result_can_be_used_again():
    substrate = examples.basic_substrate()
    with config.override(pyphi.iit3, precision=5):
        saved = pyphi.analyze(substrate, (1, 0, 0), compute="sia").config
    before = config.snapshot()
    assert before.iit_version == "IIT_4_0_2026"
    with config.override(saved):
        assert config.snapshot().affecting_results() == saved.affecting_results()
        with config.override(saved, precision=7, repr_verbosity=0):
            assert config.snapshot() == replace(saved, precision=7, repr_verbosity=0)
    with config.override(saved.as_dict()):
        assert config.snapshot() == saved
    assert config.snapshot() == before


def test_update_changes_the_settings_of_the_process():
    before = config.snapshot()
    try:
        contextvars.Context().run(config.update, pyphi.iit3, precision=7)
        assert contextvars.Context().run(config.snapshot).iit_version == "IIT_3_0"
        assert contextvars.Context().run(lambda: config.precision) == 7
        contextvars.Context().run(config.update, before)
        assert contextvars.Context().run(config.snapshot) == before
    finally:
        _config._process_settings = _config.Settings()


# ---- Changes that fail


@WAYS
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("precision", "six"),
        ("precison", 6),
        ("ces_measure", "BOGUS"),
        ("ces_measure", "EMD"),
        ("iit_version", "IIT_3_0"),
    ],
)
def test_a_change_that_fails_has_no_effect(change, option, value):
    before = config.snapshot()
    with pytest.raises(ConfigurationError, match=option):
        change(option, value)
    assert config.snapshot() == before
    with pytest.raises(ConfigurationError, match=option):
        config.update({"repr_verbosity": 0, option: value})
    assert config.snapshot() == before


@WAYS
def test_any_error_in_the_check_leaves_the_settings_as_they_were(change, monkeypatch):
    def fail(_):
        raise RuntimeError("the check failed")

    before = config.snapshot()
    monkeypatch.setattr(_config, "check_settings", fail)
    with pytest.raises(RuntimeError, match="the check failed"):
        change("purview_tie_resolution", ["PHI", "PURVIEW_SIZE"])
    assert config.snapshot() == before


def test_every_unknown_option_is_in_the_message():
    with pytest.raises(ConfigurationError) as raised:
        config.update({"precison": 6, 3: 4, "PARALLEL": True})
    lines = str(raised.value).splitlines()
    assert lines[0] == "Unknown option 'precison'. Did you mean precision?"
    assert lines[1].startswith("Unknown option 3. See the 2.0 migration guide")
    assert lines[2] == "Unknown option 'PARALLEL'. It is now parallel."


@WAYS
def test_a_value_of_another_type_is_refused_also_if_it_is_equal(change):
    settings = config.snapshot()
    for option, value in (
        ("parallel", int(settings.parallel)),
        ("precision", float(settings.precision)),
    ):
        with pytest.raises(ConfigurationError, match=f"{option} must be"):
            change(option, value)
    assert config.snapshot() is settings


@pytest.mark.parametrize("change", [assign, update, override])
@pytest.mark.parametrize("name", ["iit3", "iit4_2023"])
def test_a_version_alone_is_refused_with_advice_to_use_its_preset(change, name):
    version = presets.canonical(name)
    with pytest.raises(ConfigurationError) as raised:
        change("iit_version", version)
    message = str(raised.value)
    assert f"pyphi.config.override(pyphi.{name})" in message
    assert f"pyphi.config.update(pyphi.{name})" in message
    assert f"formalism={version!r}" in message


@pytest.mark.parametrize("version", [4.0, "IIT_4_0"])
def test_a_version_that_does_not_exist_recommends_a_preset(version):
    with pytest.raises(ConfigurationError, match="iit_version"):
        config.iit_version = version
    with pytest.raises(UnregisteredValueError, match=r"override\(pyphi\.iit4_2023\)"):
        config.iit_version = "IIT_4_0"


def test_options_that_must_agree_have_to_change_together():
    changes = {
        "iit_version": "IIT_4_0_2023",
        "system_phi_measure": "INTRINSIC_INFORMATON",
    }
    with pytest.raises(ConfigurationError, match="cannot change one assignment at a"):
        config.mechanism_phi_measure = "EMD"
    with pytest.raises(UnregisteredValueError) as raised:
        config.mechanism_phi_measure = changes["system_phi_measure"]
    assert "Did you mean 'INTRINSIC_INFORMATION'" in str(raised.value)
    assert "one assignment" not in str(raised.value)
    changes["system_phi_measure"] = "GENERALIZED_INTRINSIC_DIFFERENCE"
    with config.override():
        config.update(changes)
        assert config.iit_version == "IIT_4_0_2023"


def test_a_preset_or_a_result_with_options_that_do_not_agree_is_refused():
    before = config.snapshot()
    with config.override(validate_config=False, mechanism_phi_measure="EMD"):
        mixed = config.snapshot()
    for change in (config.update, lambda s: config.override(s).__enter__()):
        with pytest.raises(ConfigurationError, match="mechanism_phi_measure='EMD'"):
            change(replace(mixed, validate_config=True))
        assert config.snapshot() == before


# ---- Names that options had before


def test_former_names_are_not_names_of_options():
    assert not OPTIONS.keys() & {name.rpartition(".")[2] for name in RENAMED} - {
        "mechanism_partition_scheme"  # still the name of the option for IIT
    }
    assert not OPTIONS.keys() & REMOVED.keys()
    for new in RENAMED.values():
        assert set(new.split(" and ")) <= OPTIONS.keys()


# The options of PyPhi 1.2.0 and 1.2.1.
OPTIONS_OF_1_2 = {
    *("ASSUME_CUTS_CANNOT_CREATE_NEW_CONCEPTS", "CACHE_POTENTIAL_PURVIEWS"),
    *("CACHE_REPERTOIRES", "CACHE_SIAS", "CACHING_BACKEND"),
    *("CLEAR_SUBSYSTEM_CACHES_AFTER_COMPUTING_SIA", "CUT_ONE_APPROXIMATION"),
    *("FS_CACHE_DIRECTORY", "FS_CACHE_VERBOSITY", "LOG_FILE", "LOG_FILE_LEVEL"),
    *("LOG_STDOUT_LEVEL", "MAXIMUM_CACHE_MEMORY_PERCENTAGE", "MEASURE"),
    *("MONGODB_CONFIG", "NUMBER_OF_CORES", "PARALLEL_COMPLEX_EVALUATION"),
    *("PARALLEL_CONCEPT_EVALUATION", "PARALLEL_CUT_EVALUATION", "PARTITION_TYPE"),
    *("PICK_SMALLEST_PURVIEW", "PRECISION", "PRINT_FRACTIONS", "PROGRESS_BARS"),
    *("REDIS_CACHE", "REDIS_CONFIG", "REPR_VERBOSITY"),
    *("SINGLE_MICRO_NODES_WITH_SELFLOOPS_HAVE_PHI", "SYSTEM_CUTS"),
    *("USE_SMALL_PHI_DIFFERENCE_FOR_CES_DISTANCE", "VALIDATE_CONDITIONAL_INDEPENDENCE"),
    *("VALIDATE_SUBSYSTEM_STATES", "WELCOME_OFF"),
}

# The options of the release candidates of PyPhi 2.0, by their groups.
OPTIONS_OF_THE_RELEASE_CANDIDATES = {
    "formalism.iit": """
        assume_partitions_cannot_create_new_concepts background_conditioning
        ces_measure distinction_phi_normalization mechanism_partition_scheme
        mechanism_phi_measure mip_tie_resolution purview_tie_resolution
        relation_computation shortcircuit_distinctions shortcircuit_sia
        sia_tie_resolution single_micro_nodes_with_selfloops_have_phi
        specification_measure state_tie_resolution system_partition_include_total
        system_partition_scheme system_phi_measure version""",
    "formalism.actual_causation": """
        alpha_aggregation alpha_measure background_scheme mechanism_partition_scheme
        partitioned_repertoire_scheme version""",
    "infrastructure": """
        agent_note_off cache_macro_construction cache_potential_purviews
        cache_repertoires clear_system_caches_after_computing_sia disk_cache_results
        label_separator memory_ceiling_bytes memory_ceiling_percentage parallel
        parallel_backend parallel_complex_evaluation parallel_distinction_evaluation
        parallel_macro_system_evaluation parallel_mechanism_partition_evaluation
        parallel_partition_evaluation parallel_purview_evaluation
        parallel_relation_evaluation parallel_workers print_fractions progress_bars
        repr_max_table_rows repr_verbosity validate_conditional_independence
        validate_config validate_connectivity validate_phi_bounds
        validate_system_states welcome_off""",
    "numerics": "precision",
}
FORMER_NAMES = sorted(
    {*OPTIONS_OF_1_2, *RENAMED, *REMOVED}
    | {
        f"{group}.{name}"
        for group, names in OPTIONS_OF_THE_RELEASE_CANDIDATES.items()
        for name in names.split()
    }
)


def errors(name):
    """Yield the error of each way to use a name that is not that of an option."""
    for change in (assign, update, override, lambda name, _: config[name]):
        with pytest.raises(ConfigurationError) as raised:
            change(name, 1)
        yield str(raised.value)
    if "." not in name:
        for owner in (config, config.snapshot()):
            with pytest.raises(AttributeError) as raised:
                getattr(owner, name)
            yield str(raised.value)


@pytest.mark.parametrize("name", FORMER_NAMES)
def test_every_former_name_is_an_error_that_says_what_to_write(name):
    """With its group, with a part of it or without it, and in upper or lower case."""
    path = name.lower()
    option = path.rpartition(".")[2]
    if path in RENAMED:
        answer = f"It is now {RENAMED[path]}."
    elif path in REMOVED or option in REMOVED:
        answer = "PyPhi 2.0 removed it"
    else:
        answer = f"It is now {RENAMED.get(option, option)}."
        assert RENAMED.get(option, option) in OPTIONS
    spellings = {name, name.upper(), path, path.removeprefix("formalism.")}
    if path != "formalism.actual_causation.version":  # `version` was that of IIT
        spellings |= {option, option.upper()}
    for spelling in spellings - OPTIONS.keys():
        if spelling.lower() == "mechanism_partition_scheme":
            continue  # the name of the option for IIT
        for message in errors(spelling):
            assert answer in message, spelling


@pytest.mark.parametrize(
    "group", ["formalism", "iit", "actual_causation", *OPTIONS_OF_THE_RELEASE_CANDIDATES]
)
def test_a_former_group_is_an_error_with_the_new_names(group):
    messages = [*errors(group)]
    if group in ("iit", "actual_causation"):
        with pytest.raises(KeyError) as raised:
            pyphi.iit3[group]
        messages.append(str(raised.value))
    for message in messages:
        assert "Options are no longer in groups, so write pyphi.config.prec" in message
        for former, new in RENAMED.items():
            if f".{group}." in f".{former}":
                assert f"{former.partition(f'{group}.')[2]} is now {new}" in message


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("precison", "Did you mean precision?"),
        ("PRECISION", "It is now precision."),
        ("MECHANISM_PARTITION_SCHEME", "It is now mechanism_partition_scheme."),
        ("sia_tie_resolution", "It is now system_partition_tie_resolution."),
        ("IIT_VERSION", "It is now iit_version."),
        ("LOG_FILE", "PyPhi 2.0 removed it: call pyphi.enable_logging(level, file)."),
        ("background_scheme", "PyPhi 2.0 removed it: it had a single value"),
        ("numerics", "Options are no longer in groups, so write pyphi.config.precision"),
        ("formalism", "iit.version is now iit_version"),
        ("iit", "Some have a new name: version is now iit_version"),
        ("version", "It is now iit_version."),
        ("completely_different", "See the 2.0 migration guide"),
    ],
)
def test_advice_when_reading(name, message):
    for owner in (config, config.snapshot()):
        with pytest.raises(AttributeError) as raised:
            getattr(owner, name)
        assert message in str(raised.value)


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("precision", "Write pyphi.config.precision."),
        ("numerics.precision", "It is now precision."),
        ("iit.version", "It is now iit_version."),
        ("formalism.iit.version", "It is now iit_version."),
        ("iit.mechanism_partition_scheme", "It is now mechanism_partition_scheme."),
        ("actual_causation.mechanism_partition_scheme", "It is now actual_causation_p"),
        ("actual_causation.version", "PyPhi 2.0 removed it: actual causation has a"),
        ("infrastructure.memory_ceiling_bytes", "It is now maximum_cache_memory_bytes."),
        (0, "pyphi.config.snapshot().as_dict() returns all of them by name."),
    ],
)
def test_options_are_not_read_or_set_by_item(path, message):
    with pytest.raises(ConfigurationError, match=re.escape(message)):
        config[path]
    with pytest.raises(ConfigurationError, match=re.escape(message)):
        config[path] = 6
    assert config.precision != 6


PAGES = Path(__file__).parents[2] / "docs/migration"


def test_the_page_for_release_candidates_lists_every_new_name():
    text = (PAGES / "from-release-candidates.md").read_text(encoding="utf-8")
    rows = [row.split("|") for row in text.splitlines() if row.startswith("| ")]
    for former, new in RENAMED.items():
        if "." in former:
            assert any(
                f"`{former}`" in row[1] and f"`{new}`" in row[2] for row in rows
            ), former


def test_the_migration_guide_lists_every_option_of_earlier_versions():
    text = (PAGES / "migration-2.0.md").read_text(encoding="utf-8")

    def rows(header):
        table = text.split(f"| {header} option | 2.0 option |", 1)[1].split("\n\n")[0]
        for row in table.splitlines()[2:]:
            _, former, new, *_ = row.split("|")
            yield from ((n, new) for n in re.findall(r"`([A-Z_0-9]+)`", former))

    released = dict(rows("PyPhi 1.2.x"))
    assert released.keys() == OPTIONS_OF_1_2
    for name, new in (released | dict(rows("Development"))).items():
        text = advice(name, OPTIONS)
        assert text.startswith(("It is now", "PyPhi 2.0 removed it")), name
        for option in re.findall(r"It is now (.*)\.", text):
            assert all(f"`{o}`" in new for o in option.split(" and ")), name


# ---- Threads, generators and coroutines


def test_overrides_in_other_threads_are_independent():
    names = ("IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026")
    barrier = Barrier(len(names))
    before = config.snapshot()

    @config.override(progress_bars=False)
    def check(version, precision):
        outside = config.precision
        for _ in range(40):
            with config.override(presets.by_name[version], precision=precision):
                barrier.wait(timeout=10)
                assert (config.iit_version, config.precision) == (version, precision)
                config.precision = precision + 1
                barrier.wait(timeout=10)
                assert config.precision == precision + 1
            assert config.precision == outside

    with ThreadPoolExecutor(max_workers=len(names)) as executor:
        for future in [executor.submit(check, n, i + 6) for i, n in enumerate(names)]:
            future.result()
    assert config.snapshot() == before


def test_an_assignment_outside_a_block_applies_to_every_thread():
    def run_outside(function, *args):
        return contextvars.Context().run(function, *args)

    before = run_outside(lambda: config.progress_bars)
    try:
        # On free-threaded Python, a thread that starts in a block inherits its settings.
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(int).result()
            run_outside(assign, "progress_bars", False)
            with config.override(progress_bars=True):
                assert executor.submit(lambda: config.progress_bars).result() is False
                assert run_outside(lambda: config.progress_bars) is False
                assert config.progress_bars is True
    finally:
        run_outside(assign, "progress_bars", before)


def _steps(precision, error=None):
    with config.override(precision=precision):
        yield config.precision
        if error is not None:
            raise error
        yield config.precision


def test_blocks_that_end_in_another_order_are_an_error():
    before = config.snapshot()
    with pytest.raises(RuntimeError, match="different order"):
        list(zip(_steps(6), _steps(8), strict=True))
    assert config.snapshot() == before


def test_a_block_keeps_its_settings_when_an_earlier_one_ends_inside_it():
    before = config.snapshot()
    outer = _steps(6)
    next(outer)
    with config.override(precision=8, repr_verbosity=0):
        inside = config.snapshot()
        with pytest.raises(RuntimeError, match="different order"):
            outer.close()
        assert config.snapshot() == inside
    assert config.snapshot() == before


def test_blocks_that_end_in_another_order_do_not_hide_an_error():
    before = config.snapshot()
    with pytest.raises(KeyError, match="mine"):
        list(zip(_steps(6, KeyError("mine")), _steps(8), strict=True))
    assert config.snapshot() == before


def _generator():
    yield


async def _coroutine():
    pass


async def _async_generator():
    yield


@pytest.mark.parametrize("function", [_generator, _coroutine, _async_generator])
def test_functions_whose_body_runs_after_the_call_cannot_be_decorated(function):
    with pytest.raises(TypeError, match=function.__name__):
        config.override(precision=6)(function)


# ---- Arguments that take the place of an option


def test_the_arguments_for_one_level_are_those_of_map_fold():
    assert set(PARALLEL_KWARGS) <= set(inspect.signature(map_fold).parameters)


def test_an_argument_takes_the_place_of_the_option():
    level = {"parallel": True, "progress": True}
    with config.override(parallel=False, progress_bars=False):
        assert parallel_kwargs(level) == {"parallel": False, "progress": False}
        assert parallel_kwargs(level, parallel=True, progress=True) == level


def test_unknown_arguments_are_refused():
    reject_unknown_kwargs("f", {"a": 1}, allowed={"a", "b"})
    reject_unknown_kwargs("f", {"a": 1}, allowed=(name for name in ("a", "b")))
    with pytest.raises(TypeError, match="Did you mean 'chunksize'"):
        reject_unknown_kwargs("f", {"chunksiz": 4})


def test_unknown_levels_of_parallel_work_are_refused():
    message = r"'partitions'\. Did you mean 'system_partitions'\?"
    with pytest.raises(ValueError, match=message):
        parallel_overrides(["purviews", "partitions"])
