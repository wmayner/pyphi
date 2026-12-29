"""Reading and changing options with ``pyphi.config``."""

import contextvars
import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

import pyphi
from pyphi import examples
from pyphi.conf import _config
from pyphi.conf import config
from pyphi.conf import presets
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
        config.update({"precison": 6, 3: 4, "PARALLEL": True, "numerics": {}})
    assert str(raised.value).splitlines() == [
        "Unknown option 'precison'. Did you mean 'precision'?",
        "Unknown option 3.",
        "Unknown option 'PARALLEL'. Did you mean 'parallel'?",
        "Unknown option 'numerics'.",
    ]


@pytest.mark.parametrize("option", OPTIONS)
def test_an_option_with_a_wrong_letter_is_recognized(option):
    for i in (0, len(option) // 2, len(option) - 1):
        with pytest.raises(ConfigurationError, match=f"Did you mean '{option}'"):
            config.update({f"{option[:i]}q{option[i + 1 :]}": 1})


@pytest.mark.parametrize("name", ["MEASURE", "numerics", "numerics.precision"])
def test_only_options_can_be_read_and_set(name):
    for change in (assign, update, override):
        with pytest.raises(ConfigurationError, match=f"Unknown option '{name}'"):
            change(name, 6)
    for settings in (config, config.snapshot()):
        assert not hasattr(settings, name)
        with pytest.raises(TypeError, match="not subscriptable"):
            settings[name]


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
