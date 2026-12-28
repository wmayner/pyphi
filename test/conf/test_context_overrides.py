import contextvars
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from pyphi.conf import config
from pyphi.conf import presets


def test_concurrent_decorated_overrides_keep_formalism_and_precision():
    names = ("IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026")
    barrier = Barrier(len(names))
    root = config.snapshot()

    @config.override(progress_bars=False)
    def check(formalism, precision):
        caller_precision = config.numerics.precision
        for _ in range(40):
            with config.override(
                **{**presets.by_name[formalism], "precision": precision}
            ):
                barrier.wait(timeout=10)
                assert config.formalism.iit.version == formalism
                assert config.numerics.precision == precision
                config.precision = precision + 1
                barrier.wait(timeout=10)
                assert config["numerics.precision"] == precision + 1
            assert config.numerics.precision == caller_precision

    with ThreadPoolExecutor(max_workers=len(names)) as executor:
        futures = [executor.submit(check, name, i + 6) for i, name in enumerate(names)]
        for future in futures:
            future.result()

    assert config.snapshot() == root


def test_root_write_is_visible_to_new_threads_and_survives_scoped_override():
    root = config.snapshot()
    try:
        config.progress_bars = False
        # Spawn the worker thread before entering the override so the test
        # works identically on Python 3.14t (where new threads spawned inside
        # a context inherit a copy of the caller's ContextVar state by default).
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(lambda: config.progress_bars).result() is False
            with config.override(progress_bars=True):
                assert executor.submit(lambda: config.progress_bars).result() is False
                assert contextvars.Context().run(lambda: config.progress_bars) is False
                assert config.progress_bars is True
        assert config.progress_bars is False
    finally:
        config.install_snapshot(root)


def _steps(precision, error=None):
    with config.override(precision=precision):
        yield config.precision
        if error is not None:
            raise error
        yield config.precision


def test_blocks_left_out_of_order_raise_and_restore_the_settings():
    root = config.snapshot()
    with pytest.raises(RuntimeError, match="different order"):
        list(zip(_steps(6), _steps(8), strict=True))
    assert config.snapshot() == root


def test_a_block_keeps_its_settings_when_an_earlier_one_ends_inside_it():
    root = config.snapshot()
    outer = _steps(6)
    next(outer)
    with config.override(precision=8, repr_verbosity=0):
        inside = config.snapshot()
        with pytest.raises(RuntimeError, match="different order"):
            outer.close()
        assert config.snapshot() == inside
    assert config.snapshot() == root


def test_leaving_a_block_out_of_order_does_not_hide_an_error():
    root = config.snapshot()
    with pytest.raises(KeyError, match="mine"):
        list(zip(_steps(6, KeyError("mine")), _steps(8), strict=True))
    assert config.snapshot() == root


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
