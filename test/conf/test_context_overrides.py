import contextvars
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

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
