#!/usr/bin/env python3

import importlib.util
import os
import re

import pytest
from hypothesis import settings

import pyphi

# Hypothesis allows each example 200 ms, and the generation of the first ten a second.
# A busy machine needs longer, and so does the first run in a new checkout, in which
# Hypothesis prepares its tables of characters.
settings.register_profile("default", settings.get_profile("default"), deadline=None)
# Registered before the Hypothesis pytest plugin loads the requested profile.
settings.register_profile(
    "nightly", max_examples=1000, deadline=None, derandomize=False, print_blob=True
)

# The MCP server package imports the optional ``mcp`` dependency at module
# level, so exclude it from doctest-module collection when that extra is absent.
collect_ignore = [] if importlib.util.find_spec("mcp") else ["pyphi/mcp"]


# Run slow tests separately with command-line option, filter tests
# ================================================================


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", help="run slow tests")
    parser.addoption("--veryslow", action="store_true", help="run very slow tests")


def pytest_configure(config):
    # ``-m slow`` alone selects slow-marked tests and then skips every one
    # (the setup hook below requires ``--slow``), which reads as a green
    # run. Fail loudly instead of silently skipping the whole selection.
    markexpr = getattr(config.option, "markexpr", "") or ""
    for mark, flag in (("slow", "--slow"), ("veryslow", "--veryslow")):
        if re.search(rf"(?<!not )\b{mark}\b", markexpr) and not config.getoption(flag):
            raise pytest.UsageError(
                f"'-m {mark}' selects {mark}-marked tests, but they are "
                f"skipped unless {flag} is also given; add {flag}"
            )


def pytest_runtest_setup(item):
    if "slow" in item.keywords and not item.config.getoption("--slow"):
        pytest.skip("need --slow option to run")
    if "veryslow" in item.keywords and not item.config.getoption("--veryslow"):
        pytest.skip("need --veryslow option to run")


# PyPhi configuration management
# ================================================================


@pytest.fixture(scope="session", autouse=True)
def disable_progress_bars():
    """Disable progress bars during tests.

    Without this progress bars are already disabled for unit tests; doctests
    work differently, I think because of output redirection.
    """
    with pyphi.config.override(progress_bars=False):
        yield


@pytest.fixture(scope="session", autouse=True)
def cap_test_parallel_workers():
    """Cap default worker pools during test runs for shared-host safety.

    Tests that explicitly override ``parallel_workers`` (such as
    ``TestGetNumProcesses``) are unaffected; override this cap via
    ``PYPHI_TEST_WORKERS``.
    """
    env_cap = os.environ.get("PYPHI_TEST_WORKERS")
    default_cap = min(4, os.cpu_count() or 1)
    cap = int(env_cap) if env_cap else default_cap
    with pyphi.config.override(parallel_workers=cap):
        yield


@pytest.fixture(autouse=True)
def _restore_config_after_test():
    """Snapshot the global config before each test and restore after.

    Defensive test hygiene against any test or doctest that mutates
    ``pyphi.config`` without unwinding (e.g. a raw assignment outside an
    ``override`` block). Lives at the root so it covers doctests collected
    from ``pyphi/`` as well as tests under ``test/``.
    """
    snapshot = pyphi.config.snapshot()
    try:
        yield
    finally:
        pyphi.config.install_snapshot(snapshot)
