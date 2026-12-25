import socket
from concurrent.futures import wait
from contextlib import contextmanager

import numpy as np
import pytest

import pyphi
from pyphi import Substrate
from pyphi import actual
from pyphi import config
from pyphi.conf import presets

from . import example_substrates

# Suppress tqdm progress bars in test output. The global gate cascades
# to every ``parallel_*_evaluation`` per-site ``progress`` flag (see
# ``pyphi.conf._helpers.parallel_kwargs``), so this single switch covers
# all parallel and sequential progress chrome at once.
pyphi.config.progress_bars = False

# B1: exercise the theorem-certified phi upper-bound assertions (Zaeemzadeh
# 2024) across the whole suite. ``check_phi_bound`` is a no-op outside the
# certified domain (non-IIT-4.0, non-binary, degenerate partitions), so this
# only adds checks where the bounds are theorem-backed; any in-domain phi that
# exceeds its certified ceiling — a proof of a formalism bug — then fails
# loudly instead of going unnoticed. Tests that need the check off override
# ``validate_phi_bounds`` locally.
pyphi.config.validate_phi_bounds = True


# IIT Version Configuration Overrides
# =============================================================================
#
# These config overrides allow tests to run under specific IIT version settings.
# Use them in test classes with an autouse fixture:
#
#     class TestMyFeatureIIT30:
#         @pytest.fixture(autouse=True)
#         def _apply_config(self):
#             with IIT_3_CONFIG:
#                 yield
#
#         def test_something(self):
#             ...
#
# ``IIT_3_CONFIG`` and ``IIT_4_CONFIG`` are preset-sourced and complete: each
# carries every ``iit.*`` field the formalism needs, not just ``iit.version``.
# Any test that asserts a φ value must apply one of these — never hand-list
# ``iit.version`` alone, which leaves the remaining fields on the ambient
# default and can silently recompute under a different formalism once that
# default changes.

# IIT 3.0 configuration for regression tests.
# Sourced from the canonical ``presets.iit3`` so the test config and the
# library's documented preset cannot drift apart.
IIT_3_CONFIG = config.override(**presets.iit3)

# IIT 4.0 (2023) configuration, complete and preset-sourced. Use this to pin a
# test to the 2023/GID formalism explicitly, independent of the ambient default.
IIT_4_CONFIG = config.override(**presets.iit4_2023)


@pytest.fixture(scope="session")
def local_tcp():
    """Jupyter and Dask both require permission to bind a loopback socket."""
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("local TCP sockets are unavailable")


@contextmanager
def _forced_dispatch(
    level="parallel_partition_evaluation",
    *,
    backend="local",
    via_argument=False,
    chunksize=1,
):
    """Require the chosen backend to submit work at the requested level."""
    from pyphi.formalism.iit4 import _kernels

    if backend == "thread":
        from concurrent.futures import ThreadPoolExecutor as pool
    elif backend == "dask":
        from distributed import Client as pool
    else:
        from joblib.externals.loky import ProcessPoolExecutor as pool

    # A tied SIA can also submit concept work. Do not count those tasks
    # as evidence that partition evaluation reached the workers.
    operation = {
        "parallel_partition_evaluation": "evaluate_partition",
        "parallel_distinction_evaluation": "compute_concept",
    }[level]
    tasks = 0
    process_futures = []
    submit = pool.submit

    def counted_submit(executor, *args, **kwargs):
        nonlocal tasks
        result = submit(executor, *args, **kwargs)
        if backend == "local":
            process_futures.append(result)
        if any(getattr(arg, "__name__", None) == operation for arg in args):
            tasks += 1
        return result

    options = {
        **getattr(config.infrastructure, level),
        "parallel": not via_argument,
        "chunksize": chunksize,
        "sequential_threshold": 1,
    }
    # Table kernels evaluate all partitions in one process. Exercise the
    # general partition search that actually has a worker dispatch path.
    with (
        pytest.MonkeyPatch.context() as patch,
        _kernels.disabled(),
        config.override(
            parallel=not via_argument,
            parallel_backend=backend,
            parallel_workers=2,
            **{level: options},
        ),
    ):
        patch.setattr(pool, "submit", counted_submit)
        try:
            yield
        finally:
            # A short circuit can leave prefetched chunks running. Drain them
            # before the next test resizes loky's shared two-worker pool.
            wait(process_futures)
    assert tasks > 0, f"{backend} submitted no {operation} work"


@pytest.fixture
def forced_dispatch():
    return _forced_dispatch


# Pytest configuration
# =============================================================================


def pytest_addoption(parser):
    """Custom CLI options."""
    parser.addoption(
        "--regenerate-golden",
        action="store_true",
        default=False,
        help=(
            "Regenerate golden fixture data (test/data/golden/v1/) from current "
            "code. Use after intentional formula changes; verify against "
            "published IIT results before committing the regenerated fixtures."
        ),
    )


def pytest_configure(config):
    """Register the golden and performance markers."""
    config.addinivalue_line(
        "markers",
        "golden: Golden reference test comparing full structure against JSON fixture",
    )
    config.addinivalue_line(
        "markers",
        "perf: Check wall time and outputs without coverage instrumentation",
    )


def pytest_assertrepr_compare(op, left, right):
    """Custom assertion messages for SIA comparisons.

    Provides detailed diff output when SystemIrreducibilityAnalysis
    objects are compared, showing exactly which attributes differ.
    """
    # Import here to avoid circular imports
    try:
        from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis
    except ImportError:
        return None

    # Check if we're comparing two SIA objects
    if (
        isinstance(left, SystemIrreducibilityAnalysis)
        and isinstance(right, SystemIrreducibilityAnalysis)
        and op == "=="
    ):
        try:
            from .test_helpers import diff_sia_results

            diff_output = diff_sia_results(left, right)
            return [
                "Comparing SystemIrreducibilityAnalysis objects:",
                *diff_output.split("\n"),
            ]
        except (ImportError, AttributeError):
            # If test_helpers not available, fall back to default
            return None

    return None


# Check if the EMD backend (POT) is available
# =============================================================================

try:
    import ot  # noqa: F401

    EMD_BACKEND_AVAILABLE = True
except ImportError:
    EMD_BACKEND_AVAILABLE = False

# Skip decorator for EMD tests
skip_if_no_emd_backend = pytest.mark.skipif(
    not EMD_BACKEND_AVAILABLE,
    reason="EMD backend (POT) not installed (install with: pip install pyphi[emd])",
)


@pytest.fixture(scope="module")
def parquet():
    """Require the optional Parquet engine for tests that persist tables."""
    pytest.importorskip("pyarrow")


# Test fixtures from example substrates
# =============================================================================


# Matlab standard substrate and systems
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def standard():
    return example_substrates.standard()


@pytest.fixture()
def s():
    return example_substrates.s()


@pytest.fixture()
def s_empty():
    return example_substrates.s_empty()


@pytest.fixture()
def s_single():
    return example_substrates.s_single()


@pytest.fixture()
def subsys_n0n2():
    return example_substrates.subsys_n0n2()


@pytest.fixture()
def subsys_n1n2():
    return example_substrates.subsys_n1n2()


@pytest.fixture
def xor_iit3_s():
    return pyphi.examples.xor_system()


# Noised standard example and systems
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def s_noised():
    return example_substrates.s_noised()


@pytest.fixture()
def noisy_selfloop_single():
    return example_substrates.noisy_selfloop_single()


# Big substrate and systems
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def big_subsys_all():
    return example_substrates.big_subsys_all()


@pytest.fixture()
def big_subsys_0_thru_3():
    return example_substrates.big_subsys_0_thru_3()


# Trivially reducible substrate
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def reducible():
    return example_substrates.reducible()


@pytest.fixture()
def rule152():
    return example_substrates.rule152()


@pytest.fixture()
def rule152_s():
    return example_substrates.rule152_s()


# Systems with complete graphs
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def s_complete():
    return example_substrates.s_complete()


@pytest.fixture()
def big_subsys_all_complete():
    return example_substrates.big_subsys_all_complete()


# Macro/Micro substrates
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def macro_s():
    return example_substrates.macro_s()


@pytest.fixture()
def micro_s():
    return example_substrates.micro_s()


# Actual causation fixtures
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture
def transition():
    """An OR gate with two inputs. The OR gate is ON, others are OFF."""
    # fmt: off
    tpm = np.array([
        [0, 0.5, 0.5],
        [0, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
        [1, 0.5, 0.5],
    ])
    cm = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [1, 0, 0],
    ])
    # fmt: on
    substrate = Substrate(tpm, cm)
    before_state = (0, 1, 1)
    after_state = (1, 0, 0)
    return actual.Transition(substrate, before_state, after_state, (1, 2), (0,))
