from contextlib import contextmanager

import numpy as np
import pytest

import pyphi
from pyphi import Substrate
from pyphi import actual
from pyphi import config
from pyphi import serialize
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


@contextmanager
def _forced_dispatch(level="parallel_partition_evaluation", *, via_argument=False):
    """Run the partition or distinction sweep on two local worker processes."""
    from joblib.externals.loky import ProcessPoolExecutor

    from pyphi.formalism.iit4 import _kernels

    tasks = 0
    submit = ProcessPoolExecutor.submit

    def counted_submit(executor, *args, **kwargs):
        nonlocal tasks
        result = submit(executor, *args, **kwargs)
        tasks += 1
        return result

    options = {
        **getattr(config.infrastructure, level),
        "parallel": not via_argument,
        "chunksize": 1,
        "sequential_threshold": 1,
    }
    # Table kernels evaluate all partitions in one process. Exercise the
    # general partition search that actually has a worker dispatch path.
    with (
        pytest.MonkeyPatch.context() as patch,
        _kernels.disabled(),
        config.override(
            parallel=not via_argument,
            parallel_backend="local",
            parallel_workers=2,
            **{level: options},
        ),
    ):
        patch.setattr(ProcessPoolExecutor, "submit", counted_submit)
        yield
    assert tasks > 0, f"{level} submitted no work"


@pytest.fixture
def forced_dispatch():
    return _forced_dispatch


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    # The MCP entry point itself must turn parallelism on and restore the
    # ambient setting. Observe its submissions for the duration of this case.
    if (
        item.nodeid
        == "test/mcp/test_server.py::test_analyze_parallel_matches_sequential"
    ):
        with _forced_dispatch("parallel_distinction_evaluation", via_argument=True):
            return (yield)
    return (yield)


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
    """Register custom markers for test categorization.

    Markers:
    - golden: Golden reference test comparing full structure against JSON fixture
    - slow: Tier-2 test (skipped by default; opt in with the root conftest's
      ``--slow`` flag). Used by the golden suite to gate IIT 4.0 (2026) and
      large-substrate fixtures.
    - perf: Wall-time floor assertion on a hot-path fixture.
    """
    config.addinivalue_line(
        "markers",
        "golden: Golden reference test comparing full structure against JSON fixture",
    )
    config.addinivalue_line(
        "markers",
        "perf: Wall-time floor assertion on a hot-path fixture",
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
def s_expected_sia():
    with open("./test/data/sia/s.json") as f:
        expected = serialize.load(f)
    return expected


@pytest.fixture
def basic_iit3_s_expected_sia():
    with open("./test/data/sia/basic_iit3_s.json") as f:
        expected = serialize.load(f)
    return expected


@pytest.fixture
def xor_iit3_s():
    return pyphi.examples.xor_system()


@pytest.fixture
def xor_iit3_s_expected_sia():
    with open("./test/data/sia/xor_iit3_s.json") as f:
        expected = serialize.load(f)
    return expected


# Noised standard example and systems
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def s_noised():
    return example_substrates.s_noised()


@pytest.fixture()
def noisy_selfloop_single():
    return example_substrates.noisy_selfloop_single()


@pytest.fixture
def s_noised_expected_sia():
    with open("./test/data/sia/s_noised.json") as f:
        expected = serialize.load(f)
    return expected


# Big substrate and systems
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def big_subsys_all():
    return example_substrates.big_subsys_all()


@pytest.fixture()
def big_subsys_0_thru_3():
    return example_substrates.big_subsys_0_thru_3()


@pytest.fixture
def big_subsys_0_thru_3_expected_sia():
    with open("./test/data/sia/big_subsys_0_thru_3.json") as f:
        expected = serialize.load(f)
    return expected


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


@pytest.fixture
def rule152_s_expected_sia():
    with open("./test/data/sia/rule152_s.json") as f:
        expected = serialize.load(f)
    return expected


# Systems with complete graphs
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def s_complete():
    return example_substrates.s_complete()


@pytest.fixture()
def big_subsys_all_complete():
    return example_substrates.big_subsys_all_complete()


@pytest.fixture
def big_subsys_all_complete_expected_sia():
    with open("./test/data/sia/big_subsys_all_complete.json") as f:
        expected = serialize.load(f)
    return expected


# Macro/Micro substrates
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture()
def macro_s():
    return example_substrates.macro_s()


@pytest.fixture
def macro_s_expected_sia():
    with open("./test/data/sia/macro_s.json") as f:
        expected = serialize.load(f)
    return expected


@pytest.fixture()
def micro_s():
    return example_substrates.micro_s()


@pytest.fixture
def micro_s_expected_sia():
    with open("./test/data/sia/micro_s.json") as f:
        expected = serialize.load(f)
    return expected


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
