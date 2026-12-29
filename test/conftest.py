import functools
import importlib.util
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
from pyphi.models import CauseEffectStructure
from pyphi.models import NullSystemIrreducibilityAnalysis
from pyphi.models import ResolvedDistinctions
from pyphi.models import SystemIrreducibilityAnalysis
from pyphi.relations import ConcreteRelations

from . import example_substrates

# Suppress tqdm progress bars in test output. The global gate cascades
# to every ``parallel_*_evaluation`` per-site ``progress`` flag (see
# ``pyphi.conf._helpers.parallel_kwargs``), so this single switch covers
# all parallel and sequential progress chrome at once.
pyphi.config.progress_bars = False

# Exercise the theorem-certified phi upper-bound assertions (Zaeemzadeh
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
# carries every ``iit.*`` field the formalism needs, not just ``iit_version``.
# Any test that asserts a φ value must apply one of these — never hand-list
# ``iit_version`` alone, which leaves the remaining fields on the ambient
# default and can silently recompute under a different formalism once that
# default changes.

# IIT 3.0 configuration for regression tests.
# Sourced from the canonical ``presets.iit3`` so the test config and the
# library's documented preset cannot drift apart.
IIT_3_CONFIG = config.override(presets.iit3)

# IIT 4.0 (2023) configuration, complete and preset-sourced. Use this to pin a
# test to the 2023/GID formalism explicitly, independent of the ambient default.
IIT_4_CONFIG = config.override(presets.iit4_2023)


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
    level="parallel_system_partition_evaluation",
    *,
    backend="local",
    via_argument=False,
    chunksize=1,
):
    """Require the chosen backend to submit work at the requested level."""
    from pyphi import _symmetry
    from pyphi.formalism.iit4 import _tables
    from pyphi.parallel import _workers

    workers = {
        "local": _workers.ProcessWorkers,
        "thread": _workers.ThreadWorkers,
        "dask": _workers.DaskWorkers,
    }[backend]
    # A tied SIA can also submit concept work. Do not count those tasks
    # as evidence that partition evaluation reached the workers.
    operation = {
        "parallel_system_partition_evaluation": "evaluate_partition",
        "parallel_distinction_evaluation": "find_distinction",
    }[level]
    functions = []
    process_futures = []
    start = workers.start
    submit = workers.submit

    def recorded_start(self, job):
        fn = job.task.fn
        while isinstance(fn, functools.partial):
            fn = fn.func
        functions.append(getattr(fn, "__name__", "").lstrip("_"))
        start(self, job)

    def recorded_submit(self, chunk):
        future = submit(self, chunk)
        if backend == "local":
            process_futures.append(future)
        return future

    options = {
        **getattr(config.infrastructure, level),
        "parallel": not via_argument,
        "chunksize": chunksize,
        "sequential_threshold": 1,
    }
    # The search with tables runs in one process. Only the general search
    # sends partitions to workers. With symmetries, one mechanism may be enough.
    with (
        pytest.MonkeyPatch.context() as patch,
        _tables.disabled(),
        _symmetry.disabled(),
        config.override(
            parallel=not via_argument,
            parallel_backend=backend,
            parallel_workers=2,
            **{level: options},
        ),
    ):
        patch.setattr(workers, "start", recorded_start)
        patch.setattr(workers, "submit", recorded_submit)
        try:
            yield
        finally:
            # A short circuit can leave chunks running. Wait for them, so that
            # they do not take time from the next test.
            wait(process_futures)
    assert operation in functions, f"{backend} submitted no {operation} work"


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


def pytest_assertrepr_compare(op, left, right):
    """Show the attributes in which two system analyses differ."""
    if op != "==" or not all(
        isinstance(x, SystemIrreducibilityAnalysis) for x in (left, right)
    ):
        return None
    lines = ["Two system analyses differ:"]
    for name in (
        "phi",
        "normalized_phi",
        "signed_phi",
        "signed_normalized_phi",
        "partition",
        "cause",
        "effect",
        "system_state",
        "current_state",
        "unit_indices",
        "intrinsic_differentiation",
    ):
        a, b = getattr(left, name), getattr(right, name)
        if a != b:
            lines += f"{name}: {a} != {b}".splitlines()
    return lines


# Check if the EMD backend (POT) is available
# =============================================================================

EMD_BACKEND_AVAILABLE = importlib.util.find_spec("ot") is not None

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
def empty_structure():
    """A cause-effect structure without distinctions."""
    return CauseEffectStructure(
        sia=NullSystemIrreducibilityAnalysis(),
        distinctions=ResolvedDistinctions([]),
        relations=ConcreteRelations([]),
    )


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


# Systems with complete graphs
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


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
