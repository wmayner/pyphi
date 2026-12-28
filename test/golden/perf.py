"""Run the golden fixtures one grain at a time and count function calls.

Used by ``test/integration/test_perf_counters.py`` and, through
``benchmarks/benchmarks/_fixtures.py``, by the ASV benchmarks. The profiler makes a
run slower, but doesn't change the counts.
"""

from __future__ import annotations

import cProfile
import pstats
from collections.abc import Callable
from pathlib import Path

import pyphi
from pyphi import System
from pyphi import config

from .compute import _compute_mechanism_mips
from .compute import _compute_repertoires
from .compute import _compute_sia
from .perf_fixtures import PERF_ONLY_FIXTURES
from .zoo import ALL_FIXTURES

# The golden zoo plus the large fixtures that carry no stored φ values (see
# ``perf_fixtures``). Golden regression reads ``ALL_FIXTURES`` directly and is
# unaffected by the additions here.
FIXTURES_BY_NAME = {f.name: f for f in (*ALL_FIXTURES, *PERF_ONLY_FIXTURES)}
GRAINS = (
    "repertoires",
    "mechanism_mips",
    "phi_structure",
    "sia",
    "specified_state",
)

# The functions whose calls the nightly benchmarks count, as (part of the path, name).
# The first five are where repeated work shows. The last three compare cache keys. If
# the hashes of different keys collide, a lookup compares them one by one: the number
# of operations stays the same, but each takes longer.
FRAMES: list[tuple[str, str]] = [
    ("repertoire_algebra.py", "cause_repertoire"),
    ("repertoire_algebra.py", "effect_repertoire"),
    ("system.py", "find_mip"),
    ("relations.py", "relations"),
    ("conf/", "override"),
    ("_collections_abc", "__eq__"),
    ("frozen_map.py", "__eq__"),
    ("frozen_map.py", "__getitem__"),
]


def _profile(thunk: Callable[[], object]) -> list[tuple[str, str, int]]:
    """Run ``thunk`` and return the file, name and number of calls of each function."""
    profiler = cProfile.Profile()
    profiler.runcall(thunk)
    # Maps (file, line, name) to (primitive calls, calls, ...).
    stats = pstats.Stats(profiler).stats  # type: ignore[attr-defined]
    return [
        (file.replace("\\", "/"), name, calls)
        for (file, _, name), (_, calls, *_) in stats.items()
    ]


def count_calls(
    thunk: Callable[[], object], frames: list[tuple[str, str]]
) -> dict[str, int]:
    """Run ``thunk`` and count the calls of each function in ``frames``."""
    counts = {f"{path}:{name}": 0 for path, name in frames}
    for file, called, calls in _profile(thunk):
        for path, name in frames:
            if name == called and path in file:
                counts[f"{path}:{name}"] += calls
    return counts


def count_package_calls(thunk: Callable[[], object]) -> int:
    """Run ``thunk`` and count the calls of all functions in PyPhi."""
    package = Path(pyphi.__file__).resolve().parent.as_posix() + "/"
    return sum(calls for file, _, calls in _profile(thunk) if file.startswith(package))


def build_system(fixture) -> System:
    substrate = fixture.build_substrate()
    nodes = fixture.unit_indices or substrate.unit_indices
    return System(substrate, fixture.state, subset=nodes)


def applies(fixture, grain: str) -> bool:
    if grain in fixture.skip_layers:
        return False
    if fixture.config_overrides["iit"].version == "IIT_3_0":
        # IIT 3.0 defines neither relations nor a specified state.
        return grain not in ("phi_structure", "specified_state")
    return True


def _compute_specified_state(system: System) -> None:
    """Search the system's specified cause and effect states (Eq. 53).

    Sweeps every state of the system as both mechanism and purview, so its
    cost grows with the size of the whole system rather than with any
    mechanism's size — the one layer here that does.
    """
    from pyphi.formalism.iit4 import system_intrinsic_specification
    from pyphi.measures.distribution import resolve_mechanism_measure

    system_intrinsic_specification(
        system,
        specification_measure=resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        ),
    )


def run_grain(fixture, grain: str) -> None:
    """Run one grain of one fixture inside its config context (no-op stash)."""
    with fixture.config_context():
        system = build_system(fixture)
        if grain == "repertoires":
            _compute_repertoires(system, lambda _a: "")
        elif grain == "mechanism_mips":
            _compute_mechanism_mips(system, lambda _a: "")
        elif grain == "phi_structure":
            system.ces()
        elif grain == "sia":
            _compute_sia(system)
        elif grain == "specified_state":
            _compute_specified_state(system)
        else:
            raise ValueError(f"unknown grain {grain!r}")
