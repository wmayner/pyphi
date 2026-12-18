"""Shared performance-harness helpers.

The single source of truth imported by the perf-counter regression gate
(``test/integration/test_perf_counters.py``), its regeneration script
(``scripts/gen_perf_counts.py``), and the ASV benchmark suite (via the
``benchmarks/benchmarks/_fixtures.py`` path shim). Keeping the FRAMES list and
the grain dispatch here means they cannot drift between consumers.

Call counts are exact and reproducible for a given computation; profiler
overhead inflates wall time only, never the counts.
"""

from __future__ import annotations

import cProfile
import pstats
from collections.abc import Callable
from pathlib import Path

import pyphi
from pyphi import System
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.core import repertoire_algebra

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

# Hot frames as (file_substring, funcname), tuned against live cProfile stats.
# Each consumer imports this canonical list. Two regression classes are
# covered, and a new frame belongs to one of them:
#
# Redundant work — the same operation performed more often than necessary.
# Counted at PyPhi frames: the repertoire kernel, the mechanism-MIP search,
# relations enumeration, and ``config.override`` (the per-partition override
# blow-up that motivated the gate).
#
# Cost per operation — the same number of operations, each more expensive.
# Counted at the frames that dictionary collision handling passes through.
# Cache keys are hashed containers, so a key type whose hash stops separating
# distinct keys leaves every count above unchanged while making each cache
# operation a linear scan. ``FrozenMap.__eq__`` is where that scan spends its
# time for the key type PyPhi memoizes repertoires on; ``Mapping.__eq__``
# covers any key type that inherits its equality instead, including one not
# yet written. ``FrozenMap.__getitem__`` tracks per-key iteration cost. All
# three counts are deterministic and independent of ``PYTHONHASHSEED``.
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


# The gate's coverage scope, stated independently of the pins file: deleting a
# pin must fail here rather than silently shrinking the gate.
GATE_SUBSET = frozenset(
    {
        "actual_causation::account",
        "basic_iit3_emd::sia",
        "basic_iit4_2023::mechanism_mips",
        "basic_iit4_2023::phi_structure",
        "basic_iit4_2023::repertoires",
        "basic_iit4_2023::sia",
        "basic_iit4_2026::sia",
        "multivalued_k3_tiny_iit4_2023::sia",
        "rule110_iit4_2023::phi_structure",
        # A ten-unit system: the only entry whose cost is driven by the size
        # of the system rather than of a mechanism.
        "ring10_iit4_2026::specified_state",
    }
)


def count_calls(
    thunk: Callable[[], object],
    frames: list[tuple[str, str]],
    *,
    include_total: bool = False,
) -> dict[str, int]:
    """Run ``thunk`` under cProfile; return total call counts for ``frames``."""
    profiler = cProfile.Profile()
    profiler.runcall(thunk)
    stats = pstats.Stats(profiler)
    counts = {f"{sub}:{func}": 0 for sub, func in frames}
    package_dir = Path(pyphi.__file__).resolve().parent.as_posix() + "/"
    if include_total:
        counts["pyphi_total"] = 0
    # stats.stats maps (filename, lineno, funcname) -> (cc, nc, tt, ct, callers).
    # Frame substrings use forward slashes (e.g. ``conf/``); normalize the
    # profiled filename so matching is platform-independent (Windows paths use
    # backslashes).
    for (filename, _lineno, funcname), (_cc, nc, *_rest) in stats.stats.items():  # type: ignore[attr-defined]
        normalized = filename.replace("\\", "/")
        if include_total and normalized.startswith(package_dir):
            counts["pyphi_total"] += nc
        for sub, func in frames:
            if func == funcname and sub in normalized:
                counts[f"{sub}:{func}"] += nc
    return counts


def build_system(fixture) -> System:
    substrate = fixture.build_substrate()
    nodes = fixture.node_indices or substrate.node_indices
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


def _run_ac():
    transition = actual.Transition(
        examples.actual_causation_substrate(), (1, 0), (1, 0), (0, 1), (0, 1)
    )
    actual.account(transition)


def pinned_counts(key: str, *, include_total: bool = False) -> dict[str, int]:
    """Profile the same bounded workloads when verifying and updating the pins."""
    # A live Analysis can keep an equivalent system's repertoires cached.
    # Start each measurement cold, outside the profiler, as in a fresh process.
    repertoire_algebra.clear_caches()
    if key == "actual_causation::account":
        # A single observed effect uses its receiver probabilities directly.
        # Count these calls alongside the full distributions they replace.
        frames = [*FRAMES, ("repertoire_algebra.py", "forward_effect_probability")]
        with config.override(**presets.iit3, parallel=False):
            return count_calls(_run_ac, frames, include_total=include_total)

    name, grain = key.split("::")
    fixture = FIXTURES_BY_NAME[name]
    with config.override(parallel=False):
        return count_calls(
            lambda: run_grain(fixture, grain), FRAMES, include_total=include_total
        )
