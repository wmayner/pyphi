#!/usr/bin/env python
"""Benchmarks for the PyPhi 2.0 release: a baseline tree against a candidate.

The harness times the same workloads in two checkouts of PyPhi, each with its
own interpreter, and writes the measurements, with their provenance, to
``docs/_static/pyphi-2.0-metrics.json``. ``scripts/build_release_figures.py``
renders the release performance figure and social card from that file.

Usage::

    python scripts/benchmark_2_0_release.py              # about 15 minutes
    python scripts/benchmark_2_0_release.py --only sia_ring_n06,ces_fig7
    python scripts/benchmark_2_0_release.py --long-baselines   # about 25 minutes
    python scripts/benchmark_2_0_release.py --static-checks    # adds pyright, Ruff

Method
------
- Every measurement runs in a fresh subprocess of the tree's own interpreter,
  with the tree as working directory, BLAS pinned to one thread, PyPhi's
  ``parallel`` and ``progress_bars`` options off, and ``nice -n 19``. The
  worker refuses to run when the ``pyphi`` it imported is not the tree's.
- Times are wall-clock seconds from :func:`time.perf_counter`. ``cold`` is the
  first call in the process. ``warm`` calls repeat it on a newly built object
  without the repertoires of earlier calls, so they keep the process-wide
  tables (partition tables, imports) and recompute the rest.
  Every repeat is saved, not only the summary.
- Each run is made in ``--replicates`` fresh processes (three by default),
  one round of all the runs after another, so a workload's processes are
  minutes apart. The process with the median headline time supplies the
  numbers reported, so its first call, its repeats and its results belong
  together, and ``replicates`` lists the headline time of every process. The
  long baselines and the sampled sweeps run in one process.
- A baseline run that exceeds ``--baseline-cap`` seconds is stopped and
  recorded as a lower bound. ``--long-baselines`` lifts the cap for the
  workloads marked ``long_baseline`` and records them as measured.
- For system partitions the baseline's sweep is also extrapolated: the exact
  number of directed set partitions times the mean evaluation time of a
  uniform random sample of them (``sample_batches`` batches of
  ``sample_size``). Where the sweep is also run live (5 and 6 units), both
  numbers are saved, so the extrapolation can be checked against a
  measurement. It holds only for a version that evaluates every partition, and
  no result is written if the two differ by more than a factor of 2.
  ``--live-baseline`` measures the baseline at every size instead.
- Besides the timings, the harness counts code and tests at four git refs,
  builds a wheel of each commit, counts the tests pytest collects in each
  tree, and checks the list of papers PyPhi implements (``PAPERS``): every
  public name is resolved and every cited test is run in the candidate tree.

Provenance tags
---------------
``measured_live``
    Timed by this harness, on this machine, in this run.
``measured_extrapolated_baseline``
    The candidate is timed live; the baseline is a count times a sampled
    per-item time, or a lower bound from a stopped run. ``baseline_method``
    says which.
``repository_metric``
    Counted from git objects or files by this harness.
``reported_prior_run``
    Quoted from a log of an earlier run, which is named. Not re-measured.

Seeds are fixed in ``SEEDS`` and saved with the output. An existing output
file is never overwritten unless ``--overwrite`` is given; the harness writes
``..._v2.json`` and so on instead. Each run's record is appended to the raw
log as the run ends, so an interrupted collection keeps what it measured and
``--from-raw`` can assemble it.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ENVIRONMENT_PINS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYPHI_WELCOME_OFF": "1",
    "PYPHI_AGENT_NOTE_OFF": "1",
}
SEEDS = {
    "partition_sample": 20261208,
    "dense_system": 8008,
    "matching_substrate": 3,
    "matching_world": 20261207,
    "differentiation_subsets": 0,
    "macro_transition": 0,
    "factored_tpm": 20261207,
}
DIRECTION_NAMES = ("CAUSE", "EFFECT", "BIDIRECTIONAL")
RESULT_MARKER = "BENCHMARK_RESULT:"
SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Combinatorics of directed set partitions (no PyPhi import needed)
# ---------------------------------------------------------------------------


def stirling_second(n: int) -> list[list[int]]:
    """Return ``table[m][k]``: Stirling numbers of the second kind up to n."""
    table = [[0] * (n + 1) for _ in range(n + 1)]
    table[0][0] = 1
    for m in range(1, n + 1):
        for k in range(1, m + 1):
            table[m][k] = table[m - 1][k - 1] + k * table[m - 1][k]
    return table


def distinct_direction_assignments(k: int) -> int:
    """Return how many direction assignments of k parts sever distinct edges.

    Each part's inputs, outputs or both are severed. A connection between two
    parts stays intact only from a part with inputs alone severed to a part
    with outputs alone severed, so the assignments that lack either kind all
    sever everything, and the others are pairwise different.
    """
    return 3**k - 2 ** (k + 1) + 2


def directed_set_partition_count(n: int) -> int:
    """Return the number of distinct directed set partitions of n units.

    This is the number of partitions the IIT 4.0 system search evaluates
    with ``system_partition_include_total`` off, the default.
    """
    stirling = stirling_second(n)
    return sum(
        stirling[n][k] * distinct_direction_assignments(k) for k in range(2, n + 1)
    )


def _draw_directed_set_partition(
    rng: Any, n: int, stirling: list[list[int]]
) -> tuple[tuple[tuple[int, ...], ...], tuple[str, ...]]:
    """Draw one directed set partition of n units uniformly at random.

    The number of blocks k is drawn with probability proportional to
    ``S(n, k) * distinct_direction_assignments(k)``, then a set partition
    into k blocks uniformly, then one of the distinct direction assignments
    uniformly: the all-``CAUSE`` assignment, which stands for every
    assignment that severs all connections between blocks, or an assignment
    with at least one ``CAUSE`` and one ``EFFECT`` block.
    """
    sizes = list(range(2, n + 1))
    weights = [stirling[n][k] * distinct_direction_assignments(k) for k in sizes]
    k = rng.choices(sizes, weights=weights)[0]
    # S(m, j) = S(m-1, j-1) + j S(m-1, j): unit m either opens a block of the
    # partition of the first m units, or joins one of the j blocks of the
    # partition of the first m-1 units. Decide from the last unit down, then
    # build from the first unit up, where blocks are in order of creation.
    decisions = [0] * (n + 1)
    remaining = k
    for m in range(n, 0, -1):
        draw = rng.randrange(stirling[m][remaining])
        opens = stirling[m - 1][remaining - 1]
        if draw < opens:
            decisions[m] = -1
            remaining -= 1
        else:
            decisions[m] = (draw - opens) // stirling[m - 1][remaining]
    blocks: list[list[int]] = []
    for m in range(1, n + 1):
        if decisions[m] < 0:
            blocks.append([m - 1])
        else:
            blocks[decisions[m]].append(m - 1)
    if rng.randrange(distinct_direction_assignments(k)) == 0:
        directions = ("CAUSE",) * k
    else:
        while True:
            directions = tuple(DIRECTION_NAMES[rng.randrange(3)] for _ in range(k))
            if "CAUSE" in directions and "EFFECT" in directions:
                break
    return tuple(tuple(block) for block in blocks), directions


def sample_directed_set_partitions(
    n: int, size: int, seed: int
) -> list[tuple[tuple[tuple[int, ...], ...], tuple[str, ...]]]:
    """Draw ``size`` distinct directed set partitions of n units uniformly.

    Returns
    -------
    list
        ``(blocks, directions)`` pairs, with one of ``"CAUSE"``,
        ``"EFFECT"``, ``"BIDIRECTIONAL"`` per block.
    """
    import random

    rng = random.Random(seed)
    stirling = stirling_second(n)
    size = min(size, directed_set_partition_count(n))
    seen: set[Any] = set()
    drawn: list[tuple[tuple[tuple[int, ...], ...], tuple[str, ...]]] = []
    while len(drawn) < size:
        candidate = _draw_directed_set_partition(rng, n, stirling)
        if candidate not in seen:
            seen.add(candidate)
            drawn.append(candidate)
    return drawn


def all_set_partitions(n: int) -> list[tuple[tuple[int, ...], ...]]:
    """Return every set partition of ``range(n)``."""
    partitions: list[list[list[int]]] = [[]]
    for unit in range(n):
        grown: list[list[list[int]]] = []
        for partition in partitions:
            grown.extend(
                [
                    [*block, unit] if position == index else block
                    for position, block in enumerate(partition)
                ]
                for index in range(len(partition))
            )
            grown.append([*partition, [unit]])
        partitions = grown
    return [tuple(tuple(block) for block in partition) for partition in partitions]


def all_directed_set_partitions(
    n: int,
) -> list[tuple[tuple[tuple[int, ...], ...], tuple[str, ...]]]:
    """Return every distinct directed set partition of n units."""
    result = []
    for blocks in all_set_partitions(n):
        k = len(blocks)
        if k < 2:
            continue
        result.append((blocks, ("CAUSE",) * k))
        result.extend(
            (blocks, directions)
            for directions in itertools.product(DIRECTION_NAMES, repeat=k)
            if "CAUSE" in directions and "EFFECT" in directions
        )
    return result


def cut_edges(
    blocks: tuple[tuple[int, ...], ...], directions: tuple[str, ...], n: int
) -> frozenset[tuple[int, int]]:
    """Return the connections ``(a, b)`` a directed set partition severs."""
    units = set(range(n))
    severed: set[tuple[int, int]] = set()
    for block, direction in zip(blocks, directions, strict=True):
        others = units - set(block)
        if direction in ("CAUSE", "BIDIRECTIONAL"):
            severed.update((a, b) for a in others for b in block)
        if direction in ("EFFECT", "BIDIRECTIONAL"):
            severed.update((a, b) for a in block for b in others)
    return frozenset(severed)


# ---------------------------------------------------------------------------
# Workers: each runs inside one tree's interpreter and returns a JSON object
# ---------------------------------------------------------------------------


def _timed(function: Any) -> tuple[float, Any]:
    start = time.perf_counter()
    value = function()
    return time.perf_counter() - start, value


def _cold_then_warm(make: Any, run: Any, repeats: int) -> tuple[dict[str, Any], Any]:
    """Time ``run(make())`` once cold, then ``repeats`` times warm.

    Only ``run`` is timed. Each warm call gets a new subject without the
    repertoires of earlier ones, so it recomputes everything about the subject
    and reuses only process-wide tables.
    """
    from pyphi.core import repertoire_algebra

    subject = make()
    cold, value = _timed(lambda: run(subject))
    warm = []
    for _ in range(repeats):
        # The baseline shares repertoires between equal systems.
        if hasattr(repertoire_algebra, "clear_caches"):
            repertoire_algebra.clear_caches()
        subject = make()
        seconds, value = _timed(lambda subject=subject: run(subject))
        warm.append(seconds)
    return {"cold": cold, "warm": warm}, value


def _repeat(run: Any, repeats: int) -> dict[str, Any]:
    """Time ``run()`` ``1 + repeats`` times; the first call is ``cold``."""
    cold, _ = _timed(run)
    return {"cold": cold, "warm": [_timed(run)[0] for _ in range(repeats)]}


def noisy_majority_ring(n: int) -> Any:
    """Return a ring of n binary units, each a noisy majority of three.

    Unit i turns on with probability ``sigmoid(2 * (s[i-1] + s[i] + s[i+1])
    - 3)``, so every state is reachable and the ring is strongly connected.
    """
    import numpy as np

    import pyphi

    states = np.array(list(pyphi.utils.all_states(n)))
    total = states + np.roll(states, 1, axis=1) + np.roll(states, -1, axis=1)
    tpm = 1.0 / (1.0 + np.exp(-(2.0 * total - 3.0)))
    cm = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in ((i - 1) % n, i, (i + 1) % n):
            cm[j, i] = 1
    return pyphi.Substrate(tpm, cm=cm)


def sparse_ring_factors(n: int) -> tuple[list[Any], Any]:
    """Return the factors and connectivity of a deterministic sparse ring.

    Unit i becomes the exclusive-or of itself and unit i-1. Each factor has
    one axis per unit, of length 1 for the units that are not its inputs.
    """
    import numpy as np

    cm = np.eye(n, dtype=int)
    factors = []
    for i in range(n):
        cm[(i - 1) % n, i] = 1
        shape = (*(2 if cm[j, i] else 1 for j in range(n)), 2)
        factors.append(np.eye(2)[np.array([[0, 1], [1, 0]])].reshape(shape))
    return factors, cm


def dense_random_system(n: int, seed: int) -> Any:
    """Return a fully connected system of n binary units in the all-off state.

    Every conditional probability is drawn uniformly from (0.05, 1) and
    normalized, with ``numpy.random.default_rng(seed)``.
    """
    import numpy as np

    import pyphi

    rng = np.random.default_rng(seed)
    factors = []
    for _ in range(n):
        table = rng.uniform(0.05, 1.0, size=(*([2] * n), 2))
        factors.append(table / table.sum(axis=-1, keepdims=True))
    substrate = pyphi.Substrate(
        marginals=factors,
        state_space=tuple((0, 1) for _ in range(n)),
        cm=np.ones((n, n), dtype=int),
    )
    return pyphi.System(substrate, (0,) * n)


def _units(subject: Any) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Return the units of a system or a substrate, and their labels as an argument.

    The baseline has older names for both.
    """
    if hasattr(subject, "unit_indices"):
        return subject.unit_indices, {"unit_labels": subject.unit_labels}
    return subject.node_indices, {"node_labels": subject.node_labels}


def _build_system_partition(
    system: Any, blocks: tuple[tuple[int, ...], ...], directions: tuple[str, ...]
) -> Any:
    """Build the tree's own partition object for a sampled partition.

    Follows ``pyphi.partition._directed_set_partitions`` line for line.
    """
    import numpy as np

    from pyphi.direction import Direction
    from pyphi.models.partitions import DirectedSetPartition

    indices, labels = _units(system)
    n = len(indices)
    units = set(range(n))
    cut_matrix = np.zeros([n, n], dtype=int)
    for part, name in zip(blocks, directions, strict=True):
        direction = Direction[name]
        nonpart = list(units - set(part))
        if direction == Direction.CAUSE:
            source, target = nonpart, list(part)
        else:
            source, target = list(part), nonpart
        cut_matrix[np.ix_(source, target)] = 1
        if direction == Direction.BIDIRECTIONAL:
            cut_matrix[np.ix_(target, source)] = 1
    return DirectedSetPartition(
        indices,
        cut_matrix,
        **labels,
        set_partition=[list(part) for part in blocks],
    )


def work_sia_ring(params: dict[str, Any]) -> dict[str, Any]:
    """System irreducibility analysis of the noisy-majority ring."""
    import numpy as np

    import pyphi

    n = params["n"]
    substrate = noisy_majority_ring(n)
    state = (1,) * n
    count = directed_set_partition_count(n)

    def make() -> Any:
        return pyphi.System(substrate, state)

    if params["mode"] == "live":
        timings, sia = _cold_then_warm(make, lambda s: s.sia(), params["repeats"])
        return {
            "timings": timings,
            "info": {"phi": float(sia.phi), "partitions": count},
        }

    # Sampled: the sweep's cost as (partitions) x (mean time per partition).
    system = make()
    info: dict[str, Any] = {"partitions": count}
    if n <= 6:
        from pyphi.partition import system_partitions

        indices, labels = _units(system)
        own = {
            p.cut_matrix(n).astype(np.uint8).tobytes()
            for p in system_partitions(indices, **labels)
        }
        mine = {
            _build_system_partition(system, blocks, directions)
            .cut_matrix(n)
            .astype(np.uint8)
            .tobytes()
            for blocks, directions in all_directed_set_partitions(n)
        }
        info["enumeration_count"] = len(own)
        info["sampler_support_equals_enumeration"] = own == mine
    size, batches = params["sample_size"], params["sample_batches"]
    drawn = sample_directed_set_partitions(n, size * batches, params["seed"])
    partitions = [_build_system_partition(system, b, d) for b, d in drawn]
    # The first call computes the specified state, which the sweep computes
    # once; later calls are given it, as the sweep's partitions are.
    first_seconds, first = _timed(lambda: system.sia(partitions=partitions[:1]))
    batch_seconds, batch_sizes, batch_phi = [], [], []
    for index in range(0, len(partitions), size):
        chunk = partitions[index : index + size]
        seconds, result = _timed(
            lambda chunk=chunk: system.sia(
                partitions=chunk, system_state=first.system_state
            )
        )
        batch_seconds.append(seconds)
        batch_sizes.append(len(chunk))
        batch_phi.append(float(result.phi))
    info.update(
        first_call_seconds=first_seconds,
        batch_seconds=batch_seconds,
        batch_sizes=batch_sizes,
        # A sweep stops at the first partition with zero phi. A positive
        # minimum over each batch shows that every sampled partition ran.
        min_phi_over_batches=min(batch_phi),
        seed=params["seed"],
    )
    return {"timings": None, "info": info}


def work_sia_example(params: dict[str, Any]) -> dict[str, Any]:
    """System irreducibility analysis of a packaged example system."""
    from pyphi import examples

    make = getattr(examples, params["example"] + "_system")
    timings, sia = _cold_then_warm(make, lambda s: s.sia(), params["repeats"])
    units = len(_units(make())[0])
    return {
        "timings": timings,
        "info": {
            "phi": float(sia.phi),
            "units": units,
            "partitions": directed_set_partition_count(units),
        },
    }


def work_ces_example(params: dict[str, Any]) -> dict[str, Any]:
    """Cause-effect structure of a packaged example system."""
    from pyphi import examples

    make = getattr(examples, params["example"] + "_system")
    timings, ces = _cold_then_warm(make, lambda s: s.ces(), params["repeats"])
    distinctions = list(ces.distinctions)
    return {
        "timings": timings,
        "info": {
            "units": len(_units(make())[0]),
            "distinctions": len(distinctions),
            "sum_phi_distinctions": float(sum(float(d.phi) for d in distinctions)),
        },
    }


def work_mechanism_mip(params: dict[str, Any]) -> dict[str, Any]:
    """Minimum partition of one mechanism over one purview."""
    from pyphi import cost
    from pyphi import examples
    from pyphi.direction import Direction

    if params["system"] == "dense":

        def make() -> Any:
            return dense_random_system(params["n"], params["seed"])

    else:
        make = getattr(examples, params["system"] + "_system")
    units = tuple(range(params["n"]))
    direction = Direction[params["direction"]]
    info: dict[str, Any] = {"mechanism_size": len(units), "purview_size": len(units)}
    if params["mode"] == "live":
        info["partitions"] = cost.partition_sweep_count(len(units), len(units))
        timings, mip = _cold_then_warm(
            make, lambda s: s.find_mip(direction, units, units), params["repeats"]
        )
        info["phi"] = float(mip.phi)
        return {"timings": timings, "info": info}

    # Sampled: every ``stride``-th of the first partitions the tree itself
    # enumerates. This is a systematic sample of the start of the enumeration
    # and not a uniform sample of all partitions.
    from pyphi.partition import all_joint_partitions

    system = make()
    size, stride = params["sample_size"], params["sample_stride"]
    enumerate_seconds, sample = _timed(
        lambda: list(
            itertools.islice(
                all_joint_partitions(units, units, **_units(system)[1]),
                0,
                size * stride,
                stride,
            )
        )
    )
    first_seconds, _ = _timed(
        lambda: system.find_mip(direction, units, units, partitions=sample[:1])
    )
    batch_seconds, batch_phi = [], []
    quarter = max(1, len(sample) // 4)
    for index in range(0, len(sample), quarter):
        chunk = sample[index : index + quarter]
        seconds, result = _timed(
            lambda chunk=chunk: system.find_mip(
                direction, units, units, partitions=chunk
            )
        )
        batch_seconds.append(seconds)
        batch_phi.append(float(result.phi))
    info.update(
        enumerated=size * stride,
        enumerate_seconds=enumerate_seconds,
        first_call_seconds=first_seconds,
        batch_seconds=batch_seconds,
        batch_sizes=[
            len(sample[index : index + quarter])
            for index in range(0, len(sample), quarter)
        ],
        min_phi_over_batches=min(batch_phi),
    )
    return {"timings": None, "info": info}


def work_estimate_analysis(params: dict[str, Any]) -> dict[str, Any]:
    """``pyphi.estimate_analysis`` of the distinctions of a sparse ring."""
    import dataclasses

    import pyphi

    factors, cm = sparse_ring_factors(params["n"])
    substrate = pyphi.Substrate(marginals=factors, cm=cm)
    estimates = []

    def run() -> None:
        estimates.append(
            pyphi.estimate_analysis(
                substrate, compute="distinctions", limit=params["limit"]
            )
        )

    timings = _repeat(run, params["repeats"])
    fields = {
        field.name: getattr(estimates[0], field.name)
        for field in dataclasses.fields(estimates[0])
    }
    return {
        "timings": timings,
        "info": {
            "units": params["n"],
            "limit": params["limit"],
            "estimate": {
                name: value if isinstance(value, (int, float, bool, str)) else str(value)
                for name, value in fields.items()
                if value is not None
            },
        },
    }


def work_state_reachable(params: dict[str, Any]) -> dict[str, Any]:
    """``pyphi.validate.state_reachable`` on a sparse deterministic ring."""
    from types import SimpleNamespace

    from pyphi import validate
    from pyphi.core.tpm.factored import FactoredTPM

    n = params["n"]
    factors, _ = sparse_ring_factors(n)
    tpm = FactoredTPM(factors)
    # ``state_reachable`` reads three attributes of a system. A stand-in with
    # those attributes isolates the check from the System constructor, which
    # runs the same check.
    system: Any = SimpleNamespace(
        # The second name is the one of earlier versions, for the baseline.
        substrate=SimpleNamespace(tpm=tpm, factored_tpm=tpm),
        state=(0,) * n,
        _resolved_background_conditioning=lambda: "CAUSAL_MARGINALIZATION",
    )
    timings = _repeat(lambda: validate.state_reachable(system), params["repeats"])
    return {"timings": timings, "info": {"units": n, "state": "all off"}}


def _matching_substrate(seed: int, n_sens: int, n_sys: int) -> tuple[Any, Any, Any]:
    """Sensory fair coins driving recurrently coupled system units."""
    import numpy as np

    import pyphi

    rng = np.random.default_rng(seed)
    n = n_sens + n_sys
    sensory = tuple(range(n_sens))
    system = tuple(range(n_sens, n))
    weights = np.zeros((n, n))
    for i in system:
        for j in system:
            weights[i, j] = rng.normal(0.0, 1.0)
    for k, s in enumerate(sensory):
        weights[s, system[k % n_sys]] = 2.5
    bias = rng.normal(0.0, 0.3, size=n)
    tpm = np.zeros((*([2] * n), n))
    for state in itertools.product((0, 1), repeat=n):
        signed = np.array(state) * 2 - 1
        for j in range(n):
            drive = 2.0 * (signed @ weights[:, j] + bias[j])
            tpm[(*state, j)] = 0.5 if j in sensory else 1.0 / (1.0 + np.exp(-drive))
    return pyphi.Substrate(tpm, cm=(weights != 0).astype(int)), sensory, system


def _matching_structures(substrate: Any, sensory: Any, system: Any) -> tuple[Any, Any]:
    """Unfold the cause-effect structure each stimulus triggers."""
    import pyphi
    from pyphi.matching import PerceptualSystem

    perceptual = PerceptualSystem(
        substrate, system_indices=system, sensory_indices=sensory
    )
    triggered = perceptual.triggered_tpm(tau=3, tau_clamp=3)
    n = len(_units(substrate)[0])
    structures = {}
    with pyphi.config.override(relation_computation="ANALYTICAL"):
        for stimulus in itertools.product((0, 1), repeat=len(sensory)):
            response = triggered.argmax_state(stimulus)
            full = [0] * n
            for index, value in zip(sensory, stimulus, strict=True):
                full[index] = value
            for index, value in zip(system, response, strict=True):
                full[index] = value
            ces = substrate.ces(state=tuple(full), subset=system)
            _ = ces.relations
            structures[stimulus] = ces
    return structures, triggered


def work_richness(params: dict[str, Any]) -> dict[str, Any]:
    """``Perception.richness`` of the structure triggered by one stimulus."""
    from pyphi.matching.perception import Perception

    substrate, sensory, system = _matching_substrate(params["seed"], 2, 4)
    structures, triggered = _matching_structures(substrate, sensory, system)
    stimulus = (0, 0)
    ces = structures[stimulus]
    values = []

    def run() -> float:
        perception = Perception(ces=ces, triggered_tpm=triggered, stimulus=stimulus)
        # Both trees need the coefficients; richness alone is timed.
        _ = perception.triggering_coefficients
        seconds, value = _timed(lambda: perception.richness)
        values.append(float(value))
        return seconds

    seconds = [run() for _ in range(1 + params["repeats"])]
    return {
        "timings": {"cold": seconds[0], "warm": seconds[1:]},
        "info": {
            "distinctions": len(ces.distinctions),
            "relations": int(ces.relations.num_relations()),
            "richness": values[0],
        },
    }


def work_analytical_differentiation(params: dict[str, Any]) -> dict[str, Any]:
    """``Differentiation.differentiation`` of K structures, by the closed form."""
    import dataclasses

    import numpy as np

    from pyphi.matching import Differentiation
    from pyphi.matching.perception import Perception

    substrate, sensory, system = _matching_substrate(params["seed"], 2, 4)
    structures, triggered = _matching_structures(substrate, sensory, system)
    stimulus = (0, 0)
    ces = structures[stimulus]
    base = list(ces.distinctions)
    # K overlapping structures: each is the base structure with three of its
    # distinctions dropped at random.
    rng = np.random.default_rng(params["subset_seed"])
    members: list[frozenset[Any]] = []
    while len(members) < params["k"]:
        drop = set(rng.choice(len(base), size=3, replace=False).tolist())
        subset = frozenset(d for i, d in enumerate(base) if i not in drop)
        if subset not in members:
            members.append(subset)
    values = []

    def structure(subset: frozenset[Any]) -> Any:
        distinctions = type(ces.distinctions)(subset)
        relations = type(ces.relations)(distinctions)
        return dataclasses.replace(ces, distinctions=distinctions, relations=relations)

    def run() -> None:
        perceptions = tuple(
            Perception(ces=structure(subset), triggered_tpm=triggered, stimulus=stimulus)
            for subset in members
        )
        values.append(float(Differentiation(perceptions).differentiation))

    timings = _repeat(run, params["repeats"])
    return {
        "timings": timings,
        "info": {
            "structures": params["k"],
            "base_distinctions": len(base),
            "value": values[0],
        },
    }


def work_exact_matching(params: dict[str, Any]) -> dict[str, Any]:
    """``MatchingAnalysis.exact_matching`` over every stimulus."""
    import numpy as np

    from pyphi.matching import MatchingAnalysis
    from pyphi.matching.perception import Perception

    if not hasattr(MatchingAnalysis, "exact_matching"):
        return {"timings": None, "info": {"available": False}}
    substrate, sensory, system = _matching_substrate(
        params["seed"], params["n_sens"], params["n_sys"]
    )
    setup_seconds, (structures, triggered) = _timed(
        lambda: _matching_structures(substrate, sensory, system)
    )
    stimuli = sorted(structures)
    rng = np.random.default_rng(params["world_seed"])
    world = dict(
        zip(stimuli, rng.dirichlet(np.ones(len(stimuli))).tolist(), strict=True)
    )
    results = []

    def run() -> None:
        perceptions = {
            x: Perception(ces=ces, triggered_tpm=triggered, stimulus=x)
            for x, ces in structures.items()
        }
        analysis = MatchingAnalysis(perceptions=perceptions, world_distribution=world)
        results.append(analysis.exact_matching(k=params["k"], subsequence_max=True))

    timings = _repeat(run, params["repeats"])
    return {
        "timings": timings,
        "info": {
            "available": True,
            "stimuli": len(stimuli),
            "window_lengths": [2, params["k"]],
            "sequences_at_longest_window": len(stimuli) ** params["k"],
            "matching": float(results[0].value),
            "best_window_length": int(results[0].window_length),
            "setup_seconds_unfolding_structures": setup_seconds,
        },
    }


def work_macro_sequences(params: dict[str, Any]) -> dict[str, Any]:
    """Cause and effect TPMs of one macro unit in a dense random substrate."""
    import tracemalloc

    import numpy as np

    import pyphi
    from pyphi.macro import MacroUnit
    from pyphi.macro.tpm import macro_tpms

    n, constituents, tau = params["n"], tuple(params["constituents"]), params["tau"]
    rng = np.random.default_rng(params["seed"])
    substrate = pyphi.Substrate(rng.random((2**n, n)))
    mapping = (*([0] * (2 ** (len(constituents) * tau) - 1)), 1)
    unit = MacroUnit(constituents, tau, mapping)
    history = ((0,) * n,) * tau

    def run() -> Any:
        pyphi.cache.clear_all()
        return macro_tpms(substrate, (unit,), history)

    timings = _repeat(run, params["repeats"])
    tracemalloc.start()
    out = run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {
        "timings": timings,
        "info": {
            "micro_units": n,
            "constituents": list(constituents),
            "micro_grain": tau,
            "peak_mib": peak / 2**20,
            "probabilities_of_on": [tpm.factor(0)[:, 1].tolist() for tpm in out],
        },
    }


def _plotted_matrix_total(figure: Any) -> float | None:
    """Return the sum above the diagonal of the first heat map of a figure."""
    import numpy as np

    for trace in figure.data:
        z = getattr(trace, "z", None)
        if z is None:
            continue
        matrix = np.array(z, dtype=float)
        if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
            return float(np.nansum(np.triu(matrix, k=1)))
    return None


def work_plot_ces(params: dict[str, Any]) -> dict[str, Any]:
    """``plot_ces`` of a packaged example, one view."""
    from pyphi import examples
    from pyphi import visualize

    system = getattr(examples, params["example"] + "_system")()
    setup_seconds, ces = _timed(system.ces)
    figures = []

    def run() -> None:
        figures.append(visualize.plot_ces(ces, view=params["view"]))

    timings = _repeat(run, params["repeats"])
    info: dict[str, Any] = {
        "distinctions": len(ces.distinctions),
        "relations": int(ces.relations.num_relations()),
        "setup_seconds_ces": setup_seconds,
    }
    if params["view"] == "matrix":
        info["sum_above_diagonal_drawn"] = _plotted_matrix_total(figures[0])
    return {"timings": timings, "info": info}


def _ring_tables(n: int, seed: int) -> tuple[list[tuple[int, ...]], list[Any]]:
    import numpy as np

    rng = np.random.default_rng(seed)
    parents = [tuple(sorted(((i - 1) % n, (i + 1) % n))) for i in range(n)]
    tables = []
    for _ in range(n):
        p = rng.random((2, 2))
        tables.append(np.stack([1.0 - p, p], axis=-1))
    return parents, tables


def _padded(n: int, parents: tuple[int, ...], table: Any) -> Any:
    shape = [1] * n + [2]
    for parent in parents:
        shape[parent] = 2
    return table.reshape(shape)


def work_factored_row(params: dict[str, Any]) -> dict[str, Any]:
    """Every unit's next-state probabilities given one state of the substrate."""
    import numpy as np

    from pyphi.core.tpm.factored import FactoredTPM

    n = params["n"]
    parents, tables = _ring_tables(n, params["seed"])
    tpm = FactoredTPM([_padded(n, parents[i], tables[i]) for i in range(n)])
    rng = np.random.default_rng(params["seed"] + 1)
    states = [tuple(int(v) for v in rng.integers(0, 2, n)) for _ in range(100)]
    lookup: Any
    if hasattr(tpm, "row"):
        method = "FactoredTPM.row(state)"
        lookup = tpm.row
    else:
        method = "FactoredTPM._factor_at(i, state) for every unit i"

        def per_unit(state: tuple[int, ...]) -> list[Any]:
            return [tpm._factor_at(i, state) for i in range(n)]

        lookup = per_unit

    reference = [
        [tables[i][state[parents[i][0]], state[parents[i][1]]] for i in range(n)]
        for state in states
    ]
    correct = all(
        np.array_equal(np.asarray(lookup(state)), np.asarray(expected))
        for state, expected in zip(states, reference, strict=True)
    )

    def run() -> None:
        for state in states:
            lookup(state)

    timings = _repeat(run, params["repeats"])
    per_row = {
        "cold": timings["cold"] / len(states),
        "warm": [seconds / len(states) for seconds in timings["warm"]],
    }
    return {
        "timings": per_row,
        "info": {
            "units": n,
            "rows_per_repeat": len(states),
            "method": method,
            "equals_reference": bool(correct),
        },
    }


def work_factored_build(params: dict[str, Any]) -> dict[str, Any]:
    """Build a FactoredTPM of n units with two inputs each."""
    import numpy as np

    from pyphi.core.tpm.factored import FactoredTPM

    n = params["n"]
    parents, tables = _ring_tables(n, params["seed"])
    if not hasattr(FactoredTPM, "from_factors"):
        try:
            FactoredTPM([_padded(n, parents[i], tables[i]) for i in range(n)])
        except Exception as error:
            return {
                "timings": None,
                "info": {
                    "available": False,
                    "error": f"{type(error).__name__}: {str(error)[:200]}",
                },
            }
        return {"timings": None, "info": {"available": False, "error": "no error"}}
    built = []

    def run() -> None:
        built.append(FactoredTPM.from_factors(tables, parents))

    timings = _repeat(run, params["repeats"])
    rng = np.random.default_rng(params["seed"])
    state = tuple(int(v) for v in rng.integers(0, 2, n))
    row = np.asarray(built[0].row(state))
    expected = np.asarray(
        [tables[i][state[parents[i][0]], state[parents[i][1]]] for i in range(n)]
    )
    return {
        "timings": timings,
        "info": {
            "available": True,
            "units": n,
            "states": f"2**{n}",
            "row_equals_reference": bool(np.array_equal(row, expected)),
        },
    }


def work_provenance(params: dict[str, Any]) -> dict[str, Any]:
    """``Provenance.capture()``, the record attached to every result."""
    from pyphi.provenance import Provenance

    calls = params["calls"]

    def run() -> None:
        for _ in range(calls):
            Provenance.capture()

    timings = _repeat(run, params["repeats"])
    return {
        "timings": {
            "cold": timings["cold"] / calls,
            "warm": [seconds / calls for seconds in timings["warm"]],
        },
        "info": {"calls_per_repeat": calls},
    }


def work_large_system(params: dict[str, Any]) -> dict[str, Any]:
    """φₛ of a large ring or square grid, or the part of its structure up to an order.

    Each unit usually keeps its state, and is more likely to change it if its neighbors
    disagree, as in ``docs/howto/large-systems.md``. All units are on.
    """
    import numpy as np

    import pyphi

    n = params["units"]
    side = math.isqrt(n)
    factors, parents = [], []
    for unit in range(n):
        if params["shape"] == "ring":
            neighbors = [(unit - 1) % n, (unit + 1) % n]
        else:
            row, column = divmod(unit, side)
            around = [(row - 1, column), (row + 1, column)]
            around += [(row, column - 1), (row, column + 1)]
            neighbors = [
                r * side + c for r, c in around if 0 <= r < side and 0 <= c < side
            ]
        own, *others = np.indices((2,) * (1 + len(neighbors)))
        disagreeing = sum((other != own).astype(int) for other in others)
        p_flip = 0.002 * (1 + 2 * disagreeing)
        p_on = np.where(own == 1, 1 - p_flip, p_flip)
        factors.append(np.stack([1 - p_on, p_on], axis=-1))
        parents.append((unit, *neighbors))
    substrate = pyphi.Substrate.from_factors(factors, parents=parents)
    order = params["max_order"]
    what: dict[str, Any] = (
        {"scope": pyphi.CESScope.up_to_order(order)} if order else {"compute": "sia"}
    )
    with pyphi.config.override(mip_search="UPPER_BOUND"):
        seconds, result = _timed(lambda: pyphi.analyze(substrate, (1,) * n, **what))
    info = {"units": n, "phi": float(result.phi)}
    if order:
        info.update(
            distinctions=len(result.distinctions),
            big_phi=float(result.big_phi),
            big_phi_is_lower_bound=result.ces.big_phi_is_lower_bound,
        )
    return {"timings": {"cold": seconds, "warm": []}, "info": info}


def work_inventory(params: dict[str, Any]) -> dict[str, Any]:
    """Resolve public names and examples, and list the registered formalisms."""
    import importlib

    import pyphi
    import pyphi.examples
    from pyphi import formalism

    def resolves(name: str) -> bool:
        parts = name.split(".")
        for cut in range(len(parts), 0, -1):
            try:
                target: Any = importlib.import_module(".".join(parts[:cut]))
            except ImportError:
                continue
            try:
                for attribute in parts[cut:]:
                    target = getattr(target, attribute)
            except AttributeError:
                return False
            return True
        return False

    return {
        "apis": {name: resolves(name) for name in params["apis"]},
        "examples": {name: hasattr(pyphi.examples, name) for name in params["examples"]},
        "formalisms": list(formalism.FORMALISM_REGISTRY),
        "default_formalism": str(pyphi.config.formalism.iit.version),
    }


WORKERS = {
    "sia_ring": work_sia_ring,
    "sia_example": work_sia_example,
    "ces_example": work_ces_example,
    "mechanism_mip": work_mechanism_mip,
    "estimate_analysis": work_estimate_analysis,
    "state_reachable": work_state_reachable,
    "richness": work_richness,
    "analytical_differentiation": work_analytical_differentiation,
    "exact_matching": work_exact_matching,
    "macro_sequences": work_macro_sequences,
    "plot_ces": work_plot_ces,
    "factored_row": work_factored_row,
    "factored_build": work_factored_build,
    "provenance": work_provenance,
    "large_system": work_large_system,
    "inventory": work_inventory,
}


def run_worker(name: str, params: dict[str, Any], expect_root: str) -> None:
    """Run one workload in this interpreter and print its result as JSON."""
    import numpy

    import pyphi

    imported = Path(pyphi.__file__).resolve()
    if Path(expect_root).resolve() not in imported.parents:
        raise SystemExit(f"pyphi was imported from {imported}, not {expect_root}")
    from pyphi.conf import presets

    overrides: dict[str, Any] = {"progress_bars": False, "parallel": False}
    formalism = params.get("formalism")
    if formalism:
        overrides.update(dict(getattr(presets, formalism)))
    started = time.perf_counter()
    with pyphi.config.override(**overrides):
        result = WORKERS[name](params)
        result["config"] = {
            "iit_version": str(pyphi.config.formalism.iit.version),
            "parallel": bool(pyphi.config.infrastructure.parallel),
            "progress_bars": bool(pyphi.config.infrastructure.progress_bars),
        }
    result["process_seconds"] = time.perf_counter() - started
    result["versions"] = {
        "pyphi": pyphi.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
    }
    print(RESULT_MARKER + json.dumps(result), flush=True)


# ---------------------------------------------------------------------------
# Orchestrator: the plan of workloads
# ---------------------------------------------------------------------------

EXACT_SYSTEM = (
    "The probability of a state under any partition is a product of one "
    "factor per unit, and a unit's factor depends on the partition only "
    "through the set of its inputs that the partition replaces with noise "
    "(Albantakis et al. 2023, Eqs. 17-18 and 39). PyPhi 2.0 tabulates those "
    "factors once per system and evaluates every directed set partition "
    "from the table, each partition exactly once. The minimum partition, "
    "its ties and the runner-up are then re-evaluated by the general "
    "partition code, so every reported number comes from the same code "
    "path as before."
)
EXACT_MECHANISM = (
    "Mechanism-purview pairs with at most 10,000 partitions are tabulated "
    "from per-unit factors. For larger pairs, integrated information and "
    "its normalization are sums of one term per purview unit, so "
    "Dinkelbach's method gives a lower bound on normalized phi for every "
    "partition of the mechanism at once. The bounds are used only to "
    "discard partitions; every partition that survives is enumerated and "
    "evaluated exactly, in PyPhi's enumeration order, so ties resolve as in "
    "a full sweep."
)

# Each workload: the worker that runs it, the parameters for each tree, and
# the text the report shows. ``baseline`` is the live run on the baseline
# tree, ``sampled`` an extrapolating run on the baseline tree.
WORKLOADS: list[dict[str, Any]] = [
    {
        "id": "sia_fig7",
        "worker": "sia_example",
        "category": "core",
        "title": "System integrated information, 5 units",
        "detail": "Figure 7 system of Albantakis et al. (2023), IIT 4.0 (2023)",
        "api": "System.sia()",
        "candidate": {"example": "iit4_2023_fig7", "repeats": 3},
        "baseline": {"example": "iit4_2023_fig7", "repeats": 1},
        "formalism": "iit4_2023",
        "why_exact": EXACT_SYSTEM,
    },
    {
        "id": "sia_fig6d",
        "worker": "sia_example",
        "category": "core",
        "title": "System integrated information, 6 units",
        "detail": "Figure 6D system of Albantakis et al. (2023), IIT 4.0 (2023)",
        "api": "System.sia()",
        "candidate": {"example": "iit4_2023_fig6d", "repeats": 3},
        "baseline": {"example": "iit4_2023_fig6d", "repeats": 0},
        "formalism": "iit4_2023",
        "why_exact": EXACT_SYSTEM,
    },
    {
        "id": "ces_fig7",
        "worker": "ces_example",
        "category": "core",
        "title": "Cause-effect structure, 5 units",
        "detail": "Figure 7 system: 23 distinctions and 13,740 relations",
        "api": "System.ces()",
        "candidate": {"example": "iit4_2023_fig7", "repeats": 1},
        "baseline": {"example": "iit4_2023_fig7", "repeats": 0},
        "formalism": "iit4_2023",
        "why_exact": EXACT_MECHANISM
        + " After this change the structure's time is dominated by "
        "repertoires and specified states, which is why the gain is smaller "
        "than for a single partition search.",
    },
    {
        "id": "ces_fig6a",
        "worker": "ces_example",
        "category": "core",
        "title": "Cause-effect structure, 6 units (Figure 6A)",
        "detail": "Figure 6A system of Albantakis et al. (2023)",
        "api": "System.ces()",
        "candidate": {"example": "iit4_2023_fig6a", "repeats": 0},
        "baseline": {"example": "iit4_2023_fig6a", "repeats": 0},
        "long_baseline": True,
        "formalism": "iit4_2023",
        "why_exact": EXACT_MECHANISM,
    },
    {
        "id": "ces_fig6d",
        "worker": "ces_example",
        "category": "core",
        "title": "Cause-effect structure, 6 units (Figure 6D)",
        "detail": "Figure 6D system of Albantakis et al. (2023)",
        "api": "System.ces()",
        "candidate": {"example": "iit4_2023_fig6d", "repeats": 0},
        "baseline": {"example": "iit4_2023_fig6d", "repeats": 0},
        "long_baseline": True,
        "formalism": "iit4_2023",
        "why_exact": EXACT_MECHANISM,
    },
    {
        "id": "mip_88_cause",
        "worker": "mechanism_mip",
        "category": "core",
        "title": "Mechanism partition search, 8 units over 8 units (cause)",
        "detail": "All 2,540,606,805 partitions of a dense random 8-unit system",
        "api": "System.find_mip(Direction.CAUSE, mechanism, purview)",
        "candidate": {
            "system": "dense",
            "n": 8,
            "direction": "CAUSE",
            "mode": "live",
            "seed": SEEDS["dense_system"],
            "repeats": 3,
        },
        "sampled": {
            "system": "dense",
            "n": 8,
            "direction": "CAUSE",
            "mode": "sampled",
            "seed": SEEDS["dense_system"],
            "sample_size": 200,
            "sample_stride": 250,
        },
        "formalism": "iit4_2023",
        "why_exact": EXACT_MECHANISM,
    },
    {
        "id": "mip_88_effect",
        "worker": "mechanism_mip",
        "category": "core",
        "title": "Mechanism partition search, 8 units over 8 units (effect)",
        "detail": "All 2,540,606,805 partitions of a dense random 8-unit system",
        "api": "System.find_mip(Direction.EFFECT, mechanism, purview)",
        "candidate": {
            "system": "dense",
            "n": 8,
            "direction": "EFFECT",
            "mode": "live",
            "seed": SEEDS["dense_system"],
            "repeats": 3,
        },
        "sampled": {
            "system": "dense",
            "n": 8,
            "direction": "EFFECT",
            "mode": "sampled",
            "seed": SEEDS["dense_system"],
            "sample_size": 200,
            "sample_stride": 250,
        },
        "formalism": "iit4_2023",
        "why_exact": EXACT_MECHANISM,
    },
    {
        "id": "estimate_analysis",
        "worker": "estimate_analysis",
        "category": "extensions",
        "title": "Cost estimate before a run, 10 units",
        "detail": "estimate_analysis(compute='distinctions', limit=10000), sparse ring",
        "api": "pyphi.estimate_analysis(substrate, compute='distinctions', limit=10000)",
        "candidate": {"n": 10, "limit": 10000, "repeats": 3},
        "baseline": {"n": 10, "limit": 10000, "repeats": 0},
        "baseline_cap": 100,
        "why_exact": (
            "Partition counts come from closed forms (sums over Stirling "
            "numbers) and no longer from enumerating the partitions, and "
            "connectivity checks of candidate purviews now count toward "
            "the work limit. Both trees return a capped lower bound; the "
            "bounds differ because the limit now stops the count sooner."
        ),
    },
    {
        "id": "state_reachable",
        "worker": "state_reachable",
        "category": "extensions",
        "title": "Reachability check of a state, 26 units",
        "detail": "validate.state_reachable on a sparse deterministic ring",
        "api": "pyphi.validate.state_reachable(system)",
        "candidate": {"n": 26, "repeats": 5},
        "baseline": {"n": 26, "repeats": 0},
        "why_exact": (
            "A state is reachable when some previous state gives every unit "
            "its current value with nonzero probability. Each unit's "
            "condition involves only its inputs, so the previous-state "
            "variables are eliminated one at a time over those small "
            "boolean tables, with the same answer as testing all 2^n "
            "previous states."
        ),
    },
    {
        "id": "analytical_differentiation",
        "worker": "analytical_differentiation",
        "category": "extensions",
        "title": "Differentiation of 16 cause-effect structures",
        "detail": "differentiation of 16 overlapping structures",
        "api": "pyphi.matching.Differentiation(perceptions).differentiation",
        "candidate": {
            "seed": SEEDS["matching_substrate"],
            "subset_seed": SEEDS["differentiation_subsets"],
            "k": 16,
            "repeats": 3,
        },
        "baseline": {
            "seed": SEEDS["matching_substrate"],
            "subset_seed": SEEDS["differentiation_subsets"],
            "k": 16,
            "repeats": 0,
        },
        "why_exact": (
            "A relation's phi is the number of purview units its "
            "distinctions share times their smallest density, so the "
            "relation term is summed unit by unit with a table that counts "
            "the sets of distinctions lying in one structure. Every term is "
            "non-negative and every count an exact integer. It replaces "
            "inclusion-exclusion over the 2^K subsets of structures, whose "
            "alternating sum also lost digits to cancellation."
        ),
    },
    {
        "id": "richness",
        "worker": "richness",
        "category": "extensions",
        "title": "Perceptual richness of one structure",
        "detail": "Perception.richness, 14 distinctions and 8,319 relations",
        "api": "pyphi.matching.Perception(...).richness",
        "candidate": {"seed": SEEDS["matching_substrate"], "repeats": 4},
        "baseline": {"seed": SEEDS["matching_substrate"], "repeats": 2},
        "why_exact": (
            "When a structure carries every relation, the sum over "
            "relations has a closed form over the distinctions, so no "
            "relation is built. A structure whose relations were "
            "enumerated or filtered still takes the enumerating path."
        ),
    },
    {
        "id": "exact_matching",
        "worker": "exact_matching",
        "category": "extensions",
        "title": "Exact matching over 256 stimuli",
        "detail": "Expectation over all stimulus sequences of length 2 to 20",
        "api": "pyphi.matching.MatchingAnalysis(...).exact_matching(k=20)",
        "candidate": {
            "seed": SEEDS["matching_substrate"],
            "world_seed": SEEDS["matching_world"],
            "n_sens": 8,
            "n_sys": 3,
            "k": 20,
            "repeats": 2,
        },
        "new_capability": True,
        "baseline_note": (
            "The baseline has no exact method: matching() estimates the "
            "same expectation by sampling sequences."
        ),
        "why_exact": (
            "The perceptual differentiation of a sequence depends only on "
            "the set of stimuli in it, and is a sum over components of the "
            "largest perception value among them. Its expectation over the "
            "m^k sequences of independently drawn stimuli is therefore a "
            "sum over components, at the cost of one differentiation of "
            "all stimuli together, whatever the sequence length."
        ),
    },
    {
        "id": "macro_sequences",
        "worker": "macro_sequences",
        "category": "extensions",
        "title": "TPMs of a macro unit, 10 micro units",
        "detail": "5 constituents updated over 2 micro steps",
        "api": "pyphi.macro.macro_tpms(substrate, units, micro_history)",
        "candidate": {
            "n": 10,
            "constituents": [0, 1, 2, 3, 4],
            "tau": 2,
            "seed": SEEDS["macro_transition"],
            "repeats": 3,
        },
        "baseline": {
            "n": 10,
            "constituents": [0, 1, 2, 3, 4],
            "tau": 2,
            "seed": SEEDS["macro_transition"],
            "repeats": 0,
        },
        "why_exact": (
            "The probabilities of a macro unit's sequences of micro states "
            "are added up one micro step at a time, so the sequences are "
            "never listed. The sums use exact integers, and each "
            "probability is rounded once at the end."
        ),
    },
    {
        "id": "factored_row",
        "worker": "factored_row",
        "category": "extensions",
        "title": "Row lookup in a 63-unit factored TPM",
        "detail": "Every unit's next-state probabilities for one state",
        "api": "FactoredTPM.row(state)",
        "statistic": "per_call_steady",
        "candidate": {"n": 63, "seed": SEEDS["factored_tpm"], "repeats": 5},
        "baseline": {"n": 63, "seed": SEEDS["factored_tpm"], "repeats": 3},
        "why_exact": (
            "Each unit's factor is stored over its inputs only, not as an "
            "array with one axis per unit of the substrate. A lookup reads "
            "the same numbers from a smaller array."
        ),
    },
    {
        "id": "factored_build",
        "worker": "factored_build",
        "category": "extensions",
        "title": "Build a 100-unit factored TPM",
        "detail": "100 binary units with two inputs each (2^100 states)",
        "api": "FactoredTPM.from_factors(tables, parents)",
        "candidate": {"n": 100, "seed": SEEDS["factored_tpm"] + 1, "repeats": 5},
        "baseline": {"n": 100, "seed": SEEDS["factored_tpm"] + 1, "repeats": 0},
        "new_capability": True,
        "baseline_note": (
            "The baseline stores one array axis per unit and NumPy arrays "
            "have at most 64 axes, so construction raises."
        ),
        "why_exact": (
            "Storing each factor over its inputs only removes the "
            "64-axis limit of NumPy arrays without changing any "
            "probability."
        ),
    },
    {
        "id": "plot_ces_lattice",
        "worker": "plot_ces",
        "category": "overhead",
        "title": "Plot a cause-effect structure (lattice view)",
        "detail": "plot_ces(view='lattice'), Figure 7 structure, 13,740 relations",
        "api": "pyphi.visualize.plot_ces(ces, view='lattice')",
        "candidate": {"example": "iit4_2023_fig7", "view": "lattice", "repeats": 2},
        "baseline": {"example": "iit4_2023_fig7", "view": "lattice", "repeats": 0},
        "why_exact": (
            "Relation faces are computed only when a view reads them, and "
            "the search for faces stops as soon as a partial intersection "
            "of purviews is empty. The lattice view reads no faces."
        ),
    },
    {
        "id": "plot_ces_matrix",
        "worker": "plot_ces",
        "category": "overhead",
        "title": "Plot a cause-effect structure (matrix view)",
        "detail": "plot_ces(view='matrix'), Figure 7 structure, 13,740 relations",
        "api": "pyphi.visualize.plot_ces(ces, view='matrix')",
        "candidate": {"example": "iit4_2023_fig7", "view": "matrix", "repeats": 2},
        "baseline": {"example": "iit4_2023_fig7", "view": "matrix", "repeats": 0},
        "why_exact": (
            "The matrix of summed relation phi between pairs of "
            "distinctions is computed in closed form from the analytical "
            "relations. The baseline summed only the 1,000 strongest "
            "relations, so its matrix was both slower and incomplete."
        ),
    },
    {
        "id": "provenance",
        "worker": "provenance",
        "category": "overhead",
        "title": "Provenance record of a result",
        "detail": "Provenance.capture(), attached to every result",
        "api": "pyphi.provenance.Provenance.capture()",
        "statistic": "per_call_steady",
        "candidate": {"calls": 2000, "repeats": 3},
        "baseline": {"calls": 2000, "repeats": 3},
        "why_exact": (
            "The installed version is looked up once per process, and a "
            "partition sweep captures provenance for the partitions it "
            "returns, not for every candidate. The record's contents are "
            "unchanged."
        ),
    },
]

SIA_RING_SIZES = (*range(3, 11), 12, 14, 16)  # the baseline ends at ten units
SIA_RING_CANDIDATE_REPEATS = {3: 3, 4: 3, 5: 3, 6: 3, 7: 3, 8: 3, 9: 1}
SIA_RING_BASELINE_LIVE = {3: 2, 4: 2, 5: 1, 6: 0}  # units -> warm repeats
SIA_RING_BASELINE_LONG = {7: 0}  # only with --long-baselines
SIA_RING_SAMPLED = range(5, 11)
SAMPLE_SIZE = 20
SAMPLE_BATCHES = 4

# Analyses that the baseline doesn't have: φₛ over the best partition that the faster
# search finds, and the part of a structure with mechanisms of one or two units.
LARGE_SYSTEMS = [
    {"id": "ub_sia_ring_100", "shape": "ring", "units": 100, "max_order": None},
    {"id": "ub_sia_grid_64", "shape": "grid", "units": 64, "max_order": None},
    {"id": "ub_sia_ring_200", "shape": "ring", "units": 200, "max_order": None},
    {"id": "scoped_ces_ring_200", "shape": "ring", "units": 200, "max_order": 2},
]


def planned_runs(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Return one record per subprocess to run."""
    runs: list[dict[str, Any]] = []
    for n in SIA_RING_SIZES:
        workload = f"sia_ring_n{n:02d}"
        runs.append(
            {
                "workload": workload,
                "role": "candidate",
                "worker": "sia_ring",
                "params": {
                    "n": n,
                    "mode": "live",
                    "repeats": SIA_RING_CANDIDATE_REPEATS.get(n, 0),
                },
                "cap": args.candidate_cap,
            }
        )
        if n in SIA_RING_BASELINE_LIVE or args.live_baseline:
            runs.append(
                {
                    "workload": workload,
                    "role": "baseline",
                    "worker": "sia_ring",
                    "params": {
                        "n": n,
                        "mode": "live",
                        "repeats": SIA_RING_BASELINE_LIVE.get(n, 0),
                    },
                    "cap": args.baseline_cap,
                }
            )
        elif n in SIA_RING_BASELINE_LONG and args.long_baselines:
            runs.append(
                {
                    "workload": workload,
                    "role": "baseline",
                    "worker": "sia_ring",
                    "params": {"n": n, "mode": "live", "repeats": 0},
                    "cap": args.long_cap,
                    "long": True,
                }
            )
        if n in SIA_RING_SAMPLED:
            runs.append(
                {
                    "workload": workload,
                    "role": "sampled",
                    "worker": "sia_ring",
                    "params": {
                        "n": n,
                        "mode": "sampled",
                        "sample_size": SAMPLE_SIZE,
                        "sample_batches": SAMPLE_BATCHES,
                        "seed": SEEDS["partition_sample"],
                    },
                    "cap": args.baseline_cap,
                }
            )
    for spec in WORKLOADS:
        for role in ("candidate", "baseline", "sampled"):
            source = role
            if role == "baseline" and "sampled" in spec and args.live_baseline:
                source = "candidate"
            if source not in spec:
                continue
            params = dict(spec[source])
            if "formalism" in spec:
                params["formalism"] = spec["formalism"]
            run = {
                "workload": spec["id"],
                "role": role,
                "worker": spec["worker"],
                "params": params,
                "cap": args.candidate_cap
                if role == "candidate"
                else spec.get("baseline_cap", args.baseline_cap),
            }
            if role == "baseline" and spec.get("long_baseline") and args.long_baselines:
                run["cap"] = args.long_cap
                run["long"] = True
            runs.append(run)
    runs.extend(
        {
            "workload": spec["id"],
            "role": "candidate",
            "worker": "large_system",
            "params": {key: value for key, value in spec.items() if key != "id"},
            "cap": args.candidate_cap,
        }
        for spec in LARGE_SYSTEMS
    )
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {run["workload"] for run in runs}
        if unknown:
            raise SystemExit(f"unknown workloads: {sorted(unknown)}")
        runs = [run for run in runs if run["workload"] in wanted]
    # Each run in several fresh processes. The long baselines, and the sampled
    # sweeps, which time several batches themselves, run in one.
    repeated = []
    for run in runs:
        once = run.get("long") or run["role"] == "sampled"
        repeated.extend(
            {**run, "replicate": index}
            for index in range(1 if once else args.replicates)
        )
    return repeated


# ---------------------------------------------------------------------------
# Orchestrator: running the plan
# ---------------------------------------------------------------------------


def git(root: Path, *arguments: str) -> str:
    """Return the output of a read-only git command in ``root``."""
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def default_roots(candidate: Path | None = None) -> tuple[Path, Path]:
    """Return the baseline and candidate trees.

    The candidate defaults to the tree this script is in. The baseline is
    the main worktree of the candidate's repository.
    """
    candidate = candidate or Path(__file__).resolve().parents[1]
    common = git(candidate, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common).parent, candidate


def run_one(run: dict[str, Any], trees: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run one planned subprocess and return its record."""
    tree = trees["candidate" if run["role"] == "candidate" else "baseline"]
    command = [
        str(tree["python"]),
        str(Path(__file__).resolve()),
        "--worker",
        run["worker"],
        "--params",
        json.dumps(run["params"]),
        "--expect-root",
        str(tree["root"]),
    ]
    if shutil.which("nice"):
        command = ["nice", "-n", "19", *command]
    record = {
        "workload": run["workload"],
        "role": run["role"],
        "tree": tree["label"],
        "commit": tree["commit"],
        "worker": run["worker"],
        "params": run["params"],
        "cap_seconds": run["cap"],
        "replicate": run.get("replicate", 0),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if run.get("long"):
        record["long_baseline"] = True
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=tree["root"],
            env={**os.environ, **ENVIRONMENT_PINS},
            capture_output=True,
            text=True,
            timeout=run["cap"],
            check=False,
        )
    except subprocess.TimeoutExpired:
        record.update(status="timeout", wall_seconds=time.perf_counter() - started)
        return record
    record["wall_seconds"] = time.perf_counter() - started
    lines = [
        line for line in completed.stdout.splitlines() if line.startswith(RESULT_MARKER)
    ]
    if completed.returncode != 0 or not lines:
        record.update(status="error", stderr_tail=completed.stderr[-1500:])
        return record
    record.update(status="ok", result=json.loads(lines[-1][len(RESULT_MARKER) :]))
    return record


def run_plan(
    runs: list[dict[str, Any]],
    trees: dict[str, dict[str, Any]],
    jobs: int,
    log: Path,
) -> list[dict[str, Any]]:
    """Run every planned subprocess, ``jobs`` at a time.

    One round of replicates follows another, longest caps first within a
    round, so the processes that time one workload are minutes apart. Each
    record is appended to ``log`` as its run ends.
    """
    ordered = sorted(runs, key=lambda run: (run.get("replicate", 0), -run["cap"]))
    total = len(ordered)
    lock = threading.Lock()

    def tracked(indexed: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        index, run = indexed
        record = run_one(run, trees)
        with lock:
            with log.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(
                f"[{index + 1:>3}/{total}] {record['workload']:<28} "
                f"{record['role']:<9} r{record['replicate']} {record['status']:<7} "
                f"{record['wall_seconds']:7.1f} s",
                file=sys.stderr,
                flush=True,
            )
        return record

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(tracked, enumerate(ordered)))


# ---------------------------------------------------------------------------
# Orchestrator: repository metrics
# ---------------------------------------------------------------------------

# Facts quoted from logs of earlier full-suite runs. This harness does not
# re-run the suites (the fast lane alone takes 14 minutes), so these carry
# the tag ``reported_prior_run`` and name their log.
PRIOR_RUNS = {
    "test_suite": [
        {
            "tree": "baseline",
            "passed": 5446,
            "skipped": 333,
            "failed": 1,
            "errors": 12,
            "duration": "20 min 18 s",
            "what": "fast lane with source doctests, 2 workers",
            "date": "2026-12-07",
            "source": "fast_baseline.log",
            "note": "The failure and the errors were environmental "
            "(a port conflict and a timing-sensitive property test).",
        },
        {
            "tree": "candidate",
            "passed": 8062,
            "skipped": 378,
            "failed": 0,
            "errors": 0,
            "duration": "14 min 12 s",
            "what": "fast lane with source doctests",
            "date": "2026-12-08",
            "source": "w4b_clean_full.log",
            "note": "",
        },
    ],
}


def _count(root: Path, ref: str, pattern: str, pathspec: str, *flags: str) -> int:
    """Count matching lines at a git ref."""
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "grep",
            "-c",
            *flags,
            "-e",
            pattern,
            ref,
            "--",
            pathspec,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return sum(int(line.rsplit(":", 1)[1]) for line in completed.stdout.splitlines())


def _files(root: Path, ref: str, directory: str) -> list[str]:
    listing = git(root, "ls-tree", "-r", "--name-only", ref, "--", directory)
    return [name for name in listing.splitlines() if name.endswith(".py")]


def _pyproject(root: Path, ref: str) -> str:
    """Return ``pyproject.toml`` at a ref, or an empty string if it has none."""
    completed = subprocess.run(
        ["git", "-C", str(root), "show", f"{ref}:pyproject.toml"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout if completed.returncode == 0 else ""


def _pyproject_value(root: Path, ref: str, key: str) -> str:
    text = _pyproject(root, ref)
    match = re.search(rf"^{re.escape(key)}\s*=\s*(.+)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else "not set"


def _per_file_ignores(root: Path, ref: str) -> int:
    """Count the rules ignored per file in Ruff's configuration at a ref."""
    match = re.search(
        r"^\[tool\.ruff\.lint\.per-file-ignores\]\n(.*?)(?=^\[)",
        _pyproject(root, ref),
        flags=re.MULTILINE | re.DOTALL,
    )
    if not match:
        return 0
    code = "\n".join(line.split("#")[0] for line in match.group(1).splitlines())
    return len(re.findall(r'"[A-Z]{1,4}[0-9]{2,4}"', code))


def repository_metrics(root: Path, baseline_commit: str) -> dict[str, Any]:
    """Count code, tests and static-analysis markers at four git refs.

    Everything here is read from git objects of the candidate repository, so
    uncommitted edits in the working tree are not counted.
    """
    refs = {
        "v1.2.0": "1.2.0",
        "v2.0.0rc4": "v2.0.0rc4",
        "baseline": baseline_commit,
        "candidate": "HEAD",
    }
    snapshots = []
    for label, ref in refs.items():
        source, tests = _files(root, ref, "pyphi"), _files(root, ref, "test")
        snapshots.append(
            {
                "label": label,
                "commit": git(root, "rev-parse", "--short=8", f"{ref}^{{commit}}"),
                "date": git(root, "log", "-1", "--format=%cs", ref),
                "source_modules": len(source),
                "source_lines": _count(root, ref, "", "pyphi/*.py"),
                "test_files": len(tests),
                "test_lines": _count(root, ref, "", "test/*.py"),
                "test_functions": _count(
                    root, ref, r"^\s*(async\s+)?def test_", "test/*.py", "-E"
                ),
                "pyright_strict_modules": _count(
                    root, ref, "^# pyright: strict", "pyphi/*.py"
                ),
                "type_ignore_comments": _count(
                    root, ref, "# type: ignore", "pyphi/*.py"
                ),
                "ruff_max_complexity": _pyproject_value(root, ref, "max-complexity"),
                "ruff_per_file_ignored_rules": _per_file_ignores(root, ref),
            }
        )
    authors = git(root, "shortlog", "-sn", "1.2.0..HEAD").splitlines()
    return {
        "provenance": "repository_metric",
        "method": (
            "Counted from git objects: files by ls-tree, lines and markers "
            "by git grep -c. test_functions counts 'def test_' definitions, "
            "so a parametrized test counts once."
        ),
        "snapshots": snapshots,
        "commits": {
            "since_v1.2.0": int(git(root, "rev-list", "--count", "1.2.0..HEAD")),
            "since_v2.0.0rc4": int(git(root, "rev-list", "--count", "v2.0.0rc4..HEAD")),
            "baseline_to_candidate": int(
                git(root, "rev-list", "--count", f"{baseline_commit}..HEAD")
            ),
        },
        "author_names_since_v1.2.0": len(authors),
        "changed_since_baseline": git(
            root, "diff", "--shortstat", baseline_commit, "HEAD"
        ),
        "prior_runs": {"provenance": "reported_prior_run", **PRIOR_RUNS},
    }


def wheel_metrics(root: Path, ref: str, scratch: Path) -> dict[str, Any]:
    """Build a wheel from ``git archive <ref>`` in a scratch folder and size it.

    The export keeps the build out of every working tree. Without git
    metadata the version in the file name is a placeholder; it does not
    affect the contents.
    """
    import tempfile
    import zipfile

    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        export = Path(folder) / "src"
        export.mkdir()
        archive = subprocess.run(
            ["git", "-C", str(root), "archive", ref], check=True, capture_output=True
        )
        subprocess.run(
            ["tar", "-x", "-C", str(export)], input=archive.stdout, check=True
        )
        out = Path(folder) / "dist"
        try:
            built = subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", str(out), str(export)],
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION": "2.0.0"},
            )
        except FileNotFoundError:
            return {"status": "not_built", "reason": "uv is not installed"}
        wheels = sorted(out.glob("*.whl")) if out.exists() else []
        if built.returncode != 0 or not wheels:
            return {"status": "not_built", "reason": built.stderr[-400:]}
        with zipfile.ZipFile(wheels[0]) as archive_file:
            names = archive_file.namelist()
            partition_lists = sum(
                item.compress_size
                for item in archive_file.infolist()
                if "partition_lists" in item.filename
            )
        return {
            "status": "built",
            "provenance": "measured_live",
            "method": "uv build --wheel on a git archive export of the commit",
            "commit": git(root, "rev-parse", "--short=8", ref),
            "bytes": wheels[0].stat().st_size,
            "files": len(names),
            "partition_lists_compressed_bytes": partition_lists,
        }


def static_checks(root: Path, python: Path) -> dict[str, Any]:
    """Run pyright and Ruff on the candidate's working tree and count findings."""
    checks: dict[str, Any] = {
        "provenance": "measured_live",
        "scope": "the candidate's working tree, including uncommitted edits",
    }
    bin_dir = python.parent
    commands = {
        # Without --pythonpath pyright does not see the environment's
        # packages and reports every import of them as unresolved.
        "pyright": [
            str(bin_dir / "pyright"),
            "--pythonpath",
            str(python),
            "--outputjson",
            "pyphi",
        ],
        "ruff_check": [
            str(bin_dir / "ruff"),
            "check",
            "--output-format",
            "json",
            "pyphi",
            "test",
        ],
        "ruff_format": [str(bin_dir / "ruff"), "format", "--check", "pyphi", "test"],
    }
    for name, command in commands.items():
        if not Path(command[0]).exists():
            checks[name] = {"status": "not_run", "reason": "tool not installed"}
            continue
        completed = subprocess.run(
            command, cwd=root, capture_output=True, text=True, check=False
        )
        if name == "pyright":
            try:
                summary = json.loads(completed.stdout)["summary"]
            except (json.JSONDecodeError, KeyError):
                checks[name] = {
                    "status": "unreadable",
                    "exit_code": completed.returncode,
                }
                continue
            checks[name] = {
                "status": "run",
                "errors": summary["errorCount"],
                "warnings": summary["warningCount"],
                "files_analyzed": summary["filesAnalyzed"],
            }
        elif name == "ruff_check":
            try:
                findings = len(json.loads(completed.stdout))
            except json.JSONDecodeError:
                checks[name] = {
                    "status": "unreadable",
                    "exit_code": completed.returncode,
                }
                continue
            checks[name] = {"status": "run", "findings": findings}
        else:
            checks[name] = {
                "status": "run",
                "files_needing_format": completed.stdout.count("Would reformat"),
            }
    return checks


def host_info() -> dict[str, Any]:
    """Describe the machine, without its name."""
    info: dict[str, Any] = {
        "system": platform.system(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count() or 0,
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
        if match:
            info["cpu_model"] = match.group(1).strip()
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        match = re.search(r"^MemTotal:\s*(\d+) kB", meminfo.read_text(), re.MULTILINE)
        if match:
            info["memory_gib"] = round(int(match.group(1)) / 2**20, 1)
    if hasattr(os, "getloadavg"):
        info["load_average_1_5_15_min"] = [round(x, 1) for x in os.getloadavg()]
    return info


def describe_tree(label: str, root: Path, python: Path) -> dict[str, Any]:
    """Return a tree's commit and whether its working tree has edits."""
    status = git(root, "status", "--porcelain", "--untracked-files=no")
    source_edits = [
        line[3:] for line in status.splitlines() if line[3:].startswith("pyphi/")
    ]
    return {
        "label": label,
        "root": root,
        "python": python,
        "commit": git(root, "rev-parse", "HEAD"),
        "describe": git(root, "describe", "--tags", "--always"),
        "branch": git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "commit_date": git(root, "log", "-1", "--format=%cs"),
        "uncommitted_source_files": source_edits,
    }


# ---------------------------------------------------------------------------
# Orchestrator: the papers PyPhi implements
# ---------------------------------------------------------------------------

# Which paper each part of PyPhi implements: the concept, the equation the
# code cites for it, and the public name that computes it; the packaged
# examples that build a figure of the paper; and the tests that pin its
# published numbers. Citations are as written in docstrings, the docs and the
# repository's concept graph. verify_papers resolves every name and runs every
# test in the candidate tree before the list is written out.
PAPERS: list[dict[str, Any]] = [
    {
        "id": "oizumi2014",
        "short": "Oizumi et al. 2014",
        "title": "From the phenomenology to the mechanisms of consciousness: "
        "Integrated Information Theory 3.0",
        "authors": "Oizumi M, Albantakis L, Tononi G",
        "year": 2014,
        "venue": "PLOS Computational Biology 10(5): e1003588",
        "link": "https://doi.org/10.1371/journal.pcbi.1003588",
        "scope": "formalism IIT_3_0",
        "role": "Defines the IIT 3.0 formalism (concepts, cause-effect structures, "
        "and system-level Φ as a distance between cause-effect structures) "
        "that PyPhi 2.0 still computes under formalism='IIT_3_0' (the "
        "pyphi.iit3 preset).",
        "implemented": [
            (
                "The IIT 3.0 formalism as a whole: φ and Φ computed as "
                "distances between distributions",
                "",
                "pyphi.formalism.IIT3Formalism",
            ),
            (
                "Concept: a mechanism with its maximally irreducible cause "
                "and effect (MIC and MIE)",
                "",
                "pyphi.formalism.iit3.concept",
            ),
            (
                "Cause-effect structure of a system (the set of its "
                "concepts; IIT 3.0 defines no relations)",
                "",
                "pyphi.formalism.iit3.ces",
            ),
            (
                "System-level Φ at the minimum information partition: the "
                "distance between the unpartitioned and partitioned "
                "cause-effect structures",
                "",
                "pyphi.formalism.iit3.sia",
            ),
            (
                "Earth mover's distance between repertoires (the 2014 "
                "paper's mechanism-level measure, "
                "mechanism_phi_measure='EMD')",
                "",
                "pyphi.measures.distribution.emd",
            ),
            (
                "Earth mover's distance over concept space between "
                "cause-effect structures (the 2014 paper's system-level "
                "measure, ces_measure='EMD')",
                "",
                "pyphi.measures.ces.emd",
            ),
            (
                "IIT 3.0 preset: the measures, partition schemes and tie "
                "rules that select this formalism",
                "",
                "pyphi.iit3",
            ),
        ],
        "examples": [
            "iit3_2014_fig1a_substrate",
            "iit3_2014_fig3a_substrate",
            "iit3_2014_fig3b_substrate",
            "iit3_2014_fig4_substrate",
            "iit3_2014_fig4_system",
            "iit3_2014_fig5a_substrate",
            "iit3_2014_fig5a_system",
            "iit3_2014_fig5b_substrate",
            "iit3_2014_fig5b_system",
            "iit3_2014_fig6_substrate",
            "iit3_2014_fig8_substrate",
            "iit3_2014_fig9_substrate",
            "iit3_2014_fig10_substrate",
            "iit3_2014_fig14_substrate",
            "iit3_2014_fig16_substrate",
        ],
        "tests": [
            (
                "test/integration/test_paper_reproduction.py::test_iit3_2014_fig12_system_phi",
                "Fig 12 worked example (OR/AND/XOR network, state (1, 0, 0)): Φ = "
                "1.92, computed as 23/12",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_iit3_2014_fig12_constellation",
                "Fig 12: six concepts with the published φ^Max values 0.5, 0.33, "
                "0.25, 0.25, 0.17, 0.17",
            ),
        ],
        "note": "The IIT 3.0 preset fixes background units at their current state on "
        "the cause side, the PyPhi 1.x convention; the paper fixed them at "
        "their past state.",
    },
    {
        "id": "mayner2018",
        "short": "Mayner et al. 2018",
        "title": "PyPhi: A toolbox for integrated information theory",
        "authors": "Mayner WGP, Marshall W, Albantakis L, Findlay G, Marchman R, "
        "Tononi G",
        "year": 2018,
        "venue": "PLOS Computational Biology 14(7): e1006343",
        "link": "https://doi.org/10.1371/journal.pcbi.1006343",
        "scope": "",
        "role": "The software paper for PyPhi: the citation PyPhi 2.0 asks users to "
        "give for the software, and the source the docs cite for the cost of "
        "the IIT 3.0 algorithm and for two of its optimizations.",
        "implemented": [
            (
                "Earth mover's distance between repertoires with the "
                "Hamming distance between states as ground metric, "
                "O(n·2^(3n)) for n binary units",
                "",
                "pyphi.measures.distribution.hamming_emd",
            ),
            (
                "Analytical earth mover's distance for effect repertoires, "
                "O(n), which conditional independence allows",
                "",
                "pyphi.measures.distribution.effect_emd",
            ),
            (
                "Skipping purviews over which a mechanism is reducible a "
                "priori because connections are missing",
                "",
                "pyphi.System.potential_purviews",
            ),
        ],
        "examples": [],
        "tests": [
            (
                "test/integration/test_paper_reproduction.py::test_iit3_2014_fig12_system_phi",
                "Φ = 23/12 for the IIT 3.0 worked example, the 1.917 that the "
                "paper's guide to calculating Φ reports",
            ),
            (
                "test/mcp/test_content.py::test_gotchas_state_the_complexity_as_the_2018_paper_prints_it",
                "The packaged reference text quotes the paper's complexity "
                "statement as printed, O(n·53ⁿ), and cites Mayner et al. (2018)",
            ),
        ],
        "note": "The paper that describes PyPhi itself. The documentation cites it "
        "for the cost of the IIT 3.0 algorithm and for these optimizations; "
        "no docstring ties a function to it.",
    },
    {
        "id": "albantakis2019",
        "short": "Albantakis et al. 2019",
        "title": "What Caused What? A Quantitative Account of Actual Causation Using "
        "Dynamical Causal Networks",
        "authors": "Albantakis L, Marshall W, Hoel E, Tononi G",
        "year": 2019,
        "venue": "Entropy 21(5): 459",
        "link": "https://doi.org/10.3390/e21050459",
        "scope": "module pyphi.actual",
        "role": "Defines the actual-causation formalism (what caused what in an "
        "observed transition) that pyphi.actual computes.",
        "implemented": [
            (
                "Transition between two occurrences of a dynamical causal "
                "network, with its cause and effect analyses",
                "",
                "pyphi.actual.Transition",
            ),
            (
                "Integrated cause and effect information α of an occurrence "
                "over its minimum information partition",
                "Eqs. 15-16",
                "pyphi.models.actual_causation.AcRepertoireIrreducibilityAnalysis",
            ),
            (
                "Partitioned effect and cause repertoires: the product of "
                "the repertoires of the parts",
                "Eq. 8; Eq. 10",
                "pyphi.actual.Transition.partitioned_repertoire",
            ),
            (
                "Partitions ψ of an occurrence and its candidate cause or effect",
                "Eq. 7",
                "pyphi.models.partitions.DirectedJointPartition",
            ),
            (
                "Actual cause of an occurrence (the maximally irreducible "
                "cause; find_actual_effect is the effect counterpart)",
                "",
                "pyphi.actual.Transition.find_actual_cause",
            ),
            (
                "Choice among candidate causes or effects with equal α: "
                "maximal α, then the minimality condition",
                "Definition 1",
                "pyphi.actual.Transition.find_causal_link",
            ),
            (
                "Causal account: the set of all causal links (actual causes "
                "and actual effects) of a transition",
                "",
                "pyphi.actual.account",
            ),
            (
                "System-level minimum information partition of a "
                "transition: the partition of minimum 𝒜 (the quantity "
                "pyphi.actual.sia returns)",
                "Eq. 20",
                "pyphi.actual.sia",
            ),
        ],
        "examples": [
            "actual_causation_substrate",
            "disjunction_conjunction_substrate",
            "prevention_transition",
            "ac_2019_three_candidate_election_substrate",
        ],
        "tests": [
            (
                "test/integration/test_paper_reproduction.py::test_ac_2019_fig6_or_and_account",
                "Fig 6 causal account of the OR-AND transition 10 → 10: four "
                "first-order links at α = 0.415 bits and one second-order cause "
                "link at 0.170 bits",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_ac_2019_fig8b_background_conditions",
                "Fig 8B and Section 3.3: with the background fixed in its actual "
                "state the cause link has α = 3.0 bits",
            ),
            (
                "test/integration/test_paper_reproduction_ac.py::test_ac_fig11_three_candidate_election",
                "Fig 11, the three-candidate election with multi-valued units",
            ),
            (
                "test/integration/test_paper_reproduction_ac.py",
                "Causal accounts of Figs 7-16 at the paper's printed precision",
            ),
        ],
        "note": "Two of the equation citations are written on tie-resolution "
        "functions; the functions a user calls are "
        "Transition.find_actual_cause, Transition.find_actual_effect and "
        "pyphi.actual.sia.",
    },
    {
        "id": "barbosa2020",
        "short": "Barbosa et al. 2020",
        "title": "A measure for intrinsic information",
        "authors": "Barbosa LS, Marshall W, Streipert S, Albantakis L, Tononi G",
        "year": 2020,
        "venue": "Sci Rep 10: 18803",
        "link": "https://doi.org/10.1038/s41598-020-75943-4",
        "scope": "measure ID, module pyphi.measures.distribution",
        "role": "Defines the intrinsic difference (ID), the measure from which the φ "
        "measures of IIT 4.0 are built; PyPhi ships it as the distribution "
        "measure ID.",
        "implemented": [
            (
                "Intrinsic difference ID(P, Q): the maximum over states of p·log₂(p/q)",
                "",
                "pyphi.measures.distribution.intrinsic_difference",
            )
        ],
        "examples": [],
        "tests": [
            (
                "test/measures/test_measures_distribution.py::test_barbosa_2020_fig2_enclosures",
                "Fig 2A-C: a noiseless bit carries 1 ibit, a noiseless byte 8 "
                "ibits, one noiseless plus seven fully noisy wires close to 0",
            ),
            (
                "test/measures/test_measures_distribution.py::test_barbosa_2020_fig2e_one_ibit_byte",
                "Fig 2E: one noiseless wire plus seven at about 0.78 conveys 1 "
                "ibit (tolerance 0.05)",
            ),
            (
                "test/measures/test_measures_distribution.py::test_barbosa_2020_fig3_channel_size",
                "Fig 3: the ID at r = 0.88 per wire peaks at 8 wires (0.72 / 2.41 "
                "/ 1.77 ibits for 1 / 8 / 16 wires, the larger two at loosened "
                "tolerance)",
            ),
            (
                "test/measures/test_measures_distribution.py::test_barbosa_2020_fig4_neuron_fanout",
                "Fig 4C-E: senders with 1 / 8 / 16 outputs convey 0.72 / 2.90 / "
                "2.10 ibits",
            ),
        ],
        "note": "Fig. 3 is pinned at a loosened tolerance: the closed form and PyPhi "
        "give 2.35 and 1.69 ibits for 8 and 16 wires, where the paper prints "
        "2.41 and 1.77.",
    },
    {
        "id": "barbosa2021",
        "short": "Barbosa et al. 2021",
        "title": "Mechanism Integrated Information",
        "authors": "Barbosa LS, Marshall W, Albantakis L, Tononi G",
        "year": 2021,
        "venue": "Entropy 23(3): 362",
        "link": "https://doi.org/10.3390/e23030362",
        "scope": "",
        "role": "Applies the intrinsic difference to mechanisms, defining the "
        "integrated information φ(m) of a mechanism and maximally "
        "irreducible mechanisms; a precursor of the distinctions of IIT 4.0 "
        "with no formalism setting of its own in PyPhi 2.0.",
        "implemented": [
            (
                "Mechanism integrated information φ of a mechanism over a purview",
                "",
                "pyphi.models.ria.RepertoireIrreducibilityAnalysis",
            ),
            (
                "Maximally irreducible cause or effect of a mechanism",
                "",
                "pyphi.models.mice.MaximallyIrreducibleCauseOrEffect",
            ),
            (
                "Cause repertoire of a mechanism over a purview "
                "(effect_repertoire is the effect counterpart)",
                "",
                "pyphi.System.cause_repertoire",
            ),
        ],
        "examples": [],
        "tests": [],
        "note": "No docstring or test names this paper; the three items are "
        "attributed to it by the repository's concept graph. What PyPhi "
        "computes there is the IIT 4.0 definition (Albantakis et al. 2023), "
        "which builds on this paper.",
    },
    {
        "id": "albantakis2023",
        "short": "Albantakis et al. 2023",
        "title": "Integrated information theory (IIT) 4.0: Formulating the "
        "properties of phenomenal existence in physical terms",
        "authors": "Albantakis L, Barbosa L, Findlay G, Grasso M, Haun AM, Marshall "
        "W, Mayner WGP, Zaeemzadeh A, Boly M, Juel BE, Sasai S, Fujii K, "
        "David I, Hendren J, Lang JP, Tononi G",
        "year": 2023,
        "venue": "PLOS Computational Biology 19(10): e1011465",
        "link": "https://doi.org/10.1371/journal.pcbi.1011465",
        "scope": "formalism IIT_4_0_2023",
        "role": "Defines the IIT 4.0 formalism (cause and effect TPMs, system "
        "integrated information φₛ, distinctions, relations and Φ) that "
        "formalism='IIT_4_0_2023' computes as published and that the default "
        "IIT_4_0_2026 extends.",
        "implemented": [
            (
                "Cause and effect TPMs of a candidate system: background "
                "units causally marginalized, conditional on the current "
                "state",
                "Eqs. 3-4",
                "pyphi.System",
            ),
            (
                "Integrated effect and cause information of a system over a "
                "partition, with the positive-part operator |·|⁺",
                "Eqs. 19-20",
                "pyphi.formalism.iit4.SystemIrreducibilityAnalysis",
            ),
            (
                "Normalization of φₛ by the maximum possible φ over a "
                "partition, used to find the minimum partition",
                "Eq. 23",
                "pyphi.models.partitions.EdgeCut.normalization_factor",
            ),
            (
                "Integrated information φ of a mechanism over a purview: "
                "the difference a partition makes to the probability of the "
                "specified state",
                "Eqs. 41 and 44",
                "pyphi.formalism.IIT4_2026Formalism",
            ),
            (
                "Relation purview: the union of the face purviews of a relation",
                "Eq. 54",
                "pyphi.relations.Relation.purview",
            ),
            (
                "Structure integrated information Φ: the sum of φ over the "
                "distinctions and relations of the cause-effect structure",
                "",
                "pyphi.models.ces.CauseEffectStructure.big_phi",
            ),
            (
                "Resolving ties between specified states by the later "
                "postulates: larger φₛ, then larger Φ (S1 Text)",
                "",
                "pyphi.formalism.iit4.SystemIrreducibilityAnalysis.state_tie",
            ),
            (
                "Analytical computation of Σφ_r and of the number of "
                "relations from the distinctions, without enumerating "
                "relations (S3 Text)",
                "",
                "pyphi.relations.AnalyticalRelations",
            ),
        ],
        "examples": [
            "iit4_2023_fig1a_substrate",
            "iit4_2023_fig1a_system",
            "iit4_2023_fig6a_substrate",
            "iit4_2023_fig6a_system",
            "iit4_2023_fig6b_substrate",
            "iit4_2023_fig6b_system",
            "iit4_2023_fig6c_substrate",
            "iit4_2023_fig6c_system",
            "iit4_2023_fig6d_substrate",
            "iit4_2023_fig6d_system",
            "iit4_2023_fig6e_substrate",
            "iit4_2023_fig6e_system",
            "iit4_2023_fig7_substrate",
            "iit4_2023_fig7_system",
            "iit4_2023_fig7_inactivated_substrate",
            "iit4_2023_fig7_inactivated_system",
        ],
        "tests": [
            (
                "test/integration/test_paper_reproduction.py::test_iit4_2023_fig1_system_phi",
                "Fig 1E: φₛ = 0.04 for a, 0.17 for the complex aB, 0.13 for aBC",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_iit4_2023_fig2_distinctions",
                "Fig 2: the three distinctions of aB with φ_d = 0.33, 0.32 and "
                "0.07 and their purviews",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_iit4_2023_fig4_relation_a_aB",
                "Fig 4: the relation between a and aB, φ_r = 0.035 with 9 faces",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_iit4_2023_fig6a_bottleneck",
                "Fig 6A: the bottleneck complex Ab with φₛ = 0.05 and Φ = 0.48",
            ),
            (
                "test/integration/test_iit4_reference.py::test_structures",
                "The distinctions and Φ of small networks equal an independent "
                "implementation of the equations, to 1e-12",
            ),
        ],
        "note": "For Fig. 6D and Fig. 7B, system integrated information and the "
        "number of distinctions match the figures, and Φ is larger than "
        "published (12,395 against 11,452 ibits for Fig. 6D). The tests "
        "attribute the difference to how ties between specified states were "
        "resolved in the published computation.",
    },
    {
        "id": "marshall2023",
        "short": "Marshall et al. 2023",
        "title": "System integrated information",
        "authors": "Marshall W, Grasso M, Mayner WGP, Zaeemzadeh A, Barbosa LS, "
        "Chastain E, Findlay G, Sasai S, Albantakis L, Tononi G",
        "year": 2023,
        "venue": "Entropy 25(2): 334",
        "link": "https://doi.org/10.3390/e25020334",
        "scope": "formalism IIT_4_0_2023",
        "role": "Introduces system integrated information φₛ over directional system "
        "partitions and proves the bound (Theorem 1) by which PyPhi "
        "normalizes φₛ when it searches for the minimum partition.",
        "implemented": [
            (
                "Maximum of φₛ over a directional partition: the number of "
                "connections the partition severs",
                "Theorem 1",
                "pyphi.models.partitions.EdgeCut.max_possible_phi",
            ),
            (
                "Normalization factor of a system partition: one over that maximum",
                "Theorem 1",
                "pyphi.models.partitions.EdgeCut.normalization_factor",
            ),
            (
                "Sigmoid (logistic) unit whose slope k sets its determinism",
                "Eq. 2",
                "pyphi.substrate_generator.mechanisms.sigmoid",
            ),
            (
                "System integrated information φₛ: the analysis of a system "
                "at its minimum partition",
                "",
                "pyphi.formalism.iit4.sia",
            ),
            (
                "Directional partitions of a system over which φₛ is evaluated",
                "",
                "pyphi.partition.system_partitions",
            ),
        ],
        "examples": [
            "marshall_2023_fig1_substrate",
            "marshall_2023_fig2_substrate",
            "marshall_2023_fig3_substrate",
        ],
        "tests": [
            (
                "test/integration/test_paper_reproduction.py::test_marshall_2023_fig1_information",
                "Fig 1B-D: ii_c / ii_e = 4 / 4 (deterministic), 1.95 / 1.95 "
                "(noisy), 1.5 / 3.0 (degenerate)",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_marshall_2023_fig2_fault_lines",
                "Fig 2: φₛ = 0.3393, 0.0628, 0.1477, and φ and ii of each direction, "
                "whose ratios are 48.1 %, 10.0 %, 21.2 %",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_marshall_2023_fig2a_two_equivalent_mips",
                "Fig 2A: the two equivalent minimum partitions",
            ),
        ],
        "note": "Theorem 1 is proved for binary units. For units with more states "
        "PyPhi counts each severed connection as log₂ of the number of "
        "states of its source unit.",
    },
    {
        "id": "marshall2026",
        "short": "Marshall et al. 2026",
        "title": "Intrinsic units: identifying a system's causal grain",
        "authors": "Marshall W, Findlay G, Albantakis L, Tononi G",
        "year": 2026,
        "venue": "Neuroscience of Consciousness 2026(1): niag013",
        "link": "https://doi.org/10.1093/nc/niag013",
        "scope": "module pyphi.macro",
        "role": "Extends IIT 4.0 to macro units: defines a macro unit, the macro "
        "cause and effect TPMs, the criteria for an intrinsic unit and "
        "exclusion across grains, all of which pyphi.macro implements.",
        "implemented": [
            (
                "Macro unit J = (U^J, V^J, τ′_J, g′_J, W^J): constituents, "
                "update grain, state mapping and background apportionment",
                "Eq. 12",
                "pyphi.macro.MacroUnit",
            ),
            (
                "Composed mapping g_J from sequences of micro states to the "
                "state of a macro unit",
                "Eq. 15",
                "pyphi.macro.MacroUnit.micro_mapping",
            ),
            (
                "Macro cause and effect TPMs by the four-step construction",
                "Eqs. 26-42",
                "pyphi.macro.macro_tpms",
            ),
            (
                "Criteria for an intrinsic unit: its constituent system is "
                "integrated and more irreducible than every competing "
                "system within it",
                "Eqs. 16-17",
                "pyphi.macro.is_intrinsic_unit",
            ),
            (
                "System of macro units with disjoint micro constituents and "
                "background apportionments",
                "Eq. 19",
                "pyphi.macro.MacroSystem.from_micro",
            ),
            (
                "Complexes across grains: exclusion among systems whose "
                "micro constituents overlap",
                "Eq. 20",
                "pyphi.macro.complexes",
            ),
        ],
        "examples": [],
        "tests": [
            (
                "test/macro/test_macro_tpm.py::TestPaperExampleTPMs::test_cg_construction_exact",
                "Macro TPM of the paper's Example 2 (coarse-graining), derived in "
                "closed form",
            ),
            (
                "test/macro/test_macro_tpm.py::TestPaperExampleTPMs::test_bbx_construction_matches_authors_computation",
                "Macro TPM of Example 3 (black-boxing) equals the TPM the authors "
                "computed, to about 1e-15",
            ),
            (
                "test/macro/test_macro_goldens.py::TestFastMicroSweeps::test_committed_value_reproduces",
                "φₛ of the subsystems of the paper's micro example networks, from "
                "the authors' committed result sets, to 1e-13",
            ),
            (
                "test/macro/test_macro_criteria.py::TestJudgeCandidate::test_valid_when_integrated_and_maximal",
                "The verdict of the intrinsic-unit criteria (Eqs. 16-17) for an "
                "integrated, maximal candidate",
            ),
        ],
        "note": "Equation numbers follow the published version, which numbers Eqs. 3 "
        "to 20 differently from the 2024 preprint. pyphi.macro accepts "
        "binary units only.",
    },
    {
        "id": "mayner2024",
        "short": "Mayner, Juel & Tononi 2024",
        "title": "Intrinsic meaning, perception, and matching",
        "authors": "Mayner WGP, Juel BE, Tononi G",
        "year": 2024,
        "venue": "arXiv:2412.21111",
        "link": "https://arxiv.org/abs/2412.21111",
        "scope": "module pyphi.matching",
        "role": "Defines triggering coefficients, perception, perceptual "
        "differentiation and matching between a complex and its environment, "
        "which pyphi.matching implements.",
        "implemented": [
            (
                "Triggering coefficient t(x, m): the connectedness of a "
                "stimulus to a mechanism state, normalized by the state's "
                "self-information",
                "Eqs. 5 and 7",
                "pyphi.matching.triggering_coefficient",
            ),
            (
                "Perception value of a distinction, t(x, m)·φ_d",
                "Eq. 8",
                "pyphi.matching.Perception.distinction_perception",
            ),
            (
                "Perception value of a relation, t(x, r(d))·φ_r",
                "Eqs. 9-10",
                "pyphi.matching.Perception.relation_perception",
            ),
            (
                "Perceptual richness P(x, y), summed over the triggered structure",
                "Eq. 13",
                "pyphi.matching.Perception.richness",
            ),
            (
                "Differentiation D: the summed φ of the unique components "
                "of the structures a set of stimuli triggers",
                "Eq. 16",
                "pyphi.matching.Differentiation.differentiation",
            ),
            (
                "Perceptual differentiation D_p: the summed maximum "
                "perception value of each unique component",
                "Eq. 19",
                "pyphi.matching.Differentiation.perceptual_differentiation",
            ),
            (
                "Matching M, estimated by seeded Monte Carlo sampling of "
                "stimulus sequences",
                "Eq. 21",
                "pyphi.matching.MatchingAnalysis.matching",
            ),
            (
                "Matching M, computed exactly for independent stimuli",
                "Eq. 21",
                "pyphi.matching.MatchingAnalysis.exact_matching",
            ),
        ],
        "examples": [],
        "tests": [
            (
                "test/matching/test_triggering.py::test_coefficient_matches_direct_formula_away_from_edges",
                "t = log₂(p/q) / −log₂(q) and connectedness log₂(p/q), the "
                "formulas of Eqs. 5-7",
            ),
            (
                "test/matching/test_matching_reference_golden.py::test_triggering_coefficients_match_reference",
                "Triggering coefficients against values from the original "
                "research code of the matching paper",
            ),
            (
                "test/matching/test_closed_forms.py",
                "Closed forms for richness, differentiation and matching against "
                "brute-force enumeration",
            ),
        ],
        "note": "A preprint. The tests check the formulas, closed forms against "
        "enumeration, and agreement with the paper's original research code; "
        "no figure of the paper is pinned.",
    },
    {
        "id": "mayner2026",
        "short": "Mayner, Marshall & Tononi 2026",
        "title": "Intrinsic cause–effect power: the tradeoff between differentiation "  # noqa: RUF001
        "and specification",
        "authors": "Mayner WGP, Marshall W, Tononi G",
        "year": 2026,
        "venue": "Entropy 28(4): 410",
        "link": "https://doi.org/10.3390/e28040410",
        "scope": "formalism IIT_4_0_2026, the default",
        "role": "Adds the intrinsic-information requirement, φₛ = min(φ_c, φ_e, "
        "ii(s)) with ii(s) set by intrinsic differentiation and intrinsic "
        "specification, which defines IIT_4_0_2026, the default formalism of "
        "PyPhi 2.0.",
        "implemented": [
            (
                "Intrinsic-information requirement on system integrated "
                "information: φₛ = min(φ_c, φ_e, ii(s))",
                "Eq. 23",
                "pyphi.formalism.IIT4_2026Formalism",
            ),
            (
                "System intrinsic information ii(s): the minimum over "
                "directions of intrinsic specification and intrinsic "
                "differentiation",
                "Eq. 13",
                "pyphi.formalism.iit4.SystemIrreducibilityAnalysis.intrinsic_information",
            ),
            (
                "Intrinsic specification of the specified system state, per direction",
                "Eqs. 7 and 9",
                "pyphi.formalism.iit4.SystemIrreducibilityAnalysis.intrinsic_specification",
            ),
            (
                "Intrinsic differentiation i_diff, evaluated at the specified state",
                "Eqs. 4 and 6",
                "pyphi.formalism.iit4.intrinsic_differentiation_value",
            ),
            (
                "Specified state: the state of maximal intrinsic specification",
                "Eq. 12",
                "pyphi.System.intrinsic_specification",
            ),
            (
                "Intrinsic information as a measure: the minimum of "
                "intrinsic specification and intrinsic differentiation, the "
                "latter taken over the Bayes posterior on the cause side",
                "Eqs. 6 and 11",
                "pyphi.measures.distribution.intrinsic_information",
            ),
        ],
        "examples": ["mayner_2026_monad_substrate"],
        "tests": [
            (
                "test/integration/test_paper_reproduction.py::test_mayner_2026_fig2_monad_peak",
                "Fig 2C and Eq. 27: the monad's φₛ peaks at p = 0.744 with φₛ = 0.427",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_mayner_2026_fig2_monad_terms",
                "Fig 2: the monad's intrinsic differentiation −log₂ p and φₛ = "
                "min{p·log₂(2p), −log₂ p} at p = 0.6, 0.744, 0.9",
            ),
            (
                "test/integration/test_iit4_reference.py::test_systems",
                "φₛ, its minimum partition and both terms of intrinsic information "
                "equal an independent implementation of the equations, to 1e-12",
            ),
            (
                "test/integration/test_paper_reproduction.py::test_mayner_2026_fig4_macro_micro_crossover",
                "Fig 4: the macro unit overtakes the micro pair between p = 0.055 "
                "and 0.060 (the paper quotes 0.096; see notes)",
            ),
        ],
        "note": "The paper prints Eq. 21 with argmax; PyPhi takes the minimum, as "
        "the paper's text defines it. Two thresholds the paper quotes (Fig. "
        "3 and Fig. 4) are not reproduced, and the tests record PyPhi's "
        "values.",
    },
]


def verify_papers(trees: dict[str, dict[str, Any]], scratch: Path) -> dict[str, Any]:
    """Resolve the names in PAPERS and run its tests in the candidate tree."""
    from xml.etree import ElementTree

    tree = trees["candidate"]
    apis = sorted({api for paper in PAPERS for _, _, api in paper["implemented"]})
    examples = sorted({name for paper in PAPERS for name in paper["examples"]})
    nodes = sorted({node for paper in PAPERS for node, _ in paper["tests"]})
    inventory = run_one(
        {
            "workload": "inventory",
            "role": "candidate",
            "worker": "inventory",
            "params": {"apis": apis, "examples": examples},
            "cap": 300.0,
        },
        trees,
    )
    found = inventory["result"] if inventory["status"] == "ok" else {}
    scratch.mkdir(parents=True, exist_ok=True)
    report = scratch / "paper_tests.xml"
    report.unlink(missing_ok=True)
    clock = time.perf_counter()
    completed = subprocess.run(
        [
            str(tree["python"]),
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            f"--junitxml={report}",
            *nodes,
        ],
        cwd=tree["root"],
        env={**os.environ, **ENVIRONMENT_PINS},
        capture_output=True,
        text=True,
        check=False,
    )
    seconds = time.perf_counter() - clock
    cases: list[tuple[str, str, str]] = []
    if report.exists():
        for case in ElementTree.parse(report).getroot().iter("testcase"):
            kinds = {child.tag for child in case}
            outcome = (
                "failed"
                if kinds & {"failure", "error"}
                else "skipped"
                if "skipped" in kinds
                else "passed"
            )
            cases.append((case.get("classname", ""), case.get("name", ""), outcome))
        report.unlink()

    def outcomes(node: str) -> dict[str, int]:
        path, *rest = node.split("::")
        prefix = ".".join([path.removesuffix(".py").replace("/", "."), *rest[:-1]])
        counts = {"cases": 0, "passed": 0, "failed": 0, "skipped": 0}
        for classname, name, outcome in cases:
            in_scope = (
                classname == prefix and name.split("[")[0] == rest[-1]
                if rest
                else classname == prefix or classname.startswith(prefix + ".")
            )
            if in_scope:
                counts["cases"] += 1
                counts[outcome] += 1
        return counts

    entries = []
    for paper in PAPERS:
        entry = {k: v for k, v in paper.items() if k not in ("implemented", "tests")}
        entry["implemented"] = [
            {
                "concept": concept,
                "equations": equations,
                "api": api,
                "resolves": bool(found.get("apis", {}).get(api, False)),
            }
            for concept, equations, api in paper["implemented"]
        ]
        entry["examples_found"] = sum(
            bool(found.get("examples", {}).get(name, False))
            for name in paper["examples"]
        )
        entry["tests"] = [
            {"node": node, "what": what, **outcomes(node)}
            for node, what in paper["tests"]
        ]
        entries.append(entry)
    tally = {
        outcome: sum(1 for case in cases if case[2] == outcome)
        for outcome in ("passed", "failed", "skipped")
    }
    return {
        "provenance": "repository_metric",
        "method": (
            "Citations are as written in the repository. Each public name was "
            "resolved by import and each example looked up in pyphi.examples, in "
            "the candidate tree; the tests named were run there with pytest."
        ),
        "verification": {
            "provenance": "measured_live",
            "inventory_status": inventory["status"],
            "names": len(apis),
            "names_resolved": sum(bool(v) for v in found.get("apis", {}).values()),
            "examples": len(examples),
            "examples_found": sum(bool(v) for v in found.get("examples", {}).values()),
            "test_cases": len(cases),
            **tally,
            "pytest_exit_code": completed.returncode,
            "pytest_seconds": seconds,
        },
        "formalisms": {
            key: found[key]
            for key in ("formalisms", "default_formalism")
            if key in found
        },
        "entries": entries,
    }


def collected_tests(trees: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Count the tests pytest collects in each tree, without running them."""
    counts: dict[str, Any] = {
        "provenance": "measured_live",
        "method": (
            "pytest --collect-only with the project's own options, which "
            "collect the tests under test/ and the doctests in the package; a "
            "parametrized test counts once per case."
        ),
    }
    for label, tree in trees.items():
        clock = time.perf_counter()
        completed = subprocess.run(
            [
                str(tree["python"]),
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            cwd=tree["root"],
            env={**os.environ, **ENVIRONMENT_PINS, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        match = re.search(r"(\d+) tests? collected", completed.stdout)
        errors = re.search(r"collected[^\n]*?(\d+) errors?", completed.stdout)
        counts[label] = (
            {
                "status": "collected",
                "tests": int(match.group(1)),
                "collection_errors": int(errors.group(1)) if errors else 0,
                "seconds": time.perf_counter() - clock,
            }
            if match
            else {"status": "failed", "exit_code": completed.returncode}
        )
    return counts


# ---------------------------------------------------------------------------
# Orchestrator: assembling the measurements
# ---------------------------------------------------------------------------


def _timing_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Return the cold time, the warm repeats and their median."""
    timings = result["timings"]
    summary: dict[str, Any] = {"cold": timings["cold"]}
    if timings["warm"]:
        summary["warm"] = timings["warm"]
        summary["steady"] = statistics.median(timings["warm"])
    if timings.get("replicates"):
        summary["replicates"] = timings["replicates"]
    return summary


def _headline(summary: dict[str, Any], statistic: str) -> float:
    if statistic == "per_call_steady" and "steady" in summary:
        return summary["steady"]
    return summary["cold"]


def _has_timings(run: dict[str, Any]) -> bool:
    """Untimed runs have null timings in raw logs and no key after strip_none."""
    return run["status"] == "ok" and bool(run["result"].get("timings"))


def merge_replicates(runs: list[dict[str, Any]], statistic: str) -> dict[str, Any]:
    """Return one record for a run made in several fresh processes.

    The record is a copy of the process with the median headline time, the
    lower of the two middle ones when their number is even, so that its first
    call, its repeats and its results belong together. Its timings gain
    ``replicates``: the headline time of every process, in the order run.
    """
    timed = [r for r in runs if _has_timings(r)]
    if len(timed) < 2:
        finished = [r for r in runs if r["status"] == "ok"]
        return (timed or finished or runs)[0]
    values = [_headline(_timing_summary(r["result"]), statistic) for r in timed]
    ranked = sorted(range(len(timed)), key=values.__getitem__)
    chosen = copy.deepcopy(timed[ranked[(len(timed) - 1) // 2]])
    chosen["result"]["timings"]["replicates"] = values
    return chosen


def _extrapolate(count: int, info: dict[str, Any], sample: str) -> dict[str, Any]:
    """Return a sweep's time as (count) x (sampled mean time per partition)."""
    per_batch = [
        seconds / size
        for seconds, size in zip(info["batch_seconds"], info["batch_sizes"], strict=True)
    ]
    mean = sum(info["batch_seconds"]) / sum(info["batch_sizes"])
    fixed = max(0.0, info["first_call_seconds"] - mean)
    return {
        "method": "exact_partition_count_x_sampled_per_partition",
        "label": "extrapolated_from_per_partition",
        "seconds": fixed + count * mean,
        "seconds_low": fixed + count * min(per_batch),
        "seconds_high": fixed + count * max(per_batch),
        "partitions": count,
        "per_partition_seconds": mean,
        "per_partition_seconds_by_batch": per_batch,
        "fixed_seconds": fixed,
        "sample": sample,
        "sampled_partitions": sum(info["batch_sizes"]),
        "every_sampled_partition_evaluated": info["min_phi_over_batches"] > 0,
        "excludes": (
            "the time and memory the baseline needs to enumerate and store "
            "the partitions before it evaluates them"
        ),
    }


def assemble_sia_scaling(
    records: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the series of system analyses of the ring."""
    series = []
    for n in SIA_RING_SIZES:
        workload = f"sia_ring_n{n:02d}"
        entry: dict[str, Any] = {
            "id": workload,
            "units": n,
            "partitions": directed_set_partition_count(n),
        }
        candidate = records.get((workload, "candidate"))
        if candidate and candidate["status"] == "ok":
            entry["candidate"] = {
                **_timing_summary(candidate["result"]),
                "phi": candidate["result"]["info"]["phi"],
            }
        baseline = records.get((workload, "baseline"))
        if baseline and baseline["status"] == "ok":
            entry["baseline"] = {
                **_timing_summary(baseline["result"]),
                "phi": baseline["result"]["info"]["phi"],
                "method": "live",
            }
            if baseline.get("long_baseline"):
                entry["baseline"]["collected_with"] = "--long-baselines"
        elif baseline and baseline["status"] == "timeout":
            entry["baseline_stopped"] = {"lower_bound_seconds": baseline["cap_seconds"]}
        sampled = records.get((workload, "sampled"))
        if sampled and sampled["status"] == "ok":
            info = sampled["result"]["info"]
            entry["baseline_extrapolated"] = _extrapolate(
                entry["partitions"],
                info,
                f"{SAMPLE_BATCHES} batches of {SAMPLE_SIZE} partitions drawn "
                "uniformly at random without replacement",
            )
            entry["baseline_extrapolated"]["seed"] = info["seed"]
            if "sampler_support_equals_enumeration" in info:
                entry["baseline_extrapolated"]["sampler_support_equals_enumeration"] = (
                    info["sampler_support_equals_enumeration"]
                )
        if "baseline" in entry and "baseline_extrapolated" in entry:
            predicted = entry["baseline_extrapolated"]["seconds"]
            measured = entry["baseline"]["cold"]
            entry["extrapolation_check"] = {
                "predicted_seconds": predicted,
                "measured_seconds": measured,
                "predicted_over_measured": predicted / measured,
            }
        if "candidate" in entry:
            if "baseline" in entry:
                entry["baseline_seconds"] = entry["baseline"]["cold"]
                entry["provenance"] = "measured_live"
            elif "baseline_extrapolated" in entry:
                entry["baseline_seconds"] = entry["baseline_extrapolated"]["seconds"]
                entry["provenance"] = "measured_extrapolated_baseline"
                entry["baseline_method"] = entry["baseline_extrapolated"]["method"]
            else:
                entry["provenance"] = "measured_live_candidate_only"
            entry["candidate_seconds"] = entry["candidate"]["cold"]
            if "baseline_seconds" in entry:
                entry["speedup"] = entry["baseline_seconds"] / entry["candidate_seconds"]
                # Repeat against repeat, only where both versions repeated.
                steady = entry["candidate"].get("steady")
                base_steady = entry.get("baseline", {}).get("steady")
                if steady and base_steady:
                    entry["speedup_steady"] = base_steady / steady
            if "baseline" in entry:
                entry["phi_difference"] = abs(
                    entry["baseline"]["phi"] - entry["candidate"]["phi"]
                )
        series.append(entry)
    _check_estimates(series)
    return series


def _check_estimates(series: list[dict[str, Any]]) -> None:
    """Refuse estimated times that measured ones contradict."""
    checked = [entry for entry in series if "extrapolation_check" in entry]
    used = any("extrapolated" in entry.get("provenance", "") for entry in series)
    if used and checked:
        ratio = checked[-1]["extrapolation_check"]["predicted_over_measured"]
        if not 0.5 < ratio < 2:
            raise ValueError(
                f"For {checked[-1]['units']} units, the estimated time of the baseline "
                f"is {ratio:.3g} times the measured one. Use --live-baseline."
            )


def assemble_large_systems(
    records: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """List the analyses of large systems, which only the candidate has."""
    rows = []
    for spec in LARGE_SYSTEMS:
        record = records.get((spec["id"], "candidate"))
        if record and record["status"] == "ok":
            timings = record["result"]["timings"]
            rows.append(
                {
                    "id": spec["id"],
                    "seconds": timings["cold"],
                    "replicates": timings.get("replicates", [timings["cold"]]),
                    "info": record["result"]["info"],
                    "provenance": "measured_live",
                }
            )
    return rows


def assemble_workloads(
    records: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build one comparison per workload."""
    assembled = []
    for spec in WORKLOADS:
        statistic = spec.get("statistic", "first_call")
        entry: dict[str, Any] = {
            key: spec[key]
            for key in ("id", "title", "detail", "api", "category", "why_exact")
        }
        entry["statistic"] = statistic
        entry["formalism"] = {
            "iit4_2023": "IIT 4.0 (2023)",
            None: "IIT 4.0 (2026), the default",
        }[spec.get("formalism")]
        candidate = records.get((spec["id"], "candidate"))
        if not candidate or candidate["status"] != "ok":
            entry["status"] = "candidate_" + (
                candidate["status"] if candidate else "missing"
            )
            assembled.append(entry)
            continue
        result = candidate["result"]
        entry["candidate"] = {**_timing_summary(result), "info": result["info"]}
        entry["candidate_seconds"] = _headline(entry["candidate"], statistic)
        baseline = records.get((spec["id"], "baseline"))
        sampled = records.get((spec["id"], "sampled"))
        if spec.get("new_capability"):
            entry["new_capability"] = True
            entry["provenance"] = "measured_live"
            entry["baseline"] = {"method": "unavailable", "note": spec["baseline_note"]}
            if baseline and baseline["status"] == "ok":
                entry["baseline"]["info"] = baseline["result"]["info"]
        elif baseline and _has_timings(baseline):
            summary = _timing_summary(baseline["result"])
            entry["baseline"] = {
                **summary,
                "method": "live",
                "info": baseline["result"]["info"],
            }
            if baseline.get("long_baseline"):
                entry["baseline"]["collected_with"] = "--long-baselines"
            entry["baseline_seconds"] = _headline(summary, statistic)
            entry["provenance"] = "measured_live"
        elif baseline and baseline["status"] == "timeout":
            entry["baseline"] = {
                "method": "stopped_at_cap",
                "lower_bound_seconds": baseline["cap_seconds"],
            }
            entry["baseline_seconds"] = float(baseline["cap_seconds"])
            entry["speedup_is_lower_bound"] = True
            entry["provenance"] = "measured_extrapolated_baseline"
            entry["baseline_method"] = "stopped_at_cap"
        elif sampled and sampled["status"] == "ok":
            info = sampled["result"]["info"]
            entry["baseline"] = _extrapolate(
                result["info"]["partitions"],
                info,
                f"{sum(info['batch_sizes'])} partitions: every "
                f"{info['enumerated'] // sum(info['batch_sizes'])}th of the first "
                f"{info['enumerated']:,} in enumeration order (not a uniform sample)",
            )
            entry["baseline_seconds"] = entry["baseline"]["seconds"]
            entry["provenance"] = "measured_extrapolated_baseline"
            entry["baseline_method"] = entry["baseline"]["method"]
        else:
            status = baseline["status"] if baseline else "missing"
            entry["status"] = (
                "baseline_untimed" if status == "ok" else f"baseline_{status}"
            )
        if "baseline_seconds" in entry:
            entry["speedup"] = entry["baseline_seconds"] / entry["candidate_seconds"]
            # Repeat against repeat, only where both versions repeated.
            steady = entry["candidate"].get("steady")
            base_steady = entry["baseline"].get("steady")
            if steady and base_steady and entry["baseline"].get("method") == "live":
                entry["speedup_steady"] = base_steady / steady
        assembled.append(entry)
    return assembled


def strip_none(value: Any) -> Any:
    """Drop ``None`` entries, so the output has no nulls."""
    if isinstance(value, dict):
        return {k: strip_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [strip_none(v) for v in value if v is not None]
    return value


def unused_path(path: Path) -> Path:
    """Return ``path``, or its first ``_vN`` variant that does not exist."""
    candidate, version = path, 1
    while candidate.exists():
        version += 1
        candidate = path.with_name(f"{path.stem}_v{version}{path.suffix}")
    return candidate


def self_test() -> int:
    """Check the partition sampler against full enumeration."""
    import collections
    import random

    for n in (3, 4, 5):
        every = all_directed_set_partitions(n)
        cuts = {cut_edges(blocks, directions, n) for blocks, directions in every}
        assert len(every) == len(cuts) == directed_set_partition_count(n)
        rng = random.Random(SEEDS["partition_sample"])
        stirling = stirling_second(n)
        draws = 400 * len(every)
        counts = collections.Counter(
            _draw_directed_set_partition(rng, n, stirling) for _ in range(draws)
        )
        assert set(counts) == set(every)
        expected = draws / len(every)
        chi_square = sum((c - expected) ** 2 / expected for c in counts.values())
        cells = len(every)
        z = (chi_square - (cells - 1)) / math.sqrt(2 * (cells - 1))
        print(
            f"n={n}: {cells} partitions, each severing a different set of "
            f"connections; chi-square {chi_square:.1f} on {cells - 1} degrees "
            f"of freedom (z = {z:+.2f})"
        )
        assert abs(z) < 4
    print(
        "counts for 2..10 units:",
        [directed_set_partition_count(n) for n in range(2, 11)],
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the benchmarks, or one worker when called with ``--worker``."""
    parser = argparse.ArgumentParser(
        description="Benchmark a baseline tree of PyPhi against a candidate tree."
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--params", default="{}", help=argparse.SUPPRESS)
    parser.add_argument("--expect-root", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help="metrics file to write")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace the output file if it exists"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="single-threaded worker processes to run at once",
    )
    parser.add_argument(
        "--baseline-cap",
        type=float,
        default=60.0,
        help="seconds after which a baseline run is stopped",
    )
    parser.add_argument("--candidate-cap", type=float, default=600.0)
    parser.add_argument(
        "--long-baselines",
        action="store_true",
        help="run the baselines that exceed the cap to completion",
    )
    parser.add_argument("--long-cap", type=float, default=7200.0)
    parser.add_argument(
        "--live-baseline",
        action="store_true",
        help="measure the baseline at every size instead of estimating its time; "
        "needed for a version that doesn't evaluate every partition",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=3,
        help="fresh processes per run; the one with the median time is reported",
    )
    parser.add_argument("--only", help="comma-separated workload ids to run")
    parser.add_argument(
        "--reuse", type=Path, help="metrics file whose raw runs fill in what is not run"
    )
    parser.add_argument(
        "--from-raw",
        type=Path,
        action="append",
        default=[],
        help="assemble from raw run logs instead of running",
    )
    parser.add_argument("--candidate-root", type=Path)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--baseline-python", type=Path)
    parser.add_argument("--candidate-python", type=Path)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="folder for the raw run log (default: a temp folder)",
    )
    parser.add_argument("--skip-wheel", action="store_true")
    parser.add_argument(
        "--skip-papers",
        action="store_true",
        help="do not resolve the names or run the tests of the papers list",
    )
    parser.add_argument(
        "--skip-collection",
        action="store_true",
        help="do not count the tests pytest collects in each tree",
    )
    parser.add_argument(
        "--static-checks",
        action="store_true",
        help="also run pyright and Ruff on the candidate tree",
    )
    parser.add_argument(
        "--self-test", action="store_true", help="check the partition sampler and exit"
    )
    args = parser.parse_args(argv)
    if args.worker:
        run_worker(args.worker, json.loads(args.params), args.expect_root)
        return 0
    if args.self_test:
        return self_test()
    if args.replicates < 1:
        parser.error("--replicates must be at least 1")

    import tempfile

    baseline_root, candidate_root = default_roots(args.candidate_root)
    baseline_root = args.baseline_root or baseline_root
    trees = {
        "baseline": describe_tree(
            "baseline",
            baseline_root,
            args.baseline_python or baseline_root / ".venv/bin/python",
        ),
        "candidate": describe_tree(
            "candidate",
            candidate_root,
            args.candidate_python or candidate_root / ".venv/bin/python",
        ),
    }
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    host = host_info()
    raw_dir = args.raw_dir or Path(tempfile.gettempdir()) / "pyphi-2.0-benchmarks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()
    if args.from_raw:
        new_records = [
            json.loads(line)
            for path in args.from_raw
            for line in path.read_text().splitlines()
        ]
        raw_path = args.from_raw[-1]
    else:
        raw_path = unused_path(
            raw_dir / f"raw_runs_{started.replace(':', '').replace('-', '')}.jsonl"
        )
        new_records = run_plan(planned_runs(args), trees, args.jobs, raw_path)
    collection_seconds = time.perf_counter() - clock

    # Every process of every run, the reused ones first.
    gathered: dict[tuple[str, str, int], dict[str, Any]] = {}
    reused = json.loads(args.reuse.read_text())["raw_runs"] if args.reuse else []
    for record in [*reused, *new_records]:
        key = (record["workload"], record["role"], record.get("replicate", 0))
        earlier = gathered.get(key)
        keep_earlier = (
            earlier is not None
            and earlier["status"] == "ok"
            and earlier.get("long_baseline")
            and record["status"] != "ok"
        )
        if not keep_earlier:
            gathered[key] = record
    # One record per run: the process with the median headline time.
    statistic_of = {
        spec["id"]: spec.get("statistic", "first_call") for spec in WORKLOADS
    }
    processes: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key in sorted(gathered):
        processes.setdefault(key[:2], []).append(gathered[key])
    records = {
        key: merge_replicates(runs, statistic_of.get(key[0], "first_call"))
        for key, runs in processes.items()
    }

    repository = repository_metrics(candidate_root, trees["baseline"]["commit"])
    if not args.skip_wheel:
        repository["wheel"] = {
            "baseline": wheel_metrics(
                candidate_root, trees["baseline"]["commit"], raw_dir / "wheel"
            ),
            "candidate": wheel_metrics(candidate_root, "HEAD", raw_dir / "wheel"),
        }
    if args.static_checks:
        repository["static_checks"] = static_checks(
            candidate_root, trees["candidate"]["python"]
        )
    if not args.skip_collection:
        repository["test_collection"] = collected_tests(trees)
    papers = None if args.skip_papers else verify_papers(trees, raw_dir / "papers")
    versions = next(
        (
            r["result"]["versions"]
            for r in records.values()
            if r["status"] == "ok" and r["role"] == "candidate"
        ),
        {},
    )
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "generated": {
            "started_utc": started,
            "collection_seconds": collection_seconds,
            "harness": "scripts/benchmark_2_0_release.py",
            "arguments": [a for a in (argv or sys.argv[1:]) if not a.startswith("/")],
        },
        "host": host,
        "trees": {
            name: {k: v for k, v in tree.items() if k not in ("root", "python")}
            for name, tree in trees.items()
        },
        "versions": versions,
        "method": {
            "environment": ENVIRONMENT_PINS,
            "niceness": 19,
            "concurrent_worker_processes": args.jobs,
            "threads_per_process": 1,
            "pyphi_config": {"parallel": False, "progress_bars": False},
            "timer": "time.perf_counter",
            "cold": "the first call in a fresh process",
            "warm": (
                "a repeat on a newly built object without the repertoires "
                "of earlier calls; process-wide tables stay"
            ),
            "steady": "the median of the warm repeats",
            "processes_per_run": max(len(runs) for runs in processes.values()),
            "replicates": (
                "each run is made in that many fresh processes, except the "
                "long baselines and the sampled sweeps, which are made in "
                "one; the process with the median headline time (the lower "
                "middle one of an even number) supplies cold, warm, steady "
                "and the results, and 'replicates' lists the headline time "
                "of every process in the order run"
            ),
            "headline": (
                "first_call compares cold with cold; per_call_steady "
                "compares the steady time per call, for operations of "
                "microseconds that are timed in a loop"
            ),
            "baseline_cap_seconds": args.baseline_cap,
            "seeds": SEEDS,
        },
        "sia_scaling": assemble_sia_scaling(records),
        "workloads": assemble_workloads(records),
        "large_system_frontier": assemble_large_systems(records),
        "repository": repository,
        "papers": papers,
        "raw_runs": [gathered[key] for key in sorted(gathered)],
    }
    text = json.dumps(strip_none(metrics), indent=1, allow_nan=False, default=str)
    output = args.output or candidate_root / "docs/_static/pyphi-2.0-metrics.json"
    if not args.overwrite:
        output = unused_path(output)
    output.write_text(text + "\n")
    failed = [r for r in new_records if r["status"] == "error"]
    for record in failed:
        print(
            f"ERROR {record['workload']} {record['role']}:\n{record['stderr_tail']}",
            file=sys.stderr,
        )
    print(
        f"raw runs: {raw_path}\nmetrics:  {output}\n"
        f"collection: {collection_seconds:.0f} s, {len(failed)} failed runs"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
