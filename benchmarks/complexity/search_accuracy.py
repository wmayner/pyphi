# ruff: noqa: T201
"""How often the faster partition search finds the minimum partition.

Compares ``mip_search="UPPER_BOUND"`` with the exact search on random networks that
are small enough for both. PyPhi always searches systems of up to 12 units exactly. Here
they are searched in both ways, so that there are more systems to compare. There are
three families:

- ``random``: every unit is an input to every unit, and the transition probabilities
  are uniformly distributed.
- ``sparse``: the same, but each unit has three inputs.
- ``logistic``: each unit has three inputs with normally distributed weights, and is a
  logistic function of their weighted sum.

For each network, states are drawn at random until the exact φₛ is positive, up to
``--max-states`` draws. A network whose φₛ is zero in all of them counts as a system
without integration.

Run::

    OMP_NUM_THREADS=1 uv run python benchmarks/complexity/search_accuracy.py --jobs 16

Every comparison of a system with a positive φₛ is written to
``benchmarks/complexity/results/``, with the seed of its network and the state.
``docs/howto/large-systems.md`` reports the result.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scaling import RESULTS_DIR
from scaling import _versioned_path
from scaling import random_substrate
from scaling import sparse_substrate
from scaling import write_records

import pyphi
from pyphi.formalism.iit4 import _upper_bound_mip

TOLERANCE = 1e-9
"""The largest relative difference between two equal values."""


def logistic_substrate(n: int, seed: int, n_inputs: int = 3) -> pyphi.Substrate:
    """Units with random weights from the previous unit and from others at random."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((n, n))
    for unit in range(n):
        previous = (unit - 1) % n
        others = [i for i in range(n) if i != previous]
        chosen = rng.choice(others, size=n_inputs - 1, replace=False)
        for source in [previous, *map(int, chosen)]:
            weights[source, unit] = rng.normal(0, 1.5)
    states = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    p_on = 1 / (1 + np.exp(-(2 * states - 1) @ weights))
    return pyphi.Substrate(p_on, cm=(weights != 0).astype(int))


FAMILIES = {
    "random": random_substrate,
    "sparse": sparse_substrate,
    "logistic": logistic_substrate,
}


def compare(family: str, n: int, seed: int, max_states: int) -> dict:
    """Analyze one network with both searches, in the first state with positive φₛ."""
    pyphi.config.progress_bars = False
    _upper_bound_mip.MAX_EXACT_UNITS = 1
    substrate = FAMILIES[family](n, seed)
    rng = np.random.default_rng([seed, 1])
    for _ in range(max_states):
        state = tuple(int(unit) for unit in rng.integers(0, 2, n))
        exact = pyphi.analyze(substrate, state, compute="sia")
        if exact.phi > 0:
            break
    with pyphi.config.override(mip_search="UPPER_BOUND"):
        faster = pyphi.analyze(substrate, state, compute="sia")
    assert faster.mip_search in (None, "UPPER_BOUND")
    return {
        "family": family,
        "n": n,
        "seed": seed,
        "state": "".join(map(str, state)),
        "phi": float(exact.phi),
        "phi_faster": float(faster.phi),
        "score": float(exact.partition_score or 0),
        "score_faster": float(faster.partition_score or 0),
    }


def summarize(rows: list[dict]) -> dict:
    """Count the systems for which the faster search found the minimum partition."""
    positive = [row for row in rows if row["phi"] > 0]
    missed = [
        row for row in positive if row["score_faster"] > row["score"] * (1 + TOLERANCE)
    ]
    return {
        "systems": len(rows),
        "positive_phi": len(positive),
        "found_minimum": len(positive) - len(missed),
        "score_ratio_when_missed": sorted(
            round(row["score_faster"] / row["score"], 3) for row in missed
        ),
        "phi_ratio_when_missed": sorted(
            round(row["phi_faster"] / row["phi"], 3) for row in missed
        ),
        "false_positive": sum(row["phi"] <= 0 and row["phi_faster"] > 0 for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--sizes", nargs="+", type=int, default=[8, 10, 12, 14, 16])
    parser.add_argument("--n-networks", type=int, default=250)
    parser.add_argument("--max-states", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--run-label", default="")
    args = parser.parse_args()

    tasks = list(itertools.product(args.families, args.sizes, range(args.n_networks)))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(
            pool.map(
                compare, *zip(*tasks, strict=True), itertools.repeat(args.max_states)
            )
        )
    summary = {
        family: {
            str(n): summarize(
                [row for row in rows if (row["family"], row["n"]) == (family, n)]
            )
            for n in args.sizes
        }
        | {"all": summarize([row for row in rows if row["family"] == family])}
        for family in args.families
    }
    name = f"search_accuracy_networks{args.n_networks}_states{args.max_states}"
    if args.run_label:
        name += f"_{args.run_label}"
    path = _versioned_path(RESULTS_DIR / f"{name}.json")
    metadata = vars(args) | {
        "pyphi": pyphi.__version__,
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
            cwd=Path(pyphi.__file__).parent,
        ).stdout.strip(),
        "python": platform.python_version(),
        "formalism": str(pyphi.config.formalism.iit.version),
    }
    positive = [row for row in rows if max(row["phi"], row["phi_faster"]) > 0]
    write_records(path, {"metadata": metadata, "summary": summary}, "rows", positive)
    print(json.dumps(summary, indent=1))
    print(path)


if __name__ == "__main__":
    main()
