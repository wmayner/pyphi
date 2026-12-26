"""Measure pruning opportunities for the Zaeemzadeh (2024) bounds.

How often do the certified upper bounds in ``pyphi/formalism/iit4/bounds.py``
exclude a full evaluation on these workloads?

Two skip opportunities are measured, each in the order that maximizes pruning
(descending ceiling):

  A. ``complexes()`` / ``major_complex``: a candidate system whose size-only
     ceiling ``n(n-1)`` is below the running-best ``phi_s`` is provably
     non-maximal. Certified only for ``n >= 2`` (the bound does not cover the
     single-node self-loop-phi convention, where ``phi_s`` can be > 0 = 0).

  B. MICE search (``find_mice``): a purview whose Theorem-1 cap ``|M||Z|`` is
     below the running-best small-phi cannot win, so its partition search is
     skippable.

Run: ``uv run python benchmarks/bounds_bite_study.py``

------------------------------------------------------------------------------
Result (2026-06-13, IIT 4.0 2023 + GID, binary substrates n <= 4):

  substrate  n  n>=2 cands  max phi_s   A: valid bite   B: MICE |M||Z| bite
  basic      3  4           2.0         0/4  = 0.0       0/30  = 0.0
  xor        3  4           1.5         0/4  = 0.0       0/50  = 0.0
  rule110    3  3           1.0         0/3  = 0.0       0/98  = 0.0
  grid3      3  4           0.814       0/4  = 0.0       0/68  = 0.0
  disj_conj  4  (reducible: no positive-phi candidates)  0/14  = 0.0

No candidate in the certified domain can be pruned on these examples.
For sizes two through four the smallest system ceiling, ``n(n-1) = 2``,
already matches or exceeds every observed φₛ. Mechanism scores are below
one, while ``|M||Z|`` is at least one. The two single-unit self-loops in
rule110 and grid3 exceed the system ceiling and illustrate why it
requires ``n >= 2``.
"""

from __future__ import annotations

from pyphi import System
from pyphi import examples
from pyphi import utils
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.core import repertoire_algebra as _ra
from pyphi.direction import Direction
from pyphi.formalism import queries
from pyphi.substrate import all_sias

BINARY = [
    ("basic", examples.basic_substrate, (1, 0, 0)),
    ("xor", examples.xor_substrate, (0, 0, 0)),
    ("rule110", examples.rule110_substrate, (1, 0, 1)),
    ("grid3", examples.grid3_substrate, (1, 0, 0)),
    ("disj_conj", examples.disjunction_conjunction_substrate, (0, 0, 0, 0)),
]


def study_a(substrate, state) -> dict:
    """complexes()/major_complex: n(n-1) ceiling vs candidate phi_s (n>=2)."""
    sias = all_sias(substrate, state)
    cands = [(len(s.unit_indices), float(s.phi)) for s in sias if s.unit_indices]
    if not cands:
        return {"candidates": 0}
    global_max = max(phi for _, phi in cands)
    valid = [(n, p) for n, p in cands if n >= 2]
    skippable = sum(1 for n, _ in valid if n * (n - 1) < global_max - 1e-12)
    return {
        "candidates": len(cands),
        "n>=2_candidates": len(valid),
        "global_max_phi_s": round(global_max, 4),
        "valid_skippable_for_major": skippable,
        "valid_bite_frac": round(skippable / len(valid), 3) if valid else 0.0,
        "single_node_phi>0_out_of_domain": sum(
            1 for n, p in cands if n == 1 and p > 1e-12
        ),
    }


def study_b(substrate, state) -> dict:
    """MICE search: |M||Z| cap vs running-best small-phi, descending-cap order."""
    cs = System(substrate, state)
    total = skippable = 0
    for mechanism in utils.powerset(cs.unit_indices, nonempty=True):
        for direction in (Direction.CAUSE, Direction.EFFECT):
            purviews = _ra.potential_purviews(cs, direction, mechanism, None)
            if not purviews:
                continue
            evaluated = [
                (
                    len(mechanism) * len(pv),
                    float(queries.find_mip(cs, direction, mechanism, pv).phi),
                )
                for pv in purviews
            ]
            evaluated.sort(key=lambda t: t[0], reverse=True)
            best = -1.0
            for cap, phi in evaluated:
                if best > cap + 1e-12:
                    skippable += 1
                else:
                    best = max(best, phi)
            total += len(evaluated)
    return {
        "total_purview_evals": total,
        "skippable": skippable,
        "bite_frac": round(skippable / total, 3) if total else 0.0,
    }


def main() -> None:
    config.progress_bars = False
    with config.override(**presets.iit4_2023):
        for name, factory, state in BINARY:
            substrate = factory()
            print(f"\n{name}  state={state}  (n={len(substrate.unit_indices)})")
            print(f"  [A] complexes n(n-1) bite: {study_a(substrate, state)}")
            print(f"  [B] MICE |M||Z| bite:       {study_b(substrate, state)}")


if __name__ == "__main__":
    main()
