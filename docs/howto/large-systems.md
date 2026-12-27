---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Analyze large systems

PyPhi's default IIT 4.0 kernels compute exact $\varphi_s$ up to **18–20 units**
and exact full cause–effect structures up to **7–9 units** (depending on
sparsity). Past those exact ceilings, three opt-in tools push substantially
further while preserving formal guarantees:

| Goal | Tool | Practical reach | Guarantee |
| --- | --- | --- | --- |
| System $\varphi_s$ past 18–20u (or 8u dense CES) | `mip_search="UPPER_BOUND"` | 18u dense, 24u sparse (dense $s^*$); 64u `8×8` grids & 100–200u sparse rings/strips (factored $s^*$) | `sia.partition_score` bounds the minimum score before the cap for the reported $s^*$ |
| Partial $\Phi$-structure on large sparse systems | `scope=pyphi.CESScope.up_to_order(k)` | 200u rings, 204u `6×34` strips (`analyze()`); 225–400u `15×15`–`20×20` 2D grids (`analyze(..., compute="distinctions", congruent=False)`) | Check `ces.big_phi_is_lower_bound` for the same specified state |
| Exact analysis of a local region inside a >63u substrate | `pyphi.analyze(sub, state, subset=...)` | Any `<= 63`-unit subset of a 100–1000u sparse `FactoredTPM` | Exact Eq. 4 causal marginalization via compact factors (no manual `subtpm`) |

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False
```

## Build a sparse substrate past 63 units

Build large sparse substrates directly from compact per-unit parent tables with
`pyphi.Substrate.from_factors(...)`, which stores each unit over its own parents
instead of allocating an $n$-dimensional joint array:

```{code-cell} python
def make_noisy_ring(n: int, eps: float = 0.002) -> tuple[pyphi.Substrate, tuple[int, ...]]:
    parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
    factors = []
    for i, ps in enumerate(parents):
        self_pos = ps.index(i)
        table = np.zeros((2, 2, 2, 2), dtype=float)
        for flat in range(8):
            bits = tuple((flat >> b) & 1 for b in range(3))
            nbr_frac = sum(bits[b] for b in range(3) if b != self_pos) / 2.0
            p1 = (
                1.0 - eps * (1.0 + 4.0 * (1.0 - nbr_frac))
                if bits[self_pos] == 1
                else eps * (1.0 + 4.0 * nbr_frac)
            )
            table[bits] = [1.0 - p1, p1]
        factors.append(table)
    return pyphi.Substrate.from_factors(factors, parents=parents), (1,) * n

ring70, state70 = make_noisy_ring(70)
ring70.size
```

## Price the scoped upper-bound run first

`pyphi.estimate_analysis` recognizes both `mip_search="UPPER_BOUND"` (including
factored elimination width) and `CESScope` connected-mechanism pruning:

```{code-cell} python
scope = pyphi.CESScope.up_to_order(2)

with pyphi.config.override(mip_search="UPPER_BOUND"):
    est = pyphi.estimate_analysis(ring70, state70, scope=scope)

est
```

## Interpret a partition search and a scoped structure separately

Run the system search under `mip_search="UPPER_BOUND"` and then use
the default exact mechanism search to unfold the scoped structure.
For a fixed specified state, `sia.partition_score` gives an upper bound on
the minimum normalized partition score before applying the intrinsic
information requirement. The cap can change the ordering of normalized
scores. Read `sia.phi` and `sia.normalized_phi` as results for the selected
partition. A certificate for the specified state concerns only that state.

```{code-cell} python
with pyphi.config.override(mip_search="UPPER_BOUND"):
    sia = pyphi.analyze(ring70, state70, compute="sia")

ces = pyphi.System(ring70, state70).ces(sia=sia, scope=scope)

(
    round(float(sia.phi), 4),
    sia.partition_score,
    sia.specified_state_certified,
    ces.big_phi_is_lower_bound,
    len(ces.distinctions),
    round(float(ces.big_phi), 2),
    ces.scope.summary(),
)
```

When `ces.big_phi_is_lower_bound` is true, `Φ (scoped LB)` bounds the full
$\Phi$ from below for the **same specified state**. The scope must leave
purviews unrestricted. Mechanism MIPs must be exact, and the included
readings must have fixed contributions when other mechanisms are added.
Even an exhaustive tie search on the subset can choose different readings
when the scope grows. The `Φ (scoped)` label reports the measured value
without certifying a bound.

`system.distinctions(scope=scope)` records its restrictions in
`distinctions.scope`. A slice or filter that removes distinctions
records the remaining mechanisms and retains the purview limits.
`system.ces(distinctions=distinctions)` keeps these restrictions visible.
PyPhi checks the units, mechanism states and recorded scientific settings.
A computed collection also carries a system fingerprint. PyPhi rejects a
mismatch in dynamics, background, partition or grain. An older collection
without a fingerprint cannot provide this check.

Matching the system alone does not certify a lower bound for a reused
collection. To request a certificate, compute `system.ces(scope=scope)`
directly and check `ces.big_phi_is_lower_bound`.

Passing `scope=` directly to `pyphi.analyze` under `mip_search="UPPER_BOUND"`
also permits heuristic mechanism searches. Use the two calls above to keep
mechanism searches exact. To inspect just the contributions, compute the
distinctions and their relation sum separately.

```{code-cell} python
dists = pyphi.analyze(ring70, state70, compute="distinctions", scope=scope)
rels = pyphi.relations.AnalyticalRelations(dists)
len(dists), rels.num_relations(), round(sum(d.phi for d in dists) + rels.sum_phi(), 2)
```

## Past the system-$s^*$ treewidth ceiling

Factored system specified-state search is bounded by the factor graph's
elimination treewidth (exact up to `8×8` square 2D grids and arbitrary-length
rings or `6×L` grid strips). On wider high-treewidth graphs such as a `15×15`
or `20×20` 2D grid, system-level $s^*$ exceeds exact elimination limits, but
**unfiltered exact distinctions** (`congruent=False`) still scale cleanly with
`CESScope` because each mechanism's repertoires stay local to its neighborhood:

```{code-cell} python
patch = (0, 1, 2, 3, 4)
patch_scope = pyphi.CESScope(mechanisms=pyphi.AxisScope(max_order=2, within=patch))
request = {"compute": "distinctions", "scope": patch_scope, "congruent": False}
work = pyphi.estimate_analysis(ring70, state70, **request)
assert work.specified_state_evaluations is None
unfiltered = pyphi.analyze(ring70, state70, **request)
len(unfiltered)
```

## Analyze a local subset inside a >63-unit substrate

Passing `subset=` on a `>63`-unit sparse `FactoredTPM` runs exact IIT 4.0 Eq. 4
causal marginalization directly over compact factors — no manual
`substrate.tpm.subtpm(...)` preprocessing required:

```{code-cell} python
local = pyphi.analyze(ring70, state70, subset=(0, 1, 2))
round(local.phi, 4), len(local.distinctions), round(local.big_phi, 4)
```

## Where to go next

- {doc}`estimate-cost` for interpreting `AnalysisEstimate` axes and budgets.
- {doc}`parallel` to spread scoped distinctions across CPU cores (`pyphi.config.parallel = True`).
- {doc}`campaigns` to shard large scoped structures across an HTCondor cluster.
- {doc}`../theory/computational-complexity` for the exact scaling derivations.
