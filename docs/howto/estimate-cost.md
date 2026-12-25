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

# Estimate the cost before you run

Analyses grow faster than exponentially with the number of units. Count the
work first; it is far cheaper than discovering the answer by waiting.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

## The practical ceilings

| What | About |
| --- | --- |
| system integrated information $\varphi_s$ | 18 units (fast kernel up to 20) |
| distinctions and relations (the Φ-structure) | 8 units |

These are what one core finishes within a few minutes on a densely
connected substrate under the default settings (12-unit $\varphi_s$ takes
~1.4 s for 3.78B cuts, 16 units take ~20 s for 54.3T cuts, 17 units take
~100 s for 650T cuts, and 18 units take ~4.5 min for 8.05Q cuts; an 8-unit
ring cause–effect structure takes ~20 s, a 9-unit ring takes ~71 s, and a
7-unit fully connected one takes ~14 s).
From 9 to 20 units (`uint32` masks), system $\varphi_s$ uses an exact
$O(4^n)$ Dinkelbach–DP solver with certified per-unit lower-bound pruning
(and flat-memory row-budgeted streaming as fallback), eliminating the
super-exponential $B_n(3)$ enumeration barrier. Sparser connectivity raises the
Φ-structure ceiling further, since absent connections shrink every search over
purviews. {doc}`/theory/computational-complexity` has the measurements.
(Under the earlier IIT 3.0, the cause–effect structure and its Φ reach about
10–12 units.)

## Count the work

{func}`pyphi.estimate_analysis <pyphi.cost.estimate_analysis>` counts candidate
mechanisms, purviews and partitions without computing any φ. It needs no state.
It uses connectivity to filter purviews. An IIT 4.0 analysis can skip many more
when the {ref}`transition probabilities rule them out <complexity-dependence>`.

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig6d_substrate()
pyphi.estimate_analysis(substrate)
```

On a fully connected substrate every count has a closed form, and the
estimate takes milliseconds at any size. On a sparsely connected substrate
the estimate walks the purview sets that the connectivity leaves, and that
walk has its own budget, `limit` (one million steps by default). When the
count would exceed the budget, as it does for a ring of ten units, the
estimate returns at once (in milliseconds) with `capped=True`. Those counts
are lower bounds on the candidate set before pruning by transition
probabilities. This six-unit example uses a small budget to show the cap.

```{code-cell} python
estimate = pyphi.estimate_analysis(substrate, limit=1_000)
estimate.capped, estimate.mechanism_partition_sweeps
```

Raise the budget for an exact count when you need one. For the ten-unit ring
an uncapped exact walk takes about five seconds:

```{code-cell} python
estimate = pyphi.estimate_analysis(substrate, limit=10_000_000)
estimate.capped, estimate.mechanism_partition_sweeps
```

Under IIT 4.0, `compute="sia"` counts the system search, including the
specified state and the partitions. `compute="distinctions"` skips system
partitions but still finds the system's specified state to check congruence.
Restricting mechanisms cannot reduce that search. To price and compute
unfiltered distinctions, pass `congruent=False` with `compute="distinctions"`
to both `estimate_analysis` and `analyze`. The default counts the full
analysis. Passing `scope=` (a {class}`~pyphi.scope.CESScope`)
prices a scoped partial $\Phi$-structure, and running under
`pyphi.config.override(mip_search="UPPER_BOUND")` prices the upper-bound search
including its factored elimination width:

```{code-cell} python
pyphi.estimate_analysis(substrate, compute="sia").system_partitions
```

(estimate-state-tie)=
## When a state tie adds work

The estimate describes one system search. Under IIT 4.0,
`conditional_composition` flags a possible appeal to the structure.
If multiple states maximize intrinsic specification, each competing
cause–effect pair needs its own partition search. A positive tie at
Integration can require a single unrestricted sweep over mechanisms,
even for `compute="sia"` or a scoped structure. Estimate both the ordinary
request and this possible additional sweep before scheduling a large run.

```{code-cell} python
ordinary = pyphi.estimate_analysis(substrate, compute="sia")
extra = pyphi.estimate_analysis(substrate, compute="distinctions", congruent=False)
ordinary.conditional_composition, extra.distinction_units, extra.capped
```

A larger system can finish sooner when it has a unique specified state.
For example, in an all-OFF noisy ring where each unit copies the XOR of
itself and its two neighbors with probability 0.9, four cause states survive
Integration at 12 units. The upper-bound partition search still needs
Composition. The 11- and 13-unit rings avoid this sweep.

When setting `mip_search="UPPER_BOUND"` with `config.override`, leave
`formalism` unset in both `estimate_analysis` and `analyze`. An explicit
version reapplies its complete preset, including `mip_search="EXACT"`.
See {doc}`cache` for memory settings when using several worker processes.

A full unscoped structure can reuse the unrestricted sweep. A scoped
structure still needs its own sweep. Under IIT 3.0 the per-cut concept
work belongs to the ordinary estimate even if only the SIA is requested.

Campaigns check the actual specified states for cells with at most 4,096
states. For tied specifications their task weights include the competing
partition searches and reserve the possible sweep before the winner is
known. A strided campaign resolves the tie at collection, so its plan
reports that extra work separately. Larger state spaces carry a partial
estimate. This planning probe computes no integrated information.

The MCP server checks a shared allowance before repeated searches,
unrestricted Composition and concrete relation expansion. Its concrete
relation limit uses a planning estimate of 2 KiB per relation and at
most one quarter of the process memory allowance, capped at 250,000
relations. Actual memory use varies. A refusal can be retried with
`confirm_large=true` when adequate resources are available. The exact
Composition solver's own limits still apply.

## What to reduce

- **Connectivity.** Pass the real connectivity matrix if you know it.
- **The candidate system.** Analyze a subset (`subset=`) rather than the
  whole substrate; `substrate.complexes(state)` still has to consider every
  subset.
- **What you compute.** `compute="sia"` for $\varphi_s$ alone.
- **Settings.** The cost-reduction table in
  {doc}`../theory/computational-complexity` lists the partition schemes and
  short-circuit options and what each gives up.
- **Scope and upper bounds.** Pass `scope=pyphi.CESScope.up_to_order(k)` to
  restrict the mechanisms or opt into `mip_search="UPPER_BOUND"` to restrict
  the partition search. See {doc}`large-systems` for the guarantees.
- **Cores and clusters.** {doc}`parallel` divides the constants;
  {doc}`campaigns` shards one analysis across machines.

## Where to go next

- {doc}`large-systems` for upper-bound MIP search, `CESScope`, and >63-unit sparse substrates.
- {doc}`../theory/computational-complexity` derives the scaling.
- {doc}`grain-search` has its own pre-flight estimate.
