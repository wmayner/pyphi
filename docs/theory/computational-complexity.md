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

# Computational complexity

Computing integrated information is combinatorially expensive: it searches over
subsets, purviews, and partitions of a system, and the number of each grows
exponentially or superexponentially with the number of units $n$. This page has two aims:
to give a sense of what each stage costs, and to lay out the options for reducing
it by configuring PyPhi to use heuristics. The page focuses on IIT 4.0; actual
causation and the earlier IIT 3.0 are covered more briefly at the end.

| Formalism | Stage | Dominant cost | Practical ceiling |
|---|---|---|---|
| IIT 4.0 | distinctions (CES) | $\gtrsim 2^n$ mechanisms, super-exponential per pair | 8 units |
| IIT 4.0 | relations | up to $2^{\,2^n-1}-1$ | no limit of its own in closed form (the default); ~5 units when enumerated |
| IIT 4.0 | system $\varphi_s$ | $O(4^n)$ Dinkelbach–DP over $B_n(3)$ cuts | 18 units (up to 20) |
| Actual causation | account | $2^n$ mechanisms × $2^n$ purviews × set partitions | ~8–10 units |
| IIT 3.0 | CES / subsystem Φ / major complex | $O(n^5\,3^n)$ / $6^n$ / $7^n$ | ~10–12 units |

The IIT 4.0 ceilings are what one processor core finishes within a few
minutes under the default settings, on the densely connected systems
{ref}`measured below <complexity-scaling>`; sparsely connected systems
reach further. The other two rows were not measured again for this version.

The single most expensive term anywhere in IIT is the 4.0 relation count,
$2^{\,2^n-1}-1$ (doubly exponential).

## Why it's expensive: the nested search

Every Φ computation is the same shape of nested loop. Reading from the outside
in, the analysis considers:

1. **candidate systems** — which subset of the substrate is the subject
   ($2^n$ subsets);
2. **system partitions** — cuts that test whether the system is irreducible;
3. **mechanisms** — subsets of the system that might specify a distinction
   ($2^n$);
4. **purviews** — subsets the mechanism might constrain, on the cause side and
   the effect side ($2^n$ each);
5. **mechanism partitions** — cuts that test whether a mechanism–purview pair is
   irreducible;
6. **sets of distinctions** — subsets of the distinctions that might bind into a
   relation (IIT 4.0 only).

Each level multiplies the work of the levels inside it, and the innermost work —
building a repertoire and measuring a distance — is itself polynomial in $n$.
The differences between formalisms are entirely in *which* levels they visit and
*how many* items each level enumerates, which is set by the configured partition
schemes.

The counts at each level are closed-form combinatorial quantities. PyPhi's
enumerators are in {mod}`pyphi.partition` and `pyphi.combinatorics`.

| Quantity | Count | Enumerator |
|---|---|---|
| Subsets / mechanisms of $n$ units | $2^n$ | `pyphi.utils.powerset` |
| Undirected bipartitions | $2^{\,n-1}$ | {func}`pyphi.partition.bipartition` |
| Directed tripartitions | $3^n$ | {func}`~pyphi.partition.directed_tripartition` |
| Set partitions | Bell number $B_n$ | `pyphi.combinatorics.set_partitions` |
| Set partitions into $k$ blocks | Stirling $S(n,k)$ | {func}`~pyphi.partition.k_partitions` |
| Directed set partitions (4.0 system cuts) | $\sum_{q\ge 2} S(n,q)\,3^q \sim B_n(3)$ | {func}`~pyphi.partition.directed_set_partitions` |

The Bell number $B_n$ already grows faster than any $c^n$; the "directed" set
partitions used for IIT 4.0 system cuts weight each block by one of three
directions, giving the Bell polynomial $B_n(3)$, faster still.

The enumerators below are shown for small `n` to illustrate the growth. Do
not call {func}`pyphi.partition.directed_set_partitions` or its relatives directly
on ten or more units: they materialize every partition. Use
{func}`pyphi.cost.estimate_analysis`, which counts without enumerating.

```{code-cell} python
import pandas as pd
from pyphi import combinatorics

def bell(n):
    return sum(1 for _ in combinatorics.set_partitions(range(n)))

pd.DataFrame(
    {
        "n": range(1, 8),
        "subsets 2**n": [2**n for n in range(1, 8)],
        "bipartitions 2**(n-1)": [2 ** (n - 1) for n in range(1, 8)],
        "set partitions B_n": [bell(n) for n in range(1, 8)],
    }
).set_index("n")
```

## The inner kernel: one repertoire

The innermost operation builds a **repertoire** — a probability distribution over
the states of a purview — and measures a distance between two of them. A
repertoire over a purview of $p$ units, in a substrate of alphabet size $k$, is an
array of $k^p$ numbers. PyPhi builds it as a product of per-unit factors over a
factored transition-probability matrix ({mod}`pyphi.core.repertoire_algebra`), so a
mechanism of $m$ units costs $O(m\,k^p)$ multiplications, and the results are
memoized so repeated mechanism–purview pairs across the partition sweep are free.
IIT 4.0's intrinsic-difference measures read the distribution in a single pass,
$O(k^p)$. (IIT 3.0 instead uses the earth mover's distance, which Mayner et al.
(2018) give as $O(n\,2^{3n})$ for a purview of $n$ binary units — that is,
$N^3 \log N$ in the number of purview states $N = 2^n$ — or $O(n)$ for effect
repertoires, where conditional independence allows an analytical solution.)

## The cost of IIT 4.0

IIT 4.0 computes a cause–effect structure — its **distinctions** and the
**relations** among them — and, at the system level, the system integrated
information $\varphi_s$. These are three separate costs.

**Distinctions** reuse the mechanism × purview loop: $2^n - 1$ mechanisms, up to
$2^n - 1$ cause and effect purviews each (pruned by the connectivity matrix), and
the mechanism partitions of each pair. The default scheme is `JOINT_PARTITION_ALL`,
which takes the minimum over *all* joint partitions of the mechanism and purview
rather than only bipartitions — a Bell-number-weighted count per pair,
super-exponential in $m+p$ and far more than 3.0's $2^{\,m+p-1}$: 48,001 for
five mechanism units over five purview units, and 2,540,606,805 for eight
over eight. PyPhi does not evaluate these one at a time (see
{ref}`complexity-table-searches`), so at the
sizes actually reachable the cost of the distinctions is set by the number of
mechanism–purview pairs and by their repertoires more than by this count.

**Relations** are the asymptotically dominant term in all of IIT. A relation binds
a set of distinctions that share a congruent purview overlap; over $n$ units the
number of *possible* relations is doubly exponential (Zaeemzadeh & Tononi, 2024,
Sec 2.2):

$$ |R| = 2^{\,2^n - 1} - 1. $$

The counts are computed exactly by {mod}`pyphi.formalism.iit4.bounds`:

```{code-cell} python
import pyphi
from pyphi.formalism.iit4 import bounds

rows = [
    {
        "n": n,
        "possible distinctions (2**n - 1)": bounds.number_of_possible_distinctions(n),
        "possible relations (2**(2**n - 1) - 1)": bounds.number_of_possible_relations(n),
    }
    for n in range(1, 7)
]

import pandas as pd
pd.DataFrame(rows).set_index("n")
```

By default, `relation_computation = "ANALYTICAL"` computes the relation count
and summed φ in closed form by inclusion–exclusion, without enumerating
individual relations at all. Setting `relation_computation = "CONCRETE"`
enumerates them explicitly, but not by walking all $2^D$ subsets of the $D$
distinctions found: it walks them depth-first and prunes a whole subtree the
moment the running purview overlap becomes empty
(`pyphi.combinatorics.combinations_with_nonempty_intersection`), so the
realized count is the number of subsets with nonempty congruent overlap —
worst case $2^D - D - 1$, but typically far fewer. Each candidate relation is
lazy: its φ and faces are computed only when read.

**System $\varphi_s$** is separate and much cheaper: it sweeps the
`DIRECTED_SET_PARTITION` system cuts — $B_n(3)$ before de-duplication — evaluating
the whole system at each, with no inner mechanism loop.

The intrinsic-information term of $\varphi_s$ (Mayner, Marshall & Tononi,
2026, Eq. 23) is evaluated once, at the already-selected minimum-information
partition. This $O(1)$ step leaves the number of partitions searched
unchanged. With {attr}`~pyphi.conf.formalism.IITConfig.shortcircuit_sia`
enabled, a system with no specified cause or effect can return before the
sweep. A system or mechanism sweep can stop at a cut with nonpositive
signed loss. The first such cut establishes a zero minimum. Its signed
value and the available ties may differ from a full search.
See {ref}`tie-early-stop`.

For binary units with conditionally independent outputs,
{mod}`pyphi.formalism.iit4.bounds` implements upper bounds from
Zaeemzadeh & Tononi (2024). Distinction φ is at most $|M|\,|Z|$
(Theorem 1) and system $\varphi_s$ is at most $n(n-1)$ for a partition
that preserves self-connections (Table 2). The general bound on the sum
of distinction φ is $n^2 2^{n-1}$ (Eq. 6). The bound on the sum of
relation φ is $O(n^2\,2^{\,2^n})$. The tighter `BY_ORDER` and `JOINT`
bounds require exact minimization of normalized effect loss.

Alongside these worst-case, size-based ceilings, the same module provides
*measured* certificates: given a computed distinction set,
{func}`~pyphi.formalism.iit4.bounds.sum_phi_relations_measured_bound` evaluates the paper's linear-program maximum
on the measured per-atom profile — a certified bound on the sum of relation φ
that is typically orders of magnitude tighter than the worst-case ceiling — and
{func}`~pyphi.formalism.iit4.bounds.big_phi_measured_bound` adds the exact distinction-φ sum to give a certified
ceiling on Φ.

(complexity-table-searches)=
### Searching partitions from per-unit tables

The counts above are what a partition search has to cover. They are not the
number of separate computations PyPhi performs. The units of a substrate are
conditionally independent given the previous state, so the probability under
any partition is a product of one factor per unit, and a unit's factor
depends on the partition only through which of that unit's inputs the
partition replaces with noise (Albantakis et al., 2023, Eqs. 16–18 for a
system partition and Eq. 39 for a partition of a mechanism and purview). A
unit with $m$ inputs has $2^m$ such factors, however many partitions there
are. Under the default settings PyPhi tabulates the factors once per system
and reads the value of each partition from the table, instead of building a
partitioned system for each partition. The search returns the minimum
partition, the ties and the margins that evaluating every partition returns.

Near a decision boundary PyPhi recomputes likelihood ratios from the
directional probability tables using rational arithmetic. A ratio of one
proves equality of the two probabilities. With binary inputs, unequal
cut weights can often be compared by raising the ratios to integer powers.
For other comparisons the solver encloses logarithms at increasing
precision. It raises an arithmetic error if an ordering cannot be established.
A large background contraction that exceeds the integer replay budget
uses the stored conditioned factors. The original probabilities and
reported scores are still limited by their floating-point representation.

- **System partitions.** Different assignments of directions can sever the
  same connections, so the distinct directed set partitions are fewer than
  $B_n(3)$: 510,313 for 8 units, 40,124,922 for 10, $5.43 \times 10^{13}$ for
  16, and $8.05 \times 10^{15}$ (8.05 quadrillion) for 18. Up to 8 units they
  are evaluated together as one array. From 9 to 20 units (`uint32` masks),
  PyPhi avoids super-exponential enumeration altogether via an exact $O(4^n)$
  Dinkelbach–DP search (`pyphi.formalism.iit4._system_dp`): decomposing every
  directed partition by the union $E$ of its output-severed parts makes
  $\varphi_c$, $\varphi_e$, and $K$ additive over blocks of $S \setminus E$
  and $E$, while a certified per-unit lower bound prunes most emitting subsets
  $E$ before their block tables are built and high-bit slice factoring bounds
  split-table memory. Subset-partition dynamic programming then finds the
  exact global minimum, ties, runner-up, and partition margin without visiting
  the rest. Where a system has zero-valued factors or exceeds the DP
  collection budget (4,096 soft, growing adaptively up to 16,384 hard), it
  falls back seamlessly to row-budgeted block streaming (~40 MB working
  memory, up to 20 units); 21 or more units use the general route.
- **Mechanism partitions.** A pair with at most 10,000 joint partitions (four
  mechanism units over five purview units have 9,195) is tabulated in full.
  For larger pairs PyPhi searches up to ten sources and sixteen targets
  in batches. Sources are mechanism units for effects and purview units
  for causes. The normalized score is a ratio of two sums, each with one
  term per target. At a trial ratio, Dinkelbach's method gives a lower
  bound for each grouping of the sources. The search evaluates only
  groupings that could contain a candidate.

  For one to three effect targets or two to three cause targets, a subset
  search extends the limit to sixteen sources. Each target keeps a set of
  sources. Two such sets must be identical or disjoint. The cheapest
  legal choice for the last target follows from a table of subset minima,
  built in $O(s 2^s)$ time per trial for $s$ sources. With three targets,
  the search also checks up to $3^s + 2^s - 1$ pairs of sets for the first
  two targets. At ten sources that is 60,072 pairs for over 1.2 million
  possible cuts. A separate pass collects candidates for ties and the
  partition margin.

  For 11 to 16 binary sources and 4 to 16 binary targets PyPhi can also
  bound the second score using two legal cuts. At that score it subtracts
  the cost allowance for each severed link. A competitive cut has a
  nonpositive total after subtraction, allowing for rounding. Fix one target's source set. Every other target must retain
  that same set or a subset of its complement. The sum of their cheapest
  choices is a lower bound, even if some choices conflict. This can
  exclude most combinations before any partition is built. A full
  retained set on the cause side requires every other set to be full or
  empty and is handled separately.

  Each traversal visits at most 65,536 choices and each scored batch
  contains at most 4,096 candidates. A separate pass can resolve an
  early stop in the first two mechanism partitions. If too many pairs
  survive on the cause side, PyPhi checks just the assignments with
  one or two purview blocks, which precede all three-block assignments.
  For a large batch it can try the survivors among the first 64 cause
  partitions before reconstructing the rest. If none stops the sweep,
  the next comparison includes those earlier rows again to retain ties.
  It scores candidates in the usual order and accepts a partial search
  only when it reaches a stopping cut. The bounds include a margin for
  floating-point rounding at both ends of the comparison. These searches require
  positive factors, products safely above underflow and supported tie
  rules. Three further steps can resolve a crowded search.

  - Once the disjoint sets of retained inputs are fixed, each target
    independently keeps its cheapest set or none. The solver branches only
    on these sets, of which there are at most as many as partitions of
    one more item than there are inputs, whatever the number of targets.
    This resolves targets that share inputs, such as a ring of parity
    gates. It gives up after pricing $2^{26}$ partial choices across all attempts, when
    more than $2^{18}$ states are waiting, or when
    more than 4,096 partitions remain in contention.
  - If every lost input strictly decreases its target probability,
    subtracting a common log loss per severed link shifts all normalized
    scores by the same amount. The solver computes the residual from
    integer products before rounding, then retries the search. Identical
    losses per link give an exact normalized tie. The complete cut then
    wins on raw loss under the default mechanism rule.
  - On a flat or decoupled table, many cuts can preserve every required
    connection. The solver verifies that each target is maximal at its
    intact value and identifies exactly the sets of retained inputs
    that preserve it. A product can stay unchanged only if all of its
    factors stay unchanged. This yields a family of zero cuts without
    enumerating the cuts that break a dependency.

  The first preserving partition wins with early stopping.
  With stopping disabled and a compatible tie strategy, `partition_ties`
  is a lazy sequence in ordinary enumeration order. Accessing one member
  does not construct the preceding partitions. For a mechanism of size
  $m$ and a purview of size $p$, let $b = \min(m,p+1)$. The mechanism
  counting tables use $O(mb)$ integer entries for all partitions and
  $O(mb^2)$ for component constraints. Each step of purview ranking counts
  feasible prefixes by the number of open blocks, using at most $O(pb)$
  arithmetic operations per candidate branch.

  The sequence's `.size` is exact even when `len` would overflow.
  Prefer indexing or slicing to converting the whole sequence to a list.
  Membership and `index` distinguish tied analyses by partition, even
  when the analyses compare equal. Format 5 saves the generating rule
  and references to the winners in both JSON and MessagePack.

  A cause query can share a zero selection across tied specified states
  if every varying input leaves each target likelihood unchanged for
  every setting of the other inputs. Both selectivity and forward
  probability must agree exactly. The solver evaluates the selected
  partitions separately for each state.

  For 11–16 sources and 4–16 targets, a subset dynamic program also
  handles mixed alphabets and binary searches that exhaust their
  candidate budgets. It subtracts a trial normalized score times each
  cut's capacity from the loss. A negative reduced cost means that a
  better partition exists. Relaxing the constraint that each target
  uses at most one source block gives a lower bound by dynamic programming
  over disjoint source subsets. A second bound uses target subsets when
  there are few targets. Branching resolves conflicting assignments.
  The search restores enumeration order and uses the usual score and tie
  rules on the remaining candidates. An inconclusive bound or exhausted
  budget leaves the exhaustive fallback available.

  These checks are per mechanism, purview and specified state. They do
  not bound the number of those triples in a complete analysis.

  If a check is inconclusive, the general search can still be prohibitive.
  Eleven sources and four targets already allow over 74 million partitions.

  When exact search in this size range hands a specified state to the
  general search, ``MechanismFallbackWarning`` gives the full partition
  count for that state before enumeration starts. An early stop can
  reduce the actual work. For a direct call, turn this warning into an
  exception to decline enumeration in the calling process.

  ```python
  import warnings
  from pyphi.warnings import MechanismFallbackWarning

  with warnings.catch_warnings():
      warnings.simplefilter("error", MechanismFallbackWarning)
      result = system.find_mip(direction, mechanism, purview)
  ```

  This warning applies only to that fallback. An unsupported pair can
  start with general enumeration. Use ``pyphi.estimate_analysis`` when
  planning a full analysis.

  Inside `find_mice`, the search uses the complete cut to bound each
  purview's $\varphi$. A bound strictly below the current runner-up lets
  the search skip the partition sweep while preserving the margin.
  The search constructs partitions and rechecks the full calculation for
  potential winners, borderline ties and rivals that can set the margin.

  In exact mode, the search can also postpone purviews that add units with
  no dependence on the mechanism after inputs outside the pair are averaged.
  Write $Z = C \cup F$, where $C$ contains the linked units and $F$ the
  added units. For a **fixed state**, the added units scale each partition
  loss by $p$, their unconstrained probability for an effect or their
  uniform probability for a cause. Separating all of $F$ from the mechanism
  adds the same capacity $D$ to every cut. If cut $i$ minimizes $L_i/K_i$
  on $C$ and cut $j$ minimizes $L_j/(K_j+D)$, then $L_j \le L_i$. Otherwise
  the second minimum would require $K_j > K_i$, giving the contradiction

  $$
  \frac{L_j}{L_i} \le \frac{K_j+D}{K_i+D}
    < \frac{K_j}{K_i} \le \frac{L_j}{L_i}.
  $$

  A zero minimum stays zero. Thus the larger purview's loss is at most
  $p L_i$. This bound alone cannot eliminate a purview. Scaling intrinsic
  information can bring another state within the configured tie tolerance.
  The search checks the gap to states outside the tie and the range of the
  probabilities before applying the bound. When the checks are inconclusive,
  it evaluates the larger purview. A losing purview can still determine
  the exact margin.

The table searches apply to both `System` and `MacroSystem` instances under
the `DIRECTED_SET_PARTITION` and `JOINT_PARTITION_ALL` schemes, with the
generalized intrinsic difference and, for mechanisms, the
`NUM_CONNECTIONS_CUT` normalization. These are the defaults of both IIT 4.0
versions. Other partition schemes, other measures, and custom tie-resolution
strategies use the general route.

(complexity-scaling)=
### How it scales in practice

`benchmarks/complexity/scaling.py` times each stage on a family of
stochastic-majority ring systems of growing size. Each unit's next state is a
logistic function of the summed spins of its two ring neighbours and itself; the
construction is deterministic in $(n, \beta)$, so the systems reproduce exactly.
For each size it records several timing trials and saves the raw values.

```{note}
The figures, IIT 3.0 timings and actual-causation timings come from
`benchmarks/complexity/results/`. The IIT 4.0 curves in the figures predate
the table searches described above. The tables give newer measurements on
the same systems using PyPhi 2.0 on one core of a shared Linux server
(Intel Xeon Gold 6138, 2.0 GHz). We remeasured the CES columns after the
change to tie resolution described below. Compare the two routes for a
given stage, as server load varied between runs.
```

```{figure} ../_static/complexity/scaling.png
:alt: Log-scale wall-clock runtime versus system size for each stage.
:width: 100%
:class: dark-light

Median wall-clock runtime versus system size $n$, one curve per stage, on a
logarithmic vertical axis. A straight line indicates exponential growth.
IIT 3.0 is shown for comparison. The IIT 4.0 curves predate the table
searches; the table below gives the current timings.
```

Wall-clock seconds for the all-on ring with $\beta=4$ under
`IIT_4_0_2026`. The
general route is the same computation with the table searches turned off, so
that each partition is evaluated on a partitioned system.

| $n$ | $\varphi_s$ | $\varphi_s$, general route | CES | CES, general route | distinctions | relations |
|---|---|---|---|---|---|---|
| 2 | 0.010 | 0.007 | 0.023 | 0.028 | 3 | 5 |
| 3 | 0.011 | 0.038 | 0.096 | 0.28 | 7 | 127 |
| 4 | 0.019 | 0.30 | 0.23 | 4.7 | 15 | 6 879 |
| 5 | 0.051 | 2.5 | 0.78 | 128 | 31 | 2 535 103 |
| 6 | 0.045 | 23 | 2.2 | — | 60 | $3.0 \times 10^{10}$ |
| 7 | 0.17 | 228 | 6.6 | — | 113 | $1.6 \times 10^{19}$ |
| 8 | 0.28 | — | 19 | — | 207 | $5.2 \times 10^{34}$ |
| 9 | 0.53 | — | 64 | — | 373 | $2.7 \times 10^{63}$ |
| 10 | 0.45 | — | — | — | | |
| 11 | 1.4 | — | — | — | | |
| 12 | 1.4 | — | — | — | | |
| 13 | 4.2 | — | — | — | | |
| 14 | 4.3 | — | — | — | | |
| 15 | 14 | — | — | — | | |
| 16 | 20 | — | — | — | | |
| 17 | 100 | — | — | — | | |
| 18 | 272 | — | — | — | | |

Each entry is the median of three runs, except the slowest runs (128, 228,
6.6–64 s for 7–9 unit CES, and 4.3–272 s for 14–18 unit $\varphi_s$), which
are single runs. A dash means not measured.

**System $\varphi_s$** now scales purely exponentially ($O(4^n)$ worst case,
pruned tightly in practice by certified per-unit lower bounds) rather than
super-exponentially ($B_n(3)$): 10 units (40.1M cuts) finish in 0.45 s,
12 units (3.78B cuts) in 1.4 s, 14 units (420B cuts) in 4.3 s, 16 units
(54.3 trillion cuts) in 20 s (455 MB RSS), 17 units (650 trillion cuts) in
100 s (584 MB RSS), and 18 units (**8.05 quadrillion** cuts) in 4.5 min on a
single core (732 MB RSS).

**The cause–effect structure** is now the main frontier bottleneck: combining
2-block Dinkelbach warm-starts with exact runner-up cutoff pruning and
certified candidate filtering, shared per-mechanism effect factors in direct
arithmetic order, single-pass cause preparation with column-0 deferred factor
tables, cached binary normalizers, deferred partition/margin materialization,
and direct atom-level congruence scoring brings the eight-unit ring CES down to
19 s and the nine-unit ring CES (373 distinctions, $2.7 \times 10^{63}$
relations) to 64 s on one core. Under the default `ANALYTICAL` setting, closed
forms give the relation count and summed φ without enumerating the relations.

Ring symmetry gives many distinctions several equally good specified
states. Choosing among these readings can change which relations exist.
PyPhi groups readings that contribute identically to the score for every
choice of the other distinctions. On the three-unit ring, all 2,187
combinations reduce to one. The same holds for the 31,104 combinations
on the four-unit ring. On the five-unit ring, 39,813,120 combinations
reduce to 243, so PyPhi can score them all and maximize Φ exactly.
From six units up on these rings, more than 4,096 combinations remain.
PyPhi then tries to prove the same choice by branch and bound.
For a given unit in a given state, let $k$ count the readings whose
density reaches a threshold and whose purview union includes that
unit-state pair. There are $2^k-k-1$ subsets of at least two such
readings. Summing these counts weighted by the increments between
successive density thresholds recovers that pair's contribution to the
relation sum. Each distinction with a single reading contributes a fixed
hit through its own density. PyPhi counts it once and removes it after
that threshold. Only distinctions with several readings need to be
checked at every threshold. Self-relations contribute separately.

The count is convex in $k$. A straight line joining the counts at the
smallest and largest possible $k$ therefore gives an upper bound. Summed
over thresholds, these lines give a score that can be maximized separately
for each distinction. If even that score is too small, the search can skip
the entire branch.

Many thresholds can have the same set of qualifying options for a given
distinction. PyPhi adds their slopes before updating those options. If
fixing one distinction at a time fails to settle the maximum, PyPhi can
spend the work saved on another split. For one threshold, either every
distinction that can reach it does so, or at least one misses it. In the
first branch each such distinction must pick a qualifying reading. In
the second the upper endpoint of the count decreases by one, tightening
the line. This search requires that the analytical sum discard no bits
before its final rounding. It also checks that no earlier reading ties
the maximum at the configured precision.

In the worst case the search is still exponential.
PyPhi bounds its work. An uncertified search raises
`UnresolvedCompositionError` by default. Exploratory greedy selection
requires `allow_greedy_composition=True` and can miss the maximum. See {doc}`../howto/tie-breaking` for the
methods recorded in `ces.distinctions.resolution_method`.

### Connectivity matters as much as size

The timings above are specific to the ring family used for the
measurements, and they are best read as a single point in a space parameterized as
much by a system's connectivity as by its size. For a fixed number of units $n$,
the sparsity of the connectivity matrix governs the practical cost through several
distinct mechanisms.

The most consequential is purview pruning. A mechanism can constrain only those
purviews it reaches through the connectivity matrix, so in a sparsely connected
system the number of candidate purviews evaluated per mechanism falls well below
$2^n$. Because the surviving purviews are also smaller, the repertoires and
distances computed over them are defined on distributions of correspondingly
reduced support ($k^p$ with $p \ll n$); as this per-operation cost enters the
exponential base rather than a leading constant, connectivity influences the
*rate* of growth and not merely its scale. Missing connections save work a
second way: when they imply that a mechanism's repertoire factorizes over a
purview, the mechanism is reducible over that purview a priori and need not be
evaluated at all (Mayner et al., 2018).

(complexity-dependence)=
The transition probabilities can rule out purviews that the connectivity
allows. The parity of several inputs, for example, reveals nothing about any
of them once one is unknown. For a mechanism and a purview, average the
inputs outside the pair uniformly and link each output unit to the inputs that
still change its probability. If a mechanism unit has no link, or the links
form separate groups, some disintegrating partition severs only pairs without a
link, and $\varphi = 0$ in every state. Under the default settings of both IIT 4.0
versions, `find_mice` leaves such purviews out before computing any repertoire.
The test uses exact integer arithmetic. A purview unit without a link
alone provides no such guarantee. A disintegrating partition that keeps the
whole mechanism together must separate it from the entire purview
(Albantakis et al., 2023, Eq. 38).

In the 12-unit all-OFF ring from [#161](https://github.com/wmayner/pyphi/issues/161),
each unit computes the parity of itself and its two neighbors with a 10% error
rate. With every connection declared, the test leaves 107,564 of 33,538,050
mechanism–purview pairs across both directions. Of those, 103,488 extend a
smaller candidate by unlinked units.

Declaring only the three inputs per unit gives the same 109 distinctions and
the same $\varphi_s$ and $\Phi$ on this example. It also changes which rivals
are eligible. In 84 cause searches, adding one unconnected unit to the winning
purview gives the closest competitor under the dense declaration. That rival
is absent under the sparse declaration, so the purview margin differs.

Two further reductions act at the system level. A subsystem that is not strongly
connected has $\varphi_s = 0$ by construction and is excluded from the search for
the maximal complex, so the measured major-complex cost lies below its $7^n$
worst case. And because relations are supported on the
congruent overlaps of distinction purviews, the smaller and less overlapping
purviews of a sparse system yield far fewer realized relations than the
$2^{\,2^n-1}-1$ worst case.

A fully connected substrate shows the difference. With every unit an input
to every unit (a transition probability matrix drawn uniformly at random, one
substrate timed once), the seven-unit cause–effect structure took 14 s against
6.6 s for the seven-unit ring, whose units have three inputs each.

These effects bound the *realized* cost, not the asymptotic worst case, which is
attained at complete connectivity and is unchanged. This qualification matters
in practice: integration, the quantity IIT is designed to measure, works
against sparsity. The systems of greatest scientific interest tend to be
densely connected and therefore costly, while a system sparse enough to fall
apart into independent parts has $\varphi_s = 0$ anyway. Connectivity
determines the practical ceiling at least as much as unit count does.

The substrate itself is not what limits size. A transition probability matrix
is stored as one table per unit over that unit's inputs, so its size grows
with the number of connections and not with $2^n$. A ring of 100 units, each
with two inputs, builds in about 15 ms, and testing whether a state of a
26-unit ring is reachable takes under a millisecond. The ceilings on this page
are those of the searches. One limit of a different kind applies: dense
whole-system exact `sia()` and full-substrate joint arrays hit NumPy's 64-axis
limit past 63 units. Sparse substrates larger than 63 units remain fully
analyzable for `<= 63`-unit subsets (`subset=`, via compact Eq. 4 causal
marginalization), factored `mip_search="UPPER_BOUND"` system $\varphi_s$, and
`CESScope` partial $\Phi$-structures via compact per-unit factors (see
{doc}`/howto/large-systems`).

## Estimating a workload before running it

Every count above is knowable before any φ is computed.
{func}`pyphi.estimate_analysis <pyphi.cost.estimate_analysis>` walks the same enumeration machinery the analysis
would use — the active system partition scheme, the connectivity-pruned
purview sets, the mechanism partitions per (mechanism, purview) size pair —
and returns the counts as an {class}`~pyphi.cost.AnalysisEstimate`, without evaluating
anything. It does not test which purviews the
{ref}`transition probabilities rule out <complexity-dependence>`, so it can count
many more purviews than the analysis evaluates:

```{code-cell} python
import pyphi
from pyphi import examples

pyphi.estimate_analysis(examples.basic_substrate())
```

The estimate reports counts and structural weights (the state-space size is
the per-evaluation cost scale); it never predicts wall time, which is
machine- and configuration-dependent. It computes no φ. On a fully connected
substrate every count has a closed form and the estimate takes milliseconds.
On a sparsely connected one it walks the pruned purview sets, which is itself
work: the default `limit` budget returns in milliseconds with `capped=True`
(reporting lower bounds), while raising `limit` for an uncapped exact walk on a
10-unit ring takes about 5 s; see
{doc}`../howto/estimate-cost` for raising the budget. The
counterpart for grain searches is
`SearchBounds.estimate`, described in the next section.

## The cost of the grain search

The sections above cost a *single* IIT 4.0 analysis, evaluated at the micro
grain. When the units that exist for a substrate are not its smallest parts, the
analysis must instead search over grains — grouping micro units into macro units,
reading them over windows of several updates, and asking which grouping maximizes
$\varphi_s$ (Marshall et al., 2026). This search wraps a full system-$\varphi_s$
computation inside a further combinatorial sweep, so its cost is the per-candidate
cost of the previous sections multiplied by the number of candidates the sweep
visits. The theory is on the {doc}`macro-units page <macro-units>`; running and
bounding the search is covered in {doc}`../howto/grain-search`.

**The axes of the sweep.** Four combinatorial choices compound into the candidate
count.

- *Decompositions.* Partitioning the micro units into groups follows the
  set-partition growth of the earlier table (Bell numbers), with each group capped
  at `max_constituents` units.
- *Mappings.* Each group of $|V|$ constituents read over an update grain $\tau'$
  admits $2^{\,2^{\tau'|V|}} - 2$ non-constant state mappings (Marshall et al.,
  2026, in the text after Eq. 14). Counted up to complementation of the macro
  state labels, as PyPhi enumerates them, that is $2^{\,2^{\tau'|V|} - 1} - 1$,
  doubly exponential in $\tau'|V|$: a pair at grain 1
  already admits 7, three constituents 127, four constituents 32 767. This is why
  the default search enumerates only the coarse-graining and blackboxing families
  and bounds the exhaustive alternative with `exhaustive_cap`.
- *Update grains.* Each macroing level contributes its own temporal window, and the
  grains multiply down a hierarchy of depth `max_depth`; the product
  `max_update_grain ** max_depth` is the length of micro history the search then
  requires.
- *Assemblies.* Valid units combine into a candidate system only when their micro
  footprints and backgrounds are disjoint (Marshall et al., 2026, Eq. 19).

One structural fact keeps this short of the full product of the four axes. A
candidate's mapping enters neither intrinsic-unit criterion (Marshall et al.,
2026, Eqs. 16–17), so the search judges each decomposition once per update grain,
and that verdict covers all of its mapped variants at that grain. The update
grain does enter, because Eq. 17 compares a candidate only with systems whose
units have an update grain of at most its own. Building a unit on meso
constituents rather than directly on the micro units narrows the mapping axis
further, because the meso units' own mappings are already fixed (Marshall et
al., 2026, Fig. 3E).

**What one candidate costs.** Each candidate has two separate costs.
Constructing its macro transition-probability matrix depends on the number
of micro units $n$, the temporal grain $\tau$ and the mappings. One update
uses the input axes needed by the constituents. Longer histories use a
discounted transition matrix with $4^n$ entries. A unit spanning $b$ micro
units can have $2^{b\tau}$ histories per starting state.

For one update a receiver whose factors use no background inputs
needs only a predecessor check for the observed state. Its cause and
effect tables then coincide. This can avoid a sum over all $2^n$ states,
even if the receiver drives the rest of the substrate. The support
check itself can take exponential time.

On more than eleven binary sites, each one-step receiver that uses
background inputs needs only their **joint** posterior. Conditional
dependence matters. For example, observing an entire chain of XOR gates
OFF forces its two endpoints to agree. Every observed output enters
the likelihood even when it lies outside the receiver. After checking
that a predecessor exists, any likelihood component disconnected from
the retained inputs cancels. Variable elimination then sums out system
inputs and the unused background. Its cost depends on the widest
intermediate table, which can still be exponential. Receivers with the
same inputs and observation share the posterior within a construction.

Small products use integer likelihoods. Larger ones carry an exponent
per cell. Let $\delta=2^{-1074}$ be the smallest positive binary64 value.
PyPhi tests the estimate against the scaled endpoints of
$[\delta/4, 2^{-1021})$ before undoing the scale. For an entry in this
interval it can recompute the probability from the binary64 factors and
integer counts of input states. The interval includes the first normal
exponent because a series of rounded operations can move an estimate
across the normal boundary. A point intervention that copies a stored
column directly needs no second calculation.

For example, an AND of independent outputs at $5\delta$ and the stored
value of 0.1 has probability just above the midpoint between zero and
$\delta$. Rounding the product before removing the scale can erase it.

The two stored probabilities in a row can sum to one in binary64 yet
have a different sum as rational numbers. Using those two rational
weights directly can make a strict subset of an event more probable
than the event itself. For the integer calculation PyPhi first applies
the usual binary64 row normalization. It preserves the smaller branch
and obtains the larger one by exact subtraction from one. This keeps
a positive tail even if the larger branch was stored as one. The
choice is symmetric under exchanging the binary labels.

For normalized binary inputs the same rule applies to the system's
cause marginal (Eq. 4) and to the corresponding macro unit. It covers
observed likelihoods, background discounting and forward updates in
the retry. Direct microscopic readings keep the stored row even if an
unused exterior parent repeats it. When a row passes validation only
within tolerance, a direct reading can therefore differ from the
corresponding macro unit, which normalizes by the row sum. An ordinary
floating-point result can need this check even when no arithmetic
operation raised an underflow. The system calculation uses compact
parent labels and needs only a posterior on the receiver's exterior
parents. A disconnected factor cancels because the full observation
has already been checked. Nonbinary systems keep their existing
rounding rules.

Each integer table has at most 4,096 cells. Unused macro inputs stay at
length one through rounding. Wider one-step calculations can visit source
and output preimages separately and divide the retained exterior inputs
into blocks. Within each block, conditioning on extra inputs can reduce
the width of the elimination. The relative scales of the sums must be
restored before adding them. The number of slices times the largest
permitted table size, rounded down to a power of two, is initially bounded
by $2^{20}$ or the largest likelihood in that block, whichever is greater.

A product of several small likelihoods can require a larger intermediate.
A second attempt can raise this bound to the number of table entries in
the estimated floating-point elimination, up to $2^{27}$. The size limit
on each integer table stays the same. PyPhi can also keep shared inputs
temporarily, contract the separated components with individual budgets,
multiply their weights, and finally sum out those shared inputs. If
the retained inputs occupy the entire table, smaller exterior blocks
can free space for the shared inputs. PyPhi chooses the block size
on the first block. Factors can be revisited many times. The time and
the final result can still grow exponentially.

If these attempts cannot resolve a flagged posterior, the cause
calculation raises {class}`~pyphi.exceptions.IntractableCauseInversionError`.
This signals a resource limit and leaves reachability undecided.

Some mappings, including the standard black boxes, read only the last
micro frame. When this holds through the hierarchy, each update needs only
the distribution of that final state, with $2^b$ entries per starting state.
In the general case the order of the frame readings can matter.

If the direct constituents are $k < b$ units that each read one micro frame,
the parent needs only $2^{k\tau}$ histories per starting state. For example,
a temporal map of three successive majorities on five sites sees eight
histories. Expanding all the micro histories would give 32,768. Each update
still conditions on the full next micro state so that the calculation
preserves correlations across time.

The implementation carries an extra power of two through temporal
products and sums to preserve contributions smaller than one subnormal
when their sum is representable. For flagged entries, a second pass
starts at the requested output and works backward through the same
updates. Older prefixes with identical remaining truth tables share one
calculation. For each distinct continuation the algorithm sums over
successor bits using the discounted factors. It keeps the integer
weights and their common power-of-two divisor, removing common powers
of two after each step. Final-frame mappings need only one continuation
per step. If this leaves a closed two-state chain with crossing
probabilities $a,b$, its remaining updates use a geometric sum with
ratio $1-a-b$. The number of continuations of a general mapping can
still be exponential in the grain.

The 4,096-entry limit applies per integer transition table. It does
not bound the number of tables or the bit length of their entries,
which can grow with every update. A temporal transition that exceeds
the table or elimination budget raises
{class}`~pyphi.exceptions.IntractableMacroTransitionError` and leaves
reachability undecided. The initial screen uses floating-point arithmetic.
Outside the replay interval, reordering sums can change the last bits
and affect comparisons close to a tie.

By default {attr}`~pyphi.conf.infrastructure.InfrastructureConfig.cache_macro_construction`
shares the discounted transition for each footprint and apportionment.
At a fixed grain it shares mapping-independent tables of final states
or full histories, keeping the two kinds of table separate.
Sequences grouped by constituent outputs depend on the inner maps and are
computed locally. The estimate's `construction_keys_upper_bound` counts distinct
(footprint, grain) pairs. Apportionment and the size of the history tables
can change the work per pair.
Evaluating its $\varphi_s$ is a full
IIT 4.0 system analysis over the candidate's $m$ macro units, so it sweeps the same
`DIRECTED_SET_PARTITION` system cuts as the previous section, now counted in the
macro unit count $m$:

| macro units $m$ | directed set partitions |
|---|---|
| 1 | 1 |
| 2 | 3 |
| 3 | 22 |
| 4 | 150 |
| 5 | 1 061 |
| 6 | 7 896 |

The $\varphi_s$ evaluations dominate: macro-TPM construction is polynomial in the
fixed micro size $n$, while the partition sweep grows with $m$ and is paid for
every candidate.

**Measured shape.** On the four-unit substrate of Example 2 from Marshall et al.
(2026) — the coarse-graining example worked through in the
{doc}`intrinsic-units tutorial <../tutorials/macro>` — the default bounds (one
macroing level, update grain 1, the coarse-graining and blackboxing families)
evaluate about eighty candidate systems and finish in about a second, almost
all of it in the $\varphi_s$ evaluations rather than in constructing the macro
TPMs.

**Pre-flight before running.** Because the candidate count can grow quickly,
`SearchBounds.estimate` counts the systems a set of bounds would visit — walking the
search's own enumerators with lightweight stand-in units — before any macro TPM is
built or any $\varphi_s$ computed:

```{code-cell} python
import numpy as np

from pyphi.macro import SearchBounds
from pyphi.substrate import Substrate

tpm = np.array(
    [
        [0.05, 0.05],
        [0.05, 0.06],
        [0.06, 0.05],
        [0.95, 0.95],
    ]
)
substrate = Substrate(tpm, unit_labels=("A", "B"))

estimate = SearchBounds().estimate(substrate)
estimate.distinct_systems_upper_bound
```

The count is an exact worst case: it assumes every judged decomposition passes the
criteria, so the search can only do less work than reported, never more. The
first-level judgment counts are exact, since the micro units are given, but the
mapped and grained variants those judgments spawn already assume every candidate
passes, so any macroing level makes the totals a worst case — which is why
`is_exact` is `True` only at `max_depth=0`, where no judgment happens at all. The
counting walk stops if it exceeds an internal `limit`
(`truncated`), reporting lower bounds when it does. Comparing
`distinct_systems_upper_bound` against `len(result.records)` after a run shows how
much of the worst case the substrate actually forced.

## Reducing the cost

Several options change how much of the search PyPhi performs.

- **Exact reformulations** compute the same answer with less work.
- **Early exits** skip part of a search. Check which comparisons and
  diagnostics depend on the skipped candidates.
- **Approximations** trade exactness for speed and return a bound or an estimate.
- **Formalism choices** change *which* quantity is computed. Comparing
  runtimes across schemes can mean comparing different definitions.

| Option | Setting | Kind | Effect on cost |
|---|---|---|---|
| `relation_computation` | `ANALYTICAL` (default); set `CONCRETE` to enumerate | exact reformulation (yields the count and summed φ, not individual relations) | removes the $2^D$ relation enumeration; the CES then scales like its distinctions alone |
| `mechanism_partition_scheme` | `JOINT_PARTITION_ALL` (default) / `WEDGE_TRIPARTITION` / `JOINT_BIPARTITION` | formalism choice | per-(mechanism, purview) partition count Bell-weighted $> 2^{m-1}3^p > 2^{m+p-1}$; the default is nonetheless the fastest, because only it is searched from tables |
| `prune` (grain search) | `"certified"` (default); `"off"` evaluates everything | exact reformulation (identical complexes, ties, and verdicts; skipped candidates report their certified ceiling) | skips candidate partition sweeps certified below an overlapping accepted complex by the intrinsic-information requirement (2026) and/or the O(m²) single-sender effect-perturbation bound (2023 and 2026); saves most when mapped variants or weakly coupled competitors dominate the candidate set |
| {attr}`~pyphi.conf.formalism.IITConfig.shortcircuit_sia` | `True` | early exit | skips the sweep if a system has no cause or effect and can stop system and mechanism sweeps at zero clamped φ (see {ref}`tie-early-stop`) |
| `shortcircuit_distinctions` | `True` | exact early-exit | skips a distinction's remaining search for its maximally irreducible cause and effect (MICE) once one direction is found reducible; on reducible mechanisms this saves an entire purview sweep |
| `parallel` | `False` → `True` | exact | constant factor set by the number of cores |
| `mip_search` (4.0) | `"EXACT"` → `"UPPER_BOUND"` | approximation (upper bound on the minimum partition score before the cap at fixed $s^*$) | replaces exhaustive partition sweeps with sensitivity-guided local search / 2-block Dinkelbach + factored $s^*$ elimination past $2^{24}$ states; reaches 18u dense and 64–200+ sparse units |
| `scope` (4.0) | `None` → `CESScope.up_to_order(k)` | partial structure (check `ces.big_phi_is_lower_bound` for the reported state) | enumerates only connected mechanisms up to order $k$ with compact local repertoires; reaches 200–400 sparse units |
| `system_partition_scheme` (3.0) | `DIRECTED_BIPARTITION` → `…_CUT_ONE` | approximation (upper bound on Φ) | system cuts $2^n \to 2n$ |
| `assume_partitions_cannot_create_new_concepts` (3.0) | `False` → `True` | approximation (no guaranteed bound) | reuses the unpartitioned distinctions across cuts |

Measured on the same ring family (`benchmarks/complexity/options.py`):

```{figure} ../_static/complexity/options.png
:alt: Runtime versus system size for each configuration option, three panels.
:width: 100%
:class: dark-light

Median runtime versus $n$ for each option, logarithmic vertical axis. Right:
the IIT 3.0 cut-one approximation is shallower and reaches one unit further
than the full cut sweep. The left and middle panels (the IIT 4.0 mechanism
partition scheme and relation computation) predate the table searches; the
table below gives the current timings.
```

The IIT 4.0 rows below compare options on the same ring under the `iit4_2023`
preset (with analytical relations in the three scheme rows). These timings
predate the CES optimizations and the change to tie resolution measured
in the scaling table above.

| Option | Setting | Median at $n=5$ | Median at $n=6$ | Largest $n$ under a 45 s/eval budget |
|---|---|---|---|---|
| mechanism scheme | `JOINT_PARTITION_ALL` (default) | 2.9 s | 9.1 s | **7** |
| | `JOINT_BIPARTITION` | 9.2 s | 70 s | 5 |
| | `WEDGE_TRIPARTITION` | 38 s | 465 s | 5 |
| relations | `ANALYTICAL` (default) | 2.9 s | 8.8 s | **7** |
| | `CONCRETE` | 202 s | — | 4 |
| system cuts (3.0) | cut-one ($2n$) | 22 s | — | **6** |
| | full ($2^n$, default) | 56 s | — | 5 |

Reading the table, one option at a time:

- **The default mechanism partition scheme is the fastest.**
  `JOINT_PARTITION_ALL` covers the most partitions, but it is the scheme the
  table searches cover, while the other two evaluate each of their partitions
  on a partitioned system. At $n=5$ the default is 3× faster than
  `JOINT_BIPARTITION` and 13× faster than `WEDGE_TRIPARTITION`; at $n=6$ the
  factors are 8 and 51. The schemes are a formalism choice in any case: they
  minimize over different families of partitions and give different φ
  values, so a restricted scheme was never a faster route to the same answer,
  and it is no longer a faster route at all.

- **Analytical relations are what make the structure tractable.** The
  five-unit ring has 2.5 million relations. Enumerating them takes 202 s,
  against 2.9 s for the closed forms, and the six-unit ring has
  $3 \times 10^{10}$. Set `CONCRETE` only for a structure small enough to
  enumerate, when the individual relations are needed.

- **Cut-one is the most effective approximation** for IIT 3.0, ~2.6× at $n=5$, and
  it reaches $n=6$ where the full sweep does not, because it replaces the $2^n$
  system cuts with $2n$. It returns an upper bound on Φ rather than the exact
  value.

For exact IIT 4.0, then, the fastest configuration is the default one, and
neither a restricted mechanism scheme nor concrete relations extends its reach.
What extends reach is a more sparsely connected system, more cores, computing
$\varphi_s$ alone (`compute="sia"`, exact up to 18 units), or opting into
`mip_search="UPPER_BOUND"` and `CESScope` (see *Practical guidance* below).

### Stacking settings

The same measurements, read as stacks of settings:

```{figure} ../_static/complexity/combos.png
:alt: Runtime versus system size for stacked settings, two panels.
:width: 100%
:class: dark-light

Median runtime versus $n$ for stacked settings, logarithmic vertical axis.
Left, IIT 3.0 big Φ: `+ cut-one` and `cut-one + no-new-concepts` coincide
(lower pair); `default` and `+ no-new-concepts` coincide (upper pair) —
no-new-concepts adds nothing here. The right panel (IIT 4.0 CES) predates the
table searches; the table below gives the current timings.
```

Median seconds, by stack (— = not measured, past the measured size range or the
per-evaluation budget):

| Stack | $n=5$ | $n=6$ | $n=7$ |
|---|---|---|---|
| **IIT 4.0 CES** all-partitions + concrete | 202 | — | — |
| **all-partitions + analytical (the default)** | **2.9** | 8.8 | 35 |
| bipartitions + concrete | 207 | — | — |
| bipartitions + analytical | 9.3 | 70 | — |
| **IIT 3.0 big Φ** default (full cuts) | 58 | — | — |
| + no-new-concepts | 61 | — | — |
| + cut-one | 24 | 225 | — |
| cut-one + no-new-concepts | 23 | 228 | — |

**IIT 4.0 — nothing stacks on the default.** With the distinctions cheap,
the relations decide the cost: enumerating them takes nearly all of the time
under either mechanism scheme (202 s and 207 s at $n=5$), and the closed
forms remove it. Switching the mechanism scheme to bipartitions on top of
analytical relations makes the computation slower (9.3 s against 2.9 s at
$n=5$, 70 s against 8.8 s at $n=6$), as well as changing the quantity
computed.

**IIT 3.0 — cut-one is the only setting that helps here; no-new-concepts needs
a sparse system.** Cut-one gives ~2.4× at $n=5$, growing with $n$ (the full sweep's cut
count is $2^n$ against cut-one's $2n$). No-new-concepts, though, gives *nothing*
on this system — it skips re-evaluating mechanisms that do not specify a concept,
but this strongly connected ring is dense: every one of the $2^n-1$ mechanisms
specifies a distinction, so there is nothing to skip. No-new-concepts pays off
only on sparse systems with few concepts. So `cut-one + no-new-concepts` is
indistinguishable from cut-one alone here.

The IIT 3.0 settings do not change the exponential base — they lower the
constant and the polynomial factor, buying a unit or two, not a new
complexity class. The base is fixed by the formalism.

### Practical guidance

- **Provide a connectivity matrix.** Missing edges let PyPhi prove reducibility
  without computing repertoires, pruning purviews and cuts a priori.
- **For IIT 4.0, keep the default partition schemes and measures.** They are
  the ones the table searches cover. A restricted mechanism scheme is slower
  and computes a different quantity.
- **Keep `ANALYTICAL` relations** unless you need the individual relations of
  a structure small enough to enumerate. The closed forms give the relation
  count and summed φ without the $2^D$ enumeration.
- **Compute only what the question needs.** Exact `compute="sia"` reaches 18
  units (fast DP kernel up to 20); the full structure reaches 7–9 units.
- **Parallelize** (`pyphi.config.parallel = True`) and keep **repertoire caching** on
  (the default).
- **For IIT 4.0 past the exact ceiling, opt into `mip_search="UPPER_BOUND"`**
  (`with pyphi.config.override(mip_search="UPPER_BOUND"):`) to run
  sensitivity-guided local search for system $\varphi_s$ and 2-block
  Dinkelbach + greedy multi-block refinement for mechanism MIPs with up
  to 16 units per side. Up to $2^{24}$ states (~18 dense units, ~24
  sparse units) specified states $s^*$ are enumerated densely and every
  selected partition is re-evaluated exactly. For fixed $s^*$,
  `sia.partition_score` bounds the minimum normalized score before the
  intrinsic-information cap from above. The displayed $\varphi_s$ and its
  capped normalized value can move in either direction. Above
  $2^{24}$ states, sparse systems switch automatically to factored log-space
  elimination (exact top-2 max-sum on cause, best-first A\* with the exact
  $p_e(s'\mid s)\log_2|\Omega|$ optimality certificate on effect), reaching
  **64-unit `8×8` square grids and 100–200+ unit sparse rings and strips** and
  recording whether $s^*$ was certified exact on `sia.specified_state_certified`.
- **Use `CESScope` for large sparse $\Phi$-structures.** Passing
  `scope=pyphi.CESScope.up_to_order(k)` to `pyphi.analyze` or
  `System.distinctions` enumerates only connected candidate mechanisms and
  evaluates compact purview-only repertoires past NumPy's 64-axis cap.
  A scoped $\Phi$ bounds the full result for the same specified state when
  mechanism MIPs are exact, purviews are unrestricted and included readings
  keep their contributions as mechanisms are added (see
  {doc}`/howto/large-systems`).
- **For IIT 3.0, use cut-one** when an upper bound on Φ suffices; its advantage
  over the full sweep grows with $n$. No-new-concepts only helps on sparse systems.

## IIT 3.0 (historical)

IIT 3.0 has three nested levels, and the exponential base grows at each. **One
cause–effect structure** nests over mechanisms ($2^n-1$), cause and effect
purviews (up to $2^n-1$ each, connectivity-pruned), and the `JOINT_BIPARTITION`
mechanism partitions ($\approx 2^{\,m-1}\cdot 2^p$ per pair). This is
$O(n^5\,3^n)$:[^typeset] the base is $3$ because each unit is in the mechanism, the purview, or neither —
three choices per unit (allowing *both* would give $4^n$, which pruning removes),
and the $n^5$ collects the polynomial per-operation work. **One subsystem's Φ**
recomputes the whole structure for each of the $2^n$ system cuts, multiplying by
$2^n$ and taking the base to $6$: $O(n^5\,6^n)$. **The major complex** evaluates a
subsystem's Φ for every candidate subsystem; a size-$k$ subsystem costs $\sim 6^k$
and there are $\binom{n}{k}$ of them, so $\sum_k \binom{n}{k} 6^k = 7^n$ takes the
base to $7$: $O(n^5\,7^n)$.[^hw]

The measured growth follows the $3 \to 6 \to 7$ progression. After dividing out the
$n^5$ polynomial, a single cause–effect structure fits base **3.1** ($R^2=0.999$)
and one subsystem's Φ fits **4.7**, rising toward 6 at larger sizes. The major
complex (`Substrate.maximal_complex`, timed in
`benchmarks/complexity/complex_search.py`) takes 0.15 / 0.31 / 4.6 / 69 s at
$n = 2/3/4/5$ — at $n=5$ only ~1.2× the single-subsystem Φ, since the search is
dominated by its largest subsystem and the ring prunes non-strongly-connected
candidates, holding it below the $7^n$ worst case.

Two approximations lower the constant: **cut-one** evaluates only the $2n$
single-unit cuts rather than all $2^n$ (an upper bound on Φ), and
**no-new-concepts** reuses the unpartitioned distinctions across cuts (both
measured under *Reducing the cost*, above).

[^typeset]: Mayner et al. (2018) state this complexity in their *Limitations*
    section. The published PDF typesets it as $O(n\,53^n)$, with only the final
    $n$ raised. The derivation given here and the measured base of 3.1 reported
    below both give $O(n^5\,3^n)$, which is the form this page uses.

[^hw]: Hanson & Walker (2023) derive $O(13^m)$ for the major complex by counting
    "elementary distance calculations". Their analysis is erroneous because it
    treats each distance evaluation as a constant-time operation, yet a distance
    evaluation compares two distributions over the $2^p$ states of a $p$-unit
    purview and is not constant-time — the general earth mover's distance is
    $O(p\,2^{3p})$ (Mayner et al. 2018), so its cost belongs inside the sum, not
    as a unit weight. The largest purviews reach $p \approx m$, so the dominant
    evaluation alone costs $O(m\,2^{3m})$; folding this back in raises the base
    well above 13, so $O(13^m)$ understates the worst-case operation count by a
    factor that grows exponentially in $m$.

## Actual causation

The actual-causation account of a transition nests like a 3.0 cause–effect
structure: over the $2^n-1$ candidate mechanisms, the $\le 2^n-1$ candidate
purviews on each side, and the mechanism partitions (`JOINT_PARTITION_ALL`,
super-exponential per pair), with a full account recomputed for each system cut.
Each evaluation compares an actual probability against a partitioned one under the
configured α measure (pointwise mutual information, by default). The cost is
super-exponential in $n$, in the same family as the IIT 4.0 distinctions step; the
account fits a base of 2.3 after dividing out $n^5$ over the measured range.

## References

- Mayner WGP, Marshall W, Albantakis L, Findlay G, Marchman R, Tononi G (2018).
  PyPhi: A toolbox for integrated information theory. *PLOS Computational
  Biology* 14(7): e1006343.
- Albantakis L, Barbosa L, Findlay G, Grasso M, et al. (2023). Integrated
  information theory (IIT) 4.0. *PLOS Computational Biology* 19(10): e1011465.
- Marshall W, Findlay G, Albantakis L, Tononi G (2026). Intrinsic units:
  identifying a system's causal grain. *Neuroscience of Consciousness*
  2026(1): niag013.
- Zaeemzadeh A, Tononi G (2024). Upper bounds for integrated information.
  *PLOS Computational Biology* 20(8): e1012323.
- Hanson JR, Walker SI (2023). On the non-uniqueness problem in integrated
  information theory. *Neuroscience of Consciousness* 2023(1): niad014.
