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

# Search across grains

A substrate's cause-effect power need not be maximal at the grain of its
smallest parts. The intrinsic-units search asks which units — at which spatial
grouping and over which temporal window — are the ones that actually exist for
a substrate in a given state. The search is combinatorial: it builds candidate
macro units, assembles them into candidate systems, and compares those systems
in an exclusion cascade. Because the number of candidates grows quickly, the
first step of any real analysis is to pre-flight its cost. For the theory
behind macro units and grains, see
{doc}`../theory/macro-units`; for a guided walkthrough, see the
{doc}`intrinsic-units tutorial <../tutorials/macro>`.

The examples reproduce values from Marshall et al. (2026), which were computed
before the system's intrinsic information became part of the definition of
$\varphi_s$, so this page pins the version of IIT that paper used (see
{doc}`earlier-versions`).

The search is defined for IIT 4.0 with the background outside each candidate
system causally marginalized, the default value of
`config.formalism.iit.background_conditioning`. The macro cause TPM weights the
micro background before the update window by its posterior (Marshall et al.
2026, Eq. 34), and the paper defines no version of it that conditions the
background on its current state. The search, and
{meth}`MacroSystem.from_micro <pyphi.macro.system.MacroSystem.from_micro>`, raise
`ValueError` under the IIT 3.0 preset or under
`background_conditioning="CONDITION_CURRENT_STATE"`.

```{code-cell} python
import numpy as np

import pyphi
from pyphi import config
from pyphi.conf import presets
from pyphi.macro.search import SearchBounds
from pyphi.substrate import Substrate

pyphi.config.progress_bars = False

# Reproduce the paper's values under the version of IIT it used.
config.iit = presets.iit4_2023["iit"]
```

The demos use a two-unit substrate. Each unit is nearly silent on its own and
strongly ON only when both are already ON. The rows are the little-endian
states `00, 10, 01, 11`; the columns give each unit's probability of being ON
at the next update:

```{code-cell} python
tpm = np.array(
    [
        [0.05, 0.05],
        [0.05, 0.06],
        [0.06, 0.05],
        [0.95, 0.95],
    ]
)
substrate = Substrate(tpm, unit_labels=("A", "B"))
```

## Pre-flight the cost

{meth}`SearchBounds.estimate <pyphi.macro.search.SearchBounds.estimate>`
counts the candidate systems a set of bounds would visit, without constructing
a single macro TPM or computing any φₛ. Run it before the search itself:

```{code-cell} python
bounds = SearchBounds()
estimate = bounds.estimate(substrate)
estimate.distinct_systems_upper_bound
```

The number of distinct candidate systems is the count to compare against the
search's own record of what it evaluated. Three flags qualify it:

- `is_exact` is `True` only when the enumeration is not an upper bound but the
  exact number of candidates. That happens only at `max_depth=0`, where no
  macro grains are built and the count is a plain enumeration. With any macro
  levels the count is a worst case, so `is_exact` is `False`.
- `truncated` is `True` if the counting itself hit its internal `limit` and
  stopped early, in which case the reported counts are lower bounds of the true
  bound.
- `partitions_capped` is `True` if some candidate has more macro units than the
  partition-count cap, so the partition-sweep total covers only the counted
  candidates.

```{code-cell} python
estimate.is_exact, estimate.truncated, estimate.partitions_capped
```

Every count is a worst case that assumes each candidate decomposition passes
the intrinsic-unit criteria. The search can only do less work than the
estimate, never more.

## Run the search

Pass `grains=True` to {func}`pyphi.analyze <pyphi.analyze>` to run the search
with the default bounds:

```{code-cell} python
result = pyphi.analyze(substrate, (0, 0), grains=True)
round(result.maximal_complex.phi, 6)
```

`grains=True` is shorthand for `grains=SearchBounds()`. To control the search,
pass a configured `SearchBounds` instead of `True`. The underlying driver is
{func}`pyphi.macro.complexes <pyphi.macro.search.complexes>`, which
`analyze` calls with the substrate, state, and bounds; call it directly when
you want the driver without the rest of the `analyze` interface.

## Supply a micro history for temporal grains

A macro unit at update grain τ reads its constituents over τ micro updates, so
its state is defined by a window of past states, not a single one. As soon as
the bounds admit any grain above 1, the search needs a micro history rather
than a bare state. Passing a bare state raises:

```{code-cell} python
try:
    pyphi.analyze(substrate, (0, 0), grains=SearchBounds(max_update_grain=2))
except ValueError as error:
    print(error)
```

Supply the history as a sequence of universe states, oldest first. Its
required length is `max_update_grain ** max_depth` — here `2 ** 1 == 2`:

```{code-cell} python
temporal = pyphi.analyze(
    substrate, [(0, 0), (0, 0)], grains=SearchBounds(max_update_grain=2)
)
len(temporal.complexes)
```

## Read the result

{func}`pyphi.analyze <pyphi.analyze>` with `grains` returns a
`ComplexesResult`. Its `complexes` are the winners of the exclusion cascade,
each a `Complex` with its micro footprint (`unit_indices`), its φₛ, and its
macro units. Iterate them to see which units won and at which grain (each
unit's `update_grain` is its temporal window):

```{code-cell} python
for complex_ in result.complexes:
    grains = tuple(unit.update_grain for unit in complex_.macro_units)
    print(complex_.unit_indices, round(complex_.phi, 6), grains)
```

Every winner reports its `exclusion_margin` — how far it finished ahead of the
best rival it beat, in φₛ — and whether that margin is small enough to
count as an effective tie at the configured precision:

```{code-cell} python
winner = result.maximal_complex
round(winner.exclusion_margin, 6), winner.effectively_tied
```

Each winner also records the candidates it excluded, in `excluded` (including
any gated candidates with `gated=True` and `phi=None`, whose partition sweep
was skipped because a certified upper bound already fell below the winner).
Here the winner is a coarse-graining of both units, and its strongest
evaluated rival is a *blackboxing* of the same two units:

```{code-cell} python
evaluated = [c for c in winner.excluded if not c.gated]
rival = max(evaluated, key=lambda candidate: candidate.phi)
rival.unit_indices, round(rival.phi, 6)
```

In a condensation with several complexes, `excluded` can also hold candidates
whose own φₛ is *higher* than the complex they appear under, kept out not by
that complex but by a different one that overlapped their footprint. There is a
single complex here, so that does not arise. Exclusion is recursive: an excluded
candidate cannot in turn exclude anything. For how the cascade resolves
overlapping candidates, see the
{doc}`recursive-exclusion tutorial <../tutorials/recursive-exclusion>`.

If a candidate's state is unreachable, the search drops that candidate
and emits one `PyPhiWarning` at the end of the search. The warning counts
distinct dropped candidates by their longest micro grain. For example, if
the first state in a two-step history has no possible predecessor, all
two-step candidates can drop out even when the observed transition is
valid. Check the warning before comparing temporal grains.

`records` includes the remaining candidates, even those for which the search
skipped the partition sweep. Because a system's φₛ is
bounded by certified upper bounds — the single-sender effect-perturbation chord
bound (under both IIT 4.0 2023 and 2026) and, under IIT 4.0 (2026), the
system's intrinsic information — the search may skip some candidates' partition
sweeps; those records carry `gated=True` and an upper bound (`ii_ceiling`) in
place of an exact φₛ (pass `prune="off"` to evaluate every candidate). Here the
lengths match: the worst case of eight candidate systems was reached exactly.

```{code-cell} python
len(result.records), estimate.distinct_systems_upper_bound
```

`ties` holds cliques of overlapping candidates that stayed tied even through Φ
escalation and so failed exclusion — none of them is a complex. It is empty
here:

```{code-cell} python
result.ties
```

## Parallelize

The search evaluates candidate systems independently, so it parallelizes over
them. Pass `parallel=True` to `analyze` and the candidate systems are
evaluated across worker processes:

```python
result = pyphi.analyze(substrate, (0, 0), grains=True, parallel=True)
```

To tune that level, such as its chunk size, set the
`parallel_macro_system_evaluation` option with `pyphi.config.override`. For
the parallel backend and its options, see {doc}`parallel`.

## Bound the search

`SearchBounds` exposes the parameters that set the size of the search space.
Each tightens one axis of the combinatorial cost:

| Bound | Limits | Cost it controls |
| --- | --- | --- |
| `max_constituents` | units per candidate macro unit | how large a group may be coarse-grained or blackboxed |
| `max_update_grain` | largest temporal grain τ per level | the temporal window, and the required micro-history length |
| `max_depth` | macro levels above the micro grain | how far the hierarchy is built; `0` disables macroing |
| `mappings` | `"FAMILIES"` or `"EXHAUSTIVE"` | which candidate state mappings are enumerated per unit shape |
| `exhaustive_cap` | sequence-state count allowed under `"EXHAUSTIVE"` | guards the doubly-exponential mapping count |
| `apportionment` / `max_background` | assigning background micro units to derived candidates | extra candidates per derived unit when enumerating |

For how these axes combine into the overall cost, and how to read a pre-flight
estimate against it, see {doc}`../theory/computational-complexity`.
