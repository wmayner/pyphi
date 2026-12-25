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

# Read a result

{func}`pyphi.analyze` returns an {class}`~pyphi.Analysis`. This page
walks through what it prints and what each row means, then through the
system irreducibility analysis underneath it and how to interpret an unexpected value.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, (0, 1, 1), subset=(0, 1))
analysis
```

For a table with one row per system, use `analysis.to_pandas()`. Inspect
`system_phi_symbol`, `scope`, `big_phi_is_lower_bound`, `reading_status`
and `composition_certified` before comparing rows. Certification of a
reading applies to the supplied candidates. It cannot certify an
upper-bound partition search or an unrestricted result from a restricted
scope. `analysis.system_phi` names the system quantity in either version.
`analysis.structure_phi` returns `None` for IIT 3.0.

## The analysis card

- **Φ**: the structure integrated information, the sum of φ over every
  distinction and every relation. It measures how much structure the system
  specifies. It is `analysis.big_phi`. On a scoped partial structure
  ({doc}`large-systems`), check `analysis.ces.big_phi_is_lower_bound`.
  **Φ (scoped LB)** certifies a lower bound for the same specified state.
  This requires exact mechanism MIPs, unrestricted purviews and readings
  whose contributions cannot change when mechanisms are added. Otherwise
  the card shows **Φ (scoped)**. A greedy choice among tied readings can
  make even a smaller scope score higher than the full run.
- **$\varphi_s$**: the system integrated information: whether the system exists as
  one whole, and how irreducibly. It is `analysis.phi`. Zero means
  *reducible*, not "no structure": a system can have $\varphi_s = 0$ and a nonzero Φ.
- **Distinctions, $\Sigma\varphi_d$**: how many mechanisms specify an irreducible
  cause–effect state, and their total φ.
- **Relations, $\Sigma\varphi_r$**: how many congruent overlaps bind those distinctions,
  and their total φ. Under the default analytical backend these are computed
  in closed form; the individual relations are not enumerated, so they
  cannot be listed one by one. {doc}`query-relations` shows what can be asked
  of them and how to enumerate when you must.
- **Formalism**: appears only on a result computed under an earlier version
  of IIT, and gives that version (see {doc}`earlier-versions`). It is
  `analysis.formalism`.
- **The distinction table**: one row per distinction: its mechanism, $\varphi_d$,
  and its cause and effect purviews, each written in the *state* the
  distinction specifies. Large tables are truncated for readability to
  `pyphi.config.repr_max_table_rows` rows (default 50; set to `None` to print
  every row). An uppercase letter is a unit ON, lowercase is OFF,
  and a unit with more than two states carries its state as a subscript
  (`A₂`). A cause purview `a` means the mechanism specifies unit A being OFF
  in the past. In code, a distinction's specified cause state is
  `distinction.cause.specified_state.state`, and
  `distinction.cause.current_state` is the current state of the same units.
- **System**: the units and current state analyzed, the cause and effect
  states the system specifies, the minimum partition (the cut
  that makes the least difference: the system's weakest link), the system's
  intrinsic information ii(s), and, when the intrinsic-information
  requirement set $\varphi_s$, which term and direction did so. The next section
  explains these.

## The system irreducibility analysis

```{code-cell} python
sia = analysis.sia
sia
```

- **Normalized $\varphi_s$**: $\varphi_s$ divided by the number of connections
  the minimum partition severs. The minimum partition itself is chosen on a
  different value: for each partition, $\min(\varphi_c, \varphi_e)$ divided by
  the number of connections that partition severs. The intrinsic information
  ii(s) enters only after that choice, so when the intrinsic-information
  requirement sets $\varphi_s$, the value shown here is smaller than the one
  the partition was chosen on.
- **Specified state** (cause and effect): the past and future states the
  system specifies with maximal intrinsic specification.
- **Intrinsic specification**: how selectively and informatively the
  specified state is picked out (`sia.intrinsic_specification`).
- **Intrinsic differentiation**: the surprisal of the specified state: how
  much of a repertoire of alternatives the system provides itself. Zero for
  a deterministic transition.
- **MIP**: the partition, written as its parts followed by the connections
  it severs (the grid shows the same connections); "Tied MIPs" counts
  other partitions tied with it. When a tie keeps the same partition and
  differs only in a specified state, the card counts it under "Tied
  specified states" instead. When computed under `mip_search="UPPER_BOUND"`,
  the card also shows a **Search** row noting the heuristic upper-bound MIP
  search and whether factored specified-state search was certified exact
  (`sia.specified_state_certified`), and `partition_margin` is `None`.

$\varphi_s$ is the smallest of three terms: the cause-side integration
$\varphi_c$, the effect-side integration $\varphi_e$, and the intrinsic
information ii(s), itself the smaller of specification and
differentiation over both directions (see
{doc}`../theory/intrinsic-information`). `sia.explain()` says which term
won:

```{code-cell} python
for finding in sia.explain().findings:
    print(finding.kind, "=", finding.value)
```

Here the effect-side differentiation is the smallest term, so it is $\varphi_s$.
The `runner_up` and `gap` findings compare the minimum partition with the
next-best partition using the normalized value that decided the choice,
before ii(s) enters. `gap` is how much larger the runner-up's value is.
After excluding the winner and its peers at the configured precision,
PyPhi groups the remaining scores that tie with the smallest remaining
score. The partition with the smallest canonical key wins this tie.
Its gap can exceed the margin to the nearest other partition.

## When φₛ is zero

There are two different reasons, and the findings above tell them apart.

**Ordinary reducibility.** One side's integration is already zero: some
partition of the system makes no difference to its cause or effect
repertoire. Then `binding_direction` gives that side and there is no
`requirement_binding` finding.

**The intrinsic-information requirement.** Both $\varphi_c$ and $\varphi_e$ are positive,
but the system provides itself no repertoire of alternatives (a
deterministic transition has zero differentiation), so ii(s) is zero and
with it $\varphi_s$. Then a `requirement_binding` finding gives the term
(`differentiation` or `specification`) and the direction, and the result card
adds a "Why φ_s = 0" row reading "no repertoire of alternatives".

```{code-cell} python
basic = pyphi.analyze(pyphi.examples.basic_substrate(), (1, 1, 0), compute="sia")
print(float(basic.cause.phi), float(basic.effect.phi), basic.intrinsic_information)
[f.value for f in basic.explain().findings if f.kind == "requirement_binding"]
```

## Where to go next

- {doc}`../theory/overview` for what these quantities are in the theory.
- {doc}`tie-breaking` for the selection margins and what an "effectively
  tied" result means.
- {doc}`sweep` to compute the same quantities over every state at once.
