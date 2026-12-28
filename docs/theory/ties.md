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

# Ties

An IIT analysis makes a sequence of discrete choices. A system specifies *one*
cause state and *one* effect state. Its minimum partition (MIP) is the *one*
that makes the least difference relative to its **capacity** — the total bits
of connections it severs (for binary units, the number of severed connections,
not the number of parts). Each mechanism within the system specifies *one*
cause and *one* effect (its **reading**, consisting of a purview and a
specified state). And recursive exclusion selects non-overlapping complexes
from the candidate subsets of a substrate. Every choice maximizes or minimizes
a numerical quantity; when two candidates score equally, that comparison alone
does not decide between them.

Ties arise from symmetries in a substrate's wiring or input–output functions.
They are common in small, symmetric, or deterministic toy models and unlikely
in larger systems with graded weights and noise
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465),
[S1 Text](https://doi.org/10.1371/journal.pcbi.1011465.s001), p. 2). IIT still
needs principled rules for them: without rules, $\Phi$ could depend on
arbitrary tie-breakers, an objection raised against IIT 3.0
([Moon, 2019](https://doi.org/10.3390/e21040405);
[Hanson & Walker, 2023](https://doi.org/10.1093/nc/niad014)). At the same time,
Albantakis et al. (2023, Discussion, p. 40) note that "the resolution of ties
given symmetries in the TPMs of specific systems" remains open to further
evaluation.

This page explains the IIT 4.0 tie rules and how PyPhi implements them. For
checking whether a tie affects your result and what to report, see
{doc}`../howto/tie-breaking`.

```{code-cell} python
import itertools

import numpy as np
import pyphi

pyphi.config.progress_bars = False
```

## How IIT 4.0 resolves ties

IIT's principle of maximal existence states that "when it comes to a
requirement for existence, what exists is what exists the most"
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465), Box 2).
When candidates tie at one step of the algorithm, they are therefore compared
at the next postulate in order, and the largest value wins
([S1 Text](https://doi.org/10.1371/journal.pcbi.1011465.s001); the partition
rule appears in the main text after Eq. 23).

| What ties | Compared next | If that ties too |
| --- | --- | --- |
| **System cause or effect states** | $\varphi_s$, then $\Phi$[^main-vs-s1] | The system does not comply with the information postulate and does not qualify as a complex — unless the tied cause–effect structures (`ces`) are identical from the intrinsic perspective (an *extrinsic* tie). |
| **Overlapping candidate systems** | $\Phi$ | None of the tied systems qualifies as a complex (there is **no** extrinsic-identity exception); recursive exclusion continues to lower-$\varphi_s$ candidates. |
| **Mechanism causes or effects (readings)** | Congruence with the system's specified state, then joint $\Phi$ across all distinctions | {ref}`Open in the theory <mechanism-ties>`. $\Phi$ is unique, while individual purviews and relations can differ. |
| **System partitions with equal normalized $\varphi_s$** | Largest unnormalized $\varphi_s$ (after Eq. 23); at clamped zero, smallest signed normalized $\varphi_s$ | All survivors share the same $\varphi_s$. PyPhi picks one representative in the system's canonical frame (independent of unit numbering, up to exact automorphisms). |
| **Mechanism partitions with equal normalized $\varphi$** | No separate rule is given in the paper; PyPhi applies the same rule as for system partitions (largest unnormalized $\varphi$) | All survivors share the same $\varphi$ and are retained for ties unless `PARTITION_LEX` is configured. |

[^main-vs-s1]: S1 Text (pp. 2–3) resolves tied system states by $\varphi_s$ and then $\Phi$. The main text after Eq. 20 states an earlier shorthand ("maximizes $\varphi_{c/e}$"). PyPhi follows S1 Text, using $\varphi_s$ (including the intrinsic-information requirement under IIT 4.0 (2026); [Mayner, Marshall & Tononi, 2026](https://doi.org/10.3390/e28040410), Eq. 23) and then $\Phi$.

## System-state ties: resolved, extrinsic, and nonunique

### Resolved by $\Phi$ (`"resolved"`)

Take three units, each ON when exactly one of the other two was ON, with 15%
noise. In state `(0, 0, 0)`, both `(0, 0, 0)` and `(1, 1, 1)` are equally good
causes and yield the same positive $\varphi_s$, but their cause–effect
structures (`ces`) have different $\Phi$:

```{code-cell} python
p_on = np.zeros((2, 2, 2, 3))
for a, b, c in itertools.product((0, 1), repeat=3):
    inputs_on = (b + c, a + c, a + b)
    p_on[a, b, c] = [0.85 if count == 1 else 0.15 for count in inputs_on]

cm = np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)
xor3 = pyphi.Substrate(p_on, cm=cm, unit_labels=("A", "B", "C"))
sia = pyphi.analyze(xor3, (0, 0, 0), compute="sia")
system = pyphi.System(xor3, (0, 0, 0))

for tied in sia.ties:
    structure = system.ces(sia=tied)
    print(
        "cause", tied.system_state.cause.state,
        " φₛ =", round(float(tied.phi), 4),
        " Φ =", round(float(structure.big_phi), 4),
    )

sia.state_tie.status, sia.system_state.cause.state
```

Because `(0, 0, 0)` attains the strictly larger $\Phi$, Composition resolves
the tie: `sia.state_tie.status` is `"resolved"`.

### Intrinsically identical mirror images (`"extrinsic"`)

In a symmetric network, two tied system states can give the same $\varphi_s$
and the same $\Phi$ because their cause–effect structures are mirror images of
one another. S1 Text (p. 3) exempts this case: when the tied structures are
"actually identical from the intrinsic perspective", the tie is *extrinsic* and
not a violation of the information postulate.

Take two units that are each ON when their previous states differed (noisy
XOR, 10% noise). In state `(1, 1)`, the two tied cause states `(1, 0)` and
`(0, 1)` produce mirror-image structures with identical $\varphi_s$ and $\Phi$:

```{code-cell} python
xor2_tpm = np.array([[0.1, 0.1], [0.9, 0.9], [0.9, 0.9], [0.1, 0.1]])
xor2 = pyphi.Substrate(xor2_tpm, unit_labels=("A", "B"))
mirror = pyphi.analyze(xor2, (1, 1))

print("φₛ =", round(float(mirror.phi), 4), " Φ =", round(float(mirror.big_phi), 4))
print("status:", mirror.sia.state_tie.status)
print("maximizers:", mirror.sia.state_tie.maximizers)
print("selected:", mirror.sia.state_tie.selected)
```

Here `sia.state_tie.status` is `"extrinsic"`, the system qualifies with
positive $\varphi_s$, and PyPhi selects a canonical representative state pair
(`sia.state_tie.selected`).

When checking whether two cause–effect structures are intrinsically identical
({func}`~pyphi.automorphism.are_structures_isomorphic`), PyPhi allows any
bijection of the unit indices **together with** consistent per-unit bijections
of each unit's state alphabet (applied uniformly across the unit's current
state, mechanism states, and specified cause and effect states). Because the
same per-unit bijection applies across time steps, temporal state identity
(such as whether a unit's specified cause state equals its current or effect
state) and every relation overlap are strictly preserved, while merely renaming
a unit's state labels (`0 ↔ 1`) never turns an extrinsic tie into a
disqualification.

(specificity-zero)=
### Genuinely distinct tied structures (`"nonunique"`)

Two tied system states can also reach the same $\varphi_s > 0$ and the same
$\Phi$ with genuinely non-isomorphic structures. In this three-unit network,
all units are ON:

```{code-cell} python
def probability_on(a, b, c):
    usually_on = (b == c, c or not a, a or not b)
    return [0.75 if on else 0.25 for on in usually_on]


p_on = np.array([probability_on(*state) for state in pyphi.utils.all_states(3)])
unresolved = pyphi.analyze(pyphi.Substrate(p_on), (1, 1, 1), compute="sia")

print("reason:", unresolved.reasons[0].name)
print("status:", unresolved.state_tie.status)
print("pre_specificity_phi:", round(unresolved.pre_specificity_phi, 4))
print("reported φₛ:", float(unresolved.phi))
```

Both `(0, 0, 0)` and `(1, 1, 1)` tie on $\varphi_s \approx 0.1480$ and
$\Phi \approx 0.1578$. Under `(0, 0, 0)`, unit C's single distinction has both
its cause and its effect on unit B; under `(1, 1, 1)`, its cause is on unit A
while its effect is on unit B. No relabeling of units or states maps one
structure onto the other.

S1 Text (p. 3) states that such a system "does not qualify as a complex".
Setting $\varphi_s = 0$ with reason `NONUNIQUE_SYSTEM_STATE` is **PyPhi's
convention** for representing that disqualification; the common tied value
before disqualification is preserved on `sia.pre_specificity_phi`.

### Tied states when $\varphi_s = 0$ (`"inapplicable"`)

When every tied specified state already has $\varphi_s = 0$ (for example, in
any reducible or deterministic system under IIT 4.0 (2026)), the system does
not exist as a complex under any of them, so Composition does not adjudicate.
`sia.state_tie.status` is `"inapplicable"`, PyPhi selects a unit-order-invariant
diagnostic state via {func}`~pyphi.automorphism.canonical_state_pair`, and any
$\Phi$ subsequently computed for that reducible system is diagnostic and
conditional on that representative state (flagged on the result card and in
`explain()`).

## Overlapping systems: no extrinsic-identity exception

When overlapping candidate subsets of a substrate tie for the highest $\varphi_s$,
exclusion escalates to $\Phi$. If overlapping candidates still tie in $\Phi$,
**none** of them qualifies as a complex — even when they are symmetric mirror
images of one another (S1 Text, p. 2, gives no extrinsic-identity exception for
exclusion). Recursive exclusion drops the failed clique and continues to
lower-$\varphi_s$ candidates.

Take three symmetric units that are each ON if at least one other unit was ON
(10% noise). {meth}`~pyphi.substrate.Substrate.complexes` returns a
{class}`~pyphi.models.complex.Complexes` tuple whose `.ties` attribute records
every dropped clique, even when no complexes remain:

```{code-cell} python
or3_tpm = np.array(
    [
        [
            0.9 if (b or c) else 0.1,
            0.9 if (a or c) else 0.1,
            0.9 if (a or b) else 0.1,
        ]
        for a, b, c in pyphi.utils.all_states(3)
    ]
)
or3 = pyphi.Substrate(or3_tpm, unit_labels=("A", "B", "C"))

for state in ((1, 0, 0), (0, 0, 0)):
    found = or3.complexes(state, parallel=False)
    print(
        state,
        "complexes:", [(c.unit_indices, round(float(c.phi), 4)) for c in found],
        "dropped cliques:", [[(e.unit_indices, round(float(e.phi), 4)) for e in cl] for cl in found.ties],
    )
```

In state `(1, 0, 0)`, `{A, B}` and `{A, C}` tie at $\varphi_s \approx 0.2706$
and equal $\Phi$, leaving no complexes (`len(found) == 0`) with the dropped
clique on `found.ties`. In state `(0, 0, 0)`, all three pairs tie at
$\varphi_s \approx 0.3040$ and fail exclusion, so the lower-$\varphi_s$ whole
substrate `{A, B, C}` ($\varphi_s \approx 0.0601$) is accepted while the
dropped three-pair clique is recorded on `found.ties`.

(mechanism-ties)=
## An open question about mechanisms

When a mechanism has several equally irreducible causes or effects, readings
incongruent with the system's specified cause–effect state are discarded first.
Among the congruent readings that remain, IIT selects the combination across
all distinctions that maximizes the structure integrated information $\Phi$
(S1 Text, p. 3). Because relations exist only where distinctions' purviews
overlap in matching states, the choices for different mechanisms interact and
must be solved jointly.

S1 Text does not settle what follows when several combinations reach the same
maximal $\Phi$ yet produce structurally different cause–effect structures.
PyPhi retains the maximal $\Phi$, displays one deterministic representative,
and records what is known on `ces.reading_status`:

| `ces.reading_status` | Meaning |
| --- | --- |
| `"unique"` | Exactly one combination of congruent mechanism readings attains the maximal $\Phi$ (whether or not individual mechanisms had ties before Composition resolved them). |
| `"tied"` | Multiple combinations attain the maximal $\Phi$ and PyPhi found no structural witness separating them (their intrinsic identity remains open). |
| `"indeterminate"` | Multiple combinations attain the maximal $\Phi$ and PyPhi proved that at least two produce structurally different cause–effect structures (`ces.distinctions.composition.distinct_witness`). |
| `"unknown"` | The bounded exact solver certified that the selected combination attains the maximal $\Phi$, without proving whether other combinations tie it. |
| `"uncertified"` | A greedy fallback ran (only when `allow_greedy_composition=True`); $\Phi$ itself may fall short of the maximum. |

## What counts as equal

Floating-point calculations carry rounding error, so PyPhi separates three
regimes of numerical comparison:

1. **Exact zero versus positive.** A value of zero never ties a positive value,
   however small: zero versus positive is the boundary between reducible and
   irreducible.
2. **States, purviews, $\Phi$, and overlapping systems.** Positive values are
   compared up to `config.numerics.precision` decimal places (13 by default;
   {func}`pyphi.numerics.eq`).
3. **IIT 4.0 partitions (fixed-state MIPs).** Close partition candidates are
   refined from the stored transition probabilities in rational arithmetic and
   enclosed logarithms so intermediate calculation roundoff never flips a cut.
   Because binary64 inputs themselves store decimal probabilities (such as
   `0.3` versus `1 - 0.7`) with ~1-ULP representation error, PyPhi treats
   nonzero same-sign partition scores within a fixed storage-noise band of
   $\max\bigl(10^{-14}|m|,\; \min(5\times 10^{-16}\,s,\; 10^{-6}|m|)\bigr)$
   of the minimum $m$ (where $s$ is the selectivity) as tied — independent of
   `config.numerics.precision` — while keeping exact zero strictly separate
   from every nonzero loss.

A near-tie that stays outside the tie band can still matter if your transition
probabilities are uncertain. {doc}`../howto/tie-breaking` explains how to check
ties, margins, and sensitivity on your own results.
