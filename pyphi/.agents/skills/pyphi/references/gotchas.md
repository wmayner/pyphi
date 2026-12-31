# IIT and PyPhi gotchas

Common pitfalls that lead to incorrect results or misleading interpretations.

## 1. States are little-endian

The state of the **first** unit changes fastest, opposite to standard binary numeral notation. In
a three-unit network, the state `(1, 0, 0)` is row 1 of a state-by-unit matrix and `(0, 0, 1)` is
row 4. A matrix whose rows are in big-endian order silently produces wrong results without raising
an error. Represent states as tuples in unit order, generate rows with
`pyphi.utils.all_states(n)`, and let PyPhi handle indexing. To flatten an array with one axis per
unit, use Fortran order.

## 2. φₛ = 0 can mean several things

φₛ = 0 means that these units do not exist as one whole in this state. Reducibility is only one
possible cause. Print `analysis.explain()`, or inspect these attributes of `analysis.sia`:

- `reasons` lists a structural reason, such as "not strongly connected" (as in every feed-forward
  network).
- `cause.phi` or `effect.phi` is 0. The system is reducible: some partition leaves its cause or
  effect unchanged.
- Both are positive, but `intrinsic_information` is 0. The system is integrated, yet it has no
  alternatives to its specified state. **This is why every deterministic network has φₛ = 0 in the
  2026 version of IIT 4.0:** each state has only one possible next state. To obtain a positive
  value, add noise to the units. The 2023 version does not include this requirement.
- `pre_specificity_phi` is positive. Two candidate states tie and yield non-isomorphic structures,
  so the system fails to specify a single definite state.

Such a system can still have distinctions, relations, and a large Φ.

## 3. φₛ and Φ are different quantities

- **φₛ** (system integrated information) measures the extent to which the units exist as one
  whole (`analysis.phi`).
- **Φ** (structure integrated information) is the sum of φ over all distinctions and relations
  (`analysis.big_phi`).

A system with a small φₛ can have a large Φ, and vice versa. Always specify which quantity is
being reported.

Having φₛ > 0 does not make a set of units a complex. The set with the highest φₛ forms a
complex, every overlapping set is excluded, and the same rule is applied recursively to the
remaining sets. `analyze` does not check for exclusion; `substrate.complexes(state)` does.

## 4. Small, symmetric networks have ties

When two candidates have equal values, direct comparison cannot distinguish them. Ties are common
in small networks of identical units (often the first examples users test) and rare when
connections differ. IIT resolves ties as follows (Albantakis et al. 2023, S1 Text):

- **Specified states of a system:** φₛ breaks the tie first, then Φ. If states tie in both and
  their structures differ by more than a relabeling of units and states, φₛ is set to 0. If φₛ is
  0 for all tied states regardless, the structure is taken from a state maximizing Φ. `explain`
  lists such ties under `System state`.
- **Overlapping systems with equal φₛ:** Φ breaks the tie. If they also tie in Φ, none of them is
  a complex. `substrate.complexes(state).ties` records these ties.
- **Partitions with equal normalized φₛ:** the partition with the largest unnormalized φₛ is
  selected. Values are treated as equal when their difference falls within numerical rounding
  tolerance.
- **Causes or effects of a mechanism:** only candidates congruent with the system's specified
  state are considered, and among those, combinations maximizing Φ are selected. What happens when
  multiple combinations achieve the same maximum Φ with different structures remains an open
  question. PyPhi reports one representative, and `reading_status` is `tied` or `indeterminate`.
  In this case, Φ is reliable, while the specific purviews and relations represent one choice
  among several; note this when reporting results.

If too many tied combinations exist to evaluate exhaustively, PyPhi raises an
`UnresolvedCompositionError`. When a small example produces an unexpected result, check for ties
first.

## 5. Values from different versions of IIT are not comparable

PyPhi defaults to IIT 4.0 (2026) unless configured otherwise. Most published IIT 4.0 papers use
the 2023 version, whose φₛ is never smaller and can be substantially larger. Under IIT 3.0,
`analysis.phi` and `system_phi` correspond to IIT 3.0 Φ, which differs from both IIT 4.0
quantities. To reproduce a published value, match the paper's formalism (`formalism="IIT_4_0_2023"`
or `"IIT_3_0"`), units, and state, and state which version produced the result.

## 6. Units can have more than two states

For multi-state units, the total number of network states is the product of each unit's alphabet
size rather than 2ⁿ. Both the earth mover's distance (IIT 3.0) and the intrinsic-difference
measures (IIT 4.0) are defined for multi-valued units. Gomez et al. (2021) demonstrated two
counterintuitive properties: additional states that make no causal difference can lower Φ, and
binarizing a network does not, in general, preserve its cause-effect structure.

## 7. The connectivity matrix must include every real connection

The connectivity matrix is optional. PyPhi infers connections directly from the transition
probabilities, so results are identical without it. A matrix with extra connections is harmless.
If it omits a connection on which the probabilities depend, PyPhi raises a `ValueError` naming
the missing connection. With `validate_connectivity=False`, PyPhi instead marginalizes over the
missing input, yielding the φ of a different network.

## 8. Transition probabilities must come from interventions

The transition probability matrix specifies how each unit behaves when the network is *set* into
each state. An observational recording, such as an EEG, shows only what happened to occur,
confounded by unrecorded influences. A matrix counted directly from a recording is therefore not a
valid input without modification. If the user appears unaware of this, point it out.
`pyphi.estimate_substrate` estimates a matrix from interventional trials or recordings and
quantifies its uncertainty.

Units must also be conditionally independent: given the current state, the next state of one unit
does not depend on the simultaneous next state of another. PyPhi rejects any matrix that violates
conditional independence.

## 9. The analyzed state must be reachable

If no prior state can transition to the current state, the system has no cause and PyPhi raises a
`StateUnreachableForwardsError`. This occurs frequently in deterministic networks. For example, if
each of three units computes the XOR of the other two, an odd number of units can never be ON
after one step. The states `(1, 0, 0)`, `(0, 1, 0)`, `(0, 0, 1)`, and `(1, 1, 1)` can be imposed
externally, but the network cannot reach them on its own. Select a reachable state.

## 10. Computational cost grows superexponentially

On a single core, the following complete within minutes: φₛ of an 18-unit system, the complete
structure of an 8-unit system, and all complexes of a 12-unit network. IIT 3.0 takes minutes for 5
units; its algorithm requires O(n·53ⁿ) steps (Mayner et al. (2018)). Call
`pyphi.estimate_analysis` before analyzing more than a handful of units, and confirm with the user
before starting any run taking more than a few minutes. `pyphi.analyze` runs unconditionally
without prompting.

`references/performance.md` covers options for larger systems, including an approximate φₛ search
(`mip_search="UPPER_BOUND"`) and scopes that compute partial structures. Always report approximate
or partial results explicitly as such.

The number of relations grows even faster. PyPhi counts relations and sums their φ analytically
without enumerating them. When roughly a thousand distinctions overlap, the sum overflows
floating-point precision, making `relations.sum_phi()` and `big_phi` equal to `inf`. Φ is not
infinite: `relations.log2_sum_phi()` returns its base-2 logarithm.

## 11. Actual causation answers a different question

φₛ and Φ characterize what a system *can* do across all possible states. Actual causation asks
what caused what in a single realized transition. It uses its own measure, α (in bits), and its
own module, `pyphi.actual`. Do not compare α with φ. The transition must have nonzero probability;
otherwise PyPhi raises a `TransitionUnreachableError`.

## 12. A result is about the model, not about consciousness

A high φₛ or Φ does not imply that a simulated network is conscious. In IIT, only a physical
system can be conscious, and an analysis applies to a physical substrate only if the model
faithfully captures the causal interactions of its physical units at the appropriate grain. A
computer simulating a network possesses the causal structure of the computer hardware, not that of
the simulated network.
