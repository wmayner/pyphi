# IIT and PyPhi gotchas

The mistakes that most often lead to wrong results or wrong explanations.

## 1. States are little-endian

The state of the **first** unit changes fastest, which is the opposite of how numbers are
written. In a network of three units, the state `(1, 0, 0)` is row 1 of a state-by-unit
matrix and `(0, 0, 1)` is row 4. A matrix whose rows are in the other order gives wrong
results without an error. Write states as tuples in the order of the units, get the rows
from `pyphi.utils.all_states(n)`, and let PyPhi do the indexing. To flatten an array that
has one axis for each unit, use Fortran order.

## 2. φₛ = 0 can mean several things

φₛ = 0 means that these units don't exist as one whole in this state. A reducible system is
only one of the reasons. Look at the summary, or call `explain`:

- `null_reason` gives a structural reason, such as "not strongly connected". Every
  feed-forward network is an example.
- `cause_phi` or `effect_phi` is 0. The system is reducible: some partition makes no
  difference to its cause or to its effect.
- Both are positive, but `intrinsic_information` is 0. The system is integrated, but it has
  no alternatives to its state. **This is why every deterministic network has φₛ = 0:** it
  has only one possible next state. To get a positive value, give the units some noise.
- `pre_specificity_phi` is positive. Two states are equally good and give different
  structures, so the system doesn't specify one definite state. In some networks this
  depends on which state of a unit is called ON, an open question
  (https://github.com/wmayner/pyphi/issues/162).

Such a system can still have distinctions, relations and a large Φ.

## 3. φₛ and Φ are different quantities

- **φₛ**, system integrated information, says how much the units exist as one whole. It is
  `analysis.phi` in Python and `system_phi` in a summary.
- **Φ**, structure integrated information, is the sum of φ over all distinctions and
  relations. It is `analysis.big_phi` and `big_phi`.

A system with a small φₛ can have a large Φ, and the reverse. Always say which one you
report.

φₛ > 0 doesn't make a set of units a complex. The set with the highest φₛ is one, every set
that overlaps it is excluded, and the same rule is applied to those that remain. `analyze`
doesn't check this. `substrate.complexes(state)` does.

## 4. Small, symmetric networks have ties

If two candidates are exactly equal, comparing them doesn't decide between them. This is
common in small networks of identical units, which are what most people try first. It is
unlikely if all connections differ. IIT resolves ties as follows (Albantakis et al. 2023,
S1 Text):

- **Specified states of a system:** φₛ decides, then Φ. If the states tie in both and their
  structures differ, φₛ is 0.
- **Systems that share units and have the same φₛ:** Φ decides. If they tie in that too,
  none of them is a complex.
- **Partitions with the same normalized φₛ:** the one with the largest φₛ counts. PyPhi can
  miss such a tie if the units are equally strong and their probabilities can't be stored
  exactly, such as 0.2. φₛ is then too small, sometimes several times. To check, round the
  probabilities to multiples of 2⁻²⁰, `np.round(p * 2**20) / 2**20`, and repeat the
  analysis. If φₛ changes by more than about 10⁻⁵, the second value is the right one.
- **Causes or effects of a mechanism:** only those that agree with the state that the system
  specifies are considered, and then those that make Φ largest. What follows if several
  combinations give the same Φ but different structures is an open question. PyPhi reports
  one of them, and `reading_status` is `tied` or `indeterminate`. Φ is reliable then, but
  the purviews and relations are one choice among several. Say so.

If there are too many combinations to find the best one, PyPhi raises an
`UnresolvedCompositionError`. If a small example gives a surprising result, look for a tie
first.

## 5. Values from different versions of IIT are not comparable

PyPhi uses IIT 4.0 as of 2026 unless you say otherwise. Most papers on IIT 4.0 use the version
of 2023, whose φₛ is never smaller and can be much larger. Under IIT 3.0, `analysis.phi` and
`system_phi` are Φ as that version defined it, which is neither of the two quantities above.
To reproduce a published value, use the paper's version (`formalism="IIT_4_0_2023"` or
`"IIT_3_0"`), its units and its state. Say which version a value comes from.

## 6. Units can have more than two states

The number of states of the network is then the product of the numbers of states of its
units, not 2ⁿ. Both the earth mover's distance (IIT 3.0) and the intrinsic-difference
measures (IIT 4.0) are defined for multi-valued units. Gomez et al. (2021) found two things
that surprise people. Additional states that make no causal difference can lower Φ. And a
binary version of a network doesn't, in general, have the same cause-effect structure.

## 7. The connectivity matrix must include every real connection

The matrix tells PyPhi which connections it needn't consider, which makes an analysis
faster. A matrix with extra connections is harmless. If it leaves out a connection that the
probabilities depend on, PyPhi raises a `ValueError` that says which one. With
`validate_connectivity=False`, it averages over the missing input instead, and φ is that of
a different network. If you don't know the connections, leave the matrix out.

φₛ is the same with and without the matrix. Φ can be smaller with it if a unit of the system
goes to the same state whatever the others do, because PyPhi then leaves out purviews that
tie with the best one. φₛ of such a system is 0.

## 8. The probabilities have to come from interventions

The transition probability matrix says what each unit does when the network is *put* into each
state. A recording, such as an EEG, shows only what happened to occur, including the
influence of everything outside it. A matrix counted from a recording is therefore not a
valid input as it is. If the user seems unaware of this, tell them. `pyphi.estimate_substrate`
estimates a matrix from trials or recordings, and gives its uncertainty.

The units must also be conditionally independent: given the current state, the next state of
one unit doesn't depend on the next state of another. PyPhi rejects a matrix for which this
doesn't hold.

## 9. The network must be able to reach the state

If no state can lead to the current one, the system has no cause, and PyPhi raises a
`StateUnreachableForwardsError`. This is common in deterministic networks. If each of three
units is the XOR of the other two, for example, an odd number of units can never be ON after
a step. The states `(1, 0, 0)`, `(0, 1, 0)`, `(0, 0, 1)` and `(1, 1, 1)` can be imposed from
outside, but the network can't have got there by itself. Choose another state.

## 10. The work grows faster than exponentially

On one core, these are practical within minutes: φₛ of a system of 16 units, the complete
structure of a system of 8 units, and all complexes of a network of 12 units. IIT 3.0 takes
minutes for 5 units; its algorithm needs O(n·53ⁿ) steps (Mayner et al. (2018)). Call
`estimate_cost`, or `pyphi.estimate_analysis` in Python, before you analyze more than a
handful of units. The `analyze` tool refuses a request that is too large, unless you pass
`confirm_large=True`.

`get_iit_reference("performance")` explains what to do with larger systems. It describes a
search that gives only an approximate φₛ (`mip_search="UPPER_BOUND"`) and scopes that compute
only part of a structure. Report such values as what they are.

The number of relations grows even faster. PyPhi counts them and sums their φ without
listing them. If about a thousand distinctions overlap, the sum is too large for a
floating-point number, and `relations.sum_phi()` and `big_phi` are `inf`. Φ isn't infinite:
`relations.log2_sum_phi()`, or `log2_sum_phi_relations` in a summary, gives the logarithm.

## 11. Actual causation answers a different question

φₛ and Φ are about what a system *can* do, over all possible states. Actual causation asks
what caused what in one transition that happened. It has its own measure, α, in bits, and its
own module, `pyphi.actual`. Don't compare α with φ. The transition must be possible,
otherwise PyPhi raises a `TransitionUnreachableError`.

## 12. A result is about the model, not about consciousness

A high φₛ or Φ doesn't mean that the network is conscious. In IIT, only something physical can
be conscious, and an analysis applies to it only if the model describes what its physical
units do to each other, at the right grain. A computer that simulates a network has the
causal structure of the computer, not that of the network.
