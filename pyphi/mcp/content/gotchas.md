# IIT and PyPhi gotchas

The subtleties that most often lead to wrong results or wrong interpretations.

## 1. States are little-endian

PyPhi orders states so the **first unit is the least-significant bit** — the
opposite of ordinary positional notation. In a 3-unit system, state `(0, 0, 1)`
(only the third unit on) is row index 4 of a state-by-unit TPM, and `(1, 0, 0)`
(only the first unit on) is row index 1. "The first unit varies fastest." When
flattening a repertoire array to one dimension, use Fortran (column-major)
order. This is the most common source of indexing mistakes. Always pass and
read states as tuples in unit order, e.g. `(1, 1, 0)`, and let PyPhi handle the
indexing.

## 2. φₛ = 0 means the system does not exist as one whole, not "no structure"

A zero value of φₛ means the system does not exist as one integrated whole.
There are two ways to reach it. Either the system is **reducible**: some
partition makes no difference. Or the system provides itself no repertoire of
alternatives (ii(s) = 0), which sets φₛ to 0 even when φ_c and φ_e are both
positive; the `requirement_binding` key of the `analyze` summary says when
this is the case. Neither means the system is empty
or uninteresting. Feed-forward systems, for instance, have φₛ = 0 by
construction: the way the minimum partition is defined (Albantakis et al. 2023,
Eq. 23) ensures φₛ = 0 for any system that is not strongly connected.

## 3. φₛ and Φ are different quantities

`analyze(...).phi` (and `.sia.phi`) is **φₛ**, system integrated information:
whether the system exists as one whole, computed as the minimum of the cause
side, the effect side (both over the normalized minimum partition), and the
system's intrinsic information ii(s).
`analyze(...).big_phi` (and `.ces.big_phi`) is **Φ**, structure integrated
information: the plain sum of φ over all distinctions and relations. φₛ decides
existence; Φ measures the quantity of structure. Do not report one as if it were
the other. The result card prints both, labelled `φ_s` and `Φ`; the `analyze`
tool's summary returns them as `system_phi` and `big_phi`.

## 4. Ties are common in small toy networks

Ties for maximal φ arise from **symmetries in the transition probability
matrix**, and they are frequent in small, deterministic toy models — exactly
the networks a newcomer reaches for first. IIT resolves them by appealing to
the subsequent postulates: tied system states are compared on φₛ and then on
the structure integrated information Φ; a distinction's tied readings are
filtered to those congruent with the system's cause–effect state. PyPhi
can certify the joint choice even above 4,096 distinct combinations.
`summary.reading_selection="exact"` records that success. A certified
maximum can have multiple readings. Check `summary.reading_status`.
`indeterminate` indicates demonstrably distinct maximizing readings.
Inspect `ces.distinctions.composition` for the joint choices and witness,
and `sia.state_tie` for the separate system-state appeal. Failure to
certify a maximum raises `UnresolvedCompositionError` by default. An
explicitly requested greedy result is uncertified and cannot decide
system-state or exclusion comparisons. If overlapping candidate systems tie at the top of an exclusion round in φₛ
and then Φ, none of those tied systems qualifies as a complex (even if they
are mirror images), and `substrate.complexes(state).ties` records those
dropped cliques even when no complexes remain. If tied specified cause–effect
states of a single system still tie in Φ at φₛ > 0, the system does not
qualify as a complex (φₛ = 0 with reason `NONUNIQUE_SYSTEM_STATE` and
`sia.pre_specificity_phi` preserving the tied value) unless their cause–effect
structures are identical from the intrinsic perspective — up to unit
relabeling and consistent per-unit state relabelings (`state_tie.status == "extrinsic"`).
When φₛ = 0 and specified states tie (`state_tie.status == "inapplicable"`),
Composition does not adjudicate: the reported Φ is diagnostic and conditional
on the canonical representative state. For nonzero IIT 4.0 partition scores,
PyPhi treats cuts within a fixed storage-noise tie band as tied (independent
of `precision`) while keeping exact zero separate from every nonzero loss,
and breaks remaining `PARTITION_LEX` ties in the system's canonical frame
independently of unit numbering. If a small example gives a surprising or
unstable result, suspect a tie. In realistic systems with graded connection
strengths and some indeterminism, ties are less likely.

## 5. Results from earlier versions of IIT are not comparable

PyPhi can also compute earlier versions of IIT, to reproduce published results.
Their φ values are defined differently and cannot be compared with values
computed under IIT; read `get_iit_reference("configuration")` before running or
interpreting one.

## 6. Multi-valued (k-ary) units

Units may have more than two states (set with `alphabet`). Then the number of
states is the **product** of the per-unit alphabet sizes, not 2ⁿ. Two
consequences worth stating: **more states does not mean more Φ** — adding
causally irrelevant states can lower it — and **binarizing a multi-valued model
generally does not preserve its causal structure**, so a Boolean approximation
of a k-ary network can have a very different Φ. Both the earth mover's
distance (IIT 3.0) and the intrinsic-difference measures (IIT 4.0) are defined
for multi-valued units.

## 7. The connectivity matrix must include every real connection

The connectivity matrix is an optimization: absent connections let PyPhi rule
out influence and skip work. A matrix with extra connections is harmless.
Purview eligibility uses effective connectivity from the TPM, so unused
declared connections cannot add spurious purviews or change Φ even when
φₛ = 0. A matrix that omits a real connection is an error: by default PyPhi
checks the matrix against the TPM and raises a `ValueError` naming the missing
connections. If that check is turned off (`validate_connectivity=False`), the
omitted dependency is silently marginalized out and φ is wrong. When unsure of
the wiring, omit the matrix; PyPhi then assumes full connectivity, which is
always correct and only slower.

## 8. The TPM must be interventional

IIT's analysis is defined on a transition probability matrix obtained by
**intervention** (perturbing the units into every state and recording the
outcome — the do-operator), and the units must be conditionally independent
given the previous state. A TPM fit from observed time-series data (e.g. an EEG
recording) without checking these properties is not a technically valid input,
though users may nonetheless want to conduct analyses on such data. If the user
appears unaware of this caveat, alert them.

## 9. A system must be in a state it could have reached

IIT evaluates a system that *is* in a state, and a state with
no possible predecessor has no cause. PyPhi refuses such a state: `analyze` raises
`StateUnreachableForwardsError`. The substrate's state must have a possible
predecessor (its marginal probability must be positive). Because IIT causally
marginalizes the background (Albantakis et al. 2023, Eq. 4), that is
sufficient.

This is common in small deterministic toy models. In the 3-unit XOR network
every unit is the XOR of the other two, so every state the network can produce
has even parity. The four odd-parity states — `(1,0,0)`, `(0,1,0)`, `(0,0,1)`,
`(1,1,1)` — have no preimage and each raises. They are states the units can be
*put into* by an outside intervention, but not states the system can have
arrived at on its own, so IIT assigns them no Φ-structure rather than assigning
one that would rest on a past that could not have happened. This is a different
error from actual causation's `TransitionUnreachableError` (§11), which is about
a *pair* of states.

## 10. Cost grows very fast

The computation is exponential in the number of units: Mayner et al. (2018)
give O(n·53ⁿ) for the IIT 3.0 algorithm. The number of *possible relations*
grows doubly-exponentially (2^(2^N−1)−1). The exact IIT 4.0 kernels are fast at
small sizes — on one core, φₛ reaches 16 units in ~20 seconds and 18 units
(8.05Q cuts) in ~4.5 minutes (via exact O(4ⁿ) Dinkelbach–DP up to 20 units)
and the full cause–effect structure of a 6–9 unit ring takes 2 to 71 seconds
(8 units in ~20 s; 7-unit fully connected in ~14 s) —
but each added unit still multiplies the work. The
practical ceiling for a full IIT 4.0 cause–effect structure is ~8 units densely
connected (higher when sparse, or ~10–12 units under IIT 3.0), depending on
the substrate topology and the machine specs, and a full cause–effect structure
is far more expensive than system integrated information alone. A concrete
Φ-structure can be megabytes. For relation totals, the analytical backend (the
default) does not enumerate relations; for individual relations, cap the
degree. Σφ_r itself outgrows floating point once about a thousand distinctions
share a unit in one state: `relations.sum_phi()` and `big_phi` are then `inf`,
and `relations.log2_sum_phi()` gives log₂ Σφ_r (the `analyze` summary reports
it as `log2_sum_phi_relations`). The `analyze` tool refuses large full/CES
requests unless `confirm_large=True`. Past these exact ceilings, opt into
`mip_search="UPPER_BOUND"` for a heuristic system partition search
(18u dense / 64–200u low-treewidth sparse). Its upper bound applies to
the minimum partition score before the cap at the reported specified state.
For partial structures, use `scope=pyphi.CESScope.up_to_order(k)` and check
`ces.big_phi_is_lower_bound` before claiming a bound. A structure built
from precomputed distinctions keeps their scope for reporting only. See
`get_iit_reference("performance")`.

## 11. Actual causation answers a different question

IIT proper asks about a system's **potential** cause–effect power over all
possible states (φₛ, Φ, complexes). **Actual causation** asks about a single
realized transition — *what actually caused what, this time* (token causation).
It operates on a `Transition`, measures link strength as α (alpha) in bits
(`alpha_measure="PMI"`), and evaluates causes and effects independently. Do not
mix its quantities with φₛ/Φ; they answer different questions. The transition
must be realizable: constructing a `Transition` whose effect occurrence has
zero probability — or calling `causal_nexus()` and related entry points with a
state pair the TPM says cannot occur — raises `TransitionUnreachableError`.
