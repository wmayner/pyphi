# Glossary

Terms used in PyPhi and the IIT 4.0 papers, with links to the pages that explain them.
Where earlier papers or the [IIT wiki](https://www.iit.wiki/glossary) use an alternative
term for the same concept, it is noted in the entry. For mathematical notation and
corresponding attribute names, see {doc}`symbols`.

```{glossary}
:sorted:

actual causation
  The analysis of actual causes and effects in a single observed transition between two
  states. The strength of a cause or an effect is α, measured in bits; it is distinct from
  φ and Φ. {doc}`../tutorials/actual-causation`.

background units
background conditions
  The units of a substrate that are not part of the system being analyzed. They influence
  the system, but the system's cause-effect power does not include theirs. For effects,
  background units are fixed in their current state; for causes, their past states are
  averaged over. {doc}`../theory/conditional-independence`.

candidate system
  A subset of units considered as a candidate complex.
  {doc}`../theory/substrate-and-system`.

cause-effect state
specified state
  The cause state and the effect state that a system or a mechanism selects: those for
  which its {term}`intrinsic specification` is largest. {doc}`../theory/intrinsic-information`.

cause-effect structure (CES)
Φ-structure
  The distinctions that a system specifies and the relations among them. It is called a
  Φ-structure if the system is a {term}`complex`. IIT 3.0 called it a *conceptual
  structure*. {doc}`../theory/phi-structure`.

complex
  A system that exists as one whole according to IIT. The candidate with the highest φₛ is
  a complex. Every candidate that overlaps it is excluded, and the best of those that
  remain is the next complex, until none is left. A complex can therefore overlap a system
  with a higher φₛ, if another complex has excluded that system.
  {doc}`../tutorials/recursive-exclusion`.

condensation
  The iterative procedure that partitions a substrate into non-overlapping complexes.
  The IIT wiki calls the first complex the *major complex*, and the others *minor
  complexes*. {mod}`pyphi.condensation`.

congruent
  Specifying the same state for the units they have in common. Only distinctions that are
  congruent with the {term}`specified state` of the system belong to its structure, and
  relations bind only purviews that are congruent.
  {doc}`../theory/distinctions-and-relations`.

connectivity matrix
  A matrix specifying directed connections between units: rows represent sources, and
  columns represent targets. {ref}`cm-conventions`.

degree
  The number of distinctions that a relation binds. {doc}`../howto/query-relations`.

distinction
  A mechanism with its cause and its effect, if both are irreducible. Its integrated
  information is φ{sub}`d`. IIT 3.0 called it a *concept*.
  {doc}`../theory/distinctions-and-relations`.

Φ-fold
  A part of a Φ-structure: some of its distinctions, and all relations that involve them.
  {doc}`../howto/query-relations`.

formalism
  The definitions of one version of IIT, or of {term}`actual causation`. The settings and
  function arguments of this name choose the version. {doc}`../howto/earlier-versions`.

grain
  The level of detail at which a system is described: which smaller parts count as one
  unit, and how many time steps count as one. {doc}`../theory/macro-units`.

integrated information (φ)
  The amount of cause-effect power that a system or mechanism loses when partitioned into
  parts, evaluated over the partition that causes the least loss. φₛ denotes system
  integrated information, φ{sub}`d` distinction integrated information, and φ{sub}`r`
  relation integrated information. {doc}`../theory/overview`.

ibit
  Short for *intrinsic bit*: the unit of φ, Φ, and intrinsic information in IIT 4.0. It is
  a number of bits weighted by a probability. The name distinguishes these values from
  those of standard information theory, which are typically additive (Albantakis et al.
  2023).

intrinsic differentiation
  How improbable the specified state is, in {term}`ibits <ibit>`: −log₂ of its probability.
  In a deterministic system it is zero for the effect, because the next state has no
  alternative.
  {doc}`../theory/intrinsic-information`.

intrinsic information (ii)
  The smallest of four values: the {term}`intrinsic specification` and the
  {term}`intrinsic differentiation` of a system's cause and of its effect. ii(s) is the
  largest value that φₛ can have, which is the
  *intrinsic-information requirement* (Mayner et al. 2026, Eqs. 13 and 23).
  {doc}`../theory/intrinsic-information`.

intrinsic specification
  How strongly a system or a mechanism selects one cause or effect state, in
  {term}`ibits <ibit>`: the probability of the state, times the logarithm of how much that
  probability is raised.
  Albantakis et al. (2023) call this quantity intrinsic information.
  {doc}`../theory/intrinsic-information`.

little-endian
  The order in which PyPhi numbers states: the first unit changes fastest. Counted from 0,
  state (1, 0, 0) is row 1 of a transition probability matrix, and (0, 0, 1) is row 4.
  {ref}`little-endian-convention`.

macro unit
  A unit made of smaller units, or of several time steps of one or more units.
  {doc}`../theory/macro-units`.

margin
  The separation between the winning candidate and the runner-up: the difference between
  the best candidate and the next one. {doc}`../howto/tie-breaking`.

mechanism
  A set of units of the system, in their current state. The wiki uses *candidate
  mechanism* for this, and *mechanism* only for one that has a {term}`distinction`.
  {doc}`../theory/distinctions-and-relations`.

mechanism reading
  One of several causes or effects that a mechanism specifies equally well. Results use
  this word when such candidates tie. {doc}`../theory/ties`.

minimum partition (MIP)
  The partition of a system or mechanism that makes the least difference, normalized by
  the connections it cuts. The system's or mechanism's φ is measured over this partition.
  Earlier papers refer to it as the *minimum information partition*.
  {doc}`../theory/system-integration`.

normalized φ
  φ over a partition, divided by the largest value it could have for the connections that
  the partition cuts. It is used to compare partitions of different sizes. The reported φₛ
  is not normalized. {ref}`partition-capacity`.

order
  The number of units in a mechanism or a purview.

partition
  A way of dividing a system, or a mechanism and its purview, into parts by replacing the
  influences between them with noise. {doc}`../theory/system-integration`.

preset
  A set of options that together define one version of IIT: `pyphi.iit4_2026`,
  `pyphi.iit4_2023`, or `pyphi.iit3`. {doc}`../howto/earlier-versions`.

purview
  The units over which a cause or an effect is specified. In results, a purview is written
  in its specified state: `Ab` means that A is ON and B is OFF.
  {doc}`../howto/read-result`.

relation
  An overlap between the causes and effects of distinctions: units that they specify in the
  same state. Its integrated information is φ{sub}`r`. One distinction whose cause and effect
  overlap has a *self-relation*. {doc}`../theory/distinctions-and-relations`.

relation face
  The overlap of some of the purviews that a relation binds. A relation has one or more
  faces. {doc}`../howto/query-relations`.

repertoire
  A probability distribution over the states of a purview, given the state of a mechanism:
  the *cause repertoire* over past states, or the *effect repertoire* over future ones.
  {doc}`../theory/distinctions-and-relations`.

specify
  To single out a state as a cause or an effect. The current state of a system or
  mechanism makes some past and future states more likely than chance, and specifies the
  state for which its {term}`intrinsic specification` is largest. This need not be the
  state that actually preceded or follows it. {doc}`../theory/intrinsic-information`.

structure integrated information (Φ)
  The sum of φ over all distinctions and relations of a structure, `analysis.big_phi`. It
  measures how much structure a system specifies. According to IIT, the Φ of a complex
  corresponds to the quantity of its experience. In IIT 3.0, Φ was a property of the
  system and is closer to φₛ. {doc}`../theory/phi-structure`.

substrate
  A network of units and the probability of each unit's next state, given the current state
  of the network. {class}`pyphi.Substrate`; {doc}`../theory/substrate-and-system`.

system
  A subset (or all) of the units of a substrate in a given state. Every PyPhi analysis
  evaluates a system. {class}`pyphi.System`; {doc}`../theory/substrate-and-system`.

system integrated information (φₛ)
  How strong a candidate a system is for existing as one whole, rather than as separate
  parts: `analysis.phi`. It is the smallest of the integration of its cause, the integration
  of its effect, and its
  {term}`intrinsic information <intrinsic information (ii)>`.
  {doc}`../theory/system-integration`.

system irreducibility analysis (SIA)
  The result of finding φₛ: the specified state, the minimum partition, and the quantities
  on which they are based. `analysis.sia`; {doc}`../howto/read-result`.

tie
  Two or more candidates that achieve the same optimal value at a step of the calculation.
  {doc}`../theory/ties`.

transition probability matrix (TPM)
  The table that describes a substrate: one row for each state of the network, one column
  for each unit, with the probability that the unit is ON in the next step.
  {ref}`tpm-conventions`.

unfolding
  Computing the structure of a complex: its distinctions and the relations among them.
  {doc}`../theory/phi-structure`.

unit
  A component of a network with at least two states, such as a binary neuron that is ON or
  OFF. Earlier papers use the terms *element* or *node*. Units in PyPhi can have more than
  two states. {doc}`../theory/substrate-and-system`.
```
