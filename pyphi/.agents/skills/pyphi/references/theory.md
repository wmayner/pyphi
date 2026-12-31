# IIT theory: what the numbers mean

Core concepts needed to use PyPhi correctly and interpret its outputs. Formal equations appear in
`references/equations.md`. Primary references are Albantakis et al. (2023), *Integrated
information theory (IIT) 4.0*, PLoS Computational Biology 19(10): e1011465, and Mayner, Marshall &
Tononi (2026), *Intrinsic cause–effect power: the tradeoff between differentiation and
specification*, Entropy 28(4): 410.

## Cause-effect power

IIT identifies physical existence with **cause-effect power**: the capacity to take and make a
difference. A **substrate** is a set of interacting units whose cause-effect power is completely
specified by its **transition probability matrix** (TPM), giving the probability of each next
state given each current state. The TPM is obtained interventionally by setting the units to every
possible state and observing what follows.

IIT assumes that units are **conditionally independent** (Albantakis et al. 2023, Eq. 2): given
the current state, the next state of each unit is independent of the simultaneous next state of
every other unit. One marginal distribution per unit therefore suffices to specify the full
next-state distribution. PyPhi rejects any matrix that violates conditional independence.

## The postulates and what PyPhi computes

- **Existence.** The units must possess cause-effect power, represented by the substrate's TPM.
- **Intrinsicality.** Cause-effect power must be intrinsic to the system itself. External units
  form the background: for effects, background units are fixed in their current state; for causes,
  their past states are marginalized, weighted by their probability given the current state.
- **Information.** The system must specify a single cause state and a single effect state: those
  maximizing **intrinsic specification**.
- **Integration.** The system must specify its cause-effect state as an irreducible whole.
  Integration is measured by comparing the intact system against its partitioned counterpart under
  the **minimum partition** (MIP), the partition producing the smallest difference relative to the
  number of connections it severs.
- **Exclusion.** No unit can belong to more than one complex. The subset with maximal φₛ forms a
  **complex**; all overlapping subsets are excluded, and the procedure recurses on the remaining
  units. The same exclusion principle applies across spatiotemporal grains (groupings of units and
  time steps into macro units).
- **Composition.** Subsets of units (**mechanisms**) specify their own causes and effects over
  subsets of units (**purviews**). These irreducible cause-effect specifications are
  **distinctions**, and their overlaps form **relations**.

## φₛ and Φ

**φₛ (system integrated information)** measures the extent to which a set of units exists as one
whole. It is the minimum of three terms, φₛ = min(φ_c, φ_e, ii(s)):

- φ_c and φ_e quantify the reduction in specified cause and effect information under the minimum
  partition. A system is only as integrated as its weaker direction.
- ii(s) is the system's **intrinsic information**. It is positive only when the system both
  specifies a state and possesses a repertoire of alternatives to it. Because a deterministic
  system has no alternatives for its effect state, its φₛ is 0. This term was introduced in 2026;
  in the 2023 version of IIT 4.0, deterministic systems can have positive φₛ.

Having φₛ > 0 makes a set of units a *candidate* complex. Whether it is actually a complex depends
on overlapping subsets, which `analyze` does not evaluate. A value of φₛ = 0 means the set does
not exist as one whole, for one of several possible reasons (see `references/gotchas.md`).

**Φ (structure integrated information)** measures the total integrated information of the
structure specified by the system. It is the plain sum of φ over all distinctions and relations,
with no system-level partition or normalization. A system with a small φₛ can have a large Φ, and
vice versa.

In PyPhi, `analysis.phi` and `analysis.sia.phi` give φₛ, while `analysis.big_phi` and
`analysis.ces.big_phi` give Φ. Both are measured in **ibits** (intrinsic bits), the unit of
IIT 4.0; do not call them bits.

## Distinctions and relations

A **distinction** consists of a mechanism together with its maximally irreducible cause and effect
(for each direction, the purview and state yielding maximum irreducibility). Its integrated
information φ_d is the minimum of its cause and effect φ. Only **congruent** distinctions belong
to the structure: their specified purview states must agree with the state specified by the
system.

A **relation** binds distinctions whose causes or effects overlap by specifying the same units in
the same state, with integrated information φ_r. A single distinction whose own cause and effect
overlap forms a self-relation. Although the number of possible relations grows doubly
exponentially, PyPhi computes the relation count and the sum of φ_r analytically without
enumerating them.

The distinctions and relations of a complex constitute its **Φ-structure**. For a subset that is
not a complex, refer to it as a cause-effect structure. According to IIT, the Φ-structure accounts
for the quality of an experience; the structure of a non-complex does not correspond to an
experience.

## In PyPhi

```python
substrate = pyphi.Substrate(tpm, unit_labels=("A", "B", "C"))   # the network
analysis = pyphi.analyze(substrate, state)         # φₛ and Φ of all of its units
analysis = pyphi.analyze(substrate, state, subset=("A", "B"))   # or of some of them
complexes = substrate.complexes(state)             # the sets that exist as wholes
```

## Actual causation

IIT characterizes what a system *can* do across all possible states. **Actual causation** asks what
caused what in a single realized transition; it is a separate analysis with its own measure, α
(see `references/gotchas.md`).
