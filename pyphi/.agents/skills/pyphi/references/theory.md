# IIT theory: what the numbers mean

What you need to know to use PyPhi correctly and to explain its results. The equations are
in `references/equations.md`. The sources are Albantakis et al. (2023),
*Integrated information theory (IIT) 4.0*, PLoS Computational Biology 19(10): e1011465, and
Mayner, Marshall & Tononi (2026), *Intrinsic cause–effect power: the tradeoff between
differentiation and specification*, Entropy 28(4): 410.

## Cause-effect power

IIT takes physical existence to mean **cause-effect power**: the ability to take and make
a difference. A **substrate** is a set of units that influence one another. Its cause-effect power is
described completely by its **transition probability matrix** (TPM), the probability of each
next state given each current state. The matrix is found by intervention: setting the units
to every state and observing what follows.

IIT assumes that the units are **conditionally independent** (Albantakis et al. 2023, Eq. 2):
given the current state, the next state of one unit doesn't depend on the next state of
another. One probability per unit is then enough to describe the next state. PyPhi rejects a
matrix for which this doesn't hold.

## The postulates, and what PyPhi computes for each

- **Existence.** The units must have cause-effect power: the TPM of the substrate.
- **Intrinsicality.** The power must be the system's own, over itself. Units outside the
  system are its background. For effects they keep their current state. For causes, their
  past states are averaged, weighted by how probable they are given the current state.
- **Information.** The system must specify one cause state and one effect state: those with
  the largest **intrinsic specification**.
- **Integration.** The system must specify them as one whole. This is measured by comparing
  it with itself after a partition, and what counts is the **minimum partition**, the one
  that makes the least difference relative to the number of connections that it cuts.
- **Exclusion.** No unit can belong to two wholes. The set of units with the highest φₛ is a
  **complex**. The sets that overlap it are excluded, and the best of the remaining sets is
  the next complex. The same holds for grains, which are ways of grouping units and time
  steps into larger units.
- **Composition.** Subsets of the units, called **mechanisms**, specify causes and effects of
  their own over other subsets, called **purviews**. These are the **distinctions**, and
  their overlaps are the **relations**.

## φₛ and Φ

**φₛ, system integrated information,** says how much a set of units exists as one whole. It is
the smallest of three terms, φₛ = min(φ_c, φ_e, ii(s)):

- φ_c and φ_e are what the minimum partition takes away from the specified cause and
  effect. A system is only as integrated as its weaker side.
- ii(s) is the **intrinsic information** of the system. It is positive only if the system
  specifies a state and also has alternatives to it. A deterministic system has no
  alternatives for its effect, so its φₛ is 0. This term was added in 2026. In the 2023
  version of IIT 4.0, a deterministic system can have a positive φₛ.

φₛ > 0 makes a set of units a *candidate*. Whether it is a complex depends on the sets that
overlap it, which `analyze` doesn't look at. φₛ = 0 means that the set doesn't exist as one
whole, for one of several reasons (see the gotchas).

**Φ, structure integrated information,** says how much structure the system specifies. It is
the sum of φ over all distinctions and relations. No partition and no normalization are involved. A
system with a small φₛ can have a large Φ, and the reverse.

In PyPhi, `analysis.phi` and `analysis.sia.phi` are φₛ, and `analysis.big_phi` and
`analysis.ces.big_phi` are Φ. Both are in **ibits** (intrinsic bits), a unit of IIT 4.0. Don't
call them bits.

## Distinctions and relations

A **distinction** is a mechanism with its cause and its effect: for each side, the purview and
the state over which the mechanism is most irreducible. Its φ_d is the smaller of the two. Only
distinctions that are **congruent** belong to the structure: they specify the same states for
their purview units as the system does.

A **relation** binds distinctions whose causes or effects overlap: they specify the same
units in the same state. Its integrated information is φ_r. A single distinction whose cause and
effect overlap has a relation with itself. The number of possible relations grows doubly
exponentially, but PyPhi calculates how many there are, and the sum of their φ_r, without listing
them.

The distinctions and relations of a complex are its **Φ-structure**. For a set of units that
isn't a complex, call it a cause-effect structure. According to IIT, the Φ-structure accounts
for the quality of an experience, so a structure of a set that isn't a complex is not
anyone's experience.

## In PyPhi

```python
substrate = pyphi.Substrate(tpm, unit_labels=("A", "B", "C"))   # the network
analysis = pyphi.analyze(substrate, state)         # φₛ and Φ of all of its units
analysis = pyphi.analyze(substrate, state, subset=("A", "B"))   # or of some of them
complexes = substrate.complexes(state)             # the sets that exist as wholes
```

## Actual causation

IIT asks what a system *can* do, over all possible states. **Actual causation** asks what
caused what in one transition that happened. It is a separate analysis with its own
measure, α (see the gotchas).
