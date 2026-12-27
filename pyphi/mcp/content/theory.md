# IIT theory: what the numbers mean

This is a working understanding of Integrated Information Theory sufficient to
use PyPhi correctly and explain its results. For the equations, see
`get_iit_reference("equations")`; for the subtleties, `get_iit_reference("gotchas")`.
The authoritative sources are Albantakis et al. (2023), *Integrated
information theory (IIT) 4.0*, PLoS Computational Biology 19(10): e1011465, and
Mayner, Marshall & Tononi (2026), *Intrinsic cause–effect power: the tradeoff
between differentiation and specification*, Entropy 28(4): 410.

## The starting point: cause–effect power

IIT takes physical existence to mean having **cause–effect power** — the ability
to take and make a difference. A **substrate** is a set of interacting units
whose cause–effect power is captured entirely by its **transition probability
matrix** (TPM): the probability of each next state given each current state. The
theory assumes 'atomism': **micro-level units** are assumed to be the minimal
elements that admit independent perturbation and observation. This entails that
units are **conditionally independent** given the previous state, which is what
lets the substrate be described by per-unit transition probabilities rather than
joint ones. PyPhi therefore assumes conditional independence among micro-level
units.

## The postulates

IIT derives its formalism from postulates, each the physical counterpart of a
property of experience:

- **Existence** — the units must have cause–effect power.
- **Intrinsicality** — that power must be assessed from the system's own
  perspective. Units outside the system are background conditions, *causally
  marginalized* conditional on the current state so they do not contribute: held
  at their current state for effects, and weighted by their probability given
  the current state for causes.
- **Information** — the system in its state must select a specific cause–effect
  state, the one with maximal **intrinsic specification** (i_spec; Mayner et
  al. 2026, Eq. 12).
- **Integration** — the system must specify that state *irreducibly*, as one
  whole. Irreducibility is measured over the **minimum partition**
  (MIP) — the partition that minimizes the normalized φ (Eq. 23).
- **Exclusion** — among overlapping sets of units, exactly one counts. Accept
  the candidate with the highest φₛ as a **complex**, exclude every candidate
  that overlaps it, and repeat on the rest.
- **Composition** — subsets of the units (**mechanisms**) specify their own
  cause–effect states over subsets of units (**purviews**); these are the
  **distinctions**, and their congruent overlaps are the **relations**.

## φₛ versus Φ — two different quantities

This distinction is important to keep straight.

**φₛ (system integrated information)** answers *does this system exist as one
integrated whole?* It is the minimum of three terms:
φₛ = min(φ_c, φ_e, ii(s)). φ_c and φ_e are the integration of the system on
the cause side and the effect side, evaluated over the *normalized* minimum
partition; a system is only as integrated as its weaker direction. ii(s) is
the system's **intrinsic information**, which is positive only if the system
both specifies a cause–effect state and provides itself a repertoire of
alternatives to it (Mayner, Marshall & Tononi 2026). A fully deterministic
system provides no alternatives, so its φₛ is 0. φₛ is **not**
compositional. Complexes are found by recursive exclusion over the candidate
sets of units: accept the candidate with the highest φₛ, exclude everything
that overlaps it, and repeat on the rest.
With φₛ = 0 the system does not qualify as a complex. Check `null_reason`
for structural causes or a failure of specificity after a tie between
system states. A partition can also cause zero loss on one side, or
intrinsic information can limit φₛ to zero. The `requirement_binding`
key of the `analyze` summary identifies a binding intrinsic-information
requirement.

**Φ (structure integrated information)** answers *how much structure does the
complex specify?* Once the complex is fixed, its Φ-structure is unfolded, and Φ
is the plain **sum** of the integrated information of every distinction and
every relation. There is no partition and no normalization in Φ; it is a sum
over content.

So: φₛ decides existence-as-one; Φ measures quantity-of-content. A system can
have modest φₛ but large Φ, or vice versa. In PyPhi, `analyze(...).phi` and
`.sia.phi` are φₛ; `analyze(...).big_phi` and `.ces.big_phi` are Φ. Result cards
print them as separate rows, `φ_s` and `Φ`.

## Distinctions and relations

A **distinction** is a mechanism together with the specific cause state and
effect state it specifies, over its maximally irreducible cause and effect
purviews, carrying an integrated information value φ_d. Only distinctions whose
states are *congruent* with the complex's own cause–effect state belong to it.

A **relation** is a congruent overlap among the purviews of two or more
distinctions — the same units in the same states — with its own integrated
information φ_r. Relations are how the distinctions are bound together. The
number of *possible* relations grows doubly-exponentially in the number of
units, which is why a full Φ-structure is expensive and large; PyPhi can
compute relation totals analytically without enumerating them.

## The pipeline in PyPhi

```
Substrate  →  System (a candidate subset in a state)  →  Φ-structure
```

`pyphi.analyze(substrate, state)` analyzes the given units — the whole
substrate by default, or a `subset` — computing φₛ and unfolding the
Φ-structure. It does **not** search for the complex; use
`substrate.complexes(state)` or `substrate.maximal_complex(state)` for that. The MCP
`analyze` tool wraps `pyphi.analyze`.

## Actual causation

**Actual causation** answers a different question from the rest of IIT: what
caused what in a single realized transition. See the gotchas reference.
