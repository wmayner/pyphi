# Symbols

The symbols of the IIT 4.0 papers, and where to find each quantity in PyPhi. In
the right-hand column, `analysis` is the result of {func}`pyphi.analyze`,
`distinction` is one of `analysis.distinctions`, and `relation` is one of
`analysis.relations.materialize()`.

Equation numbers are from Albantakis et al. (2023), or from Mayner, Marshall &
Tononi (2026) where indicated by "2026"; {doc}`papers` has both references. For
the meaning of each term, see the {doc}`glossary`.

All values of $\varphi$, $\Phi$, and intrinsic information are in {term}`ibits <ibit>`.

## Substrate and system

| Symbol | Quantity | In PyPhi |
| --- | --- | --- |
| $U$ | Substrate: the units and how they influence each other | {class}`~pyphi.substrate.Substrate` |
| $\mathcal{T}_U$ | Transition probabilities (Eq. 1) | `substrate.tpm` |
| $u$ | Current state of the substrate | The `state` argument |
| $S$, $s$ | Candidate system, and its current state | {class}`~pyphi.system.System`, `analysis.system`; `system.state` |
| $W$, $w$ | Background: the units outside the system | `system.external_indices`, `system.background_state` |
| $\mathcal{T}_c$, $\mathcal{T}_e$ | Transition probabilities of the system, with the background accounted for (Eqs. 4 and 3) | `system.cause_marginal`, `system.effect_marginal` |

## System

| Symbol | Quantity | In PyPhi |
| --- | --- | --- |
| $s'_c$, $s'_e$ | Specified cause and effect states of the system (2026, Eq. 12) | `analysis.sia.system_state.cause.state`, `.effect.state` |
| $i_{\mathrm{spec}}$ | Intrinsic specification of the specified state (2026, Eqs. 7, 9) | `analysis.sia.intrinsic_specification`, by direction |
| $i_{\mathrm{diff}}$ | Intrinsic differentiation (2026, Eqs. 4, 6) | `analysis.sia.intrinsic_differentiation`, by direction |
| $\mathit{ii}(s)$ | Intrinsic information of the system (2026, Eq. 13) | `analysis.sia.intrinsic_information` |
| $\theta$ | A partition of the system | {class}`~pyphi.models.partitions.DirectedSetPartition` |
| $\theta'$ | Minimum partition, or MIP (2026, Eq. 21) | `analysis.sia.partition` |
| $\varphi_c$, $\varphi_e$ | Integrated cause and effect information | `analysis.sia.cause.phi`, `analysis.sia.effect.phi` |
| $\varphi_s$ | System integrated information (2026, Eq. 23) | `analysis.phi` |
| $\varphi_s^{\ast}$ | $\varphi_s$ of a complex: the largest among the sets of units that no earlier complex excludes (Eq. 24) | `complex_.phi`, for each one in {meth}`substrate.complexes() <pyphi.substrate.Substrate.complexes>` |

## Distinctions

| Symbol | Quantity | In PyPhi |
| --- | --- | --- |
| $M$, $m$ | Mechanism, and its current state | `distinction.mechanism`, `distinction.mechanism_state` |
| $Z$ | A purview: the units over which a mechanism's cause or effect is specified | `distinction.cause_purview`, `distinction.effect_purview` |
| $z^{\ast}_c$, $z^{\ast}_e$ | The cause and the effect of the mechanism: its purviews in the states it specifies (Eq. 45) | `distinction.cause.specified_state`, `distinction.effect.specified_state` |
| $\varphi_c(m)$, $\varphi_e(m)$ | Integrated information of the cause and of the effect (Eq. 46) | `distinction.cause.phi`, `distinction.effect.phi` |
| $\pi_c$, $\pi_e$ | Cause and effect repertoires: the probability of each past or future state of a purview | {meth}`system.cause_repertoire() <pyphi.system.System.cause_repertoire>`, {meth}`system.effect_repertoire() <pyphi.system.System.effect_repertoire>` |
| $d(m)$ | Distinction: a mechanism with its cause and effect (Eq. 27) | {class}`~pyphi.models.distinction.Distinction` |
| $\varphi_d$ | Integrated information of a distinction (Eq. 47) | `distinction.phi` |
| $D(s)$ | The distinctions of the system (Eq. 48) | `analysis.distinctions` |

## Relations and the whole structure

| Symbol | Quantity | In PyPhi |
| --- | --- | --- |
| $r(\mathbf{d})$ | Relation: distinctions whose causes or effects overlap in the same state (Eq. 51) | {class}`~pyphi.relations.Relation` |
| $f(\mathbf{z})$ | Face: one way in which the causes and effects overlap (Eq. 52) | `relation.faces` |
| $\bigcup o^{\ast}_f$ | The units over which they overlap: the relation purview (Eq. 54) | `relation.purview` |
| $\varphi_r$ | Integrated information of a relation (Eq. 55) | `relation.phi` |
| $R(D)$ | The relations of the structure (Eq. 56) | `analysis.relations` |
| $C(D)$ | Cause-effect structure (Eq. 57); for a complex, its $\Phi$-structure (Eq. 58) | `analysis.ces` |
| $\Phi$ | Structure integrated information: $\sum \varphi_d + \sum \varphi_r$ (Eq. 59) | `analysis.big_phi` |

## Names from IIT 3.0

Earlier papers and PyPhi 1.x code use different terminology for several of these
quantities.

| Earlier name | Name in IIT 4.0 | In PyPhi 2.0 |
| --- | --- | --- |
| Concept | Distinction | {class}`~pyphi.models.distinction.Distinction` |
| Conceptual structure, constellation | Cause-effect structure | `analysis.ces` |
| Minimum information partition | Minimum partition | `analysis.sia.partition` |
| Subsystem, candidate set | System | {class}`~pyphi.system.System` |
| Network | Substrate | {class}`~pyphi.substrate.Substrate` |
| Node, element | Unit | {class}`~pyphi.core.unit.Unit` |
| $\Phi$ of a system | No equivalent: IIT 4.0 has $\varphi_s$ for the system and $\Phi$ for its structure | `analysis.phi` and `analysis.big_phi` |
