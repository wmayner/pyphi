# Papers and examples

The papers whose methods PyPhi implements, and the built-in examples that
reproduce their networks. An example is a function in {mod}`pyphi.examples`:
`pyphi.examples.iit4_2023_fig1a_substrate()` returns a network, and the matching
`…_system()` returns it in the state used in the paper.

## IIT 4.0

**Albantakis et al. (2023).** Integrated information theory (IIT) 4.0:
Formulating the properties of phenomenal existence in physical terms. *PLOS
Computational Biology* 19(10): e1011465.
[doi:10.1371/journal.pcbi.1011465](https://doi.org/10.1371/journal.pcbi.1011465)

Defines the theory that PyPhi computes: systems, distinctions, relations,
complexes and $\Phi$-structures. The published values of $\varphi_s$ need
`formalism="IIT_4_0_2023"`; see {doc}`../howto/earlier-versions`.

| Figure | Example | Worked through in |
| --- | --- | --- |
| 1, 2, 4 | `iit4_2023_fig1a` | {doc}`../tutorials/worked-example` |
| 6A–6E | `iit4_2023_fig6a` to `iit4_2023_fig6e` | {doc}`../tutorials/network-architectures` |
| 7A, 7B | `iit4_2023_fig7` | {doc}`../tutorials/network-architectures` |
| 7C | `iit4_2023_fig7_inactivated` | {doc}`../tutorials/network-architectures` |

**Mayner, Marshall & Tononi (2026).** Intrinsic cause–effect power: the tradeoff
between differentiation and specification. *Entropy* 28(4): 410.
[doi:10.3390/e28040410](https://doi.org/10.3390/e28040410)

Adds the requirement that a system has intrinsic information. PyPhi computes this
version by default. Explained in {doc}`../theory/intrinsic-information`.

| Figure | Example |
| --- | --- |
| 2 | `mayner_2026_monad` |

**Marshall et al. (2023).** System integrated information. *Entropy* 25(2): 334.
[doi:10.3390/e25020334](https://doi.org/10.3390/e25020334)

Defines $\varphi_s$ and the partitions of a system in detail. The published values
need the 2023 version and the paper's treatment of the units outside the system:
`pyphi.config.override(**pyphi.iit4_2023, background_conditioning="CONDITION_CURRENT_STATE")`.

| Figure | Example |
| --- | --- |
| 1 | `marshall_2023_fig1` |
| 2 | `marshall_2023_fig2` |
| 3 | `marshall_2023_fig3` |

**Barbosa et al. (2020).** A measure for intrinsic information. *Scientific
Reports* 10: 18803.
[doi:10.1038/s41598-020-75943-4](https://doi.org/10.1038/s41598-020-75943-4)

**Barbosa et al. (2021).** Mechanism integrated information. *Entropy* 23(3): 362.
[doi:10.3390/e23030362](https://doi.org/10.3390/e23030362)

Introduce the intrinsic difference, on which the measures of IIT 4.0 are based, and
apply it to mechanisms.

## Extensions of IIT 4.0

**Marshall, Findlay, Albantakis & Tononi (2026).** Intrinsic units: identifying a
system's causal grain. *Neuroscience of Consciousness* 2026(1): niag013.
[doi:10.1093/nc/niag013](https://doi.org/10.1093/nc/niag013)

Macro units: which groups of units, over how many time steps, are the units of a
system. Implemented in {mod}`pyphi.macro`; see {doc}`../theory/macro-units` and
{doc}`../tutorials/macro`. The published values need `formalism="IIT_4_0_2023"`.

| Figure | Example | Worked through in |
| --- | --- | --- |
| 4 | `marshall_2026_fig4` | {doc}`../theory/macro-units` |

**Mayner, Juel & Tononi (2024).** Intrinsic meaning, perception, and matching.
[arXiv:2412.21111](https://arxiv.org/abs/2412.21111)

How a stimulus triggers part of a structure, and how well a structure matches an
environment. Implemented in {mod}`pyphi.matching`; see {doc}`../howto/matching`.

**Zaeemzadeh & Tononi (2024).** Upper bounds for integrated information. *PLOS
Computational Biology* 20(8): e1012323.
[doi:10.1371/journal.pcbi.1012323](https://doi.org/10.1371/journal.pcbi.1012323)

How large $\varphi$ and $\Phi$ can be for a given number of units. Implemented in
{mod}`pyphi.formalism.iit4.bounds`; see {ref}`upper-bounds`.

## Actual causation

**Albantakis et al. (2019).** What caused what? A quantitative account of actual
causation using dynamical causal networks. *Entropy* 21(5): 459.
[doi:10.3390/e21050459](https://doi.org/10.3390/e21050459)

What caused a particular event, and what that event caused. Implemented in
{mod}`pyphi.actual`; see {doc}`../tutorials/actual-causation`, which works through
Figures 6 and 7.

| Figure | Example |
| --- | --- |
| 1 and others (OR and AND gate) | `actual_causation` |
| 7D (prevention) | `prevention` (a transition) |
| 9 (disjunction of conjunctions) | `disjunction_conjunction` |
| 11 (election with three candidates) | `ac_2019_three_candidate_election` |

**Grasso et al. (2021).** Causal reductionism and causal structures. *Nature
Neuroscience* 24: 1348–1355.
[doi:10.1038/s41593-021-00911-8](https://doi.org/10.1038/s41593-021-00911-8)

Shows with three simulated frogs that neurons together can have a cause and an effect
that none of them has alone. Example: `frog`, worked through in
{doc}`../tutorials/causal-reductionism`.

## Earlier versions

**Oizumi, Albantakis & Tononi (2014).** From the phenomenology to the mechanisms of
consciousness: Integrated Information Theory 3.0. *PLOS Computational Biology*
10(5): e1003588.
[doi:10.1371/journal.pcbi.1003588](https://doi.org/10.1371/journal.pcbi.1003588)

Use `formalism="IIT_3_0"`.

| Figure | Example |
| --- | --- |
| 1A | `iit3_2014_fig1a` |
| 3A, 3B | `iit3_2014_fig3a`, `iit3_2014_fig3b` |
| 4, 6, 8, 9, 10 | `iit3_2014_fig4` |
| 5A, 5B | `iit3_2014_fig5a`, `iit3_2014_fig5b` |
| 16 | `iit3_2014_fig16` |

**Mayner et al. (2018).** PyPhi: A toolbox for integrated information theory. *PLOS
Computational Biology* 14(7): e1006343.
[doi:10.1371/journal.pcbi.1006343](https://doi.org/10.1371/journal.pcbi.1006343)

Describes PyPhi 1.x. The code in the paper has to be
{doc}`ported <../migration/migration-2.0>` to run on PyPhi 2.0.

**Gomez et al. (2021).** Computing integrated information (Φ) in discrete dynamical
systems with multi-valued elements. *Entropy* 23(1): 6.
[doi:10.3390/e23010006](https://doi.org/10.3390/e23010006)

Units with more than two states. Example: `gomez_p53_mdm2`.

(published-values)=
## Where PyPhi's values differ from the published ones

PyPhi's test suite recomputes published values and compares them with the papers:

- IIT 4.0 (2023), Figs. 1, 2, 4, 6, 7 and 8
- Mayner et al. (2026), Fig. 2
- Marshall et al. (2023), Figs. 1–3
- Marshall et al. (2026), Figs. 4–6
- Barbosa et al. (2020), Figs. 2–4
- Albantakis et al. (2019), Figs. 6–13, 15 and 16
- Oizumi et al. (2014), Figs. 12, 14 and 16
- Gomez et al. (2021), Fig. 3A

They agree at the precision printed (some papers cut off the last digit rather than
rounding it), with these exceptions:

| Published | PyPhi | Reason |
| --- | --- | --- |
| IIT 4.0 (2023), Fig. 6B: $\varphi_d$ = 0.7551 for the units d and f | 0.6369 | Misprint: the sum in the figure, 1.5513, needs 0.6369 |
| IIT 4.0 (2023), Fig. 6D: $\Phi$ = 11,452 | 12,395 | Tied distinctions, see below |
| IIT 4.0 (2023), Fig. 7B: 13,111 relations, $\Phi$ = 18.55 | 13,498 relations, $\Phi$ = 19.32 | Tied distinctions, see below |
| IIT 4.0 (2023), Fig. 8C: $\Phi$ = 21.01 for the first network and 3.64 for the second | 24.40 and 3.75 | Tied distinctions, see below |
| Oizumi et al. (2014), Fig. 14: $\Phi$ = 0.5 for AB and 0.5 for BC | 0 and 1 | Units outside the system, see below |
| Oizumi et al. (2014), Fig. 16: $\Phi$ = 0.028 for DE | 0 | Units outside the system, see below |
| Oizumi et al. (2014), Fig. 16: $\Phi$ = 0.028 for FG | 0.069 | Tied purviews, see below |

**Tied distinctions.** In the three figures of IIT 4.0, some mechanisms have several causes
or effects with the same $\varphi$: another state of the same purview, or another purview.
The published values use the one that was listed first. PyPhi uses the combination that gives
the largest $\Phi$, which is the rule in the paper's supplement (S1). $\varphi_s$ and the
number of distinctions are the same as published. See {doc}`../theory/ties`.

**Units outside the system.** To compute causes, the 2014 paper holds these units in the
state that they had one step earlier. PyPhi holds them in their current state, as PyPhi 1.x
does.

**Tied purviews.** In IIT 3.0, several purviews of a mechanism can have the same $\varphi$,
and $\Phi$ depends on which of them is used. PyPhi uses the largest, as the 2014 paper says
(Fig. S1), and among purviews of the same size the first in the order of the units. The paper
has no rule for those. $\Phi$ can therefore change if you list the units in another order.

Fig. 7 of IIT 4.0 (2023) shows two weights that don't give the values printed in it: 0.05 for
the connection from D to A, and 0.2 for the one from each unit to itself. With 0.4 and 0.05, the
weights of `iit4_2023_fig7`, PyPhi gives every $\varphi_d$ in the figure.

Eq. 21 of Mayner et al. (2026) is printed with argmax where the text and PyPhi use
argmin.

## Other examples

`basic`, `xor`, `grid3`, `rule110`, `rule154`, `residue`, `propagation_delay`,
`macro` and `blackbox` are small networks used in tests and demonstrations.
{doc}`examples` shows every one of them.
