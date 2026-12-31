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

# The Φ-structure

The distinctions of a system and the relations that bind them form its **cause-effect
structure**. If the system is a complex, the structure is called a
**$\Phi$-structure**. According to IIT, an experience is identical to the
$\Phi$-structure of a complex: every property of the experience should correspond to a
property of the structure, with nothing added
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465)).

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, (0, 1, 1), subset=("A", "B"))
analysis.ces
```

## Φ measures the size of the structure

**Structure integrated information**, $\Phi$ ("big phi"), is the sum of the integrated
information of all distinctions and all relations (Eq. 59):

$$ \Phi = \sum_{d} \varphi_d \;+\; \sum_{r} \varphi_r. $$

For the pair in the example, the three distinctions sum to 0.73 and the seven relations
to 0.83, giving a total of 1.56. In code, these are `sum_phi_distinctions`,
`sum_phi_relations`, and `big_phi` of `analysis.ces`.

## φₛ and Φ answer different questions

| | System integrated information, $\varphi_s$ | Structure integrated information, $\Phi$ |
| --- | --- | --- |
| Question | How strong a candidate is this set of units for existing as one whole? | How much structure does it specify? |
| Obtained from | The minimum partition of the whole system, and its intrinsic information | A sum over distinctions and relations |
| Used to | Decide which sets of units are complexes | Quantify the structure of a complex |
| In PyPhi | `analysis.phi` | `analysis.big_phi` |

One cannot be calculated from the other, and they are not on the same scale. Because the
number of relations grows so fast, a system with a modest $\varphi_s$ can have an enormous
$\Phi$. PyPhi calculates $\Phi$ for any system that you ask about, even if its
$\varphi_s$ is zero. It measures the structure of an experience only if the system is a
complex, which {meth}`~pyphi.substrate.Substrate.complexes` determines.

## Parts of the structure

Two $\Phi$-structures with the same $\Phi$ can be organized very differently, so the
number is only the start. A part of a $\Phi$-structure is called a **$\Phi$-fold**. The
simplest one is a single distinction together with every relation in which it participates.
This is the $\Phi$-fold of the distinction specified by B:

```{code-cell} python
analysis.ces.fold(["B"])
```

B is the *seed*, the requested distinction. Four of the seven relations include it.
They also bind other distinctions, so only a part of their $\varphi_r$ is counted for B: each
relation's value is divided equally among the distinctions that it binds. This is the
*apportioned* sum. Together with the $\varphi_d$ of B, it yields $\Phi_d$, the contribution of
this distinction to $\Phi$ ([Mayner, Juel & Tononi, 2024](https://arxiv.org/abs/2412.21111),
Eq. 3). The contributions of all three distinctions sum to $\Phi$.

From here you can:

- {doc}`ask questions about the relations <../howto/query-relations>`: which units are
  bound together, and by which distinctions;
- {doc}`visualize the structure <../howto/visualize>`;
- {doc}`compare it <../howto/compare-results>` with the structure of the same network in
  another state, or with other parameters.

{doc}`../reference/symbols` lists the symbols used in the papers, with the names of the
same quantities in PyPhi.
