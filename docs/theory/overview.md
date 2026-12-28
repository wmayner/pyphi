# What PyPhi computes

Integrated information theory (IIT) starts from experience. It identifies the
properties that every experience has, and asks what the physical substrate of an
experience must be like to account for them. It answers in terms of
**cause-effect power**: the power to be affected by something and to have an effect on
something, or, in the words of the theory, to *take and make a difference*.

PyPhi does the calculation. For a network of units in a given state, it
answers two questions:

1. **Which sets of units exist as one whole?** Every set of units is a candidate, and
   *system integrated information*, $\varphi_s$, measures how strong a candidate it is. The
   set with the highest $\varphi_s$ is a *complex*. It excludes every set that shares a unit
   with it, and the next complex is found among those that remain. According to IIT, every
   experience has a complex as its physical substrate. (In PyPhi, a *substrate* is the
   whole network, in which the complexes are found.)
2. **What is the structure of that whole?** The *distinctions* and *relations*
   specified by a complex form its *$\Phi$-structure*. According to IIT, this structure
   corresponds to the quality of the experience: what it is like. Its size, *structure
   integrated information* $\Phi$, corresponds to the quantity.

For the reasoning behind the theory, start with the [IIT wiki](https://www.iit.wiki).
The mathematics is defined in
[Albantakis et al. (2023)](https://doi.org/10.1371/journal.pcbi.1011465) and
[Mayner, Marshall & Tononi (2026)](https://doi.org/10.3390/e28040410), and
{doc}`../reference/papers` lists where PyPhi follows each paper.

## What it starts from

The calculation needs two things from you:

- **A model of the network**: how likely each unit is to be in each of its states next,
  for every state that the network could be put in.
- **The current state** of the network.

Any model that gives these probabilities will do, such as model neurons or a gene network,
as long as something in it is left to chance. In ordinary logic gates and most cellular
automata, every state has only one possible next state. Such a network leaves itself no
alternatives, and its $\varphi_s$ is zero, however the units are connected
({ref}`deterministic-systems`).

How often the network is in each of its states doesn't matter. IIT asks what the units
*can* do to each other, and not what they usually do, so every state counts equally.

## From postulates to code

IIT states what a substrate of consciousness must be like in the form of *postulates*.
There has to be cause-effect power at all (existence), and it has to be exerted within the
system and upon itself (intrinsicality). It also has to be specific (information), unitary
(integration), definite (exclusion) and structured (composition). In the calculation, each
postulate becomes a question about a set of units:

| Postulate | The question | Where PyPhi answers it | Page |
| --- | --- | --- | --- |
| Existence | Do the units take and make a difference at all? | The transition probabilities of a {class}`~pyphi.substrate.Substrate` | {doc}`substrate-and-system` |
| Intrinsicality | Do they do so within the system itself? | A {class}`~pyphi.system.System`. The units outside it are {term}`background units`: they influence it, but aren't part of it | {doc}`substrate-and-system` |
| Information | Which past state and which next state do they pick out, and from how many alternatives? | The specified cause and effect state, and the intrinsic information | {doc}`intrinsic-information` |
| Integration | Do they pick these out as one whole, or could separate parts do the same? | The minimum partition, and $\varphi_s$ | {doc}`system-integration` |
| Exclusion | Exactly which units belong to the system? | The search for complexes | {doc}`system-integration` |
| Composition | What do the units of the system pick out one by one and in groups? | The distinctions, the relations and $\Phi$ | {doc}`distinctions-and-relations` |

## The example on these pages

All of these pages use the network that introduces the theory in the 2023 paper (Figs. 1,
2 and 4) and in {doc}`../getting-started/index`. The paper analyzes two of its three
units, A and B, while A is OFF and B and C are ON. It writes the pair as "aB", with a
lowercase letter for a unit that is OFF.

PyPhi {doc}`reproduces the numbers <../tutorials/worked-example>` that the paper gives for
the pair, except for one. The paper has $\varphi_s$ = 0.17, and PyPhi has 0.04, because the
definition of $\varphi_s$ was extended in 2026:

- **In 2023**, $\varphi_s$ was how much less the units would specify their cause and their
  effect if they were divided. For the pair, that is 0.17.
- **Since 2026**, a system must also have alternatives to the states that it specifies. The
  pair has almost none: its next state is nearly certain. This limits $\varphi_s$ to 0.04.

The distinctions, the relations and $\Phi$ are the same under both definitions. PyPhi uses
the current one unless you {doc}`ask for an earlier one <../howto/earlier-versions>`.
