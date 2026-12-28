---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Getting started

{download}`Download this page as a Jupyter notebook <index.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/getting-started/index.ipynb)

This page takes you from installing PyPhi to a first complete result. You will
analyze the small network that introduces IIT 4.0
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465), Fig. 1A),
find which of its units form a whole, look at the causes and effects within it, and
then do the same for a network of your own. It takes about ten minutes. You need basic
Python, and should know what a conditional probability and a logarithm are.

(install-pyphi)=
## Install

PyPhi 2.0 is a **development preview**, installed from GitHub. You need
Python 3.13 or later and [Git](https://git-scm.com/downloads). The release on
PyPI is still [PyPhi 1.x](https://pyphi.readthedocs.io/en/1.2.0/), whose names
are different from the ones on these pages.

**With uv.** [Install uv](https://docs.astral.sh/uv/getting-started/installation/),
then start a project:

```bash
uv init --bare --python 3.13 my-iit-project
cd my-iit-project
uv add "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
uv run python
```

**With pip.** In a new, activated virtual environment or conda environment:

```bash
python -m pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
```

To add plots, write `pyphi[visualize]` in place of the first `pyphi`. If you also
want to use IIT 3.0, write `pyphi[visualize,emd]`. {doc}`../platforms` lists the other
extras and the supported systems.

## Build a substrate

```{code-cell} python
:tags: [remove-cell, skip-execution]

import sys
from importlib.util import find_spec

if sys.version_info < (3, 13):
    raise RuntimeError("Select a Python 3.13 or newer kernel before running this notebook.")

if find_spec("pyphi") is None:
    %pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"

import pyphi

if not hasattr(pyphi, "Unit"):
    raise RuntimeError("This notebook needs the PyPhi 2.0 preview. Use a fresh kernel with the installation above.")
```

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False  # these examples are too quick to need them
```

A **{term}`substrate`** is a set of units that influence one another, together
with the probability of what each unit does next. PyPhi comes with the
networks used in the IIT papers. This one has three units, A, B and C, each of
which can be OFF (0) or ON (1):

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
substrate
```

The first table shows which units influence which. The rows are the sources: A
influences all three units, and C influences B and itself. The second table is the
*transition probability matrix*, or TPM. Each row is a current state of the three
units, and gives the probability that each unit is ON one step later. In the first
row, for example, all three units are OFF, and B will be ON with probability 0.77.
One column for each unit is enough, because IIT {doc}`requires
<../theory/conditional-independence>` that the units change independently of one another,
given the current state.

None of these probabilities is 0 or 1, so nothing in this network is certain. That
matters: in a network in which nothing is left to chance, the quantity that comes next,
$\varphi_s$, is always zero ({ref}`why, and what to do if yours is one <no-noise>`).

## Find the units that form a whole

Integrated information belongs to a set of units *in a particular state*. That state
says something about the past and about what comes next, because it makes some states of
the units more likely than others. The past state and the next state that it points to
most strongly are its cause and its effect. In the words of IIT, the units {term}`specify`
them. Take the state studied in the paper: A is OFF, and B and C are ON.

Do the units specify them as one whole, or could separate parts do the same? The *system
integrated information*, **$\varphi_s$**, measures how strong a candidate a set of units is
for existing as one whole. It is above zero only if two conditions hold:

- *The units are integrated.* However you divide them, the parts specify less than the
  whole: they say less about their past and their next state than the units do together.
- *They have alternatives.* Their state leaves open more than one past and more than one
  next state.

In nearly all cases, the weaker of the two sets the value ({ref}`the exact rule
<what-determines-phi-s>`). Take A and B, for example. In the table, the row (0,1,1) is the
current state. It says that A will be ON with a probability of 0.97, and that B will almost
certainly be OFF. So the most likely next state of the pair has a probability of 0.97.

- Cut the connection from A to B, the one that makes the least difference here. What B does
  next is then an average over both states of A, and the probability of the same next state
  falls to 0.86. The loss is 0.97 · log₂(0.97 / 0.86) = 0.17. (For the cause it is 0.24, and
  the smaller one counts.)
- A next state that is 97% certain leaves hardly any alternative: −log₂ 0.97 = 0.04.

The smaller of the two is the $\varphi_s$ of the pair, 0.04. The next cell computes it for every
set of units, and lists the sets for which it is above zero. They are called *irreducible*, and
the result for one set is a *system irreducibility analysis*, or SIA:

```{code-cell} python
state = (0, 1, 1)


def names(network, system):
    return [network.unit_labels[i] for i in system.unit_indices]


for candidate in substrate.irreducible_sias(state):
    print(names(substrate, candidate), "φ_s =", round(candidate.phi, 4))
```

So five of the seven sets could be a whole. But IIT holds that a unit can't belong to two
wholes at once, so sets that overlap compete. The one with the highest $\varphi_s$ is a **{term}`complex`**,
which means that it exists as one whole. Here it is C by itself. Every set that shares a
unit with it is excluded, so the three units together are out. The same rule is applied to
what remains, and the pair A and B is the second complex.
{meth}`~pyphi.substrate.Substrate.complexes` does all of this for you:

```{code-cell} python
for complex_ in substrate.complexes(state):
    print(names(substrate, complex_), "φ_s =", round(complex_.phi, 4))
```

That a single unit comes first may be surprising. It can't be divided, so by definition it is
one whole, and its $\varphi_s$ depends only on how strongly it specifies its own past and next
state, and on its alternatives. But there isn't much to see inside it, so the next section
looks at the pair.

(first-structure)=
## Look inside a complex

{func}`pyphi.analyze` takes a closer look at one set of units. The state is still the one of
the whole network, because C influences the pair from outside:

```{code-cell} python
pair = pyphi.analyze(substrate, state, subset=("A", "B"))

print("φ_s =", round(pair.phi, 4))
print("Φ =", round(pair.big_phi, 4))
```

The second number, **$\Phi$**, is the *structure integrated information*. It is the Φ that
articles about IIT usually mean. Within the whole,
single units and groups of units have causes and effects of their own, and these overlap.
Together they make up the *cause-effect structure*, and $\Phi$ is its size. The structure of
a complex is called its **$\Phi$-structure**. It is made of two kinds of thing:

- **Distinctions.** A distinction is a unit or a group of units, called its *mechanism*,
  with the cause and the effect that it specifies. These are states of particular units,
  the *cause purview* and the *effect purview*.
- **Relations.** Where causes or effects overlap, a relation binds them together. It can
  bind any number of distinctions, or just the cause and the effect of a single one.

Display the result to see them:

```{code-cell} python
pair
```

This structure has three distinctions and seven relations. In the table, letters show
states: `a` means that A is OFF and `B` that B is ON.

Take the first distinction, that of A. You can read its cause from the table of
probabilities above. A comes ON with a probability of at least 0.88 if B was ON, and of at
most 0.12 if B was OFF. Now that A is OFF, B was therefore very likely OFF one step earlier,
with a probability of 0.93. Without A, it would be 0.5. IIT asks what the units *can* do to
each other, not what they usually do, so it counts all past states as equally likely. In
this way, A being OFF specifies the cause `b`. This is what the current state of A says
about the past, whether or not B was really OFF.

Each part of the structure has an integrated information, or $\varphi$, of its own:

- $\varphi_d$ of a distinction says how much of its cause and its effect would be lost
  if the mechanism were cut off from them. For the cause of A, that is
  0.93 · log₂(0.93 / 0.5) = 0.83. The effect of A is that B will be OFF. While C is ON, the
  probability of that is 0.997 with A OFF, and 0.79 if nothing is known about A, which gives
  0.997 · log₂(0.997 / 0.79) = 0.33. The smaller of the two is its $\varphi_d$. (A group of
  units can be cut off in several ways. Then the one that loses least counts.)
- $\varphi_r$ of a relation says how much of its distinctions' $\varphi_d$ falls on the
  units that their causes and effects have in common. The cause and the effect of A are both
  `b`. They overlap completely, so the relation between them has all of the 0.33.

$\Phi$ is the sum of them all: 0.728 for the three distinctions and 0.835 for the seven
relations, which makes 1.563. The unit of all these values is the {term}`ibit`, a bit of
information weighted by a probability, as in the calculation for A. According to IIT, the
$\Phi$ of a complex corresponds to the quantity of its experience. That is a claim about
physical systems, not about models like this one ({doc}`../howto/faq`).

In the lower part of the card, *MIP* is the minimum information partition: the way of
dividing the units that makes the least difference. {doc}`Read a result
<../howto/read-result>` explains the other rows.

:::{note}
The paper gives $\varphi_s$ = 0.17 for this pair, because the definition of 2023 asked only
whether the units are integrated. The condition that they have alternatives was added in 2026
([Mayner, Marshall & Tononi](https://doi.org/10.3390/e28040410), three of the authors of
IIT 4.0 and of PyPhi). {doc}`../howto/earlier-versions` shows how to get the value of the
paper.
:::

## Analyze a network of your own

Suppose two units copy each other: A becomes what B was, and B becomes what A
was, each with probability 0.9. Write one row for each current state and one
column for each unit, giving the probability that the unit will be ON. The
**first unit changes fastest** from row to row:

```{code-cell} python
import numpy as np

tpm = np.array([
    # A    B      will be ON when (A, B) is
    [0.1, 0.1],  # (0, 0)
    [0.1, 0.9],  # (1, 0)
    [0.9, 0.1],  # (0, 1)
    [0.9, 0.9],  # (1, 1)
])
copies = pyphi.Substrate(tpm, unit_labels=("A", "B"))
```

The order of the rows is the most common mistake in setting up a network, so
check one that you can work out by hand. When A is OFF and B is ON, A should
turn ON and B should turn OFF:

```{code-cell} python
copies.tpm.to_pandas().loc[(0, 1)]
```

Now analyze it, and check whether the pair is a complex:

```{code-cell} python
result = pyphi.analyze(copies, (0, 1))
print("φ_s =", round(result.phi, 4), "  Φ =", round(result.big_phi, 4))

for complex_ in copies.complexes((0, 1)):
    print("complex:", names(copies, complex_))
```

The two units form one complex. Is a $\varphi_s$ of 0.30 high? Two units that are ON or
OFF can reach at most 0.75, but there is no value above which IIT calls a system highly
integrated. The values are there to be compared: between sets of units, between states,
or between networks, always with the same version of IIT. This pair, for example, has a
higher $\varphi_s$ than A and B in the first network because it has more alternatives. Its
most likely next state has a probability of 0.81, and theirs 0.97.

(no-noise)=
### Networks without noise

Try other probabilities. If the units copy each other more reliably, with 0.99 and 0.01 in
the matrix, $\varphi_s$ falls to 0.03. If they never fail, with 1 and 0, it is zero.
Shouldn't more reliable connections make a stronger whole? They do make the units more
integrated. That is measured in the way of an experimenter, who puts the pair in each of its
states and sees that every change in A changes B. But the pair itself is in only one of these
states, and its alternatives are what can still follow from that one. If only one next state
can, then from the pair's own perspective there is a single option, and no difference to be
made. And to exist, according to IIT, is to make a difference.

The same is true of every network without noise, for example one made of ordinary logic
gates. {ref}`Can I add noise to a deterministic network? <faq-noise>` says what to do if
yours is one, and {doc}`../theory/intrinsic-information` has the details.

### Larger networks

The time that an analysis takes grows faster than exponentially with the number of
units. On one core, a complete one takes about a minute for eight units, and several
times longer for each further unit. Finding all complexes takes a few minutes in a network
of twelve. {doc}`Estimate the cost <../howto/estimate-cost>` before you analyze more than
six or seven units. If your network is larger, you can still analyze
{doc}`a small set of units in it <../howto/large-systems>`. That tells you how strong a
candidate this set is and what structure it has, but not whether it is a complex.

## Save the result

Keep what you compute. {func}`~pyphi.save` writes any PyPhi result to a file and
{func}`~pyphi.load` reads it back:

```{code-cell} python
pyphi.save(result, "copies.json")
pyphi.load("copies.json") == result
```

```{code-cell} python
:tags: [remove-cell]

from pathlib import Path

Path("copies.json").unlink()
```

`result.distinctions.to_pandas()` gives you the distinctions as a table, and
{doc}`../howto/export` shows how to export other results.

## Where to go next

- {doc}`Build a substrate <../howto/build-substrate>` from connection weights, a
  function for each unit, or recorded data.
- {doc}`Read a result <../howto/read-result>`: what each row means, what you can
  conclude from it, and {ref}`what to do when φₛ is zero <zero-system-phi>`.
- {doc}`Questions and answers <../howto/faq>`, for example whether a high $\Phi$ means
  that a network is conscious.
- {doc}`Follow a tutorial <../tutorials/index>`: see how a network divides into complexes and
  how one connection can change that, or {doc}`reproduce figures <../tutorials/worked-example>`
  of the IIT 4.0 paper with the network from this page.
- {doc}`What PyPhi computes <../theory/overview>`: where these quantities come from,
  and how the postulates of IIT become calculations.
