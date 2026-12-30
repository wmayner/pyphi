# PyPhi

```{raw} html
<p class="pp-tagline">The toolbox for Integrated Information Theory</p>
```

PyPhi is a Python library for [Integrated Information Theory](https://www.iit.wiki)
(IIT), a theory of consciousness. You describe a small network of interacting
units and the state it is in. PyPhi finds which of the units form one whole, and
works out the structure of causes and effects within it.

You can't read this off the connections, or off the activity. The three units below, for
example, are connected in a loop, but in this state they aren't one whole. They form two:
C by itself, and the pair of A and B.
{ref}`What can PyPhi tell me about my network? <faq-my-network>`

```{raw} html
:file: _templates/home-figure.html
```

```python
import pyphi

# The network of Fig. 1A in the IIT 4.0 paper, with A OFF and B and C ON
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)

substrate.complexes(state)   # the wholes: C, and A with B

analysis = pyphi.analyze(substrate, state, subset=("A", "B"))
analysis.phi                 # φₛ ≈ 0.04, system integrated information
analysis.big_phi             # Φ ≈ 1.56, structure integrated information
analysis.distinctions        # the causes and effects of its parts
```

**$\varphi_s$** measures how strong a candidate a set of units is for existing as one whole.
**$\Phi$** is the size of the structure of causes and effects within it. According to IIT, it
corresponds to the quantity of experience, but only in a physical system:
{ref}`a model isn't conscious <faq-conscious>`.

If you know the paper: its 0.17 for $\varphi_s$ follows the definition of 2023. PyPhi uses the
current one, from 2026, unless you {doc}`ask for an earlier one <howto/earlier-versions>`.

## Install

These pages describe the **PyPhi 2.0 development preview**. It needs Python
3.13 or later and Git:

```bash
python -m pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@main"
```

{ref}`Installation <install-pyphi>` covers uv, conda and the optional extras.
The release on PyPI is still 1.x, which has
[its own documentation](https://pyphi.readthedocs.io/en/1.2.0/).

## Where to start

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} {octicon}`rocket` Getting started
:link: getting-started/index
:link-type: doc
Install PyPhi and compute your first φ.
:::

:::{grid-item-card} {octicon}`book` Tutorials
:link: tutorials/index
:link-type: doc
Learn the library through worked, executable examples.
:::

:::{grid-item-card} {octicon}`tools` How-to guides
:link: howto/index
:link-type: doc
Build a substrate, read a result, size a run, configure, parallelize, export.
:::

:::{grid-item-card} {octicon}`beaker` Theory
:link: theory/index
:link-type: doc
How IIT's mathematics maps onto PyPhi's types and functions.
:::

:::{grid-item-card} {octicon}`list-unordered` Reference
:link: reference/index
:link-type: doc
The API reference, the glossary, configuration options, and conventions.
:::

:::{grid-item-card} {octicon}`arrow-switch` Migration
:link: migration/index
:link-type: doc
Moving to PyPhi 2.0 from earlier versions and related tools.
:::

:::{grid-item-card} {octicon}`pencil` Build a substrate
:link: howto/build-substrate
:link-type: doc
Describe a network by its transition probabilities, its connection weights, a function
for each unit, or recorded data.
:::

:::{grid-item-card} {octicon}`search` Read a result
:link: howto/read-result
:link-type: doc
What the rows of a result mean, and what you can conclude from them.
:::

:::{grid-item-card} {octicon}`graph` Papers and examples
:link: reference/papers
:link-type: doc
The networks behind the figures in the IIT papers, ready to analyze.
:::
::::

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`book` Learn IIT with an AI assistant
:link: howto/ai-assistants
:link-type: doc
IIT Expert answers questions about the theory from its primary literature, with
citations. A work in progress.
:::

:::{grid-item-card} {octicon}`dependabot` Compute with an AI assistant
:link: howto/mcp-server
:link-type: doc
PyPhi's MCP server lets an assistant build substrates, size runs, and analyze
them. This site is also readable by AI agents.
:::
::::

## What PyPhi can do

:::{div} pp-pages
{doc}`Analyze a system <getting-started/index>`
: Compute $\varphi_s$, the distinctions and relations, and $\Phi$, exactly.

{doc}`Find the complexes of a network <tutorials/recursive-exclusion>`
: Compare every set of units, and find those that form one whole according to IIT.

{doc}`Work across scales <tutorials/macro>`
: Compare single units with groups of units and with longer time steps, and find
  the level at which $\varphi_s$ is highest.

{doc}`Trace actual causes <tutorials/actual-causation>`
: Find out what caused a particular event in the network, and what it caused in turn.

{doc}`Measure perception and matching <howto/matching>`
: Measure how much structure a stimulus triggers in a system, and whether the stimuli
  of its own environment trigger more than random ones do.

{doc}`Start from data <howto/estimate-from-data>`
: Estimate a network from observed transitions, and how uncertain its results are.

{doc}`Run many analyses <howto/sweep>`
: Sweep over states, subsets and parameters, on a laptop or a
  {doc}`cluster <howto/campaigns>`.
:::

By default, the computation is exact, and its cost grows faster than exponentially with
the number of units. On one core, a full cause-effect structure takes about a minute for
eight units, the search for all complexes up to a minute in a network of twelve, and
$\varphi_s$ of a single system up to half a minute for eighteen.
{doc}`Estimate the cost <howto/estimate-cost>` before a large analysis.
{doc}`howto/large-systems` describes what you can compute beyond those sizes.

## Cite and contribute

If PyPhi contributes to your research, please cite the
[software paper](https://doi.org/10.1371/journal.pcbi.1006343) and the papers
that define the theory; {doc}`citing` has the references and BibTeX. Ask
questions in [GitHub Discussions](https://github.com/wmayner/pyphi/discussions),
report bugs in the [issue tracker](https://github.com/wmayner/pyphi/issues), and
see {doc}`contributing` to help with the code or these pages.

```{toctree}
:hidden:
:maxdepth: 2

getting-started/index
tutorials/index
howto/index
theory/index
reference/index
migration/index
```
