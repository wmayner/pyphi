# Tutorials

Tutorials are longer walkthroughs of real examples, most of them from the IIT papers. They
assume that you have completed {doc}`../getting-started/index`. Start with the first one.
After that, read them in any order. The tutorial on causal grains is the most demanding.

You can download each page as a notebook or open it in Colab. The notebooks also contain the
code for the figures. On one core, each of them runs in less than half a minute.

:::{div} pp-pages
{doc}`recursive-exclusion`
: How to find the complexes of a network, and why a set of units with a high $\varphi_s$ can
  still fail to be one.

{doc}`network-architectures`
: Why some networks form a single complex and others divide into several. You compare small
  networks from the IIT 4.0 paper and change one connection until a network divides.

{doc}`actual-causation`
: What caused an event, what it caused in turn, and how strongly. The examples are networks of
  logic gates.

{doc}`causal-reductionism`
: Three simulated frogs escape from the same predator. In one of them, two neurons detect it
  together, although neither does so alone.

{doc}`macro`
: Whether two coupled neurons are two units or one, and how long a time step is. You compare
  systems built from single neurons, groups of neurons, or multi-step updates.

{doc}`worked-example`
: The network that introduces IIT 4.0, with the values of φ in Figures 1, 2, and 4 of the
  paper. Read it with the paper beside you.

{doc}`IIT 4.0 demo notebook <../examples/IIT_4.0_demo>`
: The notebook published with the IIT 4.0 paper. It works through the algorithm step by step
  and derives the values in Figures 1, 2, and 4.
:::

```{toctree}
:hidden:
:maxdepth: 1

recursive-exclusion
network-architectures
actual-causation
causal-reductionism
macro
worked-example
IIT 4.0 demo notebook <../examples/IIT_4.0_demo>
```
