# Theory

These pages explain what PyPhi computes: each quantity of IIT 4.0, the
postulate it comes from, and the function that returns it. They follow one
small network from beginning to end.

They are not an introduction to the theory's motivation. For that, start with
the [IIT wiki](https://www.iit.wiki). The authoritative sources for the
mathematics are
[Albantakis et al. (2023)](https://doi.org/10.1371/journal.pcbi.1011465) and
[Mayner, Marshall & Tononi (2026)](https://doi.org/10.3390/e28040410).

## From a network to a Φ-structure

:::{div} pp-pages
{doc}`overview`
: The two questions PyPhi answers, the six postulates, and the example used on
  every page.

{doc}`substrate-and-system`
: The causal model, a candidate system in it, and what happens to the units
  outside.

{doc}`intrinsic-information`
: Which past and next state a system specifies, why it also needs alternatives,
  and why deterministic networks have $\varphi_s = 0$.

{doc}`system-integration`
: How $\varphi_s$ measures whether a system is one whole, and how complexes are
  found.

{doc}`distinctions-and-relations`
: What each part of the system specifies, and how those causes and effects
  overlap.

{doc}`phi-structure`
: The complete structure and its total, $\Phi$.
:::

## Further topics

:::{div} pp-pages
{doc}`macro-units`
: How groups of units and longer time steps can be units in their own right.

{doc}`ties`
: How the theory resolves ties when two candidates have the same value, and
  what it leaves open.

{doc}`conditional-independence`
: The one requirement that transition probabilities must satisfy, and what to
  do if yours do not.

{doc}`computational-complexity`
: Why the cost grows so fast, and which options reduce it.

{doc}`algorithms`
: How PyPhi finds exact answers without trying every partition, for readers
  who want to check or extend it.
:::

```{toctree}
:hidden:
:maxdepth: 1

overview
substrate-and-system
intrinsic-information
system-integration
distinctions-and-relations
phi-structure
macro-units
ties
conditional-independence
computational-complexity
algorithms
```
