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

# Example networks

Each example is a function in {mod}`pyphi.examples` that returns a network, ready to analyze:

```python
import pyphi

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
result = pyphi.analyze(substrate, state=(0, 1, 1))
```

This is a good starting point; the tutorials and guides use it as well, making it easy to
compare results.

- To find the network of a figure in a paper, see {doc}`papers`.
- In the current version of IIT, $\varphi_s$ is 0 for every deterministic network
  ({ref}`deterministic-systems`). Choose a probabilistic network to observe nonzero values.
- A function ending in `_system` returns the network in a specific state as a
  {class}`pyphi.System`.

In the diagrams, an arrow from A to B indicates that the next state of B depends on A.
Thicker arrows represent stronger influences on the transition probabilities of B.

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/example_gallery.py
```

## Small networks

```{code-cell} python
:tags: [remove-input]

gallery(
    "iit4_2023_fig1a",
    "grid3",
    "basic",
    "basic_noisy_selfloop",
    "xor",
    "rule110",
    "rule154",
    "residue",
    "mayner_2026_monad",
    "differentiation_micro_1",
)
```

## How connections shape a complex

{doc}`/tutorials/network-architectures` compares the five networks of Figure 6, and
{doc}`/tutorials/recursive-exclusion` shows how a network divides into complexes.

```{code-cell} python
:tags: [remove-input]

gallery(
    "iit4_2023_fig6a",
    "iit4_2023_fig6b",
    "iit4_2023_fig6c",
    "iit4_2023_fig6d",
    "iit4_2023_fig6e",
    "marshall_2023_fig1",
    "marshall_2023_fig2",
    "marshall_2023_fig3",
)
```

## Inactive and inactivated units

```{code-cell} python
:tags: [remove-input]

gallery("iit4_2023_fig7", "iit4_2023_fig7_inactivated")
```

## Larger units

The complex of this network is a single macro unit composed of both micro units, which a
search across grains identifies. {doc}`/howto/grain-search` and {doc}`/tutorials/macro`
present larger networks with macro units.

```{code-cell} python
:tags: [remove-input]

gallery("marshall_2026_fig4")
```

The following networks were constructed for earlier versions of the theory that did not
require the constituents of a macro unit to form an integrated whole. IIT 4.0 imposes this
requirement, and the groupings defined here do not satisfy it, so a search across grains
does not identify them.

```{code-cell} python
:tags: [remove-input]

gallery("macro", "blackbox", "propagation_delay")
```

## Units with more than two states

```{code-cell} python
:tags: [remove-input]

gallery("gomez_p53_mdm2", "ac_2019_three_candidate_election")
```

## Causes of an event

These are for the analysis of actual causation ({doc}`/tutorials/actual-causation`).

```{code-cell} python
:tags: [remove-input]

gallery("actual_causation", "disjunction_conjunction", "frog")
```

Two additional examples represent single-step state transitions ready for
{func}`pyphi.actual.account`: {func}`~pyphi.examples.prevention_transition`, in which one
unit prevents another from having an effect, and {func}`~pyphi.examples.frog_transition`,
the moment at which the simulated frog reacts to a super-bug.

## Networks of the IIT 3.0 paper

To reproduce the published values, analyze these networks with IIT 3.0
({doc}`/howto/earlier-versions`).

```{code-cell} python
:tags: [remove-input]

gallery(
    "iit3_2014_fig1a",
    "iit3_2014_fig3a",
    "iit3_2014_fig3b",
    "iit3_2014_fig4",
    "iit3_2014_fig5a",
    "iit3_2014_fig5b",
    "iit3_2014_fig16",
)
```

## Matrices

Two transition probability matrices illustrate conditional independence
({doc}`/theory/conditional-independence`). PyPhi rejects
{func}`~pyphi.examples.cond_depend_tpm`, in which two units are dependent within the
same time step. {func}`~pyphi.examples.cond_independ_tpm` reproduces the same dynamics in
a conditionally independent form by including a third unit as their common cause.

```{code-cell} python
:tags: [remove-cell]

check_complete(
    "prevention_transition", "frog_transition", "cond_depend_tpm", "cond_independ_tpm"
)
```

`pyphi.examples.catalog()` returns the names and descriptions of the networks in Python.
