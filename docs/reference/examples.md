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

Start with this one. The tutorials and guides use it too, so you can compare your results
with theirs.

- To find the network of a figure in a paper, see {doc}`papers`.
- In the current version of IIT, $\varphi_s$ is 0 for every deterministic network
  ({ref}`deterministic-systems`). Choose a probabilistic one to see other values.
- A function that ends in `_system` returns the network in one state, as a
  {class}`pyphi.System`.

In the drawings, an arrow from A to B means that the next state of B depends on A. The
thicker the arrow, the more A can change the probabilities of B.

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

The complex of this network is a single macro unit, made of both of its units. A search
across grains finds it. {doc}`/howto/grain-search` and {doc}`/tutorials/macro` have larger
networks with macro units.

```{code-cell} python
:tags: [remove-input]

gallery("marshall_2026_fig4")
```

The next networks were made for versions of the theory that did not require the units
inside a macro unit to form an integrated whole. IIT 4.0 does, and the groups described
here don't, so a search across grains does not find them.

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

Two more examples are changes from one state to the next, ready for
{func}`pyphi.actual.account`: {func}`~pyphi.examples.prevention_transition`, in which one
unit prevents another from having an effect, and {func}`~pyphi.examples.frog_transition`,
the moment at which the simulated frog reacts to a super-bug.

## Networks of the IIT 3.0 paper

To reproduce the paper's values, analyze them with that version of the theory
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

Two transition probability matrices show what conditional independence means
({doc}`/theory/conditional-independence`). PyPhi rejects
{func}`~pyphi.examples.cond_depend_tpm`, in which two units depend on each other within the
same time step. {func}`~pyphi.examples.cond_independ_tpm` gives them the same dynamics in a
form that PyPhi accepts, with a third unit as their common cause.

```{code-cell} python
:tags: [remove-cell]

check_complete(
    "prevention_transition", "frog_transition", "cond_depend_tpm", "cond_independ_tpm"
)
```

`pyphi.examples.catalog()` returns the names and descriptions of the networks in Python.
