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

This page installs PyPhi and then walks through a complete computation end to
end: build a small {term}`substrate` from the IIT 4.0 paper, analyze it in a chosen
state, read off the integrated information $\varphi_s$ and the associated
$\Phi$-structure, and save the result to disk. After installing, the walkthrough
takes about ten minutes.

(install-pyphi)=
## Installation

These instructions use a tested **2.0 development build**. The current PyPI
stable release is [PyPhi 1.x](https://pyphi.readthedocs.io/en/1.2.0/).
Use Python 3.13 or newer and [Git](https://git-scm.com/downloads).
For a notebook, start with a fresh kernel and run the installation cell.

### Using uv

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then run
these commands in a terminal. They also work in PowerShell.

```bash
uv init --bare --python 3.13 my-iit-project
cd my-iit-project
uv add "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
uv run python
```

### Using pip

In a fresh, activated virtual environment or conda environment, run

```bash
python -m pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
python
```

### Optional features

Use `pyphi[visualize,emd]` in place of `pyphi` before the `@` in either
install command to add plots and Earth Mover's Distance. Other extras are
`xarray` for labeled arrays, `parquet` for tables, `cluster` for Dask and
`mcp` for AI assistants. See {doc}`../platforms` for supported environments.

## Your first computation

Start by importing the package. Turning off the progress bars keeps the output
readable here; leave them on for real computations, where they are helpful.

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

pyphi.config.progress_bars = False
```

### Build a substrate

A {class}`~pyphi.substrate.Substrate` is a set of interacting units defined by a
transition probability matrix and a connectivity matrix. PyPhi ships the
example systems used in the IIT literature; we will use the three-unit network
the IIT 4.0 paper introduces the theory with (Albantakis et al. 2023, Fig 1A) —
three units `A`, `B`, and `C`, each a noisy logistic function of its inputs.

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
substrate
```

The connectivity matrix shows which units influence which, and the transition
probability matrix gives the probability that each unit turns on given the
current state of the system. Note the probabilities are strictly between 0
and 1: the network is probabilistic, not deterministic.

### Analyze a state

Integrated information is a property of a substrate *in a particular state*. We
use the state analyzed in the paper — `A` off, `B` and `C` on — ordered
`(A, B, C)`, and hand it, together with the substrate, to
{func}`~pyphi.analyze`.

```{code-cell} python
state = (0, 1, 1)
analysis = pyphi.analyze(substrate, state)
analysis
```

That single call runs the whole analysis of the three-unit system: it measures
the system's irreducibility, finds its distinctions, and computes their
relations.

### Read the results

The scalar `analysis.phi` is $\varphi_s$, the system integrated information —
how much the system, as a whole, is irreducible to its parts.

```{code-cell} python
round(analysis.phi, 4)
```

The value is positive: the three units hang together as one system. (It
reproduces the value published in the paper's Fig 1E for this system, 0.13.)

### Find the complexes

Not every subset of units exists as a whole of its own. Subsets *compete*:
accept the candidate with the highest $\varphi_s$, exclude every candidate that
overlaps it, and repeat on the candidates that remain. The accepted subsets are
the **{term}`complexes <complex>`**.
{meth}`~pyphi.substrate.Substrate.complexes` runs that competition over every
subset:

```{code-cell} python
for complex_ in substrate.complexes(state):
    print(complex_.unit_indices, round(float(complex_.phi), 4))
```

The substrate condenses into two complexes: the single unit `C`, and the pair
`{A, B}` — the complex the paper features in Fig 1E, written "aB". (Its
$\varphi_s$ here differs from the published value; see the {doc}`worked
example </tutorials/worked-example>`.) Every other candidate, including the full three-unit system we just
analyzed, is excluded by one of these two. This is IIT's exclusion postulate
in action: $\varphi_s > 0$ makes a candidate *eligible*; the competition then
proceeds recursively — the strongest candidate claims its units first, and
the remaining candidates compete over what is left, which is how aB can be a
complex even though the full system's $\varphi_s$ is larger.

### The Φ-structure

The richer object is the $\Phi$-structure, available as `analysis.ces` (a
{class}`~pyphi.models.ces.CauseEffectStructure`). It is the collection of
*distinctions* — the irreducible mechanisms the system specifies — together
with the *relations* among them.

```{code-cell} python
ces = analysis.ces
print("distinctions:", len(ces.distinctions))
print("relations:   ", ces.relations.num_relations())
```

Its `big_phi` attribute is the structure integrated information $\Phi$, the
summed $\varphi$ of the distinctions and relations.

```{code-cell} python
round(float(ces.big_phi), 4)
```

Every row of the card that `analysis` prints is explained in
{doc}`Read a result <../howto/read-result>`.

### Save the result

Analyses can be expensive, so it is worth saving them. {func}`~pyphi.save`
writes any PyPhi result object to JSON, and {func}`~pyphi.load` reads it back.

```{code-cell} python
pyphi.save(ces, "ces.json")
```

## Check a model of your own

Here is the whole workflow for two noisy copies. A reads B and B reads A.
Each unit copies its input with probability 0.9. Each row of its table
lists the probabilities of OFF and ON, given one state of its parent.

```{code-cell} python
import numpy as np

copy = np.array([[0.9, 0.1], [0.1, 0.9]])
pair = pyphi.Substrate.from_factors(
    [copy, copy], parents=[(1,), (0,)], unit_labels=("A", "B")
)
start = (0, 1)
np.testing.assert_allclose(pair.tpm.row(start), [[0.1, 0.9], [0.9, 0.1]])
assert np.isclose(pair.tpm.transition_probability(start, (1, 0)), 0.9 * 0.9)
```

The hand check matters. In state `(0, 1)`, A should switch on and B
should switch off. Both succeed together with probability 0.81.

```{code-cell} python
with pyphi.config.override(**pyphi.iit4_2026):
    estimate = pyphi.estimate_analysis(pair)
    print(estimate)
    result = pyphi.analyze(pair, start)
    print(result.system_phi, result.structure_phi)
    print([c.unit_indices for c in pair.complexes(start)])
```

The pair forms a single complex. Inspect `result.ces.distinctions` to
see which mechanisms contribute. Keep the analysis settings and reading
status with the quantities when exporting them.

```{code-cell} python
table = result.to_pandas()
table[["formalism", "state", "phi", "big_phi", "reading_status", "composition_certified"]]
```

## Where to go next

That is a full PyPhi computation. From here:

- To analyze a network of your own, {doc}`build a substrate
  <../howto/build-substrate>` from a transition probability matrix, a weight
  matrix, or a function per unit.
- The {doc}`worked example <../tutorials/worked-example>` follows this same
  network through the paper's Figures 1, 2, and 4, reproducing the published
  numbers.
- The theory page {doc}`../theory/overview` explains what these quantities mean
  and how they are defined.
- Deterministic networks have $\varphi_s = 0$, because they provide
  themselves no alternatives; {doc}`../theory/intrinsic-information`
  explains why.
