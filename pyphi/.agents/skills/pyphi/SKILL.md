---
name: pyphi
description: >-
  Use when writing, reading, or running any code that imports pyphi: building
  a Substrate or a transition probability matrix, calling analyze(), estimating
  the cost of a long run, and explaining or saving results. Covers the PyPhi 2.0
  API. PyPhi 2.0 renamed most of PyPhi 1.x without aliases, so code written from
  memory of older versions does not run.
---

# PyPhi

PyPhi computes the quantities of Integrated Information Theory (IIT). This skill covers the
software. For questions about the theory, use the `iit-expert` skill of the IIT Expert plugin
(https://learniit.org/install).

`references/` contains one file per topic; read the file relevant to the task. This page covers
the most common pitfalls.

## The PyPhi 2.0 API

```python
import pyphi

substrate = pyphi.Substrate(tpm, cm=cm, unit_labels=labels)
analysis = pyphi.analyze(substrate, state)

analysis.phi        # φₛ, system integrated information
analysis.big_phi    # Φ, structure integrated information
analysis.ces        # the distinctions and relations
analysis.explain()  # what determines φₛ, and how close the alternatives were

# A system made of some of the units. The state is still that of the whole network.
pyphi.analyze(substrate, state, subset=("A", "B"))
```

`pyphi.Network` is now `pyphi.Substrate`, `pyphi.Subsystem` is now `pyphi.System`, and
`pyphi.analyze` replaces the module `pyphi.compute`. The old names raise an error.

**Some changes raise no error.** For example, the old `CauseEffectStructure` is now
`pyphi.models.Distinctions`, and the old `PhiStructure` is now
`pyphi.models.CauseEffectStructure`. Old code that imports `CauseEffectStructure` still runs but
receives a different object. Read `references/migration.md` before modifying old code.

## Common pitfalls

- **State ordering.** States are little-endian: the first unit changes fastest, so the rows of a
  matrix for three units are (0,0,0), (1,0,0), (0,1,0), and so on. A matrix in another order
  appears valid and produces wrong results. PyPhi cannot detect this error, and a symmetric
  network does not reveal it. After building a matrix, verify a state whose expected next state is
  known (`references/building-systems.md`).
- **φₛ and Φ.** They are different quantities. φₛ measures the extent to which a system exists as
  one whole. Φ is the sum of φ over its distinctions and relations. Never report one as the other.
- **Networks without noise.** If all probabilities are 0 or 1, φₛ is 0 in the 2026 version of
  IIT 4.0 (the default). In the 2023 version, it can be positive. A value of 0 is mathematically
  correct, though often unexpected.
- **Recorded data.** A transition probability matrix must specify how each unit behaves when the
  network is *set* into each state. A neural recording, for example, shows only observed
  transitions: it reflects the influence of unrecorded variables, and some states may never occur,
  even though IIT requires all of them. Consequently, a matrix counted directly from a recording is
  not a valid input without modification. Inform the user of this. `pyphi.estimate_substrate`
  estimates the matrix from data, and `pyphi.phi_posterior` quantifies the uncertainty in φₛ
  (`references/building-systems.md`).
- **IIT version.** In scripts, apply a complete preset so that a `pyphi_config.yml` in the working
  directory or a future change to the defaults cannot alter the results:

  ```python
  with pyphi.config.override(pyphi.iit4_2026):
      analysis = pyphi.analyze(substrate, state)
  ```

  In prose, refer to the theory as IIT. Mention a specific version only if the result was computed
  with an earlier one (`references/configuration.md`).
- **Comparing values.** Use `pyphi.numerics.eq(a, b)`, not `a == b`.

`references/gotchas.md` covers additional pitfalls, and `references/interpreting-results.md`
explains how to interpret and report results. `references/theory.md` defines the quantities, and
`references/equations.md` provides the equations with citations.

## Task-specific references

`references/workflows.md` lists functions for other tasks, such as searching for complexes,
sweeps, actual causation, or estimating a network from data. Two tasks have dedicated files:
plotting (`references/visualization.md`) and scripts whose results must be saved, reproduced, or
cited (`references/reproducible-work.md`).

## Before a long run

Computational cost grows superexponentially with the number of units. On a single core, the
following take minutes: φₛ of an 18-unit system, the complete structure of an 8-unit system, and
all complexes of a 12-unit network. `pyphi.estimate_analysis` takes a few seconds to count the
work, without computing any φ. Call it before analyzing a system with more than about six units:

```python
print(pyphi.estimate_analysis(substrate))
```

If a system is too large for an exact full analysis, compute a partial structure
(`pyphi.analyze(..., scope=pyphi.CESScope.up_to_order(2))`) or an approximate φₛ
(`mip_search="UPPER_BOUND"`). Inform the user what such a result omits.
`references/performance.md` explains both.

Ask the user before starting a computation that takes more than a few minutes. PyPhi runs on a
single core unless parallelism is enabled (`references/parallelization.md`).
`references/campaigns.md` explains how to split computations taking hours or days into jobs.

## Documentation

`references/documentation.md` explains how the documentation at https://pyphi.readthedocs.io is
organized and how to read it programmatically. In Python, `help(pyphi.analyze)` displays a
function's docstring.
