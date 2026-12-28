---
name: pyphi
description: >-
  Use when writing, reading, or running any code that imports pyphi: building
  a Substrate or a transition probability matrix, calling analyze(), estimating
  the cost of a long run, or saving results. Covers the PyPhi 2.0 API and the
  tools of PyPhi's MCP server. PyPhi 2.0 renamed most of PyPhi 1.x without
  aliases, so code written from memory of older versions doesn't run.
---

# PyPhi

PyPhi computes the quantities of Integrated Information Theory (IIT). This skill is about the
software. For questions about the theory, use the `iit-expert` skill of the IIT Expert plugin
(`pyphi-mcp install` offers it; see https://learniit.org/install).

`references/` has one file per topic. Read the one that the task needs. This page has what goes
wrong most often without them.

## The server or a script

If PyPhi's MCP server is connected, use its tools to explore. They refuse analyses that would take
more than five minutes until the user agrees, and they keep φₛ and Φ apart. If it isn't connected,
`pyphi-mcp install` connects it to Claude Code, and `pyphi-mcp install --client codex` to Codex.

The server keeps results in memory until it stops. Write a script for anything that has to be
kept, repeated or cited (`references/reproducible-work.md`), and for the tasks that the tools don't
cover, such as the search for complexes, sweeps or actual causation (`references/workflows.md`).

## The API of version 2.0

```python
import pyphi

substrate = pyphi.Substrate(tpm, cm=cm, unit_labels=labels)
analysis = pyphi.analyze(substrate, state)

analysis.phi        # φₛ, system integrated information
analysis.big_phi    # Φ, structure integrated information
analysis.ces        # the distinctions and relations
analysis.explain()  # what determines φₛ, and how close the alternatives were
```

`pyphi.Network` is now `pyphi.Substrate`, `pyphi.Subsystem` is now `pyphi.System`, and
`pyphi.analyze` replaces the module `pyphi.compute`. The old names raise an error, which usually
gives the new one.

**Some changes raise no error.** For example, the old `CauseEffectStructure` is now
`pyphi.models.Distinctions`, and the old `PhiStructure` is now
`pyphi.models.CauseEffectStructure`. Old code that imports `CauseEffectStructure` still runs, but
gets another object. Read `references/migration.md` before you change old code.

## What goes wrong most often

- **The order of states.** States are little-endian: the first unit changes fastest, so the rows of
  a matrix for three units are (0,0,0), (1,0,0), (0,1,0), and so on. A matrix in another order looks
  right and gives wrong results. PyPhi can't notice it, and a symmetric network doesn't reveal it.
  After building a matrix, check a state for which you know what should happen next
  (`references/building-systems.md`).
- **φₛ and Φ.** They are different quantities. φₛ says how much a system exists as one whole. Φ
  is the sum of φ over its distinctions and relations. Never report one as the other.
- **Networks without noise.** If all probabilities are 0 or 1, φₛ is 0 in the current version of
  IIT. That is correct, but often not what the user expects.
- **The version of IIT.** In a script, apply a complete preset. Then a `pyphi_config.yml` in the
  working directory or a later change of the defaults can't change the numbers:

  ```python
  with pyphi.config.override(**pyphi.iit4_2026):
      analysis = pyphi.analyze(substrate, state)
  ```

  In a text, call the theory IIT. Mention a version only if the result was computed with an
  earlier one (`references/configuration.md`).
- **Comparing values.** Use `pyphi.numerics.eq(a, b)`, not `a == b`.

`references/gotchas.md` has more, and `references/interpreting-results.md` explains how to put a
result into words.

## Before a long run

The work grows faster than exponentially with the number of units. On one core, these take
minutes: φₛ of a system of 18 units, the complete structure of a system of 8 units, and all
complexes of a network of 12 units. `pyphi.estimate_analysis` takes a few seconds to count the
work, without computing any φ. Call it before you analyze a system of more than about six units:

```python
print(pyphi.estimate_analysis(substrate))
```

If a system is too large, you can compute a part of its structure
(`scope=pyphi.CESScope.up_to_order(2)`) or an approximate φₛ (`mip_search="UPPER_BOUND"`). Tell the
user what such a result leaves out. `references/performance.md` explains both.

## The documentation

`references/documentation.md` says where to find what at https://pyphi.readthedocs.io, and how to
read it with a program. In Python, `help(pyphi.analyze)` shows the description of a function.
