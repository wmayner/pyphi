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

# Save and load results

{func}`pyphi.save` writes a network or a result to a file, and {func}`pyphi.load` reads it back:

```{code-cell} python
:tags: [remove-cell]

import os
import tempfile

import pyphi

os.chdir(tempfile.mkdtemp())
pyphi.config.progress_bars = False
```

```{code-cell} python
import pyphi

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)
analysis = pyphi.analyze(substrate, state, subset=("A", "B"))

pyphi.save(analysis, "analysis.json.gz")
restored = pyphi.load("analysis.json.gz")
restored == analysis
```

The file contains everything: the network, its state, the settings, and all computed values. You
can use the loaded result in the same way as the original.

`analysis.save("analysis.json.gz")` does the same. `pyphi.Analysis.load("analysis.json.gz")`
also checks that the file contains an analysis.

## Choose a format

The file extension determines the format:

| Extension | Format |
| --- | --- |
| `.json` | Human-readable text, which other programs can also read |
| `.mpk` or `.msgpack` | [MessagePack](https://msgpack.org), a compact binary format |
| `.json.gz` or `.mpk.gz` | The same formats, compressed to a fraction of their size |

If the file already exists, it is replaced atomically: the old file is kept until the new one
is completely written. Each file includes a checksum, so {func}`pyphi.load` raises an error if
the file is corrupted or modified.

## What you can save

You can save networks, systems, and what PyPhi computes from them: analyses, cause-effect
structures and their parts, complexes, sweeps, trajectories, matching results, actual-causation
accounts, and more. To save several objects in one file, put them in a list or a dictionary.

**Views and comparisons** cannot be saved. These include folds, explanations, and the result of
`diff`. Save the results from which they were made.

## Repeat a computation

A result stores the settings under which it was computed. To reproduce the computation, apply
those settings:

```{code-cell} python
with pyphi.config.override(restored.config):
    repeated = pyphi.analyze(substrate, state, subset=("A", "B"))

repeated == restored
```

It also records the PyPhi version, timestamp, and elapsed wall time:

```{code-cell} python
record = restored.provenance
record.pyphi_version, record.timestamp, record.wall_time
```

## Save your own data

Scripts often derive summary values from many results. {func}`pyphi.provenance.save_data` saves
those values alongside the script parameters and the PyPhi version:

```{code-cell} python
from pyphi import provenance

path = provenance.save_data(
    {"mean_phi": 0.13}, ".", "noise-study", params={"seed": 42, "trials": 60}
)
path.name
```

It never overwrites an existing file. Running the script again appends `_v2` to the name. Use
`format="npz"` to save NumPy arrays, or `format="parquet"` to save a table (requires the
`parquet` extra; {doc}`/platforms`).

{func}`~pyphi.provenance.read_metadata` returns the parameters and provenance record from such a file:

```{code-cell} python
provenance.read_metadata(path)["params"]
```

## Files from other versions of PyPhi

Later versions of PyPhi can load files saved by PyPhi 2.0. PyPhi 2.0 cannot load results
saved by PyPhi 1.x or by a 2.0 release candidate; recompute those results instead
({doc}`/migration/migration-2.0`, {doc}`/migration/from-release-candidates`).

## Where to go next

- {doc}`export`: tables and graphs for other programs.
- {doc}`cache`: let PyPhi cache finished results on disk automatically.
- {doc}`/citing`: what to report when you publish a result.
