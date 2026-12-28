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

{func}`pyphi.save` writes a network or a result to a file, and {func}`pyphi.load` reads it again:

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

The file contains everything: the network, its state, the settings and all computed values. You
can use the loaded result in the same way as the original.

`analysis.save("analysis.json.gz")` does the same. `pyphi.Analysis.load("analysis.json.gz")`
also checks that the file contains an analysis.

## Choose a format

The ending of the file name determines the format:

| Ending | Format |
| --- | --- |
| `.json` | Text, which other programs can read as well |
| `.mpk` or `.msgpack` | [MessagePack](https://msgpack.org), a smaller binary format |
| `.json.gz` or `.mpk.gz` | The same formats, compressed to a fraction of their size |

If the file exists already, it is replaced. The old one is kept until the new one is complete.
Each file has a checksum, so {func}`pyphi.load` raises an error if the file was damaged or
changed.

## What you can save

You can save networks, systems, and what PyPhi computes from them: analyses, cause-effect
structures and their parts, complexes, sweeps, trajectories, matching results, actual-causation
accounts, and more. To save several objects in one file, put them in a list or a dictionary.

There are two exceptions:

- **Results with a table**, such as sweeps and trajectories, need the `parquet` extra
  ({doc}`/platforms`).
- **Views and comparisons** can't be saved. These include folds, explanations, and the result of
  `diff`. Save the results from which they were made.

## Repeat a computation

A result knows the settings with which it was computed. To repeat the computation, use them
again:

```{code-cell} python
with pyphi.config.override(restored.config):
    repeated = pyphi.analyze(substrate, state, subset=("A", "B"))

repeated == restored
```

It also has a record of the version of PyPhi, the time, and how long the computation took:

```{code-cell} python
record = restored.provenance
record.pyphi_version, record.timestamp, record.wall_time
```

## Save your own data

Often a script computes its own numbers from many results. The functions in
{mod}`pyphi.provenance` save them together with the parameters of the script and the version of
PyPhi:

```{code-cell} python
from pyphi import provenance

path = provenance.save_json(
    {"mean_phi": 0.13}, ".", "noise-study", params={"seed": 42, "trials": 60}
)
path.name
```

They never replace a file. If you run the script again, the name ends in `_v2`.
{func}`~pyphi.provenance.save_npz` does the same for NumPy arrays, and
{func}`~pyphi.provenance.save_dataframe` for tables.

{func}`~pyphi.provenance.read_metadata` returns the parameters and the record from each of these
files:

```{code-cell} python
provenance.read_metadata(path)["params"]
```

## Files from other versions of PyPhi

Later versions of PyPhi can load the files that PyPhi 2.0 saved. PyPhi 2.0 can't load results
that PyPhi 1.x or a release candidate of 2.0 saved, so compute them again
({doc}`/migration/migration-2.0`, {doc}`/migration/from-release-candidates`).

## Where to go next

- {doc}`export`: tables and graphs for other programs.
- {doc}`cache`: let PyPhi keep finished results on disk by itself.
- {doc}`/citing`: what to report when you publish a result.
