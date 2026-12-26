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

Use `pyphi.save` and `pyphi.load` to reopen a computation as a live PyPhi
object. Use the experiment writers when each run should get its own data
file and a record of how it was produced.

| What you want to keep | What to use |
|---|---|
| A result, a `DistanceResult` value, or a list or tuple of results | `pyphi.save(obj, path)` and `pyphi.load(path)` |
| An analysis with a type check when you load it | `analysis.save(path)` and `pyphi.Analysis.load(path)` |
| A filtered structure view | Save its parent structure and keep the selection used to make the view |
| A sweep, trajectory, landscape section, or optimization result | Install `pyphi[parquet]` and use `pyphi.save` and `pyphi.load` |
| Experiment data and parameters | `pyphi.provenance.save_json`, `save_npz`, or `save_dataframe`, then `read_metadata` |

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

First, compute something worth saving. Here `pyphi.analyze` returns an
`Analysis`, from which we take the cause-effect structure and the
system-irreducibility analysis.

```{code-cell} python
from pyphi import examples

system = examples.iit4_2023_fig1a_system()
analysis = pyphi.analyze(system.substrate, system.state)

ces = analysis.ces  # cause-effect structure (distinctions + relations)
sia = analysis.sia  # system-irreducibility analysis (φ_s)

print(f"φ_s = {float(sia.phi):.4f}   |   {len(ces.distinctions)} distinctions")
```

## Save and load

`pyphi.save` takes the object and a path. `pyphi.load` takes the path and
reconstructs the object. A tuple or list of results, such as the complexes
that `Substrate.complexes` returns, saves and loads the same way.

```{code-cell} python
from pathlib import Path
from tempfile import mkdtemp

out = Path(mkdtemp())

pyphi.save(ces, out / "ces.json")
restored = pyphi.load(out / "ces.json")

print("type preserved:", type(restored).__name__)
print("round-trips   :", restored == ces)
```

Many result types also have a `.save()` method. The class method
`Type.load(path)` checks the type and raises `TypeError` if the file holds
something else.

```{code-cell} python
ces.save(out / "ces2.json")
CauseEffectStructure = type(ces)
assert CauseEffectStructure.load(out / "ces2.json") == ces
```

Saving to a path replaces any previous file there once the new file is
complete, including gzip compression. If encoding or writing fails, the
previous file remains in place. With an open binary stream you control
the stream, including compression and recovery from a partial write.

## File formats

The file extension selects the format.

- `.json` — a human-readable JSON document.
- `.mpk` or `.msgpack` — [MessagePack](https://msgpack.org/), a compact binary encoding of the
  same document. Prefer it for large structures.
- a trailing `.gz` on either (`.json.gz`, `.mpk.gz`) is transparently
  gzip-compressed on save and decompressed on load.

```{code-cell} python
for name in ["ces.json", "ces.mpk", "ces.json.gz"]:
    pyphi.save(ces, out / name)
    size = (out / name).stat().st_size
    print(f"{name:<12} {size:>7,} bytes")
```

All three files preserve the structure.

```{code-cell} python
all(pyphi.load(out / name) == ces for name in ["ces.json", "ces.mpk", "ces.json.gz"])
```

To choose the format explicitly instead of inferring it from the extension,
pass `format="json"` or `format="msgpack"` to either function.

Both formats preserve positive and negative infinity and NaN in scientific
values, including distance results, sweep and trajectory callbacks, and
campaign outputs. PyPhi tags these numbers so they remain distinct from
`None`. Use MessagePack if free-form metadata such as a distance's auxiliary
data contains nonfinite numbers.

Portable state labels are strings, booleans, integers, and finite floats.
PyPhi converts corresponding NumPy scalars to Python values. MessagePack
integers range from `-2**63` to `2**64 - 1`. Use JSON for larger integers.
An unsupported label raises an error with the unit and label position
before the file is written.

## What is serializable

`Substrate`, `System`, cause-effect structures, system irreducibility
analyses, and actual-causation results all round-trip. You can also save
concrete relations separately. In both a structure and a standalone set of
concrete relations, relations refer to a shared table of distinctions.

```{code-cell} python
for obj in [system.substrate, system, sia, ces]:
    pyphi.save(obj, out / "obj.mpk")
    round_tripped = pyphi.load(out / "obj.mpk") == obj
    print(f"{type(obj).__name__:<30} {round_tripped}")
```

For a sweep, trajectory analysis, landscape section, or optimization result,
PyPhi embeds the DataFrame in the document as
[parquet](https://parquet.apache.org/), so dtypes and NaN values survive
alongside the raw results. Saving or loading these objects needs `pyarrow`,
which the `parquet` extra installs (see {doc}`/getting-started/index`).

```{code-cell} python
import pandas as pd

result = pyphi.sweep(system.substrate, states=[system.state], progress=False)
pyphi.save(result, out / "sweep.json")
loaded = pyphi.load(out / "sweep.json")
pd.testing.assert_frame_equal(loaded.df, result.df)
loaded.df
```

The `Analysis` returned by `pyphi.analyze` saves as a whole. Its system
irreducibility analysis is shared with the cause-effect structure. An
annotation made through either access path is visible through both.

```{code-cell} python
pyphi.save(analysis, out / "analysis.json")
reloaded = pyphi.Analysis.load(out / "analysis.json")
assert reloaded.sia is reloaded.ces.sia

print(f"φ_s = {reloaded.phi:.4f}   |   Φ = {reloaded.big_phi:.4f}")
```

Loading an analysis uses its recorded scientific settings to validate the
system and leaves your session settings unchanged. The truth value of
`reloaded.sia` and its explanations use the recorded precision.
`analysis.diff(other)` reports the change in system integration as
`delta_phi` and, under IIT 4.0, the change in structure Φ as `delta_big_phi`.
The list of structural changes uses the finer of the two saved precisions
when both are known. With a missing record it uses the session precision.

A later computation on an unpinned system follows your active settings.
Use the snapshot to repeat the original computation or change an execution
option for one call.

```{code-cell} python
with pyphi.config.override(reloaded.config, parallel=False):
    assert reloaded.system.sia() == reloaded.sia
```

To plot the repertoire comparison, `reloaded.system.plot(sia=reloaded)`
uses the saved scientific settings and your current display settings.
Older files may lack some settings. PyPhi can check only the information
they contain.

For a macro result, pass its recorded
`micro_history` straight back to the macro construction. The entries retain
their meaning as positions even when the labels are integers in reverse order.

## Reuse part of an analysis

Pass `sia=` to avoid a second system partition search. Use
`system.distinctions()` to save an unfiltered set of distinctions that
can be resolved against different tied states. For example, compare the
two IIT 4.0 versions while computing the mechanisms once.

```{code-cell} python
raw = system.distinctions(formalism="iit4_2023")
for version in ("iit4_2023", "iit4_2026"):
    result = system.ces(formalism=version, distinctions=raw)
    print(version, result.sia.phi, result.big_phi)
```

`system.ces().distinctions` has already been filtered for congruence.
If a new analysis selects a different specified state, that collection
may be missing mechanisms. PyPhi checks its recorded state, even after
slicing or saving. Calling `raw.resolve_congruence(state)` directly uses
the collection's recorded precision. When you supply the collection to
`system.ces()`, PyPhi checks the units, mechanism states and relevant
scientific settings, including precision. Use the same substrate dynamics
and background state throughout. These checks cannot establish that those
inputs were identical.

The system search and mechanism search can use different strategies.
Inspect `result.sia.config` and `result.distinctions.config` to see the
settings used at each stage.

The lower-level `pyphi.formalism.iit4.ces()` also accepts precomputed
relations. Analytical relations must summarize the resolved distinctions.
A concrete set can be restricted by degree, but all its members must refer
to distinctions in this structure.

## Experiment provenance writers

The writers in `pyphi.provenance` include the parameters in the filename
and embed the PyPhi version, timestamp, and any available Git commit and
seed. Keep the path the writer returns. Concurrent runs requesting the
same name get distinct complete files, with suffixes such as `_v2` and
`_v3`. Publication requires a filesystem that supports hard links.
`unique_path` alone suggests a free name without reserving it.

```{code-cell} python
from pyphi import provenance

path = provenance.save_json(
    {"phi": 0.133873},
    out,
    "sweep_study",
    params={"seed": 42, "trials": 60},
)
path.name
```

```{code-cell} python
provenance.save_json(
    {"phi": 0.5}, out, "sweep_study", params={"seed": 42, "trials": 60}
).name
```

`save_json` writes a plain JSON object containing `data`, `params`, and
`provenance`. Read it with `json.load`. JSON data and the metadata of all
three writers require finite numbers. For arrays or tables containing
infinities or NaN, use `save_npz` or `save_dataframe` (Parquet).
`save_npz` rejects arrays that require pickling, so you can open the archive
with `numpy.load(path, allow_pickle=False)`.
`read_metadata` recovers the provenance and parameters from any of the
three formats.

```{code-cell} python
metadata = provenance.read_metadata(path)
{key: metadata["provenance"][key] for key in ("seed", "pyphi_version")}
```

## Reading older results

New files use `format_version` 5. A large family of tied partitions is
stored as a rule for generating the partitions and a reference to the
winning analysis. Saving a different member preserves its position,
the winner and the other tied states. JSON and MessagePack store the
same evidence.

Upgrade older readers before opening version 5 files. This reader also
supports versions 1 through 4 of the PyPhi 2 format. Files written by
PyPhi 1.x's `jsonify` require
{doc}`recomputation </migration/migration-2.0>`.

- Earlier writers could omit tied alternatives. Recompute the search if you
  need the complete set. Saving the old result again cannot recover them.
- Older collections can lack settings or the specified state used for
  filtering. Missing records remain `None`. Recompute if you cannot verify
  which inputs or per-call overrides produced a result.
- Missing provenance stays `None`. A structure can inherit the configuration
  of its embedded analysis. Without a recorded configuration, the analysis
  type identifies only the IIT family. Contradictory copies of the same
  system analysis raise `ValueError`.
- If an earlier file omitted a repertoire's normalized φ, the reader uses
  the recorded normalization rule. With neither value nor rule available,
  `normalized_phi` and `signed_normalized_phi` remain `None`. The recorded
  unnormalized values are still available.
- Earlier JSON writers could store a nonfinite scalar as `null`. The reader
  uses the accompanying table when it determines the original value. An
  entry that could be either `None` or NaN stays `None` with a warning.
  A missing numeric sweep result that contradicts its table raises
  `ValueError`. MessagePack preserves nonfinite scalars directly.

## Where to go next

- {doc}`export` converts results to DataFrames, NetworkX graphs, and files
  other tools read.
- {doc}`cache` persists results automatically across runs.
- {doc}`campaigns` saves and collects the pieces of a run sharded across
  machines.
