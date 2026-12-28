# Reproducible work

The server keeps its networks and results in memory, and they are gone when it stops. Only `plot`
and the campaign tools write files. Anything that has to be kept, repeated or cited belongs in a
script. This page is about how to write one.

## Say which version of IIT you use

A script shouldn't depend on settings that it doesn't make. A `pyphi_config.yml` in the working
directory, or a later change of PyPhi's defaults, would change its numbers. So apply a complete
preset:

```python
with pyphi.config.override(**pyphi.iit4_2026):
    analysis = pyphi.analyze(substrate, state)
```

An analysis records its settings in `analysis.config`. In a text, call the theory IIT. Mention a
version only if the result was computed with an earlier one
(`get_iit_reference("configuration")`).

## Use a seed

Give every function that draws random numbers a `seed` argument, and let it make its own
generator:

```python
rng = np.random.default_rng(seed)
```

Don't call `np.random.seed()` or `random.seed()`. They change the state of the whole program, so
functions that should be independent influence each other. Save the seed with the results, not only
in the log.

## Save the results

`pyphi.save(result, "result.json.gz")` saves a PyPhi object, such as an analysis or a sweep, with
all its parts, and `pyphi.load` reads it back. It overwrites a file with the same name.

For your own data, use `pyphi.provenance.save_data`:

```python
from pyphi.provenance import save_data

path = save_data(
    results,
    directory="results",
    name="phi-sweep",
    params={"seed": seed, "n": n_trials},
)
```

It writes JSON, or NumPy arrays with `format="npz"` and a table with `format="parquet"`. It does three
things that a plain `open()` doesn't:

- **It puts the parameters into the file name:** `phi-sweep_seed42_n60.json`.
- **It never overwrites a file.** If the name exists, the new file gets the ending `_v2`, then
  `_v3`, and so on.
- **It stores where the data comes from:** the parameters, the seed, the time, the platform, the
  git commit, and the versions of PyPhi, Python, NumPy and SciPy. `read_metadata(path)` returns
  this record without reading the data.

## Save the values behind a summary

If a script computes a mean, a correlation or a rate, save the values that it was computed from
too, in the same file. Otherwise nobody can compute the summary in another way without running
everything again.

## Before a long run

`pyphi.estimate_analysis` takes a few seconds to count the work, without computing any φ. The topic
`performance` explains how to keep what is finished if a run is interrupted, and the topic
`campaigns` how to divide a computation into jobs.
