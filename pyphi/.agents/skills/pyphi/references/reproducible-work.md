# Reproducible work

Any analysis that must be preserved, reproduced, or cited belongs in a script. This guide
summarizes practices for writing reproducible PyPhi scripts.

## Pin the IIT version

A script should not rely on implicit configuration. A local `pyphi_config.yml` or a future change
to PyPhi's defaults would alter its outputs. Apply a complete preset explicitly:

```python
with pyphi.config.override(pyphi.iit4_2026):
    analysis = pyphi.analyze(substrate, state)
```

Every analysis records its configuration in `analysis.config`. In prose, refer to the theory as
IIT; mention a specific version only when results were computed with an earlier formalism
(`references/configuration.md`).

## Use explicit random seeds

Pass a `seed` argument to every function that draws random numbers and instantiate a local
generator:

```python
rng = np.random.default_rng(seed)
```

Do not call `np.random.seed()` or `random.seed()`: mutating global RNG state couples otherwise
independent functions. Record the seed alongside the saved results, not merely in logs.

## Saving results

`pyphi.save(result, "result.json.gz")` serializes any PyPhi object (such as an analysis or sweep)
completely, and `pyphi.load` restores it. Note that `pyphi.save` overwrites existing files of the
same name.

For custom result structures, use `pyphi.provenance.save_data`:

```python
from pyphi.provenance import save_data

path = save_data(
    results,
    directory="results",
    name="phi-sweep",
    params={"seed": seed, "n": n_trials},
)
```

It writes JSON by default, NumPy arrays with `format="npz"`, and tabular data with
`format="parquet"`. Compared with `open()`, it provides three safeguards:

- **Encodes parameters in the filename:** `phi-sweep_seed42_n60.json`.
- **Never overwrites existing files:** colliding names automatically receive suffixes `_v2`,
  `_v3`, and so on.
- **Records provenance metadata:** parameters, seed, timestamp, platform, Git commit, and the
  versions of PyPhi, Python, NumPy, and SciPy. `read_metadata(path)` retrieves this metadata
  without loading the payload.

## Save raw values alongside summaries

Whenever a script computes a summary statistic (such as a mean, correlation, or rate), save the
underlying values in the same file so alternative summaries can be computed without rerunning the
analysis.

## Before a long run

`pyphi.estimate_analysis` takes a few seconds to count the work without computing any φ.
`references/performance.md` explains how to checkpoint results against interruption, and
`references/campaigns.md` explains how to divide a computation into jobs.
