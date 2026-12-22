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

# Cache results

Computing $\Phi$ is expensive. PyPhi avoids repeating work at two levels: an
**in-memory cache** that memoizes the intermediate quantities (repertoires,
potential purviews, partition enumerations) reused within a single process, and
an optional **disk-backed result cache** that persists whole SIA and
cause-effect-structure results across processes and sessions.

All of the relevant options are under `pyphi.config.infrastructure`, and can
also be read or written through the top-level `pyphi.config` shortcut.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

## In-memory caches

By default PyPhi memoizes repertoire and potential-purview computations. These
caches are process-local. Worker processes have separate copies. Threads in
the same process can share the byte-bounded stores.

```{code-cell} python
pyphi.config.cache_repertoires, pyphi.config.cache_potential_purviews
```

The combined footprint of every in-memory cache is bounded by
`memory_ceiling_percentage`. Once the process crosses that fraction, the
caches hold their occupancy steady: least-recently-used entries are evicted
to admit new ones, so recent results stay served without further growth.

```{code-cell} python
pyphi.config.memory_ceiling_percentage
```

The percentage is measured against the memory the process may actually use:
its cgroup allowance when one is set (a container or a scheduler-managed
job), and the machine's total RAM otherwise. For an allowance that no cgroup
reports, set
`memory_ceiling_bytes` to what the process is actually allowed, and the
caches hold their occupancy steady (evicting least recently used entries) at
that figure instead. The byte ceiling is compared against the whole process's
resident memory, of which the caches are usually a small part, so size it from
what the process may use rather than from what you want the caches to hold.
Campaign shards set it for themselves, using the memory each shard requested.

```{code-cell} python
with pyphi.config.override(memory_ceiling_bytes=2 * 1024**3):
    print(pyphi.config.memory_ceiling_bytes)
```

### Inspecting the caches

For each byte-bounded cache, ``pyphi.cache.info()`` reports estimated resident
bytes (``nbytes``), ``evictions``, successful ``admissions`` and budget
``rejections`` alongside hits, misses and size. A repeated computation that
another worker has already stored counts as neither a new admission nor a
rejection. Clearing a cache resets its counters. Unweighted caches leave
these four counters at zero.

`pyphi.cache.info()` returns per-cache hit/miss/size statistics for every
registered cache. After a computation, the repertoire caches show the reuse
they enabled:

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
system = pyphi.System(substrate, (0, 1, 1))

pyphi.cache.clear_all()
sia = system.sia()

pyphi.cache.info()["kernel._cause_repertoire_inner"]
```

The `hits` count is the number of repertoire computations that were served from
the cache instead of recomputed.

### Clearing the caches

Clear every registered cache with `clear_all()`, or a single named cache with
`clear(name)`. The total number of stored entries drops to zero:

```{code-cell} python
pyphi.cache.clear_all()
sum(stats.currsize for stats in pyphi.cache.info().values())
```

Setting `clear_system_caches_after_computing_sia = True` clears the per-system
caches automatically after each SIA computation, trading recomputation for a
lower memory ceiling when analyzing many systems in a loop.

### Turning caching off

Disable a cache when you want to measure uncached performance or bound memory
tightly. Use a temporary override so the change is scoped:

```{code-cell} python
with pyphi.config.override(cache_repertoires=False):
    uncached = system.sia()

round(uncached.phi, 4)
```

## Disk-backed result cache

The result cache persists top-level results (SIA and cause-effect structures)
to disk, so a repeated analysis of the same system returns the stored result
instead of recomputing it. It is off by default:

```{code-cell} python
pyphi.config.disk_cache_results
```

Enable it by setting the flag (typically in your `pyphi_config.yml`):

```{code-cell} python
pyphi.config.disk_cache_results = True
```

Results are written under a `__pyphi_cache__/` directory in the working
directory, one file per key. The key includes the substrate, state, relevant
configuration, result kind, PyPhi code version, and result file format version.
After a format change, PyPhi recomputes the result on the next request. You
can leave older entries in place.

Two conditions must hold for a result to be cached:

- **The working tree must be clean** when running from a git checkout of PyPhi.
  The code-version component of the key is the git commit hash; if the tree has
  uncommitted changes, the key is undefined and the computation runs uncached.
  An installed release (a wheel, not a checkout) uses the package version
  instead and caches normally.
- **No result-affecting keyword arguments** may be passed to `sia()` or `ces()`.
  Calls that pass such arguments bypass the cache, since the key cannot capture
  them.

The disk cache registers under the name `disk.results`, so its statistics
appear alongside the in-memory caches:

```{code-cell} python
pyphi.cache.info()["disk.results"]
```

```{code-cell} python
:tags: [remove-cell]
pyphi.config.disk_cache_results = False
```

## Configuration reference

| Option | Default | Effect |
| --- | --- | --- |
| `cache_repertoires` | `True` | Memoize cause/effect repertoire computations. |
| `cache_potential_purviews` | `True` | Memoize potential-purview enumeration. |
| `memory_ceiling_percentage` | `50` | The share of the memory the process may use (its cgroup allowance, else total RAM) that the in-memory caches may occupy. Above it they evict least recently used entries. |
| `memory_ceiling_bytes` | `None` | A ceiling in bytes on the process's resident memory, for a process confined to less than the whole machine. Replaces the percentage when set. |
| `clear_system_caches_after_computing_sia` | `False` | Clear per-system caches after each SIA. |
| `disk_cache_results` | `False` | Persist SIA and CES results to `__pyphi_cache__/`. |

See {doc}`configure` for how to set these persistently in `pyphi_config.yml`.
