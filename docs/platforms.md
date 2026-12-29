# Platforms and optional features

PyPhi 2.0 needs Python 3.13 or 3.14 and runs on Linux, macOS and Windows.
{ref}`install-pyphi` has the commands.

## Optional features

Some features need additional packages. To install them, put the names of the extras in
brackets after `pyphi`, as in `pyphi[visualize,parquet]`.

| Extra | What it is for | Packages |
| --- | --- | --- |
| `visualize` | {doc}`Figures <howto/visualize>`, and networks as NetworkX graphs | Matplotlib, seaborn, Plotly, NetworkX |
| `emd` | The earth mover's distance of {doc}`IIT 3.0 <howto/earlier-versions>` | POT |
| `parquet` | {doc}`Saving your own tables <howto/save-load>` as parquet files | PyArrow |
| `xarray` | {doc}`Exporting <howto/export>` probabilities as labeled arrays | xarray |
| `cluster` | {doc}`Computing on a Dask cluster <howto/parallel>` | Dask, dask-jobqueue |
| `mcp` | {doc}`The server for AI assistants <howto/mcp-server>` | MCP, Pydantic |

Using several cores of one computer, and dividing work into
{doc}`jobs for a cluster <howto/campaigns>`, need no extra.

## Where they can be installed

PyPhi itself is written in Python alone. NumPy, SciPy and some of the optional packages are
compiled, and not all of them are published for every system. The table shows what could be
installed without a compiler in December 2026.

| System | Python 3.13 | Python 3.14 |
| --- | --- | --- |
| Linux with glibc 2.28 or later, x86-64 or ARM64 | All extras | All extras |
| macOS 13 or later, Intel or Apple silicon | All extras | All extras |
| Windows, x64 | All extras | All extras |
| Windows, ARM64 | All but `emd` and `parquet` | All but `emd` and `parquet` |
| Linux with musl (such as Alpine), x86-64 | All but `emd` | All but `emd` |
| Linux with musl, ARM64 | All but `emd` and `visualize` | All but `emd` and `visualize` |
| Linux with glibc 2.17, x86-64 | All but `emd` and `parquet` | Not PyPhi |
| Linux with glibc 2.17, ARM64 | All but `emd`, `parquet` and `visualize` | Not PyPhi |

The last two rows are for older clusters. `ldd --version` prints the version of glibc. If a
package you need is missing, use a container ({doc}`howto/chtc` shows how to build one).

On Windows, PyPhi's output can contain characters, such as φ, that Python 3.13 and 3.14
can't write to a file or a pipe. This raises a `UnicodeEncodeError`. Set the environment
variable `PYTHONUTF8` to 1 to prevent it. The console and Jupyter don't need this.

## What is tested

- The [test suite](https://github.com/wmayner/pyphi/actions/workflows/test.yml) runs on
  Linux (x86-64), macOS (Apple silicon) and Windows (x64) for every change.
- [Every week](https://github.com/wmayner/pyphi/actions/workflows/platforms.yml), PyPhi is
  also installed on Linux (ARM64), macOS (Intel) and Windows (ARM64), where it has to
  reproduce a published example.
- Python 3.15 and builds of Python without the global interpreter lock are experimental. On
  Python 3.15, the tests run
  [every week](https://github.com/wmayner/pyphi/actions/workflows/upgrade.yml), with the
  newest version of each package.
