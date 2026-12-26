# Platforms and optional dependencies

Use CPython 3.13 or 3.14. The [test suite](https://github.com/wmayner/pyphi/actions/workflows/test.yml)
runs on Linux x86-64, macOS on Apple silicon and Windows x64. The
[installation checks](https://github.com/wmayner/pyphi/actions/workflows/build.yml)
run a published example from the built wheel on each platform and from
the source distribution on Linux. They verify both φₛ and Φ, state order,
a mixed alphabet, numerical precision and a saved result.

PyPhi ships a single pure Python wheel. NumPy, SciPy and some optional
dependencies need platform-specific binaries. The following table summarizes
wheel availability from PyPI in December 2026. It records dependency
resolution only. The [weekly checks](https://github.com/wmayner/pyphi/actions/workflows/platforms.yml)
exercise additional native platforms. Free-threaded Python and Python 3.15
are experimental.

| Platform | CPython 3.13 | CPython 3.14 |
| --- | --- | --- |
| Linux with glibc 2.28, x86-64 or ARM64 | All extras | All extras |
| macOS 13, Intel or Apple silicon | All extras | All extras |
| Windows x64 | All extras | All extras |
| Windows ARM64 | Missing `emd`, `parquet` | Missing `emd`, `parquet` |
| Linux with musl, x86-64 | Missing `emd` | Missing `emd` |
| Linux with musl, ARM64 | Missing `emd`, `visualize` | Missing `emd`, `visualize` |
| Linux with glibc 2.17, x86-64 | Missing `emd`, `parquet` | No NumPy wheel |
| Linux with glibc 2.17, ARM64 | Missing `emd`, `parquet`, `visualize` | No NumPy wheel |

The limiting dependencies are POT for `emd`, PyArrow for `parquet` and
Matplotlib for `visualize`. The other extras provide labeled arrays
(`xarray`), distributed execution (`cluster`) and the assistant server
(`mcp`). Follow {doc}`getting-started/index` for installation, including
PowerShell. With conda, create and activate a fresh environment with
Python 3.13 and pip, then use the pip instructions there.

## Check a compute environment

On the target compute node, use a fresh environment with the intended
Python version. Substitute the exact wheel filename and selected extras.

```bash
uv venv --python 3.13
uv pip install --dry-run --only-binary :all: "./pyphi-VERSION-py3-none-any.whl[cluster]"
uv pip install --only-binary :all: "./pyphi-VERSION-py3-none-any.whl[cluster]"
uv pip freeze > requirements.txt
```

Keep the wheel and requirements alongside the system state, formalism,
configuration, architecture and Python version. For one thread per worker,
set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `1`
before importing NumPy. On older clusters use a recent glibc environment
or container if a required wheel is missing. See {doc}`howto/parallel`.
