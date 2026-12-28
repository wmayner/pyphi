# pyright: strict
# parallel/backends/__init__.py
"""The parallel backends: processes, threads and Dask."""

from .local_process import LocalMapReduce

__all__ = ["LocalMapReduce"]
