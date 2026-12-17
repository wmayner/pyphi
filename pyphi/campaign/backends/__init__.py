"""Pluggable execution backends for PyPhi campaigns.

All built-in backends operate over the same scheduler-agnostic campaign
directory:

- :class:`LocalBackend` — local process pool, thread pool, or sequential runner.
- :class:`HTCondorBackend` — HTCondor / CHTC submit files and worker wrapper.
- :class:`SlurmBackend` — Slurm job-array script.
- :class:`DaskBackend` — coordinator-checkpointed Dask Distributed execution.
"""

from __future__ import annotations

from typing import Any

from pyphi.campaign.backends.base import CampaignBackend
from pyphi.campaign.backends.dask import DaskBackend
from pyphi.campaign.backends.htcondor import HTCondorBackend
from pyphi.campaign.backends.local import LocalBackend
from pyphi.campaign.backends.slurm import SlurmBackend

__all__ = [
    "CampaignBackend",
    "DaskBackend",
    "HTCondorBackend",
    "LocalBackend",
    "SlurmBackend",
    "resolve_backend",
]

_NAMED_BACKENDS: dict[str, type[Any]] = {
    "local": LocalBackend,
    "htcondor": HTCondorBackend,
    "condor": HTCondorBackend,
    "chtc": HTCondorBackend,
    "slurm": SlurmBackend,
    "dask": DaskBackend,
}


def resolve_backend(backend: Any) -> Any:
    """Resolve a backend name or instance to a :class:`CampaignBackend`."""
    if isinstance(backend, str):
        key = backend.strip().lower()
        cls = _NAMED_BACKENDS.get(key)
        if cls is None:
            valid = ", ".join(sorted(_NAMED_BACKENDS))
            raise ValueError(
                f"unknown campaign backend {backend!r}; expected one of {valid}"
            )
        return cls()
    if isinstance(backend, CampaignBackend):
        return backend
    raise TypeError(
        f"backend must be a CampaignBackend or backend name string; "
        f"got {type(backend).__name__}"
    )
