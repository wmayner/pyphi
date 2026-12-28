"""Where the tasks of a campaign can run.

:class:`~pyphi.campaign.LocalBackend` runs them on this machine and
:class:`~pyphi.campaign.DaskBackend` runs them on a Dask cluster.
:class:`~pyphi.campaign.HTCondorBackend` and
:class:`~pyphi.campaign.SlurmBackend` write job files for a batch scheduler, and
can submit them. All of them use the same campaign directory, so a campaign
started with one can be finished with another.

Pass a backend to :meth:`.Campaign.run`, :meth:`.Campaign.stage` or
:meth:`.Campaign.submit`. To use its default settings, pass its name:
``"local"``, ``"dask"``, ``"htcondor"`` or ``"slurm"``.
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


def resolve_backend(backend: Any, **options: Any) -> Any:
    """Return the backend with a given name.

    Parameters
    ----------
    backend : CampaignBackend or str
        ``"local"``, ``"dask"``, ``"slurm"`` or ``"htcondor"`` (also
        ``"condor"`` or ``"chtc"``), or a backend object, which is returned
        unchanged.
    **options
        Settings for a backend that is given by name. They can't be combined
        with a backend object, which has its own.

    Returns
    -------
    CampaignBackend
        The backend.

    Raises
    ------
    ValueError
        If the name is unknown.
    TypeError
        If ``backend`` is neither a name nor a backend, or doesn't have one of
        the options.
    """
    if isinstance(backend, str):
        key = backend.strip().lower()
        cls = _NAMED_BACKENDS.get(key)
        if cls is None:
            valid = ", ".join(sorted(_NAMED_BACKENDS))
            raise ValueError(
                f"unknown campaign backend {backend!r}; expected one of {valid}"
            )
        return cls(**options)
    if isinstance(backend, CampaignBackend):
        if options:
            raise TypeError(
                f"{', '.join(options)} can't be combined with a backend object; "
                f"set them in {type(backend).__name__}(...)"
            )
        return backend
    raise TypeError(
        f"backend must be a CampaignBackend or backend name string; "
        f"got {type(backend).__name__}"
    )
