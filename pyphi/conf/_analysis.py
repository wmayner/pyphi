"""The settings that apply during one analysis."""

from __future__ import annotations

import warnings
from contextlib import AbstractContextManager
from typing import Any

from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._helpers import check_progress_flag
from pyphi.conf._helpers import parallel_overrides
from pyphi.warnings import PyPhiWarning

_IIT4_VERSION_BY_MEASURE = {
    preset["system_phi_measure"]: preset["iit_version"]
    for preset in (presets.iit4_2023, presets.iit4_2026)
}


def analysis_context(
    formalism: Any = None,
    *,
    parallel: bool | None = None,
    progress: bool | None = None,
    background_conditioning: str | None = None,
    system_measure: str | None = None,
    specification_measure: str | None = None,
    partition_scheme: str | None = None,
    mip_search: str | None = None,
) -> AbstractContextManager[Any]:
    """Return a context manager that applies the settings given in a call to an analysis.

    The settings of the preset that ``formalism`` selects come first, and the
    other arguments replace some of them. They are applied to ``pyphi.config``,
    so that parallel workers, the disk cache and the result all use the same
    ones.

    Parameters
    ----------
    formalism : str, mapping or None
        The version of IIT, as for :func:`~pyphi.conf.presets.canonical`.
    parallel, progress : bool or None
        Whether to run in parallel and to show progress bars. ``None`` keeps the
        option.
    background_conditioning : str or None
        The setting that a system was created with.
    system_measure, specification_measure, partition_scheme : str or None
        IIT 4.0 options given in the call; other versions ignore them. A
        ``system_measure`` also selects the version of IIT 4.0 that it belongs
        to.
    mip_search : str or None
        How to search for minimum partitions. ``None`` keeps the option.

    Notes
    -----
    If ``formalism`` selects an IIT 4.0 preset and ``mip_search`` is not given
    in the call, the preset sets ``mip_search``. When that replaces a different
    value already set on ``config``, PyPhi emits a warning that names the
    override form that keeps the requested search.
    """
    name = presets.canonical(formalism)
    preset = {} if name is None else presets.by_name[name]
    version = preset.get("iit_version", config.iit_version)
    if (
        name is not None
        and mip_search is None
        and version in _IIT4_VERSION_BY_MEASURE.values()
        and config.mip_search != preset["mip_search"]
    ):
        preset_attr = "iit4_2023" if name == "IIT_4_0_2023" else "iit4_2026"
        warnings.warn(
            f"formalism={formalism!r} applies the complete {name} preset, which "
            f"resets mip_search from {config.mip_search!r} to "
            f"{preset['mip_search']!r}. To combine a version preset with "
            f"mip_search={config.mip_search!r}, apply the option after the preset "
            f"(pyphi.config.override(pyphi.{preset_attr}, "
            f"mip_search={config.mip_search!r})) and leave formalism unset.",
            PyPhiWarning,
            stacklevel=3,
        )
    given: dict[str, Any] = {
        "background_conditioning": background_conditioning,
        "mip_search": mip_search,
        "progress_bars": check_progress_flag(progress),
    }
    if version in _IIT4_VERSION_BY_MEASURE.values():
        given["system_phi_measure"] = system_measure
        given["specification_measure"] = specification_measure
        given["system_partition_scheme"] = partition_scheme
        if system_measure != preset.get("system_phi_measure", config.system_phi_measure):
            # The two published variants differ only in the requirement on system phi.
            # Change the pair together, keeping all other choices.
            given["iit_version"] = _IIT4_VERSION_BY_MEASURE.get(system_measure)
    options = {name: value for name, value in given.items() if value is not None}
    options.update(parallel_overrides(parallel))
    # Also if nothing changes, so that an assignment in another thread has no effect on
    # an analysis that is running.
    return config.override(preset, **options)
