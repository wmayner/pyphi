"""The settings that apply during one analysis."""

from __future__ import annotations

from contextlib import AbstractContextManager
from contextlib import nullcontext
from typing import Any

from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._helpers import check_progress_flag
from pyphi.conf._helpers import parallel_overrides

_IIT4_VERSION_BY_MEASURE = {
    preset["iit"].system_phi_measure: preset["iit"].version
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
    isolate: bool = False,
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
    isolate : bool
        Whether to start an override even if nothing changes.
    """
    name = presets.canonical(formalism)
    options = {} if name is None else dict(presets.by_name[name])
    iit = options.get("iit", config.formalism.iit)
    if (
        background_conditioning is not None
        and background_conditioning != iit.background_conditioning
    ):
        options["background_conditioning"] = background_conditioning

    if iit.version in _IIT4_VERSION_BY_MEASURE.values():
        if system_measure is not None and system_measure != iit.system_phi_measure:
            # The two published variants differ only in the requirement on
            # system phi. Change the pair together, keeping all other choices.
            if system_measure in _IIT4_VERSION_BY_MEASURE:
                options["iit.version"] = _IIT4_VERSION_BY_MEASURE[system_measure]
            options["system_phi_measure"] = system_measure
        if (
            specification_measure is not None
            and specification_measure != iit.specification_measure
        ):
            options["specification_measure"] = specification_measure
        if (
            partition_scheme is not None
            and partition_scheme != iit.system_partition_scheme
        ):
            options["system_partition_scheme"] = partition_scheme

    if mip_search is not None:
        options["mip_search"] = mip_search
    if parallel is not None:
        options.update(parallel_overrides(parallel))
    if progress is not None:
        options["progress_bars"] = check_progress_flag(progress)
    if options or isolate:
        return config.override(**options)
    return nullcontext()
