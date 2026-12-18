"""Resolve per-call analysis settings before validation and computation."""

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
    isolate: bool = False,
) -> AbstractContextManager[Any]:
    """Apply one validated set of overrides for the lifetime of an analysis.

    Presets supply the starting point. A system's pin and explicit IIT 4.0
    options take precedence. Keeping them in the active configuration lets
    workers, cache keys, tied results and explanations see the same choices.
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

    if parallel is not None:
        options.update(parallel_overrides(parallel))
    if progress is not None:
        options["progress_bars"] = check_progress_flag(progress)
    if options or isolate:
        return config.override(**options)
    return nullcontext()
