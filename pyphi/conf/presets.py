"""The settings of each version of IIT, to apply with ``pyphi.config.override``.

- :data:`iit3`: IIT 3.0 (Oizumi et al. 2014).
- :data:`iit4_2023`: IIT 4.0 (Albantakis et al. 2023).
- :data:`iit4_2026`: IIT 4.0 with the intrinsic-information requirement (Mayner
  et al. 2026). These are PyPhi's default settings.

They are also available as ``pyphi.iit3`` and so on::

    with pyphi.config.override(pyphi.iit3):
        analysis = pyphi.analyze(substrate, state)

A preset is a dictionary that cannot be changed. It contains every option that affects
results, except ``relation_computation``, which chooses how relations are computed and
not their values. ``print(pyphi.iit3)`` shows them.

To compute with one option of a version changed, write the option after the preset::

    pyphi.config.override(pyphi.iit4_2023, shortcircuit_partitions=False)
"""

from __future__ import annotations

import contextlib
import os
import warnings
from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from pyphi.conf._former_names import advice
from pyphi.conf._io import as_yaml
from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings
from pyphi.data_structures import FrozenMap
from pyphi.warnings import PyPhiWarning

_PACKAGE_PREFIX = f"{Path(__file__).parents[1]}{os.sep}"
# CPython's C _warnings implementation treats skip_file_prefixes as strict prefixes,
# so stripping ".py" lets contextlib's @contextmanager frames be skipped cleanly.
_CONTEXTLIB_PREFIX = (
    contextlib.__file__.removesuffix(".py") if contextlib.__file__ else None
)
_SKIP_PREFIXES = tuple(
    dict.fromkeys(
        prefix
        for prefix in (
            _PACKAGE_PREFIX,
            os.path.realpath(_PACKAGE_PREFIX) + os.sep,
            _CONTEXTLIB_PREFIX,
            contextlib.contextmanager.__code__.co_filename.removesuffix(".py"),
        )
        if prefix
    )
)


class _Preset(FrozenMap[str, Any]):
    """The options of a version of IIT, with their values."""

    __slots__ = ()

    def __getitem__(self, name: str) -> Any:
        if name in self._dict or name in OPTIONS:
            return self._dict[name]
        raise KeyError(f"{name!r}. {advice(str(name), OPTIONS)}")

    def __repr__(self) -> str:
        return as_yaml(self)


def _preset(**options: Any) -> _Preset:
    """Return a preset with these options, and the default of each other one."""
    values = Settings(**options).affecting_results()
    # It chooses how relations are computed, not their values, so a preset leaves it as
    # it is.
    del values["relation_computation"]
    return _Preset(values)


# These options have no effect on the results of IIT 3.0: ``system_phi_measure``,
# ``specification_measure``, ``system_partition_include_total``,
# ``relation_computation`` and ``purview_state_tie_resolution``.
# ``distinction_phi_normalization`` only determines ``normalized_phi``, which IIT 3.0
# does not use, so ``"NONE"`` saves its computation. ``shortcircuit_partitions`` applies
# to the partitions of mechanisms. The search over the partitions of a system always
# stops at Φ = 0.
#
# Ties: ``mechanism_partition_tie_resolution`` decides between the partitions of a
# mechanism and a purview, ``purview_tie_resolution`` between purviews, and
# ``system_partition_tie_resolution`` between the partitions of a system. No option
# decides between overlapping systems with the same Φ, and then none of them is a
# complex.
iit3 = _preset(
    iit_version="IIT_3_0",
    mechanism_phi_measure="EMD",
    ces_measure="EMD",
    # Φ is the distance between cause-effect structures, not a measure for systems. The
    # default would name the requirement of the 2026 version.
    system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
    mechanism_partition_scheme="JOINT_BIPARTITION",
    system_partition_scheme="DIRECTED_BIPARTITION",
    single_micro_units_with_selfloops_have_phi=False,
    # Of the purviews with the largest φ, the largest, as in PyPhi 1.x.
    purview_tie_resolution=["PHI", "PURVIEW_SIZE"],
    mechanism_partition_tie_resolution=["PHI", "PARTITION_LEX"],
    system_partition_tie_resolution=["PHI", "PARTITION_LEX"],
    distinction_phi_normalization="NONE",
    # In cause repertoires, background units are fixed in their current state. This is
    # the convention of PyPhi 1.x and of the literature after 2014. Oizumi et al. (2014)
    # themselves fixed them in their actual past state (Albantakis et al. 2023, S2 Text).
    background_conditioning="CONDITION_CURRENT_STATE",
    # The tolerance at which the published values of IIT 3.0 were computed.
    precision=6,
)
"""The settings of IIT 3.0 (Oizumi et al. 2014).

Its measure is the earth mover's distance, which needs the ``emd`` extra.
``precision`` is set to 6, the default of PyPhi 1.x.

:meta hide-value:"""

# What defines a version is written out, also where it is the default, so that it does
# not change with the default version.
_iit4 = {
    "mechanism_phi_measure": "GENERALIZED_INTRINSIC_DIFFERENCE",
    "specification_measure": "GENERALIZED_INTRINSIC_DIFFERENCE",
    # The smallest normalized φ. Among partitions where that is zero, the most negative
    # value before clamping. Then the largest φ, and then lexicographic order.
    "system_partition_tie_resolution": (
        "NORMALIZED_PHI",
        "SIGNED_NORMALIZED_PHI",
        "NEGATIVE_PHI",
        "PARTITION_LEX",
    ),
}

iit4_2023 = _preset(
    iit_version="IIT_4_0_2023",
    system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
    **_iit4,
)
"""The settings of IIT 4.0 (Albantakis et al. 2023).

φₛ = min(φ_c, φ_e), without the intrinsic-information requirement.

:meta hide-value:"""

iit4_2026 = _preset(
    iit_version="IIT_4_0_2026", system_phi_measure="INTRINSIC_INFORMATION", **_iit4
)
"""The settings of IIT 4.0 with the intrinsic-information requirement.

φₛ = min(φ_c, φ_e, ii(s)) (Mayner et al. 2026, Eq. 23). These are PyPhi's
defaults.

:meta hide-value:"""

by_name: FrozenMap[str, _Preset] = FrozenMap(
    {preset["iit_version"]: preset for preset in (iit3, iit4_2023, iit4_2026)}
)
"""The presets by version, which is ``"IIT_3_0"``, ``"IIT_4_0_2023"`` or
``"IIT_4_0_2026"``.

:meta hide-value:"""

_VERSIONS = {
    "iit3": "IIT_3_0",
    "iit4_2023": "IIT_4_0_2023",
    "iit4_2026": "IIT_4_0_2026",
}
"""The version of IIT that each preset selects, by the name of the preset."""

_PRESET_ATTR_BY_VERSION = {version: attr for attr, version in _VERSIONS.items()}
_IIT4_VERSIONS = frozenset({"IIT_4_0_2023", "IIT_4_0_2026"})


def _warn_if_mip_search_reset(
    name: str | None, *, mip_search: str | None = None
) -> None:
    """Warn if applying an IIT 4.0 preset resets an active ``mip_search`` override.

    Parameters
    ----------
    name : str or None
        The canonical version name from :func:`canonical`.
    mip_search : str or None, optional
        An explicit ``mip_search`` passed alongside ``formalism``. When given,
        the call overrides the preset and no warning is emitted.
    """
    if name is None or mip_search is not None or name not in _IIT4_VERSIONS:
        return
    from pyphi.conf import config

    preset_value = by_name[name]["mip_search"]
    if config.mip_search == preset_value:
        return
    preset_attr = _PRESET_ATTR_BY_VERSION[name]
    warnings.warn(
        f"formalism={name!r} applies the complete {name} preset, which "
        f"resets mip_search from {config.mip_search!r} to {preset_value!r}. "
        f"To combine a version preset with mip_search={config.mip_search!r}, "
        f"pass mip_search={config.mip_search!r} to pyphi.analyze(), or apply "
        f"the option after the preset "
        f"(pyphi.config.override(pyphi.{preset_attr}, "
        f"mip_search={config.mip_search!r})) and leave formalism unset.",
        PyPhiWarning,
        skip_file_prefixes=_SKIP_PREFIXES,
    )


def canonical(formalism: Any) -> str | None:
    """Return the name of the version of IIT that a ``formalism`` argument selects.

    Parameters
    ----------
    formalism : str, mapping or None
        The name of a version (``"IIT_3_0"``) or of its preset (``"iit3"``), in
        upper or lower case, or the preset itself (``pyphi.iit3``).

    Returns
    -------
    str or None
        The version, which is a key of :data:`by_name`, or ``None`` if
        ``formalism`` is ``None``.

    Raises
    ------
    ValueError
        If there is no such version, or if ``formalism`` is a preset with
        changes. Apply a changed preset with ``pyphi.config.override`` instead.

    Examples
    --------
    >>> from pyphi.conf import presets
    >>> presets.canonical("iit3")
    'IIT_3_0'
    """
    if formalism is None:
        return None
    if isinstance(formalism, Mapping):
        name = formalism.get("iit_version")
    else:
        name = _VERSIONS.get(str(formalism).lower(), str(formalism).upper())
    preset = by_name.get(name) if isinstance(name, str) else None
    if preset is None:
        valid = ", ".join(sorted(by_name))
        raise ValueError(f"unknown formalism {formalism!r}; expected one of: {valid}")
    if isinstance(formalism, Mapping) and formalism != preset:
        raise ValueError(
            f"formalism= selects a published version of IIT by its preset, but "
            f"this mapping differs from the {name} preset. To compute with "
            "modified settings, apply them with pyphi.config.override(settings) "
            "and leave formalism unset."
        )
    return name


def use(formalism: Any) -> AbstractContextManager[Any]:
    """Return a context manager that applies the preset of a version of IIT.

    Parameters
    ----------
    formalism : str, mapping or None
        The version, as for :func:`canonical`. ``None`` changes nothing.

    Returns
    -------
    contextlib.AbstractContextManager
        The context manager.

    Raises
    ------
    ValueError
        If ``formalism`` is not accepted by :func:`canonical`.
    """
    name = canonical(formalism)
    if name is None:
        return nullcontext()
    _warn_if_mip_search_reset(name)
    from pyphi.conf import config

    return config.override(by_name[name])


__all__ = [
    "by_name",
    "canonical",
    "iit3",
    "iit4_2023",
    "iit4_2026",
    "use",
]
