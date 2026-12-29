"""Checks that the options in ``pyphi.config`` exist and agree with one another.

A measure, scheme or rule has to be registered under the name that an option gives.
Users can register their own, so the names are looked up when the option is set.

The version of IIT also has to accept it. Values that are each valid can together
match no version of IIT. The result would then be labeled as φ of a version that does
not define it.

The checks run each time the configuration changes. They run after all the values of an
``override`` or of a file are in place, so options that have to agree can change
together. A change that fails raises :class:`~pyphi.exceptions.ConfigurationError`, and
the configuration stays as it was. Computations rely on this and do not check it again.

To compute with a combination that is rejected here, set
``pyphi.config.validate_config`` to ``False``.

Notes
-----
What each version accepts is defined by its class, in attributes such as
``compatible_measures`` (see :class:`~pyphi.formalism.base.PhiFormalism`). An option
that a version does not use, such as ``system_phi_measure`` under IIT 3.0, can have any
registered value.

``iit_version`` and ``system_phi_measure`` have to agree about the
intrinsic-information requirement (Mayner et al. 2026, Eq. 23).
``"IIT_4_0_2026"`` includes it and ``"IIT_4_0_2023"`` does not, so with a
mismatch the result would carry the name of one version and the value of the
other.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING
from typing import Any

from pyphi.conf.registered import REGISTRIES
from pyphi.conf.registered import is_part_of_pyphi
from pyphi.conf.registered import load_registry
from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings
from pyphi.exceptions import ConfigurationError
from pyphi.exceptions import UnregisteredValueError
from pyphi.utils import did_you_mean

if TYPE_CHECKING:
    from pyphi.formalism.base import PhiFormalism

_ACCEPTED_IN: dict[str, str] = {
    name: option.metadata["accepted_in"]
    for name, option in OPTIONS.items()
    if option.metadata["accepted_in"] is not None
}
"""The attribute in which a version of IIT lists the values that it accepts."""

CHECKED_OPTIONS = REGISTRIES.keys() | _ACCEPTED_IN.keys()
"""The options that :func:`check_settings` checks."""

MISSPELLED = 7 / 8
"""How similar a suggestion has to be to the name that was given.

Two names of eight letters are this similar if one letter differs. A name that is less
similar can belong to another option or measure, which gives other results."""

_FIRST_RULES = ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "PHI")
"""The rules that can choose the minimum partition, before others decide between ties."""


def _names(option: str, value: Any) -> tuple[Any, ...]:
    """Return the names in the value of an option. Those for ties can have several."""
    if isinstance(value, tuple) and value and option.endswith("_tie_resolution"):
        return value
    return (value,)


def _accepted(version: PhiFormalism, option: str) -> Collection[str] | None:
    """Return the values that a version of IIT accepts, or ``None`` for any value."""
    if option == "system_phi_measure" and not version.uses_system_phi_measure:
        return None
    accepted = getattr(version, _ACCEPTED_IN[option], None)
    if accepted is None and option in ("mechanism_phi_measure", "system_phi_measure"):
        return version.compatible_measures
    return accepted


def incompatibility(
    version: PhiFormalism, option: str, value: Any, given: str | None = None
) -> str | None:
    """Return why a version of IIT does not accept a value, or ``None`` if it does.

    Parameters
    ----------
    version : PhiFormalism
        The version of IIT.
    option : str
        The option that has the value, or whose place the value takes.
    value : object
        The value.
    given : str, optional
        How the value was given, for the message. By default, as the option.
    """
    accepted = _accepted(version, option)
    if accepted is None:
        return None
    rejected = [name for name in _names(option, value) if name not in accepted]
    if option.endswith("_tie_resolution"):
        # Users can add rules of their own.
        rules = load_registry(*REGISTRIES[option][0])
        rejected = [name for name in rejected if is_part_of_pyphi(rules[name])]
    if not rejected:
        return None
    message = (
        f"{given or f'{option}={value!r}'} is not compatible with "
        f"iit_version={version.name!r}, which accepts {sorted(accepted)}."
    )
    name = rejected[0]
    others = [o for o in _ACCEPTED_IN if name in (_accepted(version, o) or ())]
    if others:
        message += f" It accepts {name!r} only as {' and '.join(others)}."
    return message


def _check_registered(option: str, value: Any) -> None:
    """Raise an error if a name in the value of an option is not registered."""
    registries = REGISTRIES[option]
    for name in _names(option, value):
        if isinstance(name, str) and any(
            name in load_registry(*registry) for registry in registries
        ):
            continue
        known = sorted({n for registry in registries for n in load_registry(*registry)})
        hint = did_you_mean(name, known, cutoff=MISSPELLED)
        given = f"{option}={value!r}"
        if name is not value:
            given += f": {name!r}"
        raise UnregisteredValueError(
            f"{given} is not a registered name.{hint} Registered: {known}."
        )


def _check_first_rule(version: PhiFormalism, settings: Settings, option: str) -> None:
    """Raise an error unless the rules for partitions begin with the smallest φ.

    φ of a mechanism or a system is that over the partition with the smallest value. A
    search relies on this, for example when it ends at a partition over which φ is zero.
    """
    value = getattr(settings, option)
    if _names(option, value)[0] not in _FIRST_RULES:
        raise ConfigurationError(
            f"{option}={value!r} is not compatible with "
            f"iit_version={version.name!r}. The first rule has to be one of "
            f"{list(_FIRST_RULES)} that this version accepts, because the minimum "
            "partition is the one with the smallest φ or normalized φ."
        )


def _check_requirement(version: PhiFormalism, measure: str) -> None:
    """Raise an error unless version and measure agree about the requirement on φₛ."""
    from pyphi.measures.distribution import resolve_system_measure

    attribute = "applies_intrinsic_information_requirement"
    required = getattr(version, attribute, False)
    if required == getattr(resolve_system_measure(measure), attribute, False):
        return
    raise ConfigurationError(
        f"iit_version={version.name!r} "
        f"{'has' if required else 'does not have'} the intrinsic-information "
        "requirement on φₛ (Mayner et al. 2026, Eq. 23), but "
        f"system_phi_measure={measure!r} "
        f"{'does not apply' if required else 'applies'} it. The presets "
        "pyphi.iit4_2023 and pyphi.iit4_2026 set both, as does the formalism= argument."
    )


def check_settings(settings: Settings) -> None:
    """Raise an error if an option names nothing, or the options do not agree.

    Parameters
    ----------
    settings : Settings
        The settings.

    Raises
    ------
    ConfigurationError
        For the first problem that is found. The message says what to change.
    """
    from pyphi.formalism.base import FORMALISM_REGISTRY

    for option in REGISTRIES:
        _check_registered(option, getattr(settings, option))

    version = FORMALISM_REGISTRY[settings.iit_version]
    for option in _ACCEPTED_IN:
        message = incompatibility(version, option, getattr(settings, option))
        if message is not None:
            raise ConfigurationError(message)
    for option in (
        "mechanism_partition_tie_resolution",
        "system_partition_tie_resolution",
    ):
        _check_first_rule(version, settings, option)
    if version.uses_system_phi_measure:
        _check_requirement(version, settings.system_phi_measure)
