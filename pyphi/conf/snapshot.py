# pyright: strict
"""A read-only copy of PyPhi's options, which each result keeps in ``result.config``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import fields
from dataclasses import replace
from typing import Any

from pyphi.conf._helpers import yaml_repr
from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import FormalismConfig
from pyphi.conf.formalism import IITConfig
from pyphi.conf.infrastructure import (
    _PARALLEL_LEVEL_FIELDS,  # pyright: ignore[reportPrivateUsage]
)
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig

_INFRA_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(InfrastructureConfig))
_NUMERICS_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(NumericsConfig))
_IIT_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(IITConfig))
_AC_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(ActualCausationConfig))
_LAYER_FIELD_SETS: dict[type, frozenset[str]] = {
    InfrastructureConfig: frozenset(_INFRA_FIELDS),
    NumericsConfig: frozenset(_NUMERICS_FIELDS),
    IITConfig: frozenset(_IIT_FIELDS),
    ActualCausationConfig: frozenset(_AC_FIELDS),
}


@dataclass(frozen=True)
class ConfigSnapshot:
    """A read-only copy of all of PyPhi's options.

    The ``config`` attribute of a result is a snapshot of the options with which
    it was computed. ``pyphi.config.snapshot()`` returns one of the current
    options. To compute something else with the same options, pass the snapshot
    to ``override``::

        with pyphi.config.override(analysis.config):
            other = pyphi.analyze(substrate, other_state)

    Attributes
    ----------
    formalism : FormalismConfig
        What was computed: the version of IIT, its measures and partitions, and
        the rules for ties.
    infrastructure : InfrastructureConfig
        How PyPhi ran: speed, memory, printed output and checks.
    numerics : NumericsConfig
        How close two numbers had to be to count as equal.
    """

    formalism: FormalismConfig
    infrastructure: InfrastructureConfig
    numerics: NumericsConfig

    __repr__ = yaml_repr

    def without_parallelism(self) -> ConfigSnapshot:
        """Return a copy of the options in which nothing runs in parallel."""
        settings = {
            name: {**getattr(self.infrastructure, name), "parallel": False}
            for name in _PARALLEL_LEVEL_FIELDS
        }
        return replace(
            self, infrastructure=replace(self.infrastructure, parallel=False, **settings)
        )

    def diff(self, other: ConfigSnapshot) -> dict[str, tuple[Any, Any]]:
        """Return the options whose values differ from those of another snapshot.

        Parameters
        ----------
        other : ConfigSnapshot
            The snapshot to compare with.

        Returns
        -------
        dict[str, tuple]
            For each option that differs, its path and its value here and in
            ``other``.

        Examples
        --------
        >>> import pyphi
        >>> before = pyphi.config.snapshot()
        >>> with pyphi.config.override(precision=6):
        ...     before.diff(pyphi.config.snapshot())
        {'numerics.precision': (13, 6)}
        """
        result: dict[str, tuple[Any, Any]] = {}
        if self.infrastructure != other.infrastructure:
            for name in _INFRA_FIELDS:
                self_val = getattr(self.infrastructure, name)
                other_val = getattr(other.infrastructure, name)
                if self_val != other_val:
                    result[f"infrastructure.{name}"] = (self_val, other_val)
        if self.numerics != other.numerics:
            for name in _NUMERICS_FIELDS:
                self_val = getattr(self.numerics, name)
                other_val = getattr(other.numerics, name)
                if self_val != other_val:
                    result[f"numerics.{name}"] = (self_val, other_val)
        if self.formalism.iit != other.formalism.iit:
            for name in _IIT_FIELDS:
                self_val = getattr(self.formalism.iit, name)
                other_val = getattr(other.formalism.iit, name)
                if self_val != other_val:
                    result[f"formalism.iit.{name}"] = (self_val, other_val)
        if self.formalism.actual_causation != other.formalism.actual_causation:
            for name in _AC_FIELDS:
                self_val = getattr(self.formalism.actual_causation, name)
                other_val = getattr(other.formalism.actual_causation, name)
                if self_val != other_val:
                    result[f"formalism.actual_causation.{name}"] = (self_val, other_val)
        return result

    def as_overrides(self) -> dict[str, Any]:
        """Return the options as a dictionary that ``pyphi.config.override`` accepts.

        ``pyphi.config.override(**snapshot.as_overrides())`` has the same effect
        as ``pyphi.config.override(snapshot)``. The dictionary can be edited
        first.

        Returns
        -------
        dict[str, object]
            The value of every option. Options of ``formalism`` have a path as
            the key, such as ``iit.version``, and the others have their name.
        """
        result: dict[str, Any] = {}
        for name in _INFRA_FIELDS:
            result[name] = getattr(self.infrastructure, name)
        for name in _NUMERICS_FIELDS:
            result[name] = getattr(self.numerics, name)
        for name in _IIT_FIELDS:
            result[f"iit.{name}"] = getattr(self.formalism.iit, name)
        for name in _AC_FIELDS:
            result[f"actual_causation.{name}"] = getattr(
                self.formalism.actual_causation, name
            )
        return result

    @classmethod
    def from_builtins(cls, data: Mapping[str, Any]) -> ConfigSnapshot:
        """Return the snapshot that nested dictionaries describe.

        Saved results contain this form.

        Parameters
        ----------
        data : mapping
            The groups of options, each a dictionary. Options that PyPhi does
            not have are ignored, and options that are missing get their default
            values, so results that another version of PyPhi saved can be read.

        Returns
        -------
        ConfigSnapshot
            The snapshot.
        """

        def build(layer_cls: type, layer_data: Mapping[str, Any]) -> Any:
            names = _LAYER_FIELD_SETS[layer_cls]
            return layer_cls(**{k: v for k, v in layer_data.items() if k in names})

        formalism_data = data.get("formalism", {})
        return cls(
            formalism=FormalismConfig(
                iit=build(IITConfig, formalism_data.get("iit", {})),
                actual_causation=build(
                    ActualCausationConfig, formalism_data.get("actual_causation", {})
                ),
            ),
            infrastructure=build(InfrastructureConfig, data.get("infrastructure", {})),
            numerics=build(NumericsConfig, data.get("numerics", {})),
        )


__all__ = [
    "ActualCausationConfig",
    "ConfigSnapshot",
    "FormalismConfig",
    "IITConfig",
    "InfrastructureConfig",
    "NumericsConfig",
]
