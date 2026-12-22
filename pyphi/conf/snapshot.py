# pyright: strict
"""Frozen snapshot of the three config layers, attached to result objects.

A :class:`ConfigSnapshot` mirrors the live ``pyphi.config`` shape but is
immutable: once a result object carries a snapshot, mutating the live
global doesn't change the snapshot's view of what produced the result.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import fields
from dataclasses import replace
from typing import Any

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
    """Immutable snapshot of the three config layers at construction time.

    Result objects carry one of these so reproducibility is self-contained:
    rerunning a saved result is ``pyphi.config.override(snap)`` (or
    ``pyphi.config.override(**snap.as_overrides())``), which restores every
    field — including the formalism version and other fields whose bare
    names collide between the IIT and actual-causation sub-namespaces.
    """

    formalism: FormalismConfig
    infrastructure: InfrastructureConfig
    numerics: NumericsConfig

    def without_parallelism(self) -> ConfigSnapshot:
        """Return a worker snapshot with every parallel evaluation disabled."""
        settings = {
            name: {**getattr(self.infrastructure, name), "parallel": False}
            for name in _PARALLEL_LEVEL_FIELDS
        }
        return replace(
            self, infrastructure=replace(self.infrastructure, parallel=False, **settings)
        )

    def diff(self, other: ConfigSnapshot) -> dict[str, tuple[Any, Any]]:
        """Return ``{dotted-path: (self_value, other_value)}`` for fields that differ.

        Walks one level deeper into ``formalism`` so nested IIT and AC
        sub-namespace fields surface with their qualified paths
        (``formalism.iit.mechanism_phi_measure``, ...).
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
        """Return a full-fidelity override mapping for this snapshot.

        Infrastructure and numerics fields appear under their flat names;
        every formalism field appears under its qualified dotted path
        (``iit.version``, ``actual_causation.mechanism_partition_scheme``,
        ...), so fields whose bare names collide between the two formalism
        sub-namespaces are included. ``pyphi.config.override(snap)`` or
        ``pyphi.config.override(**snap.as_overrides())`` reproduces the
        snapshotted configuration exactly.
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
        """Rehydrate a snapshot from its plain-builtins (dict) form.

        Inverse of ``msgspec.to_builtins`` on a snapshot, as used by the
        serialization layer. Unknown field names are ignored and missing
        fields take their defaults, so payloads written by other PyPhi
        versions still load.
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
