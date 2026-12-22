"""Eager config-combination validation.

Single-field validity is enforced by each config dataclass's
``__post_init__``. This module adds the orthogonal layer of *cross-field*
constraints: combinations of individually-valid options that together compute
nonsense or a silently-different quantity. They are evaluated on every write
to ``pyphi.config``: after each assignment, and once after all the values of an
:meth:`~pyphi.conf._global._GlobalConfig.override` or ``load_yaml`` call are
applied (gated by ``config.infrastructure.validate_config``). A wrong
combination fails at the point of configuration with a
:class:`~pyphi.conf.ConfigurationError` that names the two conflicting fields
and a concrete fix, rather than at compute time, deep in the math, or not at
all. Snapshots installed in parallel workers come from an already-checked
configuration and are not checked again.

A constraint fires only on a combination that is wrong, not one that is
merely inert. An option left at a default that the active formalism
never consults is not flagged — for example, an IIT 3.0 config leaves
``system_phi_measure`` at its IIT 4.0 default, but IIT 3.0 never reads it.

The measure/version constraint reproduces the reactive
``check_measure_compatible`` boundary (each formalism's ``compatible_measures``)
eagerly, so the two cannot diverge from what the compute path enforces. A
formalism that accepts different measures for mechanisms and for systems
declares ``compatible_mechanism_measures`` and ``compatible_system_measures``,
and each field is checked against the set for its role: under IIT 4.0,
``INTRINSIC_INFORMATION`` is a system measure (and a specification measure)
but not a mechanism measure.

Register a constraint by appending a :class:`ConfigConstraint` to
:data:`CONFIG_CONSTRAINTS`, or with :func:`register_constraint`. A check
returns a message for a combination that is wrong, and raises
:class:`~pyphi.conf._field_routing.UnregisteredValueError` for a name that
nothing is registered under (a misspelt measure, scheme or strategy), which no
other option can fix.

An option whose value names an entry of a registry is checked here as well,
not in its dataclass: the registries live in modules that import
:mod:`pyphi.conf`, and reading them at the time of the write means that an
entry a user registers after import can be selected.

Notes
-----
The intrinsic-information requirement (Eq. 23) is keyed on the system
measure (``applies_intrinsic_information_requirement``), and each IIT 4.0
formalism declares whether it is defined by the requirement. The two must
agree. ``IIT_4_0_2026`` with a measure that lacks the requirement would compute
the 2023 quantity while reporting version 2026; ``IIT_4_0_2023`` with a
measure that applies it would compute the 2026 quantity while reporting
version 2023. Both are formalism mixtures matching no paper. The second is
also what setting ``formalism.iit.version`` alone produces, since the default
system measure applies the requirement.

The ``background_conditioning_compatible_with_version`` constraint pins IIT 3.0 to
``CONDITION_CURRENT_STATE`` (the shipped preset's convention). The marginalized IIT 3.0
variant opts out via ``validate_config=False``, which also disables the matching
dispatch-boundary checks.

``precision`` is not constrained against any other field.

The ``system_partition_scheme_compatible_with_version`` constraint binds only
under formalisms that restrict their system partition schemes. IIT 3.0 accepts
only ``DIRECTED_BIPARTITION`` / ``DIRECTED_BIPARTITION_CUT_ONE`` (its
``sia_partitions`` raises for any other scheme), so the constraint mirrors that
boundary eagerly via the formalism's ``compatible_system_partition_schemes``.
IIT 4.0 accepts any registered scheme — a non-default scheme computes a
well-defined per-scheme phi — so it declares
``compatible_system_partition_schemes = None`` and its partition scheme is left
unconstrained.
"""

from __future__ import annotations

import difflib
import importlib
import sys
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pyphi.conf._field_routing import ConfigurationError
from pyphi.conf._field_routing import UnregisteredValueError

# A constraint inspects the (post-override) config and returns an error message
# — naming both conflicting fields and a fix — when violated, else ``None``.
ConstraintCheck = Callable[[Any], str | None]


@dataclass(frozen=True)
class ConfigConstraint:
    """A named cross-field config constraint."""

    name: str
    check: ConstraintCheck


CONFIG_CONSTRAINTS: list[ConfigConstraint] = []


def register_constraint(name: str) -> Callable[[ConstraintCheck], ConstraintCheck]:
    """Decorator registering a constraint-check function under ``name``."""

    def decorator(func: ConstraintCheck) -> ConstraintCheck:
        CONFIG_CONSTRAINTS.append(ConfigConstraint(name=name, check=func))
        return func

    return decorator


def check_config_constraints(config: Any) -> None:
    """Run every registered constraint against ``config``.

    Raises :class:`~pyphi.conf.ConfigurationError` on the first violation, with
    a message naming the two conflicting fields and a concrete fix.
    """
    for constraint in CONFIG_CONSTRAINTS:
        message = constraint.check(config)
        if message is not None:
            raise ConfigurationError(message)


# Sentinel: the formalism registry isn't importable yet (the conf package's
# bootstrap auto-load of ``pyphi_config.yml`` runs during ``pyphi.conf`` import,
# before ``pyphi.formalism`` exists). Validation is skipped in that window; every
# post-import ``override`` / ``load_yaml`` still validates.
_FORMALISM_UNAVAILABLE = object()


def _get_module(name: str) -> Any | None:
    """Return an imported module by name, or ``None`` if unavailable."""
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _active_formalism(version: str) -> Any:
    """Return the formalism instance for ``version``.

    Returns ``None`` if ``version`` is unregistered (which includes a value
    that is not a string), or :data:`_FORMALISM_UNAVAILABLE` if the formalism
    registry can't be imported yet (the bootstrap window; see
    :data:`_FORMALISM_UNAVAILABLE`). Imported lazily: ``pyphi.formalism``
    depends on ``pyphi.conf``, so a module-level import would be circular.
    """
    mod = _get_module("pyphi.formalism.base")
    if mod is None:
        return _FORMALISM_UNAVAILABLE
    registry = getattr(mod, "FORMALISM_REGISTRY", None)
    if registry is None:
        return _FORMALISM_UNAVAILABLE

    if type(version) is not str and not isinstance(version, str):
        return None
    return registry.store.get(version)


def _compatible_measures(version: str) -> frozenset[str] | None | object:
    """Return the active formalism's ``compatible_measures`` (or the ``None`` /
    :data:`_FORMALISM_UNAVAILABLE` sentinels from :func:`_active_formalism`)."""
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        return formalism
    measures = formalism.compatible_measures
    return measures if type(measures) is frozenset else frozenset(measures)


def _strategy_components(strategy: Any) -> tuple[str, ...] | None:
    """Return the component names of a tie-resolution strategy value.

    A strategy is one registered name or a sequence of them. Returns ``None``
    for any other value.
    """
    t = type(strategy)
    if t is str:
        return (strategy,)
    if t is tuple:
        for c in strategy:
            if type(c) is not str and not isinstance(c, str):
                return None
        return strategy
    if isinstance(strategy, str):
        return (strategy,)
    if isinstance(strategy, Sequence) and all(isinstance(c, str) for c in strategy):
        return tuple(strategy)
    return None


def _require_registered_partition_scheme(
    path: str, scheme: Any, registry_name: str
) -> None:
    """Raise :class:`UnregisteredValueError` if ``scheme`` is not a registered
    scheme name.

    ``registry_name`` names a partition-scheme registry in
    :mod:`pyphi.partition`, imported lazily because ``pyphi.partition`` depends
    on ``pyphi.conf``. The check is skipped while that module cannot be
    imported yet (the bootstrap window).
    """
    mod = _get_module("pyphi.partition")
    if mod is None:
        return
    registry = getattr(mod, registry_name, None)
    if registry is None:
        return
    store = registry.store
    if type(scheme) is str and scheme in store:
        return
    _require_registered(f"formalism.{path}", scheme, store, "partition scheme")


def _require_registered(
    path: str,
    value: Any,
    known: Any,
    kind: str,
    *,
    component: bool = False,
    accepted_by: str | None = None,
) -> None:
    """Raise :class:`UnregisteredValueError` if ``value`` is not in ``known``.

    ``component`` marks ``value`` as one entry of the option at ``path``. The
    message suggests the closest known name. ``accepted_by`` names the
    formalism that fixes ``known``; the message then says ``value`` is not
    accepted by it, which also covers a measure that is registered but
    belongs to another formalism.
    """
    if type(value) is str and value in known:
        return
    if isinstance(value, str) and value in known:
        return
    close = difflib.get_close_matches(str(value), sorted(known), n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    subject = f"{path} entry {value!r}" if component else f"{path}={value!r}"
    if accepted_by is not None:
        raise UnregisteredValueError(
            f"{subject} is not one of the {kind} that {accepted_by} accepts."
            f"{hint} Accepted: {sorted(known)}."
        )
    raise UnregisteredValueError(
        f"{subject} is not a registered {kind}.{hint} Registered: {sorted(known)}."
    )


def _require_registered_measure(field_name: str, value: Any) -> None:
    """Raise :class:`UnregisteredValueError` if no measure is registered under
    ``value`` for the IIT option ``field_name``.

    A name that is not registered cannot be fixed by changing the version, so
    it is reported as unregistered rather than as incompatible. Registries are
    imported lazily: :mod:`pyphi.measures` depends on :mod:`pyphi.conf`.
    """
    from pyphi.measures import ces
    from pyphi.measures import distribution as d

    if field_name == "system_phi_measure":
        known = set(d.composite_measures)
    elif field_name == "ces_measure":
        known = set(ces.measures)
    else:
        known = (
            set(d.distribution_measures)
            | set(d.state_aware_measures)
            | set(d.stateful_distribution_measures)
            | set(d.composite_measures)
        )
    _require_registered(f"formalism.iit.{field_name}", value, known, "measure")


def measure_role_error(
    field_name: str,
    measure: str,
    version: str,
    accepted: frozenset[str],
) -> str:
    """Build the diagnostic when a measure belongs to a formalism but not to
    the requested role (mechanism vs system). Shared by the config constraint
    layer and the IIT 4.0 runtime check."""
    role = "mechanism" if field_name == "mechanism_phi_measure" else "system"
    reason = (
        " It is defined for systems only: its minimum with the "
        "intrinsic differentiation is the intrinsic-information "
        "requirement on φₛ (Mayner et al. 2026, Eq. 23), which has no "
        "counterpart for a mechanism over a purview, and it remains "
        "valid as formalism.iit.system_phi_measure and "
        "formalism.iit.specification_measure."
        if measure == "INTRINSIC_INFORMATION" and role == "mechanism"
        else ""
    )
    return (
        f"formalism.iit.{field_name}={measure!r} is not a {role} "
        f"measure under formalism.iit.version={version!r}.{reason} "
        f"Compatible {role} measures for this version: "
        f"{sorted(accepted)}. Fix: set formalism.iit.{field_name} to "
        f"one of those."
    )


def _phi_measure_violation(
    field_name: str,
    measure: str,
    version: str,
    accepted: frozenset[str],
    compatible: frozenset[str],
) -> str:
    """Describe a φ measure that the active formalism rejects in one role.

    Parameters
    ----------
    field_name : str
        The offending field, ``"mechanism_phi_measure"`` or
        ``"system_phi_measure"``.
    measure : str
        The configured measure name.
    version : str
        The configured ``formalism.iit.version``.
    accepted : frozenset of str
        The measures the formalism accepts in the field's role.
    compatible : frozenset of str
        Every measure the formalism defines, in any role.

    Returns
    -------
    str
        The violation message. A measure that the formalism defines for the
        other role is reported as such; any other measure is reported as
        incompatible with the version.

    Raises
    ------
    ConfigurationError
        If ``measure`` is not a registered measure at all.
    """
    if measure in compatible:
        return measure_role_error(field_name, measure, version, accepted)
    _require_registered_measure(field_name, measure)
    return (
        f"formalism.iit.{field_name}={measure!r} is not compatible "
        f"with formalism.iit.version={version!r}. Compatible measures "
        f"for this version: {sorted(accepted)}. Fix: set "
        f"formalism.iit.{field_name} to one of those, or change "
        f"formalism.iit.version to one whose formalism defines "
        f"{measure!r}."
    )


@register_constraint("measure_compatible_with_version")
def _measure_compatible_with_version(config: Any) -> str | None:
    """The configured measures must be defined by the active IIT formalism.

    Pairing a version with a measure outside its ``compatible_measures`` (e.g.
    ``IIT_3_0`` with ``INTRINSIC_INFORMATION``, or ``IIT_4_0_2023`` with
    ``EMD``) computes a different mathematical object than that formalism's φ.
    """
    iit = config.formalism.iit
    version = iit.version

    formalism = _active_formalism(version)
    if formalism is _FORMALISM_UNAVAILABLE:
        return None  # bootstrap window; see _FORMALISM_UNAVAILABLE
    if formalism is None:
        from pyphi.formalism.base import FORMALISM_REGISTRY

        return (
            f"formalism.iit.version={version!r} is not a registered IIT "
            f"formalism. Fix: set formalism.iit.version to one of "
            f"{sorted(FORMALISM_REGISTRY.store)}."
        )
    raw_compatible = formalism.compatible_measures
    compatible = (
        raw_compatible
        if type(raw_compatible) is frozenset
        else frozenset(raw_compatible)
    )

    # A value that is not a string names no measure. It is reported here
    # because the membership tests below raise ``TypeError`` on an unhashable
    # value (a list or a mapping, as a configuration file can supply).
    for field_name in (
        "mechanism_phi_measure",
        "system_phi_measure",
        "specification_measure",
        "ces_measure",
    ):
        value = getattr(iit, field_name)
        if type(value) is not str and not isinstance(value, str):
            _require_registered_measure(field_name, value)

    # A formalism may accept a measure for systems but not for mechanisms
    # (or the reverse); without a declaration for the role, every measure
    # the formalism defines is accepted in it.
    fields_to_check = [("mechanism_phi_measure", "compatible_mechanism_measures")]
    # Whether ``system_phi_measure`` applies is a fact about the formalism
    # (IIT 3.0 derives system phi from the CES distance and never reads it),
    # so consult its declaration rather than the version-name spelling.
    if getattr(formalism, "uses_system_phi_measure", False):
        fields_to_check.append(("system_phi_measure", "compatible_system_measures"))

    for field_name, role_attribute in fields_to_check:
        measure = getattr(iit, field_name)
        declared = getattr(formalism, role_attribute, None)
        accepted = (
            compatible
            if declared is None
            else declared
            if type(declared) is frozenset
            else frozenset(declared)
        )
        if measure not in accepted:
            return _phi_measure_violation(
                field_name, measure, version, accepted, compatible
            )

    # ``specification_measure`` drives the specified-state search wherever
    # the formalism has one (the IIT 4.0 family; IIT 3.0 never consults it),
    # so an unsupported value silently changes Φ and φ_s. Formalisms without
    # a declaration are not constrained.
    compatible_spec = getattr(formalism, "compatible_specification_measures", None)
    if compatible_spec is not None and iit.specification_measure not in compatible_spec:
        _require_registered_measure("specification_measure", iit.specification_measure)
        return (
            f"formalism.iit.specification_measure="
            f"{iit.specification_measure!r} is not compatible with "
            f"formalism.iit.version={version!r}. Compatible specification "
            f"measures for this version: {sorted(compatible_spec)}. Fix: set "
            f"formalism.iit.specification_measure to one of those, or change "
            f"formalism.iit.version to one whose formalism accepts "
            f"{iit.specification_measure!r}."
        )

    # ``ces_measure`` defines Φ wherever the formalism derives system Φ from
    # the CES (directly for IIT 3.0's CES distance; as the Σφ convention for
    # IIT 4.0), so an unsupported value silently computes a different
    # quantity. Formalisms without a declaration are not constrained.
    compatible_ces = getattr(formalism, "compatible_ces_measures", None)
    if compatible_ces is not None and iit.ces_measure not in compatible_ces:
        _require_registered_measure("ces_measure", iit.ces_measure)
        return (
            f"formalism.iit.ces_measure={iit.ces_measure!r} is not compatible "
            f"with formalism.iit.version={version!r}. Compatible CES measures "
            f"for this version: {sorted(compatible_ces)}. Fix: set "
            f"formalism.iit.ces_measure to one of those, or change "
            f"formalism.iit.version to one that supports {iit.ces_measure!r}."
        )
    return None


@register_constraint("system_partition_scheme_compatible_with_version")
def _system_partition_scheme_compatible_with_version(config: Any) -> str | None:
    """The system partition scheme must be registered and be one the active
    formalism accepts.

    IIT 3.0 only supports ``DIRECTED_BIPARTITION`` /
    ``DIRECTED_BIPARTITION_CUT_ONE`` system schemes (its ``sia_partitions``
    raises otherwise); pairing it with any other scheme computes nothing usable.
    Formalisms that accept any registered scheme declare
    ``compatible_system_partition_schemes = None`` and are not constrained.
    """
    iit = config.formalism.iit
    _require_registered_partition_scheme(
        "iit.system_partition_scheme",
        iit.system_partition_scheme,
        "system_partition_types",
    )
    version = iit.version
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        # Bootstrap window, or unregistered version (the measure constraint
        # reports an unregistered version).
        return None
    compatible = getattr(formalism, "compatible_system_partition_schemes", None)
    if compatible is None:
        return None  # unconstrained (e.g. IIT 4.0)
    scheme = iit.system_partition_scheme
    if scheme not in compatible:
        return (
            f"formalism.iit.system_partition_scheme={scheme!r} is not compatible "
            f"with formalism.iit.version={version!r}. Compatible system partition "
            f"schemes for this version: {sorted(compatible)}. Fix: set "
            f"formalism.iit.system_partition_scheme to one of those, or change "
            f"formalism.iit.version to one whose formalism accepts {scheme!r}."
        )
    return None


@register_constraint("mechanism_partition_scheme_compatible_with_version")
def _mechanism_partition_scheme_compatible_with_version(config: Any) -> str | None:
    """The mechanism partition schemes must be registered, and the IIT one
    must be one the active formalism accepts.

    The actual-causation scheme is checked for registration only. IIT 3.0
    defines mechanism-level φ over bipartitions (with the wedge
    tripartition as its registered variant); pairing it with the IIT 4.0
    ``JOINT_PARTITION_ALL`` family silently computes a different quantity
    than the 2014 paper's φ. Formalisms that accept any registered scheme
    declare ``compatible_mechanism_partition_schemes = None`` and are not
    constrained.
    """
    formalism_cfg = config.formalism
    iit = formalism_cfg.iit
    ac_scheme = formalism_cfg.actual_causation.mechanism_partition_scheme
    mod = _get_module("pyphi.partition")
    if mod is not None:
        registry = getattr(mod, "partition_types", None)
        if registry is not None:
            store = registry.store
            if not (
                type(iit.mechanism_partition_scheme) is str
                and iit.mechanism_partition_scheme in store
            ):
                _require_registered(
                    "formalism.iit.mechanism_partition_scheme",
                    iit.mechanism_partition_scheme,
                    store,
                    "partition scheme",
                )
            if not (type(ac_scheme) is str and ac_scheme in store):
                _require_registered(
                    "formalism.actual_causation.mechanism_partition_scheme",
                    ac_scheme,
                    store,
                    "partition scheme",
                )
    version = iit.version
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        return None
    compatible = getattr(formalism, "compatible_mechanism_partition_schemes", None)
    if compatible is None:
        return None  # unconstrained (e.g. IIT 4.0)
    scheme = iit.mechanism_partition_scheme
    if scheme not in compatible:
        return (
            f"formalism.iit.mechanism_partition_scheme={scheme!r} is not "
            f"compatible with formalism.iit.version={version!r}. Compatible "
            f"mechanism partition schemes for this version: "
            f"{sorted(compatible)}. Fix: set "
            f"formalism.iit.mechanism_partition_scheme to one of those, or "
            f"change formalism.iit.version to one whose formalism accepts "
            f"{scheme!r}."
        )
    return None


@register_constraint("sia_tie_resolution_compatible_with_version")
def _sia_tie_resolution_compatible_with_version(config: Any) -> str | None:
    """The SIA tie-resolution strategies must be ones the active formalism's
    SIA result type supports.

    IIT 3.0 SIA results carry only raw phi and the MIP, so strategies reading
    ``normalized_phi`` or ``purview`` (e.g. the IIT 4.0 default
    ``NORMALIZED_PHI``) raise ``AttributeError`` at compute time. Formalisms
    whose SIA type supports every registered strategy declare
    ``compatible_sia_tie_strategies = None`` and are not constrained.
    """
    iit = config.formalism.iit
    version = iit.version
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        return None
    compatible = getattr(formalism, "compatible_sia_tie_strategies", None)
    if compatible is None:
        return None  # unconstrained (e.g. IIT 4.0)
    components = _strategy_components(iit.sia_tie_resolution)
    if components is None:
        return None  # reported by tie_resolution_strategies_registered
    for component in components:
        if component not in compatible:
            return (
                f"formalism.iit.sia_tie_resolution component {component!r} is "
                f"not compatible with formalism.iit.version={version!r}. "
                f"Compatible SIA tie strategies for this version: "
                f"{sorted(compatible)}. Fix: set formalism.iit.sia_tie_resolution "
                f"to use only those (the shipped preset uses "
                f"['PHI', 'PARTITION_LEX']), or change formalism.iit.version."
            )
    return None


@register_constraint("tie_resolution_strategies_registered")
def _tie_resolution_strategies_registered(config: Any) -> str | None:
    """Every tie-resolution strategy component must name a registered
    strategy, so a typo fails at configuration time rather than in the
    middle of a computation.

    Imported lazily: ``pyphi.resolve_ties`` depends on ``pyphi.conf``, so a
    module-level import would be circular; during the bootstrap window the
    check is skipped (every post-import ``override`` / ``load_yaml`` still
    validates).
    """
    mod = _get_module("pyphi.resolve_ties")
    if mod is None:
        return None
    registry = getattr(mod, "phi_object_tie_resolution_strategies", None)
    if registry is None:
        return None
    valid = registry.store
    iit = config.formalism.iit
    for field_name, strategy in (
        ("state_tie_resolution", iit.state_tie_resolution),
        ("mip_tie_resolution", iit.mip_tie_resolution),
        ("purview_tie_resolution", iit.purview_tie_resolution),
        ("sia_tie_resolution", iit.sia_tie_resolution),
    ):
        t = type(strategy)
        if t is str:
            if strategy in valid:
                continue
        elif t is tuple and strategy:
            for component in strategy:
                if type(component) is not str or component not in valid:
                    break
            else:
                continue
        components = _strategy_components(strategy)
        if not components:
            raise UnregisteredValueError(
                f"formalism.iit.{field_name}={strategy!r} must be a "
                f"tie-resolution strategy name or a non-empty sequence of "
                f"names. Registered strategies: {sorted(valid)}."
            )
        for component in components:
            _require_registered(
                f"formalism.iit.{field_name}",
                component,
                valid,
                "tie-resolution strategy",
                component=True,
            )
    return None


# Options whose value names an entry of a registry that no formalism restricts:
# (dotted option path, module holding the registry, registry attribute, what an
# entry is called in the error message).
_REGISTRY_KEYED_OPTIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "formalism.iit.distinction_phi_normalization",
        "pyphi.models.state_specification",
        "distinction_phi_normalizations",
        "distinction φ normalization",
    ),
    (
        "formalism.iit.relation_computation",
        "pyphi.relations",
        "relation_computations",
        "relation computation",
    ),
    (
        "formalism.actual_causation.partitioned_repertoire_scheme",
        "pyphi.formalism.actual_causation.compute",
        "partitioned_repertoire_schemes",
        "partitioned-repertoire scheme",
    ),
)


_REGISTRY_KEYED_OPTIONS_PARSED: tuple[
    tuple[str, tuple[str, ...], str, str, str], ...
] = tuple(
    (path, tuple(path.split(".")), module_name, registry_name, kind)
    for path, module_name, registry_name, kind in _REGISTRY_KEYED_OPTIONS
)


@register_constraint("registry_keyed_options_registered")
def _registry_keyed_options_registered(config: Any) -> str | None:
    """Each option in :data:`_REGISTRY_KEYED_OPTIONS` must name a registered
    entry of its registry.

    The registry is read when the option is checked, so an entry registered
    after import (a normalization or scheme a user adds) is accepted. The
    modules that hold the registries depend on :mod:`pyphi.conf` and are
    imported lazily; a check whose module cannot be imported yet (the
    bootstrap window) is skipped.
    """
    formalism = config.formalism
    for path, parts, module_name, registry_name, kind in _REGISTRY_KEYED_OPTIONS_PARSED:
        mod = _get_module(module_name)
        if mod is None:
            continue
        registry = getattr(mod, registry_name, None)
        if registry is None:
            continue
        if parts[0] == "formalism":
            value: Any = formalism
            for part in parts[1:]:
                value = getattr(value, part)
        else:
            value = config
            for part in parts:
                value = getattr(value, part)
        known = getattr(registry, "store", registry)
        if type(value) is str and value in known:
            continue
        _require_registered(path, value, known, kind)
    return None


@register_constraint("background_conditioning_compatible_with_version")
def _background_conditioning_compatible_with_version(config: Any) -> str | None:
    """The cause-side background-conditioning convention must be one the
    active formalism defines.

    PyPhi's IIT 3.0 formalism fixes background units at their observed
    current state on the cause side (the PyPhi 1.x / post-2014-literature
    convention, pinned by the shipped preset). Oizumi et al. (2014) itself
    fixed them at their actual past state for causes (IIT 4.0, S2 Text).
    Pairing it with IIT 4.0's causal marginalization silently
    computes a different phi on proper-subset systems. Formalisms that accept
    any registered convention declare
    ``compatible_background_conditioning = None`` and are not constrained.
    """
    iit = config.formalism.iit
    version = iit.version
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        return None
    compatible = getattr(formalism, "compatible_background_conditioning", None)
    if compatible is None:
        return None  # unconstrained (e.g. IIT 4.0)
    value = iit.background_conditioning
    if value not in compatible:
        return (
            f"formalism.iit.background_conditioning={value!r} is not "
            f"compatible with formalism.iit.version={version!r}. Compatible "
            f"conventions for this version: {sorted(compatible)}. Fix: set "
            f"formalism.iit.background_conditioning to one of those (the "
            f"shipped IIT 3.0 preset uses 'CONDITION_CURRENT_STATE'), or "
            f"change formalism.iit.version."
        )
    return None


@register_constraint("system_measure_matches_requirement")
def _system_measure_matches_requirement(config: Any) -> str | None:
    """The system measure applies the intrinsic-information requirement
    (Eq. 23) exactly when the version is defined by it.

    A mismatch computes one version's quantity while reporting another's; see
    the module Notes. Registered after the measure constraint, so
    ``system_phi_measure`` is known resolvable here.
    """
    iit = config.formalism.iit
    version = iit.version
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        return None
    if not getattr(formalism, "uses_system_phi_measure", False):
        return None
    dist_mod = _get_module("pyphi.measures.distribution")
    if dist_mod is None:
        return None
    measure = dist_mod.composite_measures.store.get(iit.system_phi_measure)
    if measure is None:
        measure = dist_mod.resolve_system_measure(iit.system_phi_measure)
    required = getattr(formalism, "applies_intrinsic_information_requirement", False)
    applied = getattr(
        measure,
        "applies_intrinsic_information_requirement",
        False,
    )
    if required == applied:
        return None
    does = "does" if applied else "does not"
    fix = "'INTRINSIC_INFORMATION'" if required else "'GENERALIZED_INTRINSIC_DIFFERENCE'"
    return (
        f"formalism.iit.system_phi_measure={iit.system_phi_measure!r} {does} "
        f"apply the intrinsic-information requirement (Eq. 23), which "
        f"formalism.iit.version={version!r} "
        f"{'requires' if required else 'excludes'}. Fix: select the version "
        f"with the formalism= argument or a preset (pyphi.iit4_2023, "
        f"pyphi.iit4_2026), which set every field together, or set "
        f"formalism.iit.system_phi_measure to {fix}."
    )


@register_constraint("mip_search_compatible_with_version")
def _mip_search_compatible_with_version(config: Any) -> str | None:
    """``mip_search="UPPER_BOUND"`` applies to IIT 4.0 only."""
    iit = config.formalism.iit
    if iit.mip_search == "EXACT":
        return None
    version = iit.version
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        return None
    if not getattr(formalism, "uses_system_phi_measure", False):
        return (
            f"formalism.iit.mip_search={iit.mip_search!r} is not supported "
            f"under formalism.iit.version={version!r} (IIT 4.0 only). Fix: "
            f"set formalism.iit.mip_search='EXACT' or select an IIT 4.0 "
            f"formalism."
        )
    return None


@register_constraint("actual_causation_formalism_registered")
def _actual_causation_formalism_registered(config: Any) -> str | None:
    """The actual-causation version must be registered, and its alpha measure
    one that version accepts."""
    mod = _get_module("pyphi.formalism.base")
    if mod is None:
        return None  # bootstrap window; see _FORMALISM_UNAVAILABLE
    registry = getattr(mod, "ACTUAL_CAUSATION_FORMALISM_REGISTRY", None)
    if registry is None or not registry.store:
        return None  # the formalisms are still being registered
    ac = config.formalism.actual_causation
    _require_registered(
        "formalism.actual_causation.version",
        ac.version,
        registry.store,
        "actual-causation formalism",
    )
    _require_registered(
        "formalism.actual_causation.alpha_measure",
        ac.alpha_measure,
        registry.store[ac.version].compatible_measures,
        "alpha measures",
        accepted_by=ac.version,
    )
    return None
