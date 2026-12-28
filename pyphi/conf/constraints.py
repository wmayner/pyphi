"""Checks that the options in ``pyphi.config`` agree with one another.

Each option checks its own value when it is set. The checks here are about
combinations: values that are each valid, but that together match no version of
IIT. They run after every assignment, and once after all the values of an
``override`` or ``load_yaml`` call are in place. A combination that fails raises
:class:`~pyphi.conf.ConfigurationError`, which names the options and says what
to change, and the configuration stays as it was.

They also check that a measure, scheme or rule exists. Users can register their
own, so the names are looked up when the option is set. An unknown one also
raises :class:`~pyphi.conf.ConfigurationError`, and the message lists the names
that exist.

To compute with a combination that is rejected here, set
``pyphi.config.validate_config`` to ``False``. This also turns off the same
checks during the computation.

Notes
-----
What each version accepts is defined by its formalism class, in attributes such
as ``compatible_measures``, and the computation checks the same attributes.

An option that a version does not use is not checked. IIT 3.0 does not use
``system_phi_measure``, for example.

``version`` and ``system_phi_measure`` have to agree about the
intrinsic-information requirement (Mayner et al. 2026, Eq. 23).
``"IIT_4_0_2026"`` includes it and ``"IIT_4_0_2023"`` does not, so with a
mismatch the result would carry the name of one version and the value of the
other.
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
    """A check that some options agree with one another.

    Attributes
    ----------
    name : str
        What it checks.
    check : callable
        A function of the configuration. It returns a message if the options do
        not agree and ``None`` if they do.
    """

    name: str
    check: ConstraintCheck


CONFIG_CONSTRAINTS: list[ConfigConstraint] = []
"""The checks, in the order in which they run."""


def register_constraint(name: str) -> Callable[[ConstraintCheck], ConstraintCheck]:
    """Return a decorator that adds a function to the checks of the configuration.

    Parameters
    ----------
    name : str
        A name for what the function checks.

    Returns
    -------
    callable
        The decorator. The function that it is applied to takes the
        configuration. It returns a message that says which options do not agree
        and what to change, or ``None`` if they agree.
    """

    def decorator(func: ConstraintCheck) -> ConstraintCheck:
        CONFIG_CONSTRAINTS.append(ConfigConstraint(name=name, check=func))
        return func

    return decorator


def check_config_constraints(config: Any) -> None:
    """Raise an error if the options do not agree with one another.

    Parameters
    ----------
    config : object
        ``pyphi.config``, or another object with the same groups of options.

    Raises
    ------
    ConfigurationError
        For the first check that fails. The message says what to change.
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
    """Return a module, importing it if needed, or ``None`` if it cannot be imported."""
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _active_formalism(version: str) -> Any:
    """Return the formalism object for ``version``.

    Returns ``None`` if there is no such version, and
    :data:`_FORMALISM_UNAVAILABLE` while ``pyphi`` itself is being imported and
    the formalisms are not yet available.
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
    """Return the measures that ``version`` accepts.

    If there is no formalism object for it, return what
    :func:`_active_formalism` returns.
    """
    formalism = _active_formalism(version)
    if formalism is None or formalism is _FORMALISM_UNAVAILABLE:
        return formalism
    measures = formalism.compatible_measures
    return measures if type(measures) is frozenset else frozenset(measures)


def _strategy_components(strategy: Any) -> tuple[str, ...] | None:
    """Return the rules in the value of a tie-resolution option.

    The value is one name or a sequence of names. Anything else gives ``None``.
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
    """Raise :class:`UnregisteredValueError` if a partition scheme does not exist.

    ``registry_name`` is the name of a registry in :mod:`pyphi.partition`.
    Nothing is checked while ``pyphi`` itself is being imported.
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

    The message suggests the most similar name. ``component`` says that
    ``value`` is one entry of the option at ``path``. ``accepted_by`` is the
    formalism that accepts only the names in ``known``, if that is the reason
    for the check.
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
    """Raise :class:`UnregisteredValueError` if there is no measure with this name.

    A measure that does not exist is reported in this way, and not as one that
    does not fit the version, because changing the version would not help.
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
    """Return the message for a measure that is used in the wrong place.

    An IIT 4.0 measure can be valid for systems but not for mechanisms. The
    computation uses this message as well.

    Parameters
    ----------
    field_name : str
        The option, ``"mechanism_phi_measure"`` or ``"system_phi_measure"``.
    measure : str
        Its value.
    version : str
        The version of IIT.
    accepted : frozenset of str
        The measures that the version accepts for this option.
    """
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
    """Return the message for a measure that the version does not accept for an option.

    Parameters
    ----------
    field_name : str
        The option, ``"mechanism_phi_measure"`` or ``"system_phi_measure"``.
    measure : str
        Its value.
    version : str
        The version of IIT.
    accepted : frozenset of str
        The measures that the version accepts for this option.
    compatible : frozenset of str
        The measures that the version accepts for any option.

    Returns
    -------
    str
        The message. It says whether the measure is valid for the other option
        or not valid for the version at all.

    Raises
    ------
    UnregisteredValueError
        If there is no such measure.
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
    """The version of IIT accepts the measures.

    With another measure, such as ``"EMD"`` under IIT 4.0, the result would not
    be the φ of that version.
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
    """The system partition scheme exists, and the version of IIT accepts it.

    IIT 3.0 accepts ``"DIRECTED_BIPARTITION"`` and
    ``"DIRECTED_BIPARTITION_CUT_ONE"``. IIT 4.0 accepts every scheme.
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
    """The mechanism partition schemes exist, and the version of IIT accepts its own.

    IIT 3.0 accepts ``"JOINT_BIPARTITION"`` and ``"WEDGE_TRIPARTITION"``. With
    another scheme, the result would not be the φ of Oizumi et al. (2014). IIT
    4.0 and actual causation accept every scheme.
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
    """The version of IIT can use the rules for ties between system partitions.

    A system analysis under IIT 3.0 has no normalized φ and no purview, so rules
    that compare those cannot be used.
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
    """The rules for ties exist.

    A misspelt rule is then found when it is set, and not in the middle of a
    computation.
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
    """The value of each option in ``_REGISTRY_KEYED_OPTIONS`` exists in its registry."""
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
    """The version of IIT accepts the treatment of the background in cause repertoires.

    IIT 3.0 accepts only ``"CONDITION_CURRENT_STATE"``, the convention of PyPhi
    1.x. The other value gives different results for a system that is part of a
    larger substrate. Oizumi et al. (2014) used the actual past state of the
    background for causes (Albantakis et al. 2023, S2 Text).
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
    """The version and the system measure agree about the requirement of Eq. 23.

    This is the intrinsic-information requirement of Mayner et al. (2026). See
    the Notes of the module. It runs after the check of the measures, so
    ``system_phi_measure`` is known to exist.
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
    """``mip_search="UPPER_BOUND"`` is used only with IIT 4.0."""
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
