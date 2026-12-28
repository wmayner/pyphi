# pyright: strict
"""Which group each option belongs to, and the messages for names that do not exist.

``FIELD_TO_LAYER`` gives the group of each option, and for the options of
``formalism`` the subgroup, ``"iit"`` or ``"actual_causation"``.
``pyphi.config`` uses it to read and set options by name. The names that are in
both subgroups are left out, because they have to be used with a path.

The module also lists the option names of earlier versions of PyPhi, so that the
error for an old name says which option to use.
"""

from __future__ import annotations

import difflib
from dataclasses import fields
from typing import Any

from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import FormalismConfig
from pyphi.conf.formalism import IITConfig
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig
from pyphi.constants import MIGRATION_GUIDE_URL


class ConfigurationError(ValueError):
    """An option of ``pyphi.config`` does not exist, or its value cannot be used.

    It is raised when an option is set, whether by assignment, in
    ``pyphi.config.override`` or from a file, and the configuration stays as it
    was. The message names the option and says what to change. One common cause
    is to set ``version`` alone: a version of IIT needs its own measures and
    partitions, so apply its preset, such as ``pyphi.iit3``.

    It is a ``ValueError``. A value of the wrong type, or a number out of range,
    usually raises ``ValueError`` itself.
    """


class UnregisteredValueError(ConfigurationError):
    """An option was set to a measure, scheme or rule that does not exist.

    The message lists the names that can be used, and suggests one if the name
    is misspelt.
    """


_MEASURES = ("formalism.iit.mechanism_phi_measure", "formalism.iit.system_phi_measure")

RENAMED_FIELDS: dict[str, tuple[str, ...]] = {
    "iit_version": ("formalism.iit.version",),
    "measure": _MEASURES,
    "repertoire_distance": _MEASURES,
    "repertoire_distance_specification": ("formalism.iit.specification_measure",),
    "ces_distance": ("formalism.iit.ces_measure",),
    "actual_causation_measure": ("formalism.actual_causation.alpha_measure",),
    "partition_type": ("formalism.iit.mechanism_partition_scheme",),
    "system_partition_type": ("formalism.iit.system_partition_scheme",),
    "system_partition_include_complete": (
        "formalism.iit.system_partition_include_total",
    ),
    "pick_smallest_purview": ("formalism.iit.purview_tie_resolution",),
    "assume_cuts_cannot_create_new_concepts": (
        "formalism.iit.assume_partitions_cannot_create_new_concepts",
    ),
    "single_micro_nodes_with_selfloops_have_phi": (
        "formalism.iit.single_micro_units_with_selfloops_have_phi",
    ),
    "number_of_cores": ("infrastructure.parallel_workers",),
    "parallel_cut_evaluation": ("infrastructure.parallel_partition_evaluation",),
    "parallel_concept_evaluation": ("infrastructure.parallel_distinction_evaluation",),
    "maximum_cache_memory_percentage": ("infrastructure.memory_ceiling_percentage",),
    "maximum_cache_memory_bytes": ("infrastructure.memory_ceiling_bytes",),
    "clear_subsystem_caches_after_computing_sia": (
        "infrastructure.clear_system_caches_after_computing_sia",
    ),
    "validate_subsystem_states": ("infrastructure.validate_system_states",),
}
"""The options that take the place of each renamed option.

The keys are the earlier names in lower case. An option that only changed from
upper to lower case is not listed, because its uppercase name still works."""

REMOVED_FIELDS: dict[str, str] = {
    "repertoire_distance_differentiation": (
        "intrinsic differentiation is the surprisal of the specified state "
        "and has no measure option"
    ),
    "system_cuts": (
        "the iit3 preset sets system_partition_scheme='DIRECTED_BIPARTITION', "
        "the IIT 3.0 cut"
    ),
    "cut_one_approximation": (
        "for the IIT 3.0 cut-one approximation, set "
        "formalism.iit.system_partition_scheme='DIRECTED_BIPARTITION_CUT_ONE'"
    ),
    "use_small_phi_difference_for_ces_distance": (
        "for the signed difference of summed φ under IIT 3.0, set "
        "formalism.iit.ces_measure='SUM_SMALL_PHI'"
    ),
    "cache_sias": "use infrastructure.disk_cache_results for SIAs and structures",
    "caching_backend": "the disk result cache uses the local filesystem",
    "fs_cache_directory": "the disk result cache uses ./__pyphi_cache__",
    "fs_cache_verbosity": "",
    "mongodb_config": "the disk result cache uses the local filesystem",
    "redis_cache": "results persist through infrastructure.disk_cache_results",
    "redis_config": "results persist through infrastructure.disk_cache_results",
    "ray_config": "",
    "log_file": "call pyphi.enable_logging(level, file)",
    "log_file_level": "call pyphi.enable_logging(level, file)",
    "log_stdout_level": "call pyphi.enable_logging(level, file)",
    "validate_json_version": "",
    "alpha_aggregation": "it had a single value and did not affect results",
    "background_scheme": "it had a single value and did not affect results",
    "cache_potential_purviews": "looking the purviews up took longer than finding them",
}
"""What to do in place of each option that was removed.

The keys are the earlier names in lower case. The text is empty if there is
nothing to say."""

IGNORED_OPTIONS = frozenset(
    {
        "formalism.actual_causation.alpha_aggregation",
        "formalism.actual_causation.background_scheme",
        "infrastructure.cache_potential_purviews",
    }
)
"""Removed options that a configuration file may still contain, because release
candidates of PyPhi 2.0 wrote them. They never affected results."""


def _build_field_map() -> dict[str, tuple[str, str | None]]:
    out: dict[str, tuple[str, str | None]] = {}
    flat_layers: list[tuple[str, type]] = [
        ("infrastructure", InfrastructureConfig),
        ("numerics", NumericsConfig),
    ]
    for layer_name, layer_cls in flat_layers:
        for f in fields(layer_cls):
            if f.name in out:
                raise ConfigurationError(
                    f"Config field name collision: {f.name!r} appears in both "
                    f"{out[f.name]!r} and ({layer_name!r}, None). Rename one."
                )
            out[f.name] = (layer_name, None)

    for f in fields(FormalismConfig):
        if f.name in out:
            raise ConfigurationError(
                f"Config field name collision: {f.name!r} appears in both "
                f"{out[f.name]!r} and ('formalism', None)."
            )
        out[f.name] = ("formalism", None)

    iit_field_names = {f.name for f in fields(IITConfig)}
    ac_field_names = {f.name for f in fields(ActualCausationConfig)}

    for name in iit_field_names - ac_field_names:
        if name in out:
            raise ConfigurationError(
                f"Config field name collision: IIT field {name!r} also appears in "
                f"{out[name]!r}."
            )
        out[name] = ("formalism", "iit")

    for name in ac_field_names - iit_field_names:
        if name in out:
            raise ConfigurationError(
                f"Config field name collision: AC field {name!r} also appears in "
                f"{out[name]!r}."
            )
        out[name] = ("formalism", "actual_causation")

    return out


FIELD_TO_LAYER: dict[str, tuple[str, str | None]] = _build_field_map()

_COLLIDING_FORMALISM_FIELDS: frozenset[str] = frozenset(
    {f.name for f in fields(IITConfig)} & {f.name for f in fields(ActualCausationConfig)}
)


def colliding_formalism_fields() -> set[str]:
    """Return the option names that IIT and actual causation both have.

    These options are read and set by their path, as in
    ``pyphi.config["iit.version"]``.
    """
    return set(_COLLIDING_FORMALISM_FIELDS)


def layer_path(field_name: str) -> str:
    """Return the path of an option, such as ``numerics.precision`` for ``precision``."""
    layer, sub_namespace = FIELD_TO_LAYER[field_name]
    return ".".join(p for p in (layer, sub_namespace, field_name) if p)


def former_option_location(name: str) -> str | None:
    """Return which option takes the place of one from PyPhi 1.x, or ``None`` if unknown.

    It covers options whose name only changed to lower case, renamed options,
    and options that were removed.
    """
    key = name.lower()
    if key in FIELD_TO_LAYER:
        return repr(layer_path(key))
    if key in RENAMED_FIELDS:
        return " and ".join(map(repr, RENAMED_FIELDS[key]))
    if key in REMOVED_FIELDS:
        reason = REMOVED_FIELDS[key]
        return f"removed ({reason})" if reason else "removed"
    return None


# How to select a version of IIT in a configuration file, where a preset
# cannot be applied by name.
FILE_VERSION_ADVICE = (
    "To select a version of IIT in a configuration file, write out every "
    "option its preset sets (print(pyphi.iit3) lists them); "
    "https://github.com/wmayner/pyphi/blob/main/pyphi_config_3.0.yml "
    "is a complete example for IIT 3.0."
)


def version_advice(version: Any = None) -> str:
    """Return a sentence that says how to select a version of IIT with its preset.

    The example in it uses the preset of ``version``, or ``iit4_2023`` if that
    is not a version.
    """
    # The alias table is shared within the ``conf`` package.
    from pyphi.conf.presets import _ALIASES  # pyright: ignore[reportPrivateUsage]

    preset = next(
        (alias for alias, name in _ALIASES.items() if name == version), "iit4_2023"
    )
    return (
        "To select a version of IIT, apply its preset, which also sets the "
        "measures and schemes that version requires: "
        f"pyphi.config.override(**pyphi.{preset}) for a block of code, or "
        f"pyphi.analyze(..., formalism={_ALIASES[preset]!r}) for one call."
    )


def unknown_option_hint(name: str) -> str:
    """Return a sentence that helps with an option name that does not exist.

    It gives the current name of a renamed option, says that an option was
    removed, suggests a similar name, or refers to the migration guide.
    """
    key = name.lower()
    if key in RENAMED_FIELDS:
        paths = RENAMED_FIELDS[key]
        hint = f"It is now {' and '.join(map(repr, paths))}."
        if "formalism.iit.version" in paths:
            hint += " " + version_advice()
        elif paths[0].endswith("_evaluation"):
            hint += " It takes a mapping, such as {'parallel': False}."
        return hint
    if key in REMOVED_FIELDS:
        reason = REMOVED_FIELDS[key]
        return f"PyPhi 2.0 removed it: {reason}." if reason else "PyPhi 2.0 removed it."
    candidates = sorted(set(FIELD_TO_LAYER) | _COLLIDING_FORMALISM_FIELDS)
    close = difflib.get_close_matches(key, candidates, n=1)
    if close:
        return f"Did you mean {close[0]!r}?"
    return f"See the 2.0 migration guide ({MIGRATION_GUIDE_URL}) for the rename map."


def write_hint(path: str, value: Any) -> str:
    """Return a sentence that shows how to set the option at ``path`` to ``value``."""
    if path == "formalism.iit.version":
        return version_advice(value)
    name = path.rsplit(".", 1)[-1]
    shown = repr(value) if isinstance(value, str | int | float | bool | None) else "..."
    if name in FIELD_TO_LAYER:
        return (
            f"Set the option with pyphi.config.{name} = {shown}, or "
            f"pyphi.config.override({name}={shown}) for a block of code."
        )
    key = path.removeprefix("formalism.")
    return (
        f'Set the option with pyphi.config["{key}"] = {shown}, or '
        f'pyphi.config.override({{"{key}": {shown}}}) for a block of code.'
    )


_LAYER_PATHS: dict[type[object], str] = {
    NumericsConfig: "numerics",
    InfrastructureConfig: "infrastructure",
    FormalismConfig: "formalism",
    IITConfig: "formalism.iit",
    ActualCausationConfig: "formalism.actual_causation",
}

_LAYER_FIELD_NAMES: dict[type[object], frozenset[str]] = {
    cls: frozenset(f.name for f in fields(cls))
    for cls in (
        NumericsConfig,
        InfrastructureConfig,
        FormalismConfig,
        IITConfig,
        ActualCausationConfig,
    )
}


def layer_write_error(layer: object, name: str, value: Any) -> ConfigurationError:
    """Return the error for an assignment to a read-only group of options.

    Its message shows how to set the option on ``pyphi.config``.
    """
    layer_cls = type(layer)
    cls_name = layer_cls.__name__
    known = _LAYER_FIELD_NAMES.get(layer_cls)
    if known is None:
        known = frozenset(f.name for f in fields(layer))  # pyright: ignore[reportArgumentType]
    if name not in known:
        return ConfigurationError(
            f"{cls_name} has no option {name!r}. {unknown_option_hint(name)}"
        )
    return ConfigurationError(
        f"{cls_name} objects are read-only. "
        f"{write_hint(f'{_LAYER_PATHS[layer_cls]}.{name}', value)} For a "
        f"modified copy of this object, use dataclasses.replace(obj, {name}=...)."
    )
