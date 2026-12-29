# pyright: strict
"""The names that options had before, for errors that say what to write instead."""

from __future__ import annotations

import difflib
from collections.abc import Collection
from collections.abc import Mapping

from pyphi.constants import MIGRATION_GUIDE_URL

RENAMED: dict[str, str] = {
    # PyPhi 1.x and the development branch of IIT 4.0
    "measure": "mechanism_phi_measure and system_phi_measure",
    "repertoire_distance": "mechanism_phi_measure and system_phi_measure",
    "repertoire_distance_specification": "specification_measure",
    "ces_distance": "ces_measure",
    "partition_type": "mechanism_partition_scheme",
    "system_partition_type": "system_partition_scheme",
    "system_partition_include_complete": "system_partition_include_total",
    "pick_smallest_purview": "purview_tie_resolution",
    "assume_cuts_cannot_create_new_concepts": (
        "assume_partitions_cannot_create_new_concepts"
    ),
    "single_micro_nodes_with_selfloops_have_phi": (
        "single_micro_units_with_selfloops_have_phi"
    ),
    "number_of_cores": "parallel_workers",
    "parallel_cut_evaluation": "parallel_system_partition_evaluation",
    "parallel_concept_evaluation": "parallel_distinction_evaluation",
    "validate_subsystem_states": "validate_system_states",
    # The release candidates of PyPhi 2.0, whose options were in groups
    "formalism.iit.version": "iit_version",
    "formalism.iit.state_tie_resolution": "purview_state_tie_resolution",
    "formalism.iit.mip_tie_resolution": "mechanism_partition_tie_resolution",
    "formalism.iit.sia_tie_resolution": "system_partition_tie_resolution",
    "formalism.iit.shortcircuit_sia": "shortcircuit_partitions",
    "formalism.actual_causation.alpha_measure": "actual_causation_measure",
    "formalism.actual_causation.mechanism_partition_scheme": (
        "actual_causation_partition_scheme"
    ),
    "formalism.actual_causation.partitioned_repertoire_scheme": (
        "actual_causation_partitioned_repertoire_scheme"
    ),
    "infrastructure.parallel_partition_evaluation": (
        "parallel_system_partition_evaluation"
    ),
    "infrastructure.memory_ceiling_percentage": "maximum_cache_memory_percentage",
    "infrastructure.memory_ceiling_bytes": "maximum_cache_memory_bytes",
}
"""The new name of each option that has one, by its former name in lower case.

Options that only changed from upper to lower case, or that only lost their group, are
not listed."""

GROUPS = ("formalism.iit", "formalism.actual_causation", "infrastructure", "numerics")
"""The groups that the options were in."""

REMOVED: dict[str, str] = {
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
        "system_partition_scheme='DIRECTED_BIPARTITION_CUT_ONE'"
    ),
    "use_small_phi_difference_for_ces_distance": (
        "for the absolute difference of summed φ under IIT 3.0, set "
        "ces_measure='SUM_SMALL_PHI'"
    ),
    "cache_sias": "use disk_cache_results for SIAs and structures",
    "caching_backend": "the disk result cache uses the local filesystem",
    "fs_cache_directory": "the disk result cache uses ./__pyphi_cache__",
    "fs_cache_verbosity": "",
    "mongodb_config": "the disk result cache uses the local filesystem",
    "redis_cache": "results persist through disk_cache_results",
    "redis_config": "results persist through disk_cache_results",
    "ray_config": "",
    "log_file": "call pyphi.enable_logging(level, file)",
    "log_file_level": "call pyphi.enable_logging(level, file)",
    "log_stdout_level": "call pyphi.enable_logging(level, file)",
    "validate_json_version": "",
    "formalism.actual_causation.version": "actual causation has a single version",
    "alpha_aggregation": "it had a single value and did not affect results",
    "background_scheme": "it had a single value and did not affect results",
    "cache_repertoires": (
        "to keep no repertoires, set maximum_cache_memory_percentage=0"
    ),
    "cache_macro_construction": (
        "to keep no intermediate results, set maximum_cache_memory_percentage=0"
    ),
    "cache_potential_purviews": "looking the purviews up took longer than finding them",
    "clear_subsystem_caches_after_computing_sia": "call system.clear_caches()",
    "clear_system_caches_after_computing_sia": "call system.clear_caches()",
    "parallel_relation_evaluation": "listing relations in parallel took longer",
}
"""What to do in place of each option that was removed, by its name in lower case.

The text is empty if there is nothing to say."""


def _entry(table: Mapping[str, str], name: str) -> str | None:
    """Return the entry for a name, which can lack its group or have one in front."""
    for former, text in table.items():
        if f".{former}".endswith(f".{name}") or f".{name}".endswith(f".{former}"):
            return text
    return None


def advice(name: str, options: Collection[str]) -> str:
    """Return a sentence that helps with a name that is not that of an option.

    Parameters
    ----------
    name : str
        The name, which can include the group that an option was in.
    options : collection of str
        The names of the options.
    """
    key = name.lower()
    if key not in options and (new := _entry(RENAMED, key)):
        return f"It is now {new}."
    if any(f".{key}." in f".{group}." for group in GROUPS):
        renamed = ", ".join(
            f"{former.partition(f'{key}.')[2]} is now {new}"
            for former, new in RENAMED.items()
            if f".{key}." in f".{former}"
        )
        return (
            "Options are no longer in groups, so write pyphi.config.precision, for "
            "example." + (f" Some have a new name: {renamed}." if renamed else "")
        )
    option = key.rpartition(".")[2]
    if option in options:
        return f"It is now {option}."
    reason = _entry(REMOVED, key)
    if reason is not None:
        return f"PyPhi 2.0 removed it: {reason}." if reason else "PyPhi 2.0 removed it."
    if close := difflib.get_close_matches(option, options, n=1):
        return f"Did you mean {close[0]}?"
    return (
        f"See the 2.0 migration guide ({MIGRATION_GUIDE_URL}) for the names of options."
    )


def attribute_error(
    owner: object, name: str, options: Collection[str]
) -> AttributeError:
    """Return the error for an attribute that the configuration does not have."""
    message = f"{type(owner).__name__!r} object has no attribute {name!r}"
    if name.startswith("_"):
        return AttributeError(message)
    # Without a name and an object, Python does not add a suggestion of its own.
    return AttributeError(f"{message}. {advice(name, options)}", name=None, obj=None)
