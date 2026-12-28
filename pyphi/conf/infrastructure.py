"""The options for how PyPhi runs: speed, memory, printed output and checks.

They are in ``pyphi.config.infrastructure``. See :class:`InfrastructureConfig`,
and :doc:`/howto/configure` for how to set them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyphi.conf._helpers import PARALLEL_KWARGS
from pyphi.conf._helpers import read_only
from pyphi.conf._helpers import yaml_repr
from pyphi.data_structures import FrozenMap

_VALID_REPR_VERBOSITY = frozenset({0, 1, 2, 3, 4})

# The backends that pyphi.parallel has.
_PARALLEL_BACKENDS = frozenset({"auto", "local", "process", "thread", "dask"})

_PARALLEL_LEVEL_FIELDS = (
    "parallel_complex_evaluation",
    "parallel_partition_evaluation",
    "parallel_distinction_evaluation",
    "parallel_purview_evaluation",
    "parallel_mechanism_partition_evaluation",
    "parallel_relation_evaluation",
    "parallel_macro_system_evaluation",
)

_PARALLEL_LEVEL_KEYS = frozenset(PARALLEL_KWARGS)

_NUMPY_SCALAR = (np.bool_, np.integer)

_BOOL_FIELDS = (
    "parallel",
    "cache_repertoires",
    "cache_macro_construction",
    "clear_system_caches_after_computing_sia",
    "disk_cache_results",
    "progress_bars",
    "print_fractions",
    "welcome_off",
    "agent_note_off",
    "validate_system_states",
    "validate_conditional_independence",
    "validate_connectivity",
    "validate_phi_bounds",
    "allow_greedy_composition",
    "validate_config",
)


def _default_parallel_map(
    sequential_threshold: int,
    chunksize: int,
    *,
    parallel: bool = True,
    progress: bool = True,
) -> FrozenMap[str, Any]:
    return FrozenMap(
        {
            "parallel": parallel,
            "sequential_threshold": sequential_threshold,
            "chunksize": chunksize,
            "progress": progress,
        }
    )


_PARALLEL_LEVEL_DEFAULTS: dict[str, FrozenMap[str, Any]] = {
    "parallel_complex_evaluation": _default_parallel_map(
        2**5, 2**6, parallel=True, progress=True
    ),
    "parallel_partition_evaluation": _default_parallel_map(
        2**6, 2**12, parallel=True, progress=False
    ),
    "parallel_distinction_evaluation": _default_parallel_map(
        2**4, 2**4, parallel=True, progress=True
    ),
    "parallel_purview_evaluation": _default_parallel_map(
        2**8, 2**12, parallel=True, progress=True
    ),
    "parallel_mechanism_partition_evaluation": _default_parallel_map(
        2**13, 2**12, parallel=False, progress=True
    ),
    "parallel_relation_evaluation": _default_parallel_map(
        2**13, 2**12, parallel=False, progress=True
    ),
    "parallel_macro_system_evaluation": _default_parallel_map(
        2**4, 2**4, parallel=True, progress=True
    ),
}


def _check_bool(name: str, value: Any) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be bool; got {type(value).__name__}")


def _check_int(name: str, value: Any) -> None:
    if type(value) is not int and (
        not isinstance(value, int) or isinstance(value, bool)
    ):
        raise ValueError(f"{name} must be int; got {type(value).__name__}")


def _coerce_bool(obj: object, name: str) -> None:
    value = getattr(obj, name)
    if type(value) is bool:
        return
    if isinstance(value, np.bool_):
        object.__setattr__(obj, name, bool(value))
        return
    raise ValueError(f"{name} must be bool; got {type(value).__name__}")


def _coerce_int(obj: object, name: str) -> int:
    value = getattr(obj, name)
    if type(value) is int:
        return value
    if isinstance(value, np.integer):
        coerced = int(value)
        object.__setattr__(obj, name, coerced)
        return coerced
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be int; got {type(value).__name__}")


@read_only
@dataclass(frozen=True)
class InfrastructureConfig:
    """The options for how PyPhi runs: speed, memory, printed output and checks.

    They do not change the values that are computed. The checks decide which
    problems raise an error, and ``allow_greedy_composition`` accepts an
    approximate choice where PyPhi would otherwise raise one.

    Read an option by its name, as in ``pyphi.config.parallel``, or in this
    group, ``pyphi.config.infrastructure``. Set it on ``pyphi.config``::

        pyphi.config.progress_bars = False

        with pyphi.config.override(parallel=True, parallel_workers=8):
            analysis = pyphi.analyze(substrate, state)

    See :doc:`/reference/configuration` for what each option does.
    """

    parallel: bool = False
    """Whether to divide work between processes or threads (default ``False``).
    ``True`` applies to :func:`pyphi.sweep`, :func:`pyphi.optimize`,
    :func:`pyphi.analyze_trajectory`, :func:`pyphi.landscape_section` and
    :func:`pyphi.phi_posterior`, and to each level of an analysis whose
    ``parallel_*_evaluation`` option allows it. Many functions also have a
    ``parallel`` argument, which takes the place of this option for one call.
    See :doc:`the guide to parallel computation </howto/parallel>`."""
    # Below its sequential_threshold, a level runs in the calling process, because it
    # would take longer to send the work to other processes. System partitions, purviews,
    # distinctions, complexes and macro systems take about 1 ms to 10 s each, so these
    # levels are on if ``parallel`` is. The other two are off. A relation takes a few µs,
    # less than it takes to send it back. A partition of a mechanism takes about 10 µs
    # (0.3 ms under IIT 3.0, where workers help with 5 units or more), and there are
    # usually many mechanisms, which are divided instead. Workers do not start parallel
    # work of their own, so there are never more of them than cores. The chunksize is
    # only an upper limit: there are about 16 chunks for each worker if there are enough
    # items. Purviews are an exception under IIT 4.0. Each worker searches one part of
    # them, because a search over many purviews can leave more of them out.
    parallel_complex_evaluation: Mapping[str, Any] = _PARALLEL_LEVEL_DEFAULTS[
        "parallel_complex_evaluation"
    ]
    """Parallel evaluation of the candidate systems in a search for complexes. The
    value is a mapping with four keys: ``parallel`` allows this level to run in
    parallel; ``sequential_threshold`` is the number of items below which it
    runs sequentially anyway; ``chunksize`` is the largest number of items that a
    worker receives at a time; and ``progress`` shows a progress bar, if
    ``progress_bars`` is also on. Keys that are left out keep their default
    values. The level runs in parallel only if the ``parallel`` option is also
    ``True``. See :doc:`the guide to parallel computation </howto/parallel>`."""
    parallel_partition_evaluation: Mapping[str, Any] = _PARALLEL_LEVEL_DEFAULTS[
        "parallel_partition_evaluation"
    ]
    """Parallel evaluation of the partitions of a system, when φₛ is computed. The
    keys are those of ``parallel_complex_evaluation``. Under IIT 3.0 a partition
    takes much longer, so each one is sent to a worker by itself, and
    ``sequential_threshold`` is at most 8."""
    parallel_distinction_evaluation: Mapping[str, Any] = _PARALLEL_LEVEL_DEFAULTS[
        "parallel_distinction_evaluation"
    ]
    """Parallel evaluation of the mechanisms of a system, when its distinctions are
    computed. The keys are those of ``parallel_complex_evaluation``."""
    parallel_purview_evaluation: Mapping[str, Any] = _PARALLEL_LEVEL_DEFAULTS[
        "parallel_purview_evaluation"
    ]
    """Parallel evaluation of the candidate purviews of a mechanism. The keys are
    those of ``parallel_complex_evaluation``. Under IIT 4.0, each worker searches one
    part of the purviews, or several if a part would have more than ``chunksize``. Under
    IIT 3.0 every purview is evaluated in full, which takes longer, so
    ``sequential_threshold`` is at most 64."""
    parallel_mechanism_partition_evaluation: Mapping[str, Any] = (
        _PARALLEL_LEVEL_DEFAULTS["parallel_mechanism_partition_evaluation"]
    )
    """Parallel evaluation of the partitions of a mechanism and its purview. It is
    off by default, because each partition takes too little time for this to
    help. The keys are those of ``parallel_complex_evaluation``."""
    parallel_relation_evaluation: Mapping[str, Any] = _PARALLEL_LEVEL_DEFAULTS[
        "parallel_relation_evaluation"
    ]
    """Parallel evaluation of the relations of a Φ-structure, when
    ``relation_computation`` is ``"CONCRETE"``. It is off by default, because
    sending the relations between processes takes longer than finding them. The
    keys are those of ``parallel_complex_evaluation``."""
    parallel_macro_system_evaluation: Mapping[str, Any] = _PARALLEL_LEVEL_DEFAULTS[
        "parallel_macro_system_evaluation"
    ]
    """Parallel evaluation of the candidate macro systems in a grain search. The
    keys are those of ``parallel_complex_evaluation``."""
    parallel_workers: int = -1
    """The number of worker processes or threads. ``-1`` (default) is one for each
    core that the process may use, ``-2`` is one less, and so on; ``0`` is not
    allowed. The environment variable ``PYPHI_PARALLEL_WORKERS`` sets an upper
    limit."""
    parallel_backend: str = "local"
    """Where parallel work runs. ``"local"`` (default; also ``"process"``) uses
    processes on this computer, ``"thread"`` uses threads, ``"auto"`` uses
    threads if Python is free-threaded and processes otherwise, and ``"dask"``
    uses a Dask cluster, which needs the ``cluster`` extra. See
    :mod:`pyphi.parallel`."""

    memory_ceiling_percentage: int = 50
    """How much memory the process may use before its in-memory caches stop
    growing, as a percentage from ``0`` to ``100`` of the memory that is
    available to it (default ``50``). The memory available is the limit set by a
    container or a cluster's scheduler, if there is one, or else the computer's
    memory. The limit applies to repertoires and to the intermediate results of
    macro units; with ``0``, none are kept. The other caches are small. Worker
    processes on the same computer share what the main process leaves. An
    analysis itself can use more than the limit."""
    memory_ceiling_bytes: int | None = None
    """The limit of ``memory_ceiling_percentage`` as a number of bytes for each
    process, which takes the place of the percentage if it is set (default
    ``None``). Use it when a job has a memory limit that the system does not
    report. It is compared with all the memory that the process uses, not only
    its caches, so choose it with the limit of the whole process in mind."""
    cache_repertoires: bool = True
    """Whether to keep the repertoires that are computed for a system, so that they
    can be used again (default ``True``). ``False`` saves memory, but each
    repertoire is then computed every time it is needed."""
    cache_macro_construction: bool = True
    """Whether to keep intermediate results when the TPMs of macro systems are
    computed, so that systems with a macro unit in common can share them (default
    ``True``). ``False`` saves memory in a grain search, but takes longer."""
    clear_system_caches_after_computing_sia: bool = False
    """Whether to empty the caches of a system once its φₛ is computed (default
    ``False``). ``True`` saves memory if you keep many :class:`~pyphi.system.System`
    objects, but anything else that is computed for one of them then takes longer.
    It is not needed for :func:`pyphi.analyze`, which empties the caches of its
    system when it is finished."""
    disk_cache_results: bool = False
    """Whether to save each system irreducibility analysis and cause-effect
    structure in the folder ``__pyphi_cache__`` of the working directory, and to
    load it from there when the same one is requested again (default ``False``).
    A saved result is used only for the same system, settings and version of
    PyPhi. See :doc:`the guide to caching </howto/cache>`."""

    progress_bars: bool = True
    """Whether to show progress bars during long computations (default ``True``)."""
    repr_verbosity: int = 2
    """How much is shown when a result is printed, from ``0`` to ``4``. ``0`` is
    one line, ``1`` is a summary without large tables such as a TPM, and ``2``
    (default) is the full summary. ``3`` adds details, such as how close each
    choice was to another one and which connections the partition of a mechanism
    cuts. ``4`` adds when, how and with which versions of the software the result
    was computed."""
    repr_max_table_rows: int = 50
    """The largest number of rows to show when a collection such as distinctions or
    relations is printed (default ``50``). A last line gives the number of rows
    left out. ``to_pandas()`` returns all of them."""
    print_fractions: bool = True
    """Whether ``print()`` and ``str()`` show the value of a measure as a fraction
    when it equals a simple one, such as ``1/3`` (default ``True``). The
    denominator can be up to 16, or 32, 64 or 128. This applies to a
    :class:`~pyphi.measures.distribution.DistanceResult`, which the functions in
    that module return, and not to the summaries of results."""
    label_separator: str | None = None
    """The text between the labels of units when a set of units is printed. With
    the default, ``None``, labels of one letter each are joined, as in ``AB``. If
    any label of a substrate is longer, a comma separates them, as in
    ``V1,MT``."""
    welcome_off: bool = False
    """Whether to leave out the message that PyPhi prints when it is imported
    (default ``False``). The message appears during the import, so set this
    option in ``pyphi_config.yml``, or set the environment variable
    ``PYPHI_WELCOME_OFF``."""
    agent_note_off: bool = False
    """Whether to leave out the note that PyPhi prints when an AI coding agent
    imports it (default ``False``). An agent is recognized by the environment
    variable ``CLAUDECODE`` or ``PYPHI_AGENT``. Set this option in
    ``pyphi_config.yml``, or set the environment variable
    ``PYPHI_AGENT_NOTE_OFF``."""

    validate_system_states: bool = True
    """Whether to check that the state of a system can occur when the system is
    created (default ``True``). If no previous state leads to it, the state has
    no cause, so it cannot be analyzed, and
    :class:`~pyphi.exceptions.StateUnreachableForwardsError` is raised."""
    validate_conditional_independence: bool = True
    """Whether to check that the units of a substrate are conditionally independent
    given the previous state, when it is created from a state-by-state TPM
    (default ``True``). IIT requires this. If they are not,
    :class:`~pyphi.exceptions.ConditionallyDependentError` is raised; with
    ``False``, the dependence is ignored. See
    :doc:`the page on conditional independence </theory/conditional-independence>`."""

    validate_connectivity: bool = True
    """Whether to check that the connectivity matrix of a substrate includes every
    connection that its TPM implies (default ``True``). If one is missing,
    ``ValueError`` is raised and lists the missing connections; with ``False``,
    the probabilities are averaged over the states of the input whose connection
    is missing, so the substrate is another one. The matrix can contain
    connections that the TPM does not use."""

    allow_greedy_composition: bool = False
    """Whether to accept an approximate Φ-structure when many causes or effects tie
    and PyPhi cannot find the combination with the largest Φ within its limit on
    work. With ``False`` (default),
    :class:`~pyphi.exceptions.UnresolvedCompositionError` is raised, and its
    ``distinctions`` attribute holds the approximate choice. With ``True``, that
    choice is used, with a warning, and a different one may have a larger Φ.
    Comparisons between candidate systems or between tied states of a system
    need an exact answer, so they raise the error in either case. See
    :doc:`the guide to ties </howto/tie-breaking>`."""

    validate_phi_bounds: bool = False
    """Whether to check each φ against proven upper bounds, such as those of
    Zaeemzadeh and Tononi (2024) (default ``False``). A value above its bound
    raises :class:`~pyphi.formalism.iit4.bounds.BoundViolationError` and means
    that PyPhi has a bug. The check is meant for testing PyPhi. It takes extra
    time, and is skipped where the bounds do not apply, for example with units
    that are not binary."""

    validate_config: bool = True
    """Whether to check, each time options change, that they agree with one another
    (default ``True``). A measure, scheme or rule that does not exist, or a
    combination that matches no version of IIT, raises
    :class:`~pyphi.conf.ConfigurationError`, which says what to change, and the
    configuration stays as it was. Measures given to a call, and the
    ``background_conditioning`` given to a system, are checked when they are used.
    Set this to ``False`` to try combinations that PyPhi does not support. The
    results may then match no published definition, and some combinations cannot be
    computed and raise an error."""

    __repr__ = yaml_repr

    def __post_init__(self) -> None:
        # A frozen config must not share mutable containers with callers,
        # presets, or snapshots; the per-level parallel mappings are stored
        # as immutable (and hashable) FrozenMaps. A partial mapping merges
        # over that level's tuned defaults (so setting one key never resets
        # the others to a call-site fallback); unknown keys are rejected.
        for name in _PARALLEL_LEVEL_FIELDS:
            value = getattr(self, name)
            if type(value) is FrozenMap and value._dict.keys() == _PARALLEL_LEVEL_KEYS:
                continue  # already normalized (defaults and snapshots)
            if not isinstance(value, Mapping):
                raise ValueError(
                    f"{name} takes a mapping, such as {{'parallel': False}}; "
                    f"got {value!r}"
                )
            default = _PARALLEL_LEVEL_DEFAULTS[name]
            unknown = sorted(set(value) - _PARALLEL_LEVEL_KEYS)
            if unknown:
                from pyphi.conf._field_routing import ConfigurationError

                raise ConfigurationError(
                    f"{name} has unknown key(s) {unknown}; valid keys: {sorted(default)}"
                )
            merged = {
                key: v.item() if isinstance(v, _NUMPY_SCALAR) else v
                for key, v in {**default, **dict(value)}.items()
            }
            _check_bool(f"{name}['parallel']", merged["parallel"])
            _check_bool(f"{name}['progress']", merged["progress"])
            for key, least in (("sequential_threshold", 0), ("chunksize", 1)):
                _check_int(f"{name}[{key!r}]", merged[key])
                if merged[key] < least:
                    raise ValueError(f"{name}[{key!r}] must be at least {least}")
            object.__setattr__(self, name, FrozenMap(merged))

        for name in _BOOL_FIELDS:
            _coerce_bool(self, name)

        workers = _coerce_int(self, "parallel_workers")
        if workers == 0:
            raise ValueError(
                "parallel_workers must not be 0; use a positive number of "
                "workers, or -1 for every core (-2 for all but one, and so on)"
            )
        if (
            type(self.parallel_backend) is not str
            or self.parallel_backend not in _PARALLEL_BACKENDS
        ):
            from pyphi.conf._field_routing import ConfigurationError

            raise ConfigurationError(
                f"infrastructure.parallel_backend={self.parallel_backend!r} is "
                f"not one of {sorted(_PARALLEL_BACKENDS)}."
            )
        pct = _coerce_int(self, "memory_ceiling_percentage")
        if not 0 <= pct <= 100:
            raise ValueError(
                f"memory_ceiling_percentage must be between 0 and 100; got {pct}"
            )
        if self.memory_ceiling_bytes is not None:
            ceiling_bytes = _coerce_int(self, "memory_ceiling_bytes")
            if ceiling_bytes < 0:
                raise ValueError(
                    "memory_ceiling_bytes must be a number of bytes (0 or more) "
                    f"or None; got {ceiling_bytes}"
                )
        verbosity = _coerce_int(self, "repr_verbosity")
        if verbosity not in _VALID_REPR_VERBOSITY:
            raise ValueError(
                f"repr_verbosity={verbosity!r} not in {sorted(_VALID_REPR_VERBOSITY)}"
            )
        max_rows = _coerce_int(self, "repr_max_table_rows")
        if max_rows < 0:
            raise ValueError(f"repr_max_table_rows must be at least 0; got {max_rows}")
        if not isinstance(self.label_separator, str | None):
            raise ValueError(
                "label_separator must be a string or None; got "
                f"{type(self.label_separator).__name__}"
            )
