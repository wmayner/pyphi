"""Every option of PyPhi, with its default, what it accepts and what it does.

:class:`Settings` has one attribute for each option. ``pyphi.config`` has the same
attributes, and is where to read and set them. See :doc:`/howto/configure` for how to
do that, and :doc:`/howto/earlier-versions` for how to compute with an earlier version
of IIT.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import fields
from typing import TYPE_CHECKING
from typing import Any

from pyphi.conf._former_names import attribute_error
from pyphi.conf._io import as_yaml
from pyphi.conf._option import Registries
from pyphi.conf._option import checked_value
from pyphi.conf._option import level
from pyphi.conf._option import option
from pyphi.exceptions import ConfigurationError

# Where the names that an option accepts are registered. The modules import this one, so
# they are imported when a name is looked up.
_VERSIONS: Registries = (("pyphi.formalism.base", "FORMALISM_REGISTRY"),)
_MEASURES: Registries = (
    ("pyphi.measures.distribution", "composite_measures"),
    ("pyphi.measures.distribution", "distribution_measures"),
)
_CES_MEASURES: Registries = (("pyphi.measures.ces", "measures"),)
_ACTUAL_CAUSATION_MEASURES: Registries = (
    ("pyphi.measures.distribution", "actual_causation_measures"),
)
_MECHANISM_PARTITIONS: Registries = (("pyphi.partition", "partition_types"),)
_SYSTEM_PARTITIONS: Registries = (("pyphi.partition", "system_partition_types"),)
_NORMALIZATIONS: Registries = (
    ("pyphi.models.state_specification", "distinction_phi_normalizations"),
)
_RELATIONS: Registries = (("pyphi.relations", "relation_computations"),)
_TIE_RULES: Registries = (
    ("pyphi.resolve_ties", "phi_object_tie_resolution_strategies"),
)
_REPERTOIRE_SCHEMES: Registries = (
    ("pyphi.formalism.actual_causation.compute", "partitioned_repertoire_schemes"),
)


# Without ``frozen`` for type checkers, because they take the attributes of
# ``pyphi.config`` from this class, and those can be set.
@dataclass(frozen=not TYPE_CHECKING, kw_only=True, repr=False)
class Settings:
    """A value for each of PyPhi's options, which cannot be changed.

    ``pyphi.config.snapshot()`` returns the current settings, and each result has those
    with which it was computed in its ``config`` attribute. To compute something else
    with the same settings, pass them to ``pyphi.config.override``::

        with pyphi.config.override(analysis.config):
            other = pyphi.analyze(substrate, other_state)

    See :doc:`/reference/configuration` for what each option does.
    """

    # IIT

    iit_version: str = option("IIT_4_0_2026", registries=_VERSIONS)
    """Which version of IIT to use. ``"IIT_4_0_2026"`` (default) is that of
    Albantakis et al. (2023) with the intrinsic-information requirement of
    Mayner et al. (2026), ``"IIT_4_0_2023"`` is that of Albantakis et al.
    (2023), and ``"IIT_3_0"`` is that of Oizumi et al. (2014). Change it with a
    preset (``pyphi.iit4_2026``, ``pyphi.iit4_2023`` or ``pyphi.iit3``) or with
    the ``formalism`` argument of :func:`pyphi.analyze`. These also set the
    other options that the version needs. Setting this option by itself raises
    an error, because the measures would not match the version."""
    mechanism_phi_measure: str = option(
        "GENERALIZED_INTRINSIC_DIFFERENCE",
        registries=_MEASURES,
        accepted_in="compatible_mechanism_measures",
    )
    """The measure that compares a mechanism's repertoire with its partitioned
    repertoire, which gives the φ of a distinction. IIT 4.0 accepts only
    ``"GENERALIZED_INTRINSIC_DIFFERENCE"`` (default). IIT 3.0 accepts ``"EMD"``
    (the earth mover's distance of Oizumi et al. 2014, set by the ``iit3``
    preset), ``"KLD"``, ``"L1"``, ``"ENTROPY_DIFFERENCE"``, ``"ID"``, ``"AID"``,
    ``"PSQ2"`` and ``"MP2Q"``. :mod:`pyphi.measures.distribution` describes
    them."""
    system_phi_measure: str = option(
        "INTRINSIC_INFORMATION",
        registries=_MEASURES,
        accepted_in="compatible_system_measures",
    )
    """How φₛ is computed under IIT 4.0. ``"INTRINSIC_INFORMATION"`` (default)
    gives φₛ = min(φ_c, φ_e, ii(s)), which includes the intrinsic-information
    requirement (Mayner et al. 2026, Eq. 23).
    ``"GENERALIZED_INTRINSIC_DIFFERENCE"`` gives φₛ = min(φ_c, φ_e), the
    definition of 2023. The value has to match ``iit_version``, so change both
    with a preset. IIT 3.0 does not use this option."""
    specification_measure: str = option(
        "GENERALIZED_INTRINSIC_DIFFERENCE",
        registries=_MEASURES,
        accepted_in="compatible_specification_measures",
    )
    """The measure that chooses the specified state of a system, or of a
    mechanism's purview, under IIT 4.0: the state with the largest value.
    ``"GENERALIZED_INTRINSIC_DIFFERENCE"`` (default, also accepted as
    ``"INTRINSIC_SPECIFICATION"``) uses the state's intrinsic specification.
    ``"INTRINSIC_INFORMATION"`` uses the smaller of its intrinsic specification
    and its intrinsic differentiation. IIT 3.0 does not use this option."""
    ces_measure: str = option(
        "SUM_SMALL_PHI", registries=_CES_MEASURES, accepted_in="compatible_ces_measures"
    )
    """How IIT 3.0 compares the cause-effect structure of a system with that of the
    partitioned system, which gives the system's Φ. ``"SUM_SMALL_PHI"``
    (default) is the absolute difference between their summed φ (Gomez et al. 2021).
    ``"EMD"`` is the earth mover's distance of Oizumi et al. (2014), set by the
    ``iit3`` preset. IIT 4.0 does not use this option and accepts only the
    default."""
    mechanism_partition_scheme: str = option(
        "JOINT_PARTITION_ALL",
        registries=_MECHANISM_PARTITIONS,
        accepted_in="compatible_mechanism_partition_schemes",
    )
    """The partitions of a mechanism and its purview that are compared to find the
    minimum partition. ``"JOINT_PARTITION_ALL"`` (default, the IIT 4.0
    definition) divides them into any number of parts. ``"JOINT_BIPARTITION"``
    (the IIT 3.0 definition, set by the ``iit3`` preset) divides them into two.
    ``"WEDGE_TRIPARTITION"`` divides the mechanism into two and can also cut off
    a part of the purview from both. :mod:`pyphi.partition` shows how to add a
    scheme."""
    system_partition_scheme: str = option(
        "DIRECTED_SET_PARTITION",
        registries=_SYSTEM_PARTITIONS,
        accepted_in="compatible_system_partition_schemes",
    )
    """The partitions of a system that are compared to find the minimum partition.
    ``"DIRECTED_SET_PARTITION"`` (default, the IIT 4.0 definition) divides the
    units into any number of parts and cuts the inputs of each part, its
    outputs, or both. ``"DIRECTED_BIPARTITION"`` (the IIT 3.0 definition, set by
    the ``iit3`` preset) cuts all connections from one part to the rest, and
    ``"DIRECTED_BIPARTITION_CUT_ONE"`` does so only where one side is a single
    unit. IIT 3.0 accepts these two. The others are
    ``"DIRECTED_BIPARTITION_SEQUENTIAL"``, ``"EDGE_CUT_ALL"`` and
    ``"EDGE_CUT_BIDIRECTIONAL"``. Under IIT 4.0, φₛ follows the published
    definition only with the default scheme. :mod:`pyphi.partition` describes
    each scheme and shows how to add one."""
    system_partition_include_total: bool = option(False)
    """Whether ``"DIRECTED_SET_PARTITION"`` also includes the partition that cuts
    every connection, even those from a unit to itself (default ``False``). For
    a system of one unit it always does, because there is no other partition."""
    mip_search: str = option(
        "EXACT", one_of=("EXACT", "UPPER_BOUND"), accepted_in="compatible_mip_searches"
    )
    """How the minimum partition of a system is searched for under IIT 4.0.
    ``"EXACT"`` (default) finds the minimum over every partition of the scheme.
    ``"UPPER_BOUND"`` is for systems that are too large for that. It evaluates
    only the partitions that a faster search comes across, and can miss the
    minimum. ``sia.partition_margin`` is then ``None``, and
    ``sia.partition_score`` is an upper bound on the smallest normalized φ for the
    specified state, before the intrinsic-information requirement; ``sia.phi``
    itself is not a bound. Systems of up to 12 units are searched exactly in any
    case, because that takes no longer, and so are mechanisms. See :doc:`the guide
    to large systems </howto/large-systems>`."""
    distinction_phi_normalization: str = option(
        "NUM_CONNECTIONS_CUT", registries=_NORMALIZATIONS
    )
    """What the φ of a mechanism over each partition is divided by when partitions
    are compared to find the minimum. ``"NUM_CONNECTIONS_CUT"`` (default) is the
    largest φ possible over the partition, whatever the TPM, as in IIT 4.0
    (Albantakis et al. 2023, Eq. 43). For binary units this is the number of
    connections that the partition cuts. In general, a connection from a unit
    with k states counts as log₂ k. ``"NONE"`` compares φ itself, and is set by
    the ``iit3`` preset. The reported φ is not normalized. Other rules can be
    registered in
    ``pyphi.models.state_specification.distinction_phi_normalizations``."""
    background_conditioning: str = option(
        "CAUSAL_MARGINALIZATION",
        one_of=("CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"),
        accepted_in="compatible_background_conditioning",
    )
    """How the units outside a system (its background) are treated in the system's
    cause repertoires. ``"CAUSAL_MARGINALIZATION"`` (default, the IIT 4.0
    definition) averages over their past states, weighted by the probability of
    each given the current state of the substrate (Albantakis et al. 2023, Eq.
    4). ``"CONDITION_CURRENT_STATE"`` keeps them in their current state, which
    is the convention of PyPhi 1.x; the ``iit3`` preset sets it, and IIT 3.0
    accepts no other. In effect repertoires the background is always in its
    current state. This option has no effect on a system that is the whole
    substrate, which has no background, nor in actual causation and in
    :meth:`.PerceptualSystem.perceptions`, which hold the background in a given
    state."""
    relation_computation: str = option("ANALYTICAL", registries=_RELATIONS)
    """How the relations of a Φ-structure are computed. ``"ANALYTICAL"`` (default)
    finds their number and their summed φ with a formula, so single relations
    cannot be listed. ``"CONCRETE"`` lists every relation, which can take time
    and memory that grow exponentially with the number of distinctions. Both
    give the same Φ, so a preset leaves this option as it is. Others can be
    registered in ``pyphi.relations.relation_computations``. See
    :mod:`pyphi.relations`."""
    assume_partitions_cannot_create_new_concepts: bool = option(False)
    """Whether IIT 3.0 looks for the concepts of a partitioned system only among
    the mechanisms that specify one in the intact system (default ``False``).
    ``True`` is faster, but misses the concepts that a partition creates, which
    can change Φ."""
    shortcircuit_partitions: bool = option(True)
    """Whether the search for the minimum partition of a system or a mechanism can
    stop as soon as φ is known to be 0 (default ``True``). For a given specified
    state φ is the same either way. When it is 0, a search that stopped early
    can report another partition and another ``signed_phi``, and has no
    ``partition_margin``. With ``False``, the search always goes on until the
    margin is known, and for a system it reports the partition with the lowest
    value. For a mechanism, it can report any partition over which φ isn't
    positive, unless ``mechanism_partition_tie_resolution`` contains
    ``"SIGNED_NORMALIZED_PHI"``. In actual causation, this is about the
    partitions of a transition, and about 𝒜. The search for a system's Φ under
    IIT 3.0 has its own rules for stopping early, which this option does not
    change. See :doc:`the guide to ties </howto/tie-breaking>`."""
    shortcircuit_distinctions: bool = option(True)
    """Whether to skip the rest of the search for a mechanism's cause and effect
    once one of them is known to have φ = 0 (default ``True``). The mechanism
    then specifies no distinction whatever the other one is, so cause-effect
    structures are the same either way. With ``False``, both sides are computed
    for every mechanism, which is useful for examining one that specifies no
    distinction."""
    single_micro_units_with_selfloops_have_phi: bool = option(True)
    """Whether a system of one unit that has a connection to itself can have
    positive φₛ (default ``True``). ``False`` defines its φₛ as 0, which is the
    convention of PyPhi 1.x and is set by the ``iit3`` preset. A single unit
    without such a connection has φₛ = 0 in any case."""
    purview_state_tie_resolution: str | Sequence[str] = option(
        "PHI", registries=_TIE_RULES
    )
    """How to choose when several states of a purview tie as the one that a
    mechanism specifies, under IIT 4.0. The value is the name of a rule, or a
    list of names that are applied in order, each keeping the states with the
    largest value. ``"PHI"`` (default) keeps those with the largest φ. If
    several remain, the result records them all. The rules are ``"PHI"``,
    ``"NORMALIZED_PHI"``, ``"SIGNED_NORMALIZED_PHI"``, ``"PURVIEW_SIZE"``,
    ``"PARTITION_LEX"``, and ``"NEGATIVE_PHI"``, ``"NEGATIVE_NORMALIZED_PHI"``
    and ``"NEGATIVE_PURVIEW_SIZE"``, which reverse the order. See
    :doc:`the guide to ties </howto/tie-breaking>`."""
    mechanism_partition_tie_resolution: str | Sequence[str] = option(
        ("NORMALIZED_PHI", "NEGATIVE_PHI"), registries=_TIE_RULES
    )
    """How the minimum partition of a mechanism is chosen. The value is a list of
    rules that are applied in order, each keeping the partitions with the
    smallest value. The default, ``("NORMALIZED_PHI", "NEGATIVE_PHI")``, keeps
    those with the smallest normalized φ, and among them those with the largest
    φ. The ``iit3`` preset uses ``("PHI", "PARTITION_LEX")``. The names are
    those of ``purview_state_tie_resolution``, but φ is that over the partition
    with the smallest value, so the first has to be ``"NORMALIZED_PHI"``,
    ``"SIGNED_NORMALIZED_PHI"`` or ``"PHI"``. See
    :doc:`the guide to ties </howto/tie-breaking>`."""
    purview_tie_resolution: str | Sequence[str] = option("PHI", registries=_TIE_RULES)
    """How the purview of a mechanism's cause or effect is chosen. The value is a
    rule, or a list of rules that are applied in order, each keeping the
    purviews with the largest value. The default, ``"PHI"``, keeps those with
    the largest φ, and the result records every purview that ties. The ``iit3``
    preset uses ``("PHI", "PURVIEW_SIZE")``, which then keeps the largest
    purview, as in PyPhi 1.x. The names are those of
    ``purview_state_tie_resolution``. See
    :doc:`the guide to ties </howto/tie-breaking>`."""
    system_partition_tie_resolution: str | Sequence[str] = option(
        ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"),
        registries=_TIE_RULES,
        accepted_in="compatible_sia_tie_strategies",
    )
    """How the minimum partition of a system is chosen. The value is a list of
    rules that are applied in order, each keeping the partitions with the
    smallest value. The default is
    ``("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX")``.
    It keeps the partitions with the smallest normalized φ; then, among those
    where φ is 0, the ones with the lowest value before negative values are
    replaced by 0; then the ones with the largest φ; and then the first in an
    order that does not depend on how the units are numbered. Under IIT 4.0, two
    values are equal if they differ by no more than the rounding of the stored
    probabilities can explain, whatever ``precision`` is, and a φ of exactly 0
    never equals a positive one. The ``iit3`` preset uses
    ``("PHI", "PARTITION_LEX")``. The names are those of
    ``purview_state_tie_resolution``, without the two for the size of a purview,
    and the first has to be one of those that
    ``mechanism_partition_tie_resolution`` can start with. IIT 3.0 accepts only
    ``"PHI"`` and ``"PARTITION_LEX"`` of them. See
    :doc:`the guide to ties </howto/tie-breaking>`."""

    # Actual causation

    actual_causation_measure: str = option("PMI", registries=_ACTUAL_CAUSATION_MEASURES)
    """The measure that gives the strength α of a causal link. ``"PMI"`` (default,
    the published definition) is log₂(p / q), where p is the probability that an
    occurrence gives to its cause or effect, and q is the same probability under
    the minimum partition. ``"WPMI"`` is the same value multiplied by p."""
    actual_causation_partition_scheme: str = option(
        "JOINT_PARTITION_ALL", registries=_MECHANISM_PARTITIONS
    )
    """The partitions of an occurrence and its candidate cause or effect that are
    compared to find the minimum partition. ``"JOINT_PARTITION_ALL"`` (default)
    is the published definition (Albantakis et al. 2019, Eq. 7 and Fig. 3B).
    ``"JOINT_BIPARTITION"`` divides them into two. For an occurrence of one
    unit, the published definition allows only the partition that cuts it off
    completely; ``"JOINT_BIPARTITION"`` allows others, which can lower α.
    ``"WEDGE_TRIPARTITION"`` is described in :mod:`pyphi.partition`."""
    actual_causation_partitioned_repertoire_scheme: str = option(
        "PRODUCT", registries=_REPERTOIRE_SCHEMES
    )
    """How the probability of an occurrence under a partition is computed.
    ``"PRODUCT"`` (default) multiplies the repertoires of the parts. Others can
    be registered in
    ``pyphi.formalism.actual_causation.compute.partitioned_repertoire_schemes``."""

    # Equality of numbers

    precision: int = option(13, at_least=0)
    """The number of decimal places to which two values of φ, Φ or α must agree to
    count as equal (default ``13``). A preset sets it as well: ``iit3`` to ``6``,
    and the others to ``13``. It decides which candidates tie. A lower value treats
    larger differences as ties, which helps when rounding in a TPM hides a tie that
    should be exact. When an exact IIT 4.0 search compares the partitions of a given
    state, it decides close cases from the probabilities themselves, whatever this
    value is: two partitions tie if their values differ by no more than the rounding
    of the stored probabilities can explain. See :func:`pyphi.numerics.eq`."""

    # Parallel computation

    parallel: bool = option(False, affects_results=False)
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
    # levels are on if ``parallel`` is. A partition of a mechanism takes about 10 µs
    # (0.3 ms under IIT 3.0, where workers help with 5 units or more), and there are
    # usually many mechanisms, which are divided instead. Workers do not start parallel
    # work of their own, so there are never more of them than cores. The chunksize is
    # only an upper limit: there are about 16 chunks for each worker if there are enough
    # items. Purviews are an exception under IIT 4.0. Each worker searches one part of
    # them, because a search over many purviews can leave more of them out.
    parallel_complex_evaluation: Mapping[str, Any] = level(2**5, 2**6)
    """Parallel evaluation of the candidate systems in a search for complexes. The
    value is a mapping with four keys: ``parallel`` allows this level to run in
    parallel; ``sequential_threshold`` is the number of items below which it
    runs sequentially anyway; ``chunksize`` is the largest number of items that a
    worker receives at a time; and ``progress`` shows a progress bar, if
    ``progress_bars`` is also on. Keys that are left out keep their default
    values. The level runs in parallel only if the ``parallel`` option is also
    ``True``. See :doc:`the guide to parallel computation </howto/parallel>`."""
    parallel_system_partition_evaluation: Mapping[str, Any] = level(
        2**6, 2**12, progress=False
    )
    """Parallel evaluation of the partitions of a system, when φₛ is computed. The
    keys are those of ``parallel_complex_evaluation``. Under IIT 3.0 a partition
    takes much longer, so each one is sent to a worker by itself, and
    ``sequential_threshold`` is at most 8."""
    parallel_distinction_evaluation: Mapping[str, Any] = level(2**4, 2**4)
    """Parallel evaluation of the mechanisms of a system, when its distinctions are
    computed. The keys are those of ``parallel_complex_evaluation``."""
    parallel_purview_evaluation: Mapping[str, Any] = level(2**8, 2**12)
    """Parallel evaluation of the candidate purviews of a mechanism. The keys are
    those of ``parallel_complex_evaluation``. Under IIT 4.0, each worker searches one
    part of the purviews, or several if a part would have more than ``chunksize``. Under
    IIT 3.0 every purview is evaluated in full, which takes longer, so
    ``sequential_threshold`` is at most 64."""
    parallel_mechanism_partition_evaluation: Mapping[str, Any] = level(
        2**13, 2**12, parallel=False
    )
    """Parallel evaluation of the partitions of a mechanism and its purview. It is
    off by default, because each partition takes too little time for this to
    help. The keys are those of ``parallel_complex_evaluation``."""
    parallel_macro_system_evaluation: Mapping[str, Any] = level(2**4, 2**4)
    """Parallel evaluation of the candidate macro systems in a grain search. The
    keys are those of ``parallel_complex_evaluation``."""
    parallel_workers: int = option(-1, affects_results=False)
    """The number of worker processes or threads. ``-1`` (default) is one for each
    core that the process may use, ``-2`` is one less, and so on; ``0`` is not
    allowed. The environment variable ``PYPHI_PARALLEL_WORKERS`` sets an upper
    limit."""
    parallel_backend: str = option(
        "local", one_of=("auto", "local", "thread", "dask"), affects_results=False
    )
    """Where parallel work runs. ``"local"`` (default) uses processes on this
    computer, ``"thread"`` uses threads, ``"auto"`` uses threads if Python is
    free-threaded and processes otherwise, and ``"dask"`` uses a Dask cluster,
    which needs the ``cluster`` extra. See :mod:`pyphi.parallel`."""

    # Memory and the cache on disk

    maximum_cache_memory_percentage: int = option(
        50, at_least=0, at_most=100, affects_results=False
    )
    """How much memory the process may use before its in-memory caches stop
    growing, as a percentage from ``0`` to ``100`` of the memory that is
    available to it (default ``50``). The memory available is the limit set by a
    container or a cluster's scheduler, if there is one, or else the computer's
    memory. The limit applies to repertoires and to the intermediate results of
    macro units; with ``0``, none are kept. The other caches are small. Worker
    processes on the same computer share what the main process leaves. An
    analysis itself can use more than the limit."""
    maximum_cache_memory_bytes: int | None = option(
        None, at_least=0, affects_results=False
    )
    """The limit of ``maximum_cache_memory_percentage`` as a number of bytes for
    each process, which takes the place of the percentage if it is set (default
    ``None``). Use it when a job has a memory limit that the system does not
    report. It is compared with all the memory that the process uses, not only
    its caches, so choose it with the limit of the whole process in mind."""
    disk_cache_results: bool = option(False, affects_results=False)
    """Whether to save each system irreducibility analysis and cause-effect
    structure in the folder ``__pyphi_cache__`` of the working directory, and to
    load it from there when the same one is requested again (default ``False``).
    A saved result is used only for the same system, settings and version of
    PyPhi. See :doc:`the guide to caching </howto/cache>`."""

    # Printed output

    progress_bars: bool = option(True, affects_results=False)
    """Whether to show progress bars during long computations (default ``True``)."""
    repr_verbosity: int = option(2, at_least=0, at_most=4, affects_results=False)
    """How much is shown when a result is printed, from ``0`` to ``4``. ``0`` is
    one line, ``1`` is a summary without large tables such as a TPM, and ``2``
    (default) is the full summary. ``3`` adds details, such as how close each
    choice was to another one and which connections the partition of a mechanism
    cuts. ``4`` adds when, how and with which versions of the software the result
    was computed."""
    repr_max_table_rows: int = option(50, at_least=0, affects_results=False)
    """The largest number of rows to show when a collection such as distinctions or
    relations is printed (default ``50``). A last line gives the number of rows
    left out. ``to_pandas()`` returns all of them."""
    print_fractions: bool = option(True, affects_results=False)
    """Whether ``print()`` and ``str()`` show the value of a measure as a fraction
    when it equals a simple one, such as ``1/3`` (default ``True``). The
    denominator can be up to 16, or 32, 64 or 128. This applies to a
    :class:`~pyphi.measures.distribution.DistanceResult`, which the functions in
    that module return, and not to the summaries of results."""
    label_separator: str | None = option(None, affects_results=False)
    """The text between the labels of units when a set of units is printed. With
    the default, ``None``, labels of one letter each are joined, as in ``AB``. If
    any label of a substrate is longer, a comma separates them, as in
    ``V1,MT``."""
    welcome_off: bool = option(False, affects_results=False)
    """Whether to leave out the message that PyPhi prints when it is imported
    (default ``False``). The message appears during the import, so set this
    option in ``pyphi_config.yml``, or set the environment variable
    ``PYPHI_WELCOME_OFF``."""
    agent_note_off: bool = option(False, affects_results=False)
    """Whether to leave out the note that PyPhi prints when an AI coding agent
    imports it (default ``False``). An agent is recognized by the environment
    variable ``CLAUDECODE`` or ``PYPHI_AGENT``. Set this option in
    ``pyphi_config.yml``, or set the environment variable
    ``PYPHI_AGENT_NOTE_OFF``."""

    # Checks

    validate_system_states: bool = option(True, affects_results=False)
    """Whether to check that the state of a system can occur when the system is
    created (default ``True``). If no previous state leads to it, the state has
    no cause, so it cannot be analyzed, and
    :class:`~pyphi.exceptions.StateUnreachableForwardsError` is raised."""
    validate_conditional_independence: bool = option(True, affects_results=False)
    """Whether to check that the units of a substrate are conditionally independent
    given the previous state, when it is created from a state-by-state TPM
    (default ``True``). IIT requires this. If they are not,
    :class:`~pyphi.exceptions.ConditionallyDependentError` is raised; with
    ``False``, the dependence is ignored. See
    :doc:`the page on conditional independence </theory/conditional-independence>`."""
    validate_connectivity: bool = option(True, affects_results=False)
    """Whether to check that the connectivity matrix of a substrate includes every
    connection that its TPM implies (default ``True``). If one is missing,
    ``ValueError`` is raised and lists the missing connections; with ``False``,
    the probabilities are averaged over the states of the input whose connection
    is missing, so the substrate is another one. The matrix can contain
    connections that the TPM does not use."""
    allow_greedy_composition: bool = option(False, affects_results=False)
    """Whether to accept an approximate Φ-structure when many causes or effects tie
    and PyPhi cannot find the combination with the largest Φ within its limit on
    work. With ``False`` (default),
    :class:`~pyphi.exceptions.UnresolvedCompositionError` is raised, and its
    ``distinctions`` attribute holds the approximate choice. With ``True``, that
    choice is used, with a warning, and a different one may have a larger Φ.
    Comparisons between candidate systems, or between tied states of a system with
    a positive φₛ, need an exact answer, so they raise the error in either case. If
    φₛ is 0, tied states are then not compared. See
    :doc:`the guide to ties </howto/tie-breaking>`."""
    validate_phi_bounds: bool = option(False, affects_results=False)
    """Whether to check each φ against proven upper bounds, such as those of
    Zaeemzadeh and Tononi (2024) (default ``False``). A value above its bound
    raises :class:`~pyphi.exceptions.BoundViolationError` and means
    that PyPhi has a bug. The check is meant for testing PyPhi. It takes extra
    time, and is skipped where the bounds do not apply, for example with units
    that are not binary."""
    validate_config: bool = option(True, affects_results=False)
    """Whether to check, each time options change, that they agree with one another
    (default ``True``). A measure, scheme or rule that does not exist, or a
    combination that matches no version of IIT, raises
    :class:`~pyphi.exceptions.ConfigurationError`, which says what to change, and the
    configuration stays as it was. Measures given to a call, and the
    ``background_conditioning`` given to a system, are checked when they are used.
    Set this to ``False`` to try combinations that PyPhi does not support. The
    results may then match no published definition, and some combinations cannot be
    computed and raise an error."""

    def __post_init__(self) -> None:
        for each in OPTIONS.values():
            value = getattr(self, each.name)
            if value is not each.default:
                object.__setattr__(self, each.name, checked_value(each, value))
        if self.parallel_workers == 0:
            raise ConfigurationError(
                "parallel_workers must not be 0; use a positive number of "
                "workers, or -1 for every core (-2 for all but one, and so on)"
            )

    def as_dict(self) -> dict[str, Any]:
        """Return the value of every option by its name.

        ``pyphi.config.override`` and ``pyphi.config.update`` accept the dictionary,
        which can be edited first.
        """
        return dict(self.__dict__)

    def affecting_results(self) -> dict[str, Any]:
        """Return the options that can change a result, with their values.

        Results that were computed with the same values of these are comparable. The
        others are about speed, memory, printed output and checks.
        """
        return {name: getattr(self, name) for name in RESULT_OPTIONS}

    def diff(self, other: Settings) -> dict[str, tuple[Any, Any]]:
        """Return the options whose values differ from those of other settings.

        Parameters
        ----------
        other : Settings
            The settings to compare with.

        Returns
        -------
        dict[str, tuple]
            The name of each option that differs, with its value here and in ``other``.

        Examples
        --------
        >>> import pyphi
        >>> before = pyphi.config.snapshot()
        >>> with pyphi.config.override(precision=6):
        ...     before.diff(pyphi.config.snapshot())
        {'precision': (13, 6)}
        """
        return {
            name: (value, getattr(other, name))
            for name, value in self.as_dict().items()
            if value != getattr(other, name)
        }

    def __repr__(self) -> str:
        return as_yaml(self.as_dict())

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            raise attribute_error(self, name, OPTIONS)


OPTIONS = {each.name: each for each in fields(Settings)}
"""The declaration of each option, by its name."""

RESULT_OPTIONS = tuple(
    name for name, each in OPTIONS.items() if each.metadata["affects_results"]
)
"""The options that can change a result."""
