"""The system: some units of a substrate, in a state.

A :class:`System` is what IIT analyzes. Its methods give the quantities of the analysis
one by one, from the probabilities that a mechanism specifies to the cause-effect
structure of the whole. To compute them all at once, use :func:`pyphi.analyze`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import KW_ONLY
from dataclasses import InitVar
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from functools import cached_property
from functools import wraps
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import cache
from pyphi import connectivity
from pyphi import exceptions
from pyphi import graph
from pyphi import utils
from pyphi import validate
from pyphi._units import coerce_units
from pyphi._units import unit_groups
from pyphi.cache.disk import maybe_disk_cached
from pyphi.conf import config
from pyphi.conf import reject_unknown_kwargs
from pyphi.conf._analysis import analysis_context
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.conf.formalism import _VALID_BACKGROUND_CONDITIONING
from pyphi.core import repertoire_algebra as ra
from pyphi.core._unit_tables import UnitTables
from pyphi.core.tpm import _display
from pyphi.core.tpm._unit_ops import marginalize_out
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.marginalization import CauseMarginals
from pyphi.core.tpm.marginalization import cause_conditioned as _condition_cause
from pyphi.core.tpm.marginalization import cause_marginal as _marginalize_cause
from pyphi.direction import Direction
from pyphi.display import HIGH
from pyphi.display import LOW
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Inline
from pyphi.display import Row
from pyphi.display import Section
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import SystemPartition
from pyphi.models.partitions import concise_partition
from pyphi.models.state_specification import UnitState
from pyphi.partition import system_partition_types
from pyphi.scope import _normalize_scope
from pyphi.serializable import Serializable
from pyphi.substrate import Substrate

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.distinctions import Distinctions
    from pyphi.models.distinctions import UnresolvedDistinctions
    from pyphi.types import Mechanism
    from pyphi.types import UnitIndices


def _given(**options: Any) -> dict[str, Any]:
    """Return the options that are not None."""
    return {name: value for name, value in options.items() if value is not None}


def _check_substrate(substrate: Any) -> None:
    """Raise ``TypeError`` for anything but a substrate."""
    if not isinstance(substrate, Substrate):
        hint = (
            "give the parts of the system: system.substrate, system.state and "
            "subset=system.unit_indices"
            if isinstance(substrate, System)
            else "build one with pyphi.Substrate(tpm)"
        )
        raise TypeError(f"expected a Substrate, got {type(substrate).__name__}; {hint}")


def _resolve_measure(argument: str, measure: Any, resolve: Any) -> Any:
    """Return the measure for a name, or the measure itself if one is given."""
    if measure is None or (callable(measure) and hasattr(measure, "name")):
        return measure
    if isinstance(measure, str):
        return resolve(measure)
    raise TypeError(
        f"{argument} must be a measure name or a measure returned by "
        f"{resolve.__name__}(); got {type(measure).__name__}"
    )


# What to use instead of attributes that ``System`` does not have. All but ``big_phi``
# are attributes of ``Subsystem`` in PyPhi 1.x or in its branch for IIT 4.0.
_REPLACEMENTS = {
    "phi": "sia().phi",
    "big_phi": "ces().big_phi",
    "concept": "distinction",
    "null_concept": "null_distinction",
    "phi_max": "distinction(...).phi",
    "cause_mip": "find_mip(Direction.CAUSE, ...)",
    "effect_mip": "find_mip(Direction.EFFECT, ...)",
    "phi_cause_mip": "find_mip(Direction.CAUSE, ...).phi",
    "phi_effect_mip": "find_mip(Direction.EFFECT, ...).phi",
    "unconstrained_cause_repertoire": "unconstrained_repertoire(Direction.CAUSE, ...)",
    "unconstrained_effect_repertoire": "unconstrained_repertoire(Direction.EFFECT, ...)",
    "expand_cause_repertoire": "expand_repertoire(Direction.CAUSE, ...)",
    "expand_effect_repertoire": "expand_repertoire(Direction.EFFECT, ...)",
    "forward_cause_repertoire": "forward_repertoire(Direction.CAUSE, ...)",
    "forward_effect_repertoire": "effect_repertoire",
    "forward_cause_probability": "forward_probability(Direction.CAUSE, ...)",
    "forward_effect_probability": "forward_probability(Direction.EFFECT, ...)",
    "unconstrained_forward_cause_repertoire": (
        "unconstrained_forward_repertoire(Direction.CAUSE, ...)"
    ),
    "unconstrained_forward_effect_repertoire": (
        "unconstrained_forward_repertoire(Direction.EFFECT, ...)"
    ),
    "apply_cut": "apply_partition",
    "cut": "partition",
    "is_cut": "is_partitioned",
    "cut_indices": "unit_indices",
    "cut_node_labels": "unit_labels",
    "cut_mechanisms": "partitioned_mechanisms",
    "network": "substrate",
    "connectivity_matrix": "cm",
    "tpm_size": "substrate.size",
    "intrinsic_information": "intrinsic_specification",
    "cause_tpm": "cause_marginal",
    "effect_tpm": "effect_marginal",
    "proper_cause_tpm": "proper_cause_marginal",
    "proper_effect_tpm": "proper_effect_marginal",
    "nodes": "units",
    "node_labels": "unit_labels",
    "node_indices": "unit_indices",
    "indices2nodes": "indices2units",
}


@dataclass(frozen=True, eq=False, repr=False)
class System(Displayable, ToPandasMixin, Serializable):
    """A set of units of a substrate, in a state.

    To analyze a system, call :func:`pyphi.analyze` with the substrate, the state and
    the units. Create a ``System`` to compute single quantities, such as the cause of
    one mechanism, or to evaluate your own partitions.

    Units can be given as indices or labels in every method, and mechanisms and purviews
    as tuples of them. A mechanism or purview with a unit outside the system raises a
    ``ValueError``.

    Parameters
    ----------
    substrate : Substrate
        The network that the units belong to.
    state : Sequence
        The current state of every unit of the *substrate*, in order: 0 for OFF and 1 for
        ON, for binary units. If the states have names, you can also use the names.
    subset : Sequence of int or str, optional
        The units of the system. By default, all units of the substrate. The other
        units are the *background*.
    partition : DirectedBipartition, optional
        A partition that cuts connections between the system's units. By default, no
        connection is cut. :meth:`apply_partition` returns the system with a partition.
    external_indices : Sequence of int or str, optional
        The background units, if they are not simply the units outside the system. Only
        needed for special cases, such as actual causation. In IIT 4.0, the background
        is every unit outside the system in its current state, so causes and φ are
        undefined for another one, unless ``background_conditioning`` is
        ``"CONDITION_CURRENT_STATE"``. Units that are neither in the system nor in the
        background are then averaged over. A unit of the system that is given here is
        held in one state too, so it has no influence on the others.
    background_conditioning : str, optional
        How the previous states of the background units are treated when computing
        causes. By default, the option ``config.formalism.iit.background_conditioning``
        decides when a result is computed.
    background_state : Sequence, optional
        The state of every unit of the substrate that the background is held in, if it
        differs from ``state``. Only needed for actual causation. In IIT 4.0, it is
        limited in the same way as ``external_indices``.

    Attributes
    ----------
    unit_indices : tuple[int, ...]
        The indices of the system's units, in ascending order.
    state : tuple[int, ...]
        The state of the substrate, as the position of each unit's state in its list of
        states. For binary units, this is 0 or 1.

    Raises
    ------
    ~pyphi.exceptions.StateUnreachableError
        If no previous state of the substrate can lead to ``state``. The option
        ``config.infrastructure.validate_system_states`` turns this check off.

    Notes
    -----
    Systems cannot be changed after they are created. Two systems are equal if they have
    the same transition probabilities, connections, state, units and partition.

    **Version of IIT.** Every method follows the settings, which select IIT 4.0 (2026) by
    default. :meth:`sia`, :meth:`ces`, :meth:`distinctions` and :meth:`all_distinctions`
    also have an argument for another version, ``formalism``. For the other methods,
    change the settings, as in the last example.

    Examples
    --------
    >>> import pyphi
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> system = pyphi.System(substrate, (0, 1, 1), subset=("A", "B"))

    The probability that B will be OFF and ON, given that A is OFF:

    >>> system.effect_repertoire(("A",), ("B",)).squeeze().round(3)
    array([0.997, 0.003])

    What A specifies irreducibly, as its cause and its effect:

    >>> distinction = system.distinction(("A",))
    >>> round(distinction.phi, 4)
    0.3327

    The same under IIT 3.0:

    >>> with pyphi.config.override(**pyphi.iit3):
    ...     distinction = system.distinction(("A",))
    >>> round(distinction.phi, 4)
    0.2059
    """

    substrate: Substrate
    state: tuple[Any, ...]
    _: KW_ONLY
    subset: InitVar[Iterable[int | str] | None] = None
    # ``None`` defaults are replaced in ``__post_init__``.
    partition: SystemPartition = field(default=None)  # pyright: ignore[reportAssignmentType]
    external_indices: tuple[int, ...] = field(default=None)  # pyright: ignore[reportAssignmentType]
    background_conditioning: str | None = field(default=None)
    background_state: tuple[Any, ...] | None = field(default=None)
    unit_indices: UnitIndices = field(init=False)

    def __post_init__(self, subset: Iterable[int | str] | None) -> None:
        substrate = self.substrate
        _check_substrate(substrate)
        coerced = validate._coerce_state(self.state, substrate.state_space)
        object.__setattr__(self, "state", coerced)
        if subset is None:
            object.__setattr__(self, "unit_indices", tuple(range(substrate.size)))
        else:
            object.__setattr__(
                self,
                "unit_indices",
                substrate.unit_labels.coerce_to_indices(subset),
            )
        if self.partition is None:
            object.__setattr__(
                self, "partition", NullCut(self.unit_indices, self.unit_labels)
            )
        else:
            validate.system_partition(self.partition, self.unit_indices)
        if self.external_indices is None:
            external = tuple(sorted(set(range(substrate.size)) - set(self.unit_indices)))
        else:
            external = substrate.unit_labels.coerce_to_indices(self.external_indices)
        object.__setattr__(self, "external_indices", external)
        if (
            self.background_conditioning is not None
            and self.background_conditioning not in _VALID_BACKGROUND_CONDITIONING
        ):
            raise ValueError(
                f"background_conditioning={self.background_conditioning!r} "
                f"not in {sorted(_VALID_BACKGROUND_CONDITIONING)} (or None)"
            )
        if self.background_state is not None:
            coerced_bg = validate._coerce_state(
                self.background_state, substrate.state_space
            )
            object.__setattr__(self, "background_state", coerced_bg)

        if config.infrastructure.validate_system_states:
            self._validate_state_reachable()

    def plot(self, sia: Any = None, **kwargs: Any) -> Any:
        """Plot the system's repertoires with and without its minimum partition.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        sia : SystemIrreducibilityAnalysis or pyphi.Analysis, optional
            The system's analysis, if you have it. By default, it is computed first.
        **kwargs : Any
            Options for :func:`pyphi.visualize.plot_repertoires`.

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray]
            The figure and its two axes, for causes and for effects.
        """
        from pyphi.visualize import plot_repertoires

        return plot_repertoires(self, self.sia() if sia is None else sia, **kwargs)

    def _validate_state_reachable(self) -> None:
        """Raise an error if no previous state can lead to the current one.

        The treatment of background units that this was checked for is stored.
        """
        validate.state_reachable(self)
        object.__setattr__(
            self, "_checked_conditioning", self._resolved_background_conditioning()
        )

    @contextmanager
    def _analysis_context(
        self, formalism: Any = None, **settings: Any
    ) -> Iterator[None]:
        """Apply the settings of one call, and check the state under them."""
        with analysis_context(
            formalism, background_conditioning=self.background_conditioning, **settings
        ):
            self._recheck_state()
            yield

    def _check_precomputed(self, *, sia: Any = None, distinctions: Any = None) -> None:
        """Check that supplied results fit this system and the active settings."""
        if sia is not None:
            from pyphi.formalism._reuse import check_sia

            check_sia(self, sia)
        if distinctions is not None:
            from pyphi.formalism._reuse import check_distinctions

            check_distinctions(self, distinctions)

    def _recheck_state(self) -> None:
        """Check the state again if background units are treated differently than before.

        Whether a state is reachable depends on that treatment, which the version of IIT
        determines unless the system does. A system that was created without the check
        is not checked here either.
        """
        checked = getattr(self, "_checked_conditioning", None)
        if (
            checked is not None
            and config.infrastructure.validate_system_states
            and checked != self._resolved_background_conditioning()
        ):
            self._validate_state_reachable()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, System):
            return NotImplemented
        return (
            self.substrate == other.substrate
            and self.state == other.state
            and self.unit_indices == other.unit_indices
            and self.partition == other.partition
            and self.external_indices == other.external_indices
            and self.background_conditioning == other.background_conditioning
            and self.background_state == other.background_state
        )

    def __getstate__(self) -> dict[str, Any]:
        """Leave out what is computed again, including for macro systems.

        A hash can differ between processes, and a copied array can be edited.
        """
        state = self.__dict__.copy()
        for name in ("_hash", "_averages", "_tables", "cm", "proper_cm"):
            state.pop(name, None)
        return state

    def __hash__(self) -> int:
        cached = self.__dict__.get("_hash")
        if cached is None:
            cached = hash(
                (
                    self.substrate,
                    self.state,
                    self.unit_indices,
                    self.partition,
                    self.external_indices,
                    self.background_conditioning,
                    self.background_state,
                )
            )
            object.__setattr__(self, "_hash", cached)
        return cached

    @cached_property
    def _fingerprint(self) -> bytes:
        """A hash of everything that :meth:`__eq__` compares.

        This is the substrate, the state, the units, the background units, the
        connections cut by the partition and the treatment of the background, but no
        labels.
        """
        h = hashlib.blake2b(digest_size=32)
        h.update(self.substrate._fingerprint)
        h.update(repr(tuple(self.state)).encode())
        h.update(repr(tuple(self.unit_indices)).encode())
        h.update(repr(tuple(self.external_indices)).encode())
        h.update(repr(tuple(sorted(self.partition.indices))).encode())
        h.update(repr(sorted(self.partition.removed_edges())).encode())
        h.update(repr(self.background_conditioning).encode())
        h.update(repr(self.background_state).encode())
        return h.digest()

    @property
    def fingerprint(self) -> str:
        """A hash that identifies the system, whatever its labels.

        Systems with the same transition probabilities, state and units have the same
        one. Results record it, so that PyPhi can check which system they belong to.
        """
        return self._fingerprint.hex()

    def __len__(self) -> int:
        return len(self.unit_indices)

    def _to_pandas(self):
        import pandas as pd

        rows = [
            {"unit": idx, "label": label, "state": self.state[idx]}
            for label, idx in zip(self.unit_labels, self.unit_indices, strict=True)
        ]
        return pd.DataFrame(rows)

    def _describe(self, verbosity: int) -> Description:
        def state_of(indices):
            return _display.format_state([self.state[i] for i in indices])

        units = _display.format_units(self.unit_labels, self.unit_indices)
        compact = f"System({units})"
        if verbosity == LOW:
            return Description(title="System", compact=compact)
        rows = [
            Row("Units", units),
            Row("State", state_of(self.unit_indices)),
            Row("Substrate", f"{self.substrate.size} units"),
        ]
        if self.external_indices:
            background = _display.format_units(
                self.substrate.unit_labels, self.external_indices
            )
            rows.append(Row("Background units", background))
            rows.append(Row("Background state", state_of(self.external_indices)))
        if not isinstance(self.partition, NullCut):
            rows.append(Row("Partition", concise_partition(self.partition)))

        subset_cm = connectivity.subadjacency(self._uncut_cm, self.unit_indices)
        sections = [
            Section(rows=tuple(rows)),
            Section(
                label="Connectivity",
                body=(_display.connectivity_grid(self.unit_labels, subset_cm),),
            ),
        ]
        # The conditioned cause/effect marginals are the heavy part — compute
        # them only at HIGH verbosity.
        if verbosity >= HIGH:
            try:
                cause = self.proper_cause_marginal.grid_section().body
            except exceptions.StateUnreachableBackwardsError:
                cause = (Inline("undefined, since no state leads to the current one"),)
            except exceptions.IntractableCauseInversionError:
                cause = (Inline("too large to compute"),)
            except ValueError:
                cause = (Inline("undefined for this background"),)
            effect = self.proper_effect_marginal.grid_section().body
            held = "held fixed"
            averaged = "averaged over past states, given the current state"
            conditioned = self._resolved_background_conditioning()
            treatment = held if conditioned == "CONDITION_CURRENT_STATE" else averaged
            for label, body, tone, how in (
                ("Cause TPM", cause, "cause", treatment),
                ("Effect TPM", effect, "effect", held),
            ):
                rows = (Row("Background units", how),) if self.external_indices else ()
                sections.append(Section(label=label, rows=rows, body=body, tone=tone))
        return Description(
            title="System",
            subtitle=f"{len(self.unit_indices)} units · {units}",
            sections=tuple(sections),
            compact=compact,
        )

    if not TYPE_CHECKING:  # so that type checkers report other names

        def __getattr__(self, name: str) -> Any:
            # Called only when normal attribute lookup fails.
            return utils.missing_attribute(self, name, _REPLACEMENTS)

    def apply_partition(self, partition: SystemPartition | None) -> System:
        """Return this system with a partition that cuts some of its connections.

        Parameters
        ----------
        partition : DirectedBipartition, EdgeCut, NullCut or None
            The partition. ``None`` restores all connections.

        Returns
        -------
        System
            A new system. A unit receives independent, uniformly distributed input in
            place of each connection that is cut.

        Raises
        ------
        ValueError
            If the partition is not of this system's units.
        """
        if partition is None:
            partition = NullCut(self.unit_indices, self.unit_labels)
        else:
            cut_idx = getattr(partition, "indices", None)
            if cut_idx is not None and set(cut_idx) != set(self.unit_indices):
                raise ValueError(
                    f"{partition} units are not equal to "
                    f"system units {self.unit_indices}"
                )

        # None of these depends on the partition, so all partitioned systems share them.
        # The probabilities for causes are added when they are first needed.
        _ = self._cause_marginals, self.effect_marginal, self._averages

        cls = type(self)
        new: System = object.__new__(cls)
        src = self.__dict__
        dst = new.__dict__
        if cls is System:
            dst["substrate"] = self.substrate
            dst["state"] = self.state
            dst["partition"] = partition
            dst["external_indices"] = self.external_indices
            dst["background_conditioning"] = self.background_conditioning
            dst["background_state"] = self.background_state
            dst["unit_indices"] = self.unit_indices
        else:
            for f in fields(cls):
                dst[f.name] = partition if f.name == "partition" else src[f.name]

        for name in (
            "_checked_conditioning",
            "_cause_marginals",
            "_averages",
            "_proper_cause_marginals",
            "effect_marginal",
            "proper_effect_marginal",
            "unit_labels",
            "proper_state",
            "size",
            "units",
        ):
            if name in src:
                dst[name] = src[name]

        new._recheck_state()
        return new

    # ---- cached cheap derived properties ----

    @cached_property
    def unit_labels(self) -> UnitLabels:
        """The labels of the system's units.

        ``substrate.unit_labels`` has the labels of all units.
        """
        return self.substrate.unit_labels._only(self.unit_indices)

    def to_networkx(self) -> Any:
        """Return the network as a NetworkX graph with the current states.

        This needs the ``visualize`` extra.

        Returns
        -------
        networkx.DiGraph
            A graph of all units of the substrate, without the connections that are
            cut. Each node has the attributes ``state`` and ``in_system``.
        """
        return graph.system_to_networkx(self)

    @cached_property
    def proper_state(self) -> Any:
        """The states of the system's own units, in order."""
        return utils.state_of(self.unit_indices, self.state)

    def _resolved_background_conditioning(self) -> str:
        """Return how the background is treated, by this system or by default."""
        if self.background_conditioning is not None:
            return self.background_conditioning

        return config.formalism.iit.background_conditioning

    @cached_property
    def _cause_marginals(self) -> dict[str, CauseMarginals]:
        """Cause probabilities by treatment of the background, computed when needed."""
        return {}

    @cached_property
    def _proper_cause_marginals(self) -> dict[str, FactoredTPM]:
        """The same for the system's own units only."""
        return {}

    @cached_property
    def _background(self) -> dict[int, int]:
        """The background units, each with the state in which it is held."""
        reference = (
            self.state if self.background_state is None else self.background_state
        )
        return {unit: reference[unit] for unit in self.external_indices}

    @property
    def _has_default_background(self) -> bool:
        """Whether the background is the one that IIT 4.0 defines.

        That is every unit outside the system in its current state.
        """
        return self._background == {
            i: self.state[i]
            for i in self.substrate.unit_indices
            if i not in self.unit_indices
        }

    @property
    def cause_marginal(self) -> CauseMarginals:
        """The transition probabilities used for causes.

        They give the probability of each system unit's current state, conditional on
        the previous states of the system's units. The previous states of the background
        units are averaged over, weighted by their probability given the current state
        of the substrate (Albantakis et al. 2023, Eq. 4). If ``background_conditioning``
        is ``"CONDITION_CURRENT_STATE"``, these units are held in their current states
        instead.

        Equation 4 is about a background of every unit outside the system in its current
        state. For another one, given by ``external_indices`` or ``background_state``,
        a :exc:`ValueError` is raised.
        """
        convention = self._resolved_background_conditioning()
        if convention not in self._cause_marginals:
            if convention == "CONDITION_CURRENT_STATE":
                marginals = _condition_cause(
                    self.substrate.tpm, self.unit_indices, self._background
                )
            elif self._has_default_background:
                marginals = _marginalize_cause(
                    self.substrate.tpm, self.state, self.unit_indices
                )
            else:
                raise ValueError(
                    "in IIT 4.0, the background is every unit outside the system in its "
                    "current state (Albantakis et al. 2023, Eq. 4), but this system has "
                    "another external_indices or background_state. Leave them out, or "
                    "set background_conditioning='CONDITION_CURRENT_STATE' to compute "
                    "causes with the background that they describe"
                )
            self._cause_marginals[convention] = marginals
        return self._cause_marginals[convention]

    @cached_property
    def effect_marginal(self) -> FactoredTPM:
        """The transition probabilities used for effects.

        They give the probability of each unit's next state, conditional on the current
        states of the system's units. The background units are held in their current
        states (Albantakis et al. 2023, Eq. 3).
        """
        return self.substrate.tpm.condition(self._background)

    def _proper(self, marginals: CauseMarginals | FactoredTPM) -> FactoredTPM:
        """Return the same transition probabilities for the system's units only.

        Units that are neither in the system nor in the background are averaged over
        uniformly.
        """
        position = {unit: slot for slot, unit in enumerate(self.unit_indices)}
        tables = []
        parents = []
        for i in self.unit_indices:
            table, inputs = marginals.compact_factor(i), marginals.parents(i)
            free = tuple(axis for axis, p in enumerate(inputs) if p not in position)
            tables.append(marginalize_out(table, free).squeeze(free))
            parents.append(tuple(position[p] for p in inputs if p in position))
        return FactoredTPM.from_factors(
            tables,
            parents,
            state_space=(
                tuple(self.substrate.state_space[i] for i in self.unit_indices)
                if self.unit_indices
                else None
            ),
            unit_labels=tuple(self.unit_labels),
        )

    @cached_property
    def proper_effect_marginal(self) -> FactoredTPM:
        """The transition probabilities used for effects, with the system's units only.

        This is :attr:`effect_marginal` without the axes of the units outside the
        system. Units that are neither in the system nor in the background are averaged
        over uniformly.
        """
        return self._proper(self.effect_marginal)

    @property
    def proper_cause_marginal(self) -> FactoredTPM:
        """The transition probabilities used for causes, with the system's units only.

        This is :attr:`cause_marginal` without the axes of the units outside the system.
        Units that are neither in the system nor in the background are averaged over
        uniformly.
        """
        convention = self._resolved_background_conditioning()
        if convention not in self._proper_cause_marginals:
            self._proper_cause_marginals[convention] = self._proper(self.cause_marginal)
        return self._proper_cause_marginals[convention]

    @cached_property
    def _averages(self) -> dict[str, dict[Any, Any]]:
        """Averages of single units' probabilities, shared by all partitions."""
        return {}

    @cached_property
    def _tables(self) -> dict[str, UnitTables]:
        """What :meth:`_unit_tables` has returned, by treatment of the background."""
        return {}

    def _unit_tables(self, direction: Direction) -> UnitTables:
        """Return the probabilities that repertoires are products of."""
        if direction == Direction.CAUSE:
            key = self._resolved_background_conditioning()
        else:
            validate.direction(direction)
            key = "EFFECT"
        if key not in self._tables:
            self._tables[key] = UnitTables(
                self.cause_marginal
                if direction == Direction.CAUSE
                else self.effect_marginal,
                self.unit_indices,
                self.cm,
                self._averages.setdefault(key, {}),
            )
        return self._tables[key]

    @property
    def _uncut_cm(self) -> Any:
        """The connections between all units, with those that the partition cuts."""
        return self.substrate.cm

    @cached_property
    def cm(self) -> Any:
        """The substrate's connectivity matrix, without the connections that are cut.

        It is read-only.
        """
        return utils.np_immutable(self.partition.apply_cut(self._uncut_cm))

    @cached_property
    def proper_cm(self) -> Any:
        """The connections among the system's units, without those that are cut.

        It is read-only.
        """
        return utils.np_immutable(connectivity.subadjacency(self.cm, self.unit_indices))

    @cached_property
    def is_partitioned(self) -> bool:
        """Whether some of the system's connections are cut."""
        return not isinstance(self.partition, NullCut)

    @cached_property
    def size(self) -> int:
        """The number of units in the system."""
        return len(self.unit_indices)

    @cached_property
    def units(self) -> tuple[Any, ...]:
        """The system's units, each with its index, label and current state."""
        return tuple(
            UnitState(
                index=i,
                state=int(self.state[i]),
                label=self.unit_labels.index2label(i),
            )
            for i in self.unit_indices
        )

    @cached_property
    def partitioned_mechanisms(self) -> tuple[Mechanism, ...]:
        """The mechanisms that the partition divides.

        A mechanism is divided if a connection between two of its units is cut. Every
        subset of the units is checked, so the time taken doubles with each unit.
        """
        return tuple(self.partition.all_cut_mechanisms())

    @cached_property
    def null_distinction(self) -> Any:
        """The distinction of an empty mechanism, with φ = 0."""
        return ra.null_distinction(self)

    # ---- repertoire algebra proxies ----

    def cause_repertoire(self, mechanism: Any, purview: Any) -> Any:
        """Return the probability of each previous state of a purview, given a mechanism.

        This is the cause repertoire: a distribution that is conditional on the
        mechanism's current state. It follows from :meth:`forward_repertoire` by Bayes'
        rule, with a uniform prior (Albantakis et al. 2023, Eq. 33). Only that method
        accepts another state of the mechanism.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose previous states are considered.

        Returns
        -------
        numpy.ndarray
            The probabilities, with one axis for each unit of the *substrate*, in index
            order. Units outside the purview have an axis of size 1, which ``squeeze()``
            removes. If no state of the purview can lead to the mechanism's current
            state, they are all 0.

        Raises
        ------
        ValueError
            If the substrate has more than 63 units, or the purview more than 2²⁴ states.
        """
        ra.require_axes(self)
        return ra.cause_repertoire(self, *self._coerce_pair(mechanism, purview))

    def effect_repertoire(
        self, mechanism: Any, purview: Any, *, mechanism_state: Any | None = None
    ) -> Any:
        """Return the probability of each next state of a purview, given a mechanism.

        This is the effect repertoire: a distribution that is conditional on the
        mechanism's current state (Albantakis et al. 2023, Eq. 29).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose next states are considered.
        mechanism_state : Sequence of int or str, optional
            Another state of the mechanism to use, in the order of ``mechanism``.

        Returns
        -------
        numpy.ndarray
            The probabilities, with one axis for each unit of the *substrate*, in index
            order. Units outside the purview have an axis of size 1, which ``squeeze()``
            removes.

        Raises
        ------
        ValueError
            If the substrate has more than 63 units, or the purview more than 2²⁴ states.
        """
        ra.require_axes(self)
        return ra.effect_repertoire(
            self, *self._coerce_pair(mechanism, purview, mechanism_state)
        )

    def repertoire(
        self, direction: Any, mechanism: Any, purview: Any, **kwargs: Any
    ) -> Any:
        """Return the cause or effect repertoire of a mechanism over a purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` for :meth:`cause_repertoire`, or ``Direction.EFFECT``
            for :meth:`effect_repertoire`.
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose previous or next states are considered.
        **kwargs : Any
            Further options of the method for that direction.

        Returns
        -------
        numpy.ndarray
            The probabilities.
        """
        if direction == Direction.CAUSE:
            return self.cause_repertoire(mechanism, purview, **kwargs)
        if direction == Direction.EFFECT:
            return self.effect_repertoire(mechanism, purview, **kwargs)
        validate._coerce_direction(direction)
        raise AssertionError("unreachable")

    def unconstrained_repertoire(self, direction: Any, purview: Any) -> Any:
        """Return the cause or effect repertoire of a purview without a mechanism.

        The cause repertoire is then uniform. The effect repertoire is the product of the
        distributions of the purview's units, each averaged over all states of the unit's
        inputs.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        purview : Sequence of int or str
            The units whose previous or next states are considered.

        Returns
        -------
        numpy.ndarray
            The probabilities.
        """
        ra.require_axes(self)
        return ra.unconstrained_repertoire(self, direction, self._coerce_units(purview))

    def partitioned_repertoire(
        self,
        direction: Any,
        partition: Any,
        *,
        mechanism_measure: Any,
        **kwargs: Any,
    ) -> Any:
        """Return the repertoire of a mechanism and purview that are partitioned.

        Each part of the purview then depends only on the mechanism units in the same
        part, so the result is the product of the parts' own repertoires.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        partition : JointPartition
            The parts, each with some units of the mechanism and of the purview.
        mechanism_measure : str or measure
            The measure of difference that the result is for. It determines whether one
            probability or a whole distribution is returned.
        **kwargs : Any
            ``state``: the state of the purview, which the measures of IIT 4.0 require.
            ``mechanism_state``: another state of the mechanism to use. Both are given
            in the order of ``partition.purview`` and ``partition.mechanism``.

        Returns
        -------
        float or numpy.ndarray
            For the measures of IIT 4.0, the probability of ``state``. For other
            measures, the distribution over all states of the purview.

        Raises
        ------
        ValueError
            If ``state`` is missing although the measure requires it.
        FloatingPointError
            If the probability of ``state`` is positive but too small to be accurate as a
            float.
        """
        mechanism_measure = _resolve_measure(
            "mechanism_measure", mechanism_measure, resolve_mechanism_measure
        )
        if "state" in kwargs and satisfies_composite_measure(mechanism_measure):
            # Check every unit before an impossible part can return zero.
            kwargs["state"] = validate._coerce_state(
                kwargs["state"], self.substrate.state_space, partition.purview
            )
        if kwargs.get("mechanism_state") is not None and (
            direction == Direction.EFFECT
            or satisfies_composite_measure(mechanism_measure)
        ):
            kwargs["mechanism_state"] = validate._coerce_state(
                kwargs["mechanism_state"],
                self.substrate.state_space,
                partition.mechanism,
            )
        return ra.partitioned_repertoire(
            self, direction, partition, mechanism_measure=mechanism_measure, **kwargs
        )

    def expand_repertoire(
        self,
        direction: Any,
        repertoire_array: Any,
        new_purview: Any | None = None,
    ) -> Any:
        """Return a repertoire extended to more units.

        The added units are independent of the others and have their unconstrained
        repertoire.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``, the kind of repertoire.
        repertoire_array : numpy.ndarray
            The repertoire.
        new_purview : Sequence of int or str, optional
            The larger purview. By default, all units of the system.

        Returns
        -------
        numpy.ndarray
            The distribution over the larger purview.

        Raises
        ------
        ValueError
            If ``new_purview`` does not contain the original purview.
        """
        return ra.expand_repertoire(
            self,
            direction,
            repertoire_array,
            new_purview=None if new_purview is None else self._coerce_units(new_purview),
        )

    def forward_repertoire(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        purview_state: Any | None = None,
        *,
        mechanism_state: Any | None = None,
    ) -> Any:
        """Return the forward cause or effect repertoire of a mechanism over a purview.

        The forward cause repertoire is the probability of the mechanism's current state,
        given each previous state of the purview (Albantakis et al. 2023, Eq. 30).
        Divided by its sum, it is the :meth:`cause_repertoire`. The forward effect
        repertoire is the :meth:`effect_repertoire`.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        purview_state : Sequence of int or str, optional
            For a cause, a single state of the purview to evaluate, in the order of
            ``purview``. The result is NaN for all others. It has no influence on an
            effect repertoire.
        mechanism_state : Sequence of int or str, optional
            Another state of the mechanism to use, in the order of ``mechanism``.

        Returns
        -------
        numpy.ndarray
            The probabilities, laid out as for :meth:`cause_repertoire`. For a cause,
            they do not add up to 1 in general.
        """
        mechanism, purview, mechanism_state, purview_state = self._coerce_pair(
            mechanism, purview, mechanism_state, purview_state
        )
        ra.require_axes(self)
        return ra.forward_repertoire(
            self,
            direction,
            mechanism,
            purview,
            purview_state,
            mechanism_state=mechanism_state,
        )

    def unconstrained_forward_repertoire(
        self, direction: Any, mechanism: Any, purview: Any
    ) -> Any:
        """Return the unconstrained forward cause or effect repertoire.

        For a cause, it is the probability of the mechanism's current state, averaged
        over all previous states of the purview (Albantakis et al. 2023, Eq. 32). For an
        effect, it is the effect repertoire, averaged over all states of the mechanism
        (Eq. 31). Intrinsic information compares it with the :meth:`forward_repertoire`.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.

        Returns
        -------
        numpy.ndarray
            The probabilities, laid out as for :meth:`cause_repertoire`. For a cause, one
            probability is repeated for every state of the purview.
        """
        ra.require_axes(self)
        return ra.unconstrained_forward_repertoire(
            self, direction, *self._coerce_pair(mechanism, purview)
        )

    def forward_probability(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        purview_state: Any,
        *,
        mechanism_state: Any | None = None,
    ) -> float:
        """Return the forward probability of a mechanism and a purview in given states.

        This is one entry of the :meth:`forward_repertoire`, computed without the others.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        purview_state : Sequence of int or str
            The state of the purview, in the order of ``purview``.
        mechanism_state : Sequence of int or str, optional
            Another state of the mechanism to use, in the order of ``mechanism``.

        Returns
        -------
        float
            The probability.
        """
        mechanism, purview, mechanism_state, purview_state = self._coerce_pair(
            mechanism, purview, mechanism_state, purview_state
        )
        return ra.forward_probability(
            self,
            direction,
            mechanism,
            purview,
            purview_state,
            mechanism_state=mechanism_state,
        )

    # ---- info / phi proxies ----

    def _info_kwargs(self, caller: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Check the options of :meth:`cause_info` and similar methods.

        They are returned with the measure in place of its name. Without a measure, the
        configured ``mechanism_phi_measure`` is used. Only IIT 3.0
        defines these quantities for it, so under other versions a measure is required.
        """
        reject_unknown_kwargs(
            f"System.{caller}", kwargs, ["repertoire_distance", "state"]
        )
        if kwargs.get("repertoire_distance") is not None:
            kwargs["repertoire_distance"] = _resolve_measure(
                "repertoire_distance",
                kwargs["repertoire_distance"],
                resolve_mechanism_measure,
            )
            return kwargs
        version = config.formalism.iit.version
        if version != "IIT_3_0":
            raise TypeError(
                f"System.{caller}() with the configured measure is an IIT 3.0 "
                "quantity (the distance between a mechanism's repertoire and "
                f"the unconstrained repertoire) and is not defined under "
                f"{version}; pass repertoire_distance= to choose a distance, "
                "such as 'KLD'. Under IIT 4.0, a mechanism's intrinsic "
                "specification of its purview is on System.mic() and "
                "System.mie() (mice.specified_state.intrinsic_specification) "
                "or System.intrinsic_specification(), and the system's is "
                "System.sia().intrinsic_specification."
            )
        kwargs["repertoire_distance"] = resolve_mechanism_measure(
            config.formalism.iit.mechanism_phi_measure
        )
        return kwargs

    def _info(
        self, query: Any, mechanism: Any, purview: Any, kwargs: dict[str, Any]
    ) -> float:
        """Compute a quantity such as :meth:`cause_info` for units in any order."""
        ra.require_axes(self)
        if kwargs.get("state") is None:
            mechanism, purview = self._coerce_pair(mechanism, purview)
        else:
            mechanism, purview, _, kwargs["state"] = self._coerce_pair(
                mechanism, purview, None, kwargs["state"]
            )
        return query(
            self, mechanism, purview, **self._info_kwargs(query.__name__, kwargs)
        )

    def cause_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the cause information of a mechanism over a purview, from IIT 3.0.

        This is the distance between the cause repertoire and the unconstrained one
        (Oizumi et al. 2014, Eq. 1).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            ``repertoire_distance``: the name of the distance. It is required unless the
            active version is IIT 3.0. ``state``: the state of the purview, for
            distances that depend on it.

        Returns
        -------
        float
            The distance.
        """
        return self._info(ra.cause_info, mechanism, purview, kwargs)

    def effect_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the effect information of a mechanism over a purview, from IIT 3.0.

        This is the distance between the effect repertoire and the unconstrained one
        (Oizumi et al. 2014, Eq. 2).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`cause_info`.

        Returns
        -------
        float
            The distance.
        """
        return self._info(ra.effect_info, mechanism, purview, kwargs)

    def cause_effect_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the smaller of the cause and effect information, from IIT 3.0.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`cause_info`.

        Returns
        -------
        float
            The smaller of :meth:`cause_info` and :meth:`effect_info` (Oizumi et al.
            2014, Eq. 3).
        """
        return self._info(ra.cause_effect_info, mechanism, purview, kwargs)

    def intrinsic_specification(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        *,
        specification_measure: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Return the state that a mechanism specifies over a purview.

        This is the state of the purview for which the mechanism's current state makes
        the most difference (Mayner et al. 2026, Eq. 12).

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        specification_measure : str or measure, optional
            The quantity to maximize over the purview's states. By default, it is
            ``config.formalism.iit.specification_measure``. IIT 3.0 has no such quantity,
            so under that version a measure is required.
        **kwargs : Any
            ``states``: the states of the purview to consider, in the order of
            ``purview``. By default, all of them.

        Returns
        -------
        StateSpecification
            The state and its value. If other states have the same value, to within
            ``config.numerics.precision``, this is the first of them in little-endian
            order, and its ``ties`` list them all.
        """
        if specification_measure is None:
            iit = config.formalism.iit
            if iit.version == "IIT_3_0":
                raise TypeError(
                    "a mechanism specifies a state of its purview only under IIT 4.0; "
                    "under IIT 3.0, pass specification_measure= to choose a measure, "
                    f"such as {iit.specification_measure!r}"
                )
            specification_measure = iit.specification_measure
        specification_measure = _resolve_measure(
            "specification_measure", specification_measure, resolve_mechanism_measure
        )
        if kwargs.get("states") is None:
            mechanism, purview = self._coerce_pair(mechanism, purview)
        else:
            mechanism, purview, _, *states = self._coerce_pair(
                mechanism, purview, None, *kwargs["states"]
            )
            kwargs["states"] = states
        spec = ra.intrinsic_specification(
            self,
            direction,
            mechanism,
            purview,
            specification_measure=specification_measure,
            **kwargs,
        )
        spec.set_unit_labels(self.unit_labels)
        return spec

    # ---- formalism queries ----
    #
    # ``sia``, ``ces``, ``distinctions`` and ``all_distinctions``, and the queries about
    # one mechanism (``find_mip``, ``find_mice``, ``distinction``, …), call the active
    # formalism.

    def sia(
        self,
        *,
        formalism: Any = None,
        system_state: Any = None,
        partitions: Any = None,
        partition_scheme: str | None = None,
        directions: Any = None,
        system_measure: Any = None,
        specification_measure: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Any:
        """Compute φₛ, the system integrated information, and what determines it.

        Parameters
        ----------
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        system_state : SystemStateSpecification, optional
            The state that the system specifies, if you have computed it already. It has
            to be the one that this method would compute. Whether it is optimal is not
            checked.
        partitions : Iterable of DirectedBipartition, optional
            The partitions to evaluate, in place of all partitions of the scheme. None
            is evaluated if φₛ is 0 for another reason (``sia.reasons``), such as that
            the system isn't strongly connected.
        partition_scheme : str, optional
            Which partitions to consider, in place of
            ``config.formalism.iit.system_partition_scheme``.
        directions : Iterable of Direction, optional
            ``[Direction.CAUSE]`` or ``[Direction.EFFECT]`` to consider only causes or
            effects. By default, both.
        system_measure : str or measure, optional
            The measure of φₛ, in place of ``config.formalism.iit.system_phi_measure``.
            The measure of the other version of IIT 4.0 also selects that version.
        specification_measure : str or measure, optional
            The measure that determines the specified state, in place of
            ``config.formalism.iit.specification_measure``.
        parallel : bool, optional
            Whether to evaluate partitions in several processes. By default, the
            configuration decides.
        progress : bool, optional
            Whether to show a progress bar. By default, the configuration decides.

        Returns
        -------
        SystemIrreducibilityAnalysis
            φₛ (``phi``), the minimum partition, the specified state and the intrinsic
            information. ``config`` holds the settings that were used.

        Raises
        ------
        TypeError
            If an option other than ``parallel`` or ``progress`` is given under IIT 3.0.
        ValueError
            If a measure or partition scheme is unknown, or if ``system_state`` does not
            fit this system.
        ~pyphi.exceptions.StateUnreachableError
            If no previous state can lead to the system's state under the version of IIT
            that is used.
        """
        from pyphi.formalism._queries import sia

        system_measure = _resolve_measure(
            "system_measure", system_measure, resolve_system_measure
        )
        spec = _resolve_measure(
            "specification_measure", specification_measure, resolve_mechanism_measure
        )
        if (
            partition_scheme is not None
            and partition_scheme not in system_partition_types.all()
        ):
            raise ValueError(
                f"unknown partition_scheme {partition_scheme!r}; expected one "
                f"of {system_partition_types.all()}"
            )
        options = _given(
            system_state=system_state,
            partitions=partitions,
            partition_scheme=partition_scheme,
            directions=directions,
            system_measure=system_measure,
            specification_measure=spec,
            parallel=check_parallel_flag(parallel),
            progress=check_progress_flag(progress),
        )
        with self._analysis_context(
            formalism,
            system_measure=system_measure.name if system_measure is not None else None,
            specification_measure=(
                specification_measure
                if isinstance(specification_measure, str)
                else getattr(spec, "name", None)
            ),
            partition_scheme=partition_scheme,
        ):
            # A warm cache must reject the same unused options as a cold call.
            if config.formalism.iit.version == "IIT_3_0":
                reject_unknown_kwargs("sia", options)
            return maybe_disk_cached(self, "sia", options, lambda: sia(self, **options))

    def ces(
        self,
        *,
        formalism: Any = None,
        sia: Any = None,
        distinctions: Distinctions | None = None,
        allow_unverified: bool = False,
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> CauseEffectStructure:
        """Compute the cause-effect structure: the distinctions, their relations and Φ.

        Parameters
        ----------
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        sia : SystemIrreducibilityAnalysis, optional
            The result of :meth:`sia`, if you have it. By default, it is computed first.
        distinctions : Distinctions, optional
            The result of :meth:`distinctions` or :meth:`all_distinctions`, if you have
            it. By default, they are computed.
        allow_unverified : bool, optional
            Accept a ``sia`` or ``distinctions`` for which PyPhi cannot check that they
            belong to this system, such as those that you put together yourself. By
            default, they are rejected.
        scope : CESScope, optional
            The mechanisms and purviews to evaluate. By default, all of them. It cannot
            be combined with ``distinctions``.
        parallel : bool, optional
            Whether to use several processes. By default, the configuration decides.
        progress : bool, optional
            Whether to show progress bars. By default, the configuration decides.

        Returns
        -------
        CauseEffectStructure
            The structure. Its ``big_phi`` is Φ (Albantakis et al. 2023, Eq. 57).

        Raises
        ------
        ValueError
            If a result that you supply was computed for another system or with other
            settings, or if ``distinctions`` and ``scope`` are combined.
        ~pyphi.exceptions.StateUnreachableError
            If no previous state can lead to the system's state under the version of IIT
            that is used.

        Notes
        -----
        Only the distinctions that agree with the state specified by the system are part
        of the structure.

        Under IIT 3.0, the structure has no relations and no Φ in this sense.
        """
        from pyphi.formalism import FORMALISM_REGISTRY

        options = _given(
            sia=sia, distinctions=distinctions, scope=self._normalize_scope(scope)
        )

        def _compute() -> Any:
            if not allow_unverified and (
                (sia is not None and getattr(sia, "search_domain", None) != "configured")
                or any(
                    item is not None
                    and getattr(item, "system_fingerprint", None) is None
                    for item in (sia, distinctions)
                )
            ):
                self._check_precomputed(sia=sia, distinctions=distinctions)
                raise ValueError(
                    "Precomputed input has an unverified system identity or "
                    "a restricted search domain. Recompute it or pass "
                    "allow_unverified=True to use this input intentionally."
                )
            version = config.formalism.iit.version
            if version == "IIT_3_0":
                from pyphi.formalism.iit3 import ces

                return ces(self, **options)
            return FORMALISM_REGISTRY[version].build_ces(self, **options)

        with self._analysis_context(formalism, parallel=parallel, progress=progress):
            result = maybe_disk_cached(self, "ces", options, _compute)
            if getattr(result.distinctions, "resolution_method", None) == "greedy":
                result.distinctions.check_composition()
            return result

    def _normalize_scope(self, scope: Any) -> Any:
        if scope is None:
            return None

        return _normalize_scope(scope, self.substrate.unit_labels)

    def distinctions(
        self,
        *,
        formalism: Any = None,
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Distinctions:
        """Compute the distinctions of the cause-effect structure.

        A mechanism specifies a distinction if it has an irreducible cause and an
        irreducible effect. The distinction is part of the structure if both agree with
        the states that the system specifies (Albantakis et al. 2023, Eq. 48). φₛ and the
        relations are not computed.

        Parameters
        ----------
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        scope : CESScope, optional
            The mechanisms and purviews to evaluate. By default, all of them.
        parallel : bool, optional
            Whether to use several processes. By default, the configuration decides.
        progress : bool, optional
            Whether to show progress bars. By default, the configuration decides.

        Returns
        -------
        ResolvedDistinctions or UnresolvedDistinctions
            The same distinctions as in :meth:`ces`. If several states tie for the one
            that the system specifies, φₛ is needed to choose among them. In that case
            all distinctions are returned, as by :meth:`all_distinctions`.
        """
        scope = self._normalize_scope(scope)
        with self._analysis_context(formalism, parallel=parallel, progress=progress):
            if config.formalism.iit.version == "IIT_3_0":
                # Under IIT 3.0, every distinction is part of the structure.
                return ResolvedDistinctions(self.all_distinctions(scope=scope))
            from pyphi.formalism.iit4 import congruent_distinctions

            return congruent_distinctions(
                self,
                specification_measure=resolve_mechanism_measure(
                    config.formalism.iit.specification_measure
                ),
                scope=scope,
            )

    def all_distinctions(
        self,
        *,
        formalism: Any = None,
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> UnresolvedDistinctions:
        """Compute all distinctions, also those outside the cause-effect structure.

        They do not have to agree with the states that the system specifies. Those states
        are not computed, so this is also possible for systems that are too large for
        :meth:`distinctions`.

        Parameters
        ----------
        formalism, scope, parallel, progress : optional
            As for :meth:`distinctions`.

        Returns
        -------
        UnresolvedDistinctions
            The distinctions. Their number and the sum of their φ are upper bounds for
            those of the cause-effect structure. The structure can be much smaller, or
            even empty although every mechanism has a cause and an effect.
        """
        from pyphi.formalism._distinctions import compute_distinctions

        scope = self._normalize_scope(scope)
        with self._analysis_context(formalism, parallel=parallel, progress=progress):
            return compute_distinctions(self, scope=scope)

    def find_mip(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        *,
        partitions: Any = None,
        state: Any = None,
        mechanism_measure: Any = None,
        specification_measure: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
        chunksize: int | None = None,
        sequential_threshold: int | None = None,
    ) -> Any:
        """Find the minimum partition of a mechanism and a purview, and φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        partitions : Iterable of JointPartition, optional
            The partitions to evaluate. By default, all of them.
        state : StateSpecification, optional
            The state of the purview to evaluate, such as the ``specified_state`` of
            another result. By default, the state that the mechanism specifies.
        mechanism_measure : str or measure, optional
            The measure of φ. By default, the configured one.
        specification_measure : str or measure, optional
            The measure that determines the state that the mechanism specifies. By
            default, the configured one.
        parallel : bool, optional
            Whether to evaluate partitions in several processes. By default, the
            configuration decides.
        progress : bool, optional
            Whether to show a progress bar. By default, the configuration decides.
        chunksize : int, optional
            The largest number of partitions that a process gets at a time.
        sequential_threshold : int, optional
            With fewer partitions than this, one process does everything (see
            :doc:`/howto/parallel`).

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The partition that makes the least difference, and the difference φ.

        Raises
        ------
        TypeError
            If ``state`` or a measure has the wrong type.
        ValueError
            If ``direction`` is neither cause nor effect, if a measure is unknown, if a
            partition or ``state`` is one of other units, or if ``state`` or
            ``specification_measure`` is given under IIT 3.0, which has no specified
            states.
        ~pyphi.exceptions.MeasureNotCompatibleError
            If the version of IIT that is used does not define a measure.
        """
        from pyphi.formalism._queries import find_mip

        return find_mip(
            self,
            validate._coerce_direction(direction),
            mechanism,
            purview,
            partitions=partitions,
            state=state,
            mechanism_measure=_resolve_measure(
                "mechanism_measure", mechanism_measure, resolve_mechanism_measure
            ),
            specification_measure=_resolve_measure(
                "specification_measure", specification_measure, resolve_mechanism_measure
            ),
            parallel=parallel,
            progress=progress,
            chunksize=chunksize,
            sequential_threshold=sequential_threshold,
        )

    def _coerce_units(self, nodes: Any) -> tuple[int, ...]:
        """Return the sorted indices of units of the system given by index or label.

        Raises ``TypeError`` for ``None``, and ``ValueError`` for a unit that does not
        exist, is outside the system or occurs twice.
        """
        units = coerce_units(self.substrate, nodes)
        own = self.unit_indices
        if not set(own).issuperset(units):
            labels = self.substrate.unit_labels.coerce_to_labels
            outside = [unit for unit in units if unit not in own]
            raise ValueError(
                f"units {list(labels(outside))} are outside the system, whose units "
                f"are {list(labels(own))}"
            )
        return units

    def _coerce_pair(
        self, mechanism: Any, purview: Any, *states: Any
    ) -> tuple[Any, ...]:
        """Return the sorted indices of a mechanism and a purview, and their states.

        The first state is the mechanism's and the others are the purview's. They are
        put in the order of the sorted indices. ``None`` stands for a state that is not
        given.
        """
        if not states:
            return self._coerce_units(mechanism), self._coerce_units(purview)
        mechanism, state = self._coerce_with_states(mechanism, states[0])
        if len(states) == 1:
            return mechanism, self._coerce_units(purview), state
        purview, *ordered = self._coerce_with_states(purview, *states[1:])
        return mechanism, purview, state, *ordered

    def _coerce_with_states(self, nodes: Any, *states: Any) -> tuple[Any, ...]:
        """Return the sorted indices of some units, and their states in that order."""
        units = self._coerce_units(nodes)
        if all(state is None for state in states):
            return (units, *states)
        if type(nodes) is tuple and nodes == units:
            given = units
            order = None
        else:
            given = self.substrate.unit_labels._ordered_indices(nodes)
            order = sorted(range(len(given)), key=given.__getitem__)
        ordered = []
        for state in states:
            if state is None:
                ordered.append(None)
            else:
                indices = validate._coerce_state(
                    state, self.substrate.state_space, given
                )
                if order is not None:
                    indices = tuple(indices[i] for i in order)
                ordered.append(indices)
        return (units, *ordered)

    def find_mice(
        self,
        direction: Any,
        mechanism: Any,
        *,
        purviews: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
        chunksize: int | None = None,
        sequential_threshold: int | None = None,
    ) -> Any:
        """Find the cause or effect of a mechanism: the purview with the largest φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` for :meth:`mic`, or ``Direction.EFFECT`` for
            :meth:`mie`.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purviews : Sequence of Sequence of int or str, optional
            The purviews to consider, as for :meth:`mic`. By default, all of them.
        parallel : bool, optional
            Whether to evaluate purviews in several processes. By default, the
            configuration decides.
        progress : bool, optional
            Whether to show a progress bar. By default, the configuration decides.
        chunksize : int, optional
            The largest number of purviews that a process gets at a time.
        sequential_threshold : int, optional
            With fewer purviews than this, one process does everything (see
            :doc:`/howto/parallel`).

        Returns
        -------
        MaximallyIrreducibleCause or MaximallyIrreducibleEffect
            The cause or effect.
        """
        from pyphi.formalism._queries import find_mice

        return find_mice(
            self,
            validate._coerce_direction(direction),
            mechanism,
            purviews=purviews,
            parallel=parallel,
            progress=progress,
            chunksize=chunksize,
            sequential_threshold=sequential_threshold,
        )

    def mic(self, mechanism: Any, *, purviews: Any = None) -> Any:
        """Find the cause of a mechanism: the purview with the largest cause φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purviews : Sequence of Sequence of int or str, optional
            The purviews to consider. By default, all sets of the system's units. In
            either case, only :meth:`potential_purviews` are evaluated.

        Returns
        -------
        MaximallyIrreducibleCause
            The cause, with its purview, the state that the mechanism specifies, the
            minimum partition and φ.

        Raises
        ------
        ValueError
            If a unit does not exist, is outside the system or is given twice.
        """
        return self.find_mice(Direction.CAUSE, mechanism, purviews=purviews)

    def mie(self, mechanism: Any, *, purviews: Any = None) -> Any:
        """Find the effect of a mechanism: the purview with the largest effect φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purviews : Sequence of Sequence of int or str, optional
            The purviews to consider. By default, all sets of the system's units. In
            either case, only :meth:`potential_purviews` are evaluated.

        Returns
        -------
        MaximallyIrreducibleEffect
            The effect, with its purview, the state that the mechanism specifies, the
            minimum partition and φ.

        Raises
        ------
        ValueError
            If a unit does not exist, is outside the system or is given twice.
        """
        return self.find_mice(Direction.EFFECT, mechanism, purviews=purviews)

    def distinction(
        self,
        mechanism: Any,
        *,
        purviews: Any = None,
        cause_purviews: Any = None,
        effect_purviews: Any = None,
    ) -> Any:
        """Compute what a mechanism specifies: its cause and its effect.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purviews : Sequence of Sequence of int or str, optional
            The purviews to consider for the cause and for the effect. By default, all
            sets of the system's units. In either case, only :meth:`potential_purviews`
            are evaluated.
        cause_purviews, effect_purviews : Sequence of Sequence of int or str, optional
            The purviews to consider for the cause or for the effect, in place of
            ``purviews``.

        Returns
        -------
        Distinction
            The cause, the effect and φ_d, which is the smaller of their two values. If
            φ_d is 0, the mechanism does not contribute to the system's structure.
        """
        from pyphi.formalism._queries import distinction

        return distinction(
            self,
            mechanism,
            purviews=purviews,
            cause_purviews=cause_purviews,
            effect_purviews=effect_purviews,
        )

    def evaluate_partition(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        partition: Any,
        *,
        state: Any = None,
        mechanism_measure: Any = None,
        repertoire: Any = None,
        partitioned_repertoire: Any = None,
        partitioned_repertoire_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Evaluate one partition of a mechanism and a purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        partition : JointPartition
            The partition.
        state : StateSpecification, optional
            The specified state of the purview, such as the ``specified_state`` of the
            analysis that :meth:`find_mip` returns. IIT 4.0 requires it. Under IIT 3.0,
            it is only for measures that compare repertoires at one state, and can also
            be the states of the units, in the order of ``purview``.
        mechanism_measure : str or measure, optional
            The measure to use instead of the configured one.
        repertoire : numpy.ndarray, optional
            The repertoire of the mechanism over the purview, if already computed.
        partitioned_repertoire : numpy.ndarray or float, optional
            The repertoire after the partition, if already computed. Under IIT 4.0, this
            is the probability of the specified state only.
        partitioned_repertoire_kwargs : dict, optional
            Options for computing the partitioned repertoire, under IIT 3.0 only.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The analysis for this partition. Its ``phi`` is the difference that the
            partition makes.

        Raises
        ------
        TypeError
            If ``state`` is not a specified state under IIT 4.0, or an option is only
            for IIT 3.0.
        ValueError
            If ``direction`` is neither cause nor effect, if a measure is unknown, or if
            the partition or ``state`` is one of other units.
        ~pyphi.exceptions.MeasureNotCompatibleError
            If the version of IIT 4.0 that is used does not define the measure.
        """
        from pyphi.formalism import _queries

        direction = validate._coerce_direction(direction)
        if isinstance(state, (tuple, list, np.ndarray)):
            mechanism, purview, _, state = self._coerce_pair(
                mechanism, purview, None, state
            )
        else:
            mechanism, purview = self._coerce_pair(mechanism, purview)
        mechanism_measure = _resolve_measure(
            "mechanism_measure", mechanism_measure, resolve_mechanism_measure
        )
        if config.formalism.iit.version != "IIT_3_0":
            # Under IIT 3.0, any measure of two repertoires can be used here.
            _queries.check_measure(
                "mechanism_measure", mechanism_measure, "mechanism_phi_measure"
            )
            _queries.check_state(self, direction, purview, state)
        _queries.check_partition(self, mechanism, purview, partition)
        options = _given(
            state=state,
            mechanism_measure=mechanism_measure,
            repertoire=repertoire,
            partitioned_repertoire=partitioned_repertoire,
            partitioned_repertoire_kwargs=partitioned_repertoire_kwargs,
        )
        return _queries.evaluate_partition(
            self, direction, mechanism, purview, partition, **options
        )

    def potential_purviews(self, direction: Any, mechanism: Any, **kwargs: Any) -> Any:
        """Return the candidates for the purview of a mechanism's cause or effect.

        A purview is left out if its connections with the mechanism fall into separate
        groups, because φ is then zero. Without ``purviews``, one with a unit that has no
        connection with the mechanism is left out too, because φ is at least as large
        without this unit.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        **kwargs : Any
            ``purviews``: consider only these purviews. ``max_order``: consider only
            purviews of at most this many units. ``purview_indices``: consider only
            purviews of these units, given as indices or labels.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            The purviews, as unit indices, ordered by size and then by indices. Of
            purviews that ``config.formalism.iit.purview_tie_resolution`` leaves tied,
            the first in this order is used.
        """
        mechanism = self._coerce_units(mechanism)
        if kwargs.get("purviews") is not None:
            kwargs["purviews"] = unit_groups(self._coerce_units, kwargs["purviews"])
        if kwargs.get("purview_indices") is not None:
            units = coerce_units(self.substrate, kwargs["purview_indices"])
            kwargs["purview_indices"] = units
        return ra.potential_purviews(self, direction, mechanism, **kwargs)

    def indices2units(self, indices: Any) -> Any:
        """Return the units that have the given indices, with their current states.

        Parameters
        ----------
        indices : Sequence of int
            Indices of units of the system.

        Returns
        -------
        tuple of UnitState
            The units, in the same order.

        Raises
        ------
        ValueError
            If an index is not that of a unit of the system.
        """
        return ra.indices2units(self, self.unit_labels._ordered_indices(indices))

    # ---- cache surface + serialization ----

    def clear_caches(self) -> None:
        """Delete the repertoires and related results that are kept for this system."""
        cache.forget(self)
        self._tables.clear()
        for averages in self._averages.values():
            averages.clear()


def _subset(self: System) -> UnitIndices:
    """The indices of the system's units, the same as ``unit_indices``."""
    return self.unit_indices


# ``subset`` is the constructor's spelling of ``unit_indices``. Reading it
# back gives the resolved units, so ``dataclasses.replace`` and
# ``copy.replace`` keep a system's units. This replaces the InitVar default
# the dataclass leaves behind as a class attribute.
System.subset = property(_subset)  # pyright: ignore[reportAttributeAccessIssue]


_dataclass_init = System.__init__


@wraps(_dataclass_init)
def _init(self: System, *args: Any, **kwargs: Any) -> None:
    # Point a ported ``Subsystem(network, state, nodes)`` call at the
    # keyword-only ``subset`` instead of a bare argument-count error.
    # ``wraps`` keeps the dataclass signature for help(), inspect and Sphinx.
    old = [
        name
        for name in ("indices", "nodes", "node_indices", "unit_indices")
        if name in kwargs
    ]
    if len(args) > 2 or old:
        given = f"keyword argument {old[0]!r}" if old else "a third positional argument"
        raise TypeError(
            f"{type(self).__name__}() got {given}; pass the units of the "
            "candidate system as the keyword-only subset=..."
        )
    _dataclass_init(self, *args, **kwargs)


System.__init__ = _init
