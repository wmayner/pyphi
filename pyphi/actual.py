# actual.py
"""
Methods for computing actual causation of systems and mechanisms.

If you use this module, please cite the following papers:

    Albantakis L, Marshall W, Hoel E, Tononi G (2019).
    What Caused What? A quantitative Account of Actual Causation Using
    Dynamical Causal Networks.
    *Entropy*, 21 (5), pp. 459.
    `<https://doi.org/10.3390/e21050459>`_

    Mayner WGP, Marshall W, Albantakis L, Findlay G, Marchman R, Tononi G. (2018).
    PyPhi: A toolbox for integrated information theory.
    *PLOS Computational Biology* 14(7): e1006343.
    `<https://doi.org/10.1371/journal.pcbi.1006343>`_
"""

import contextlib
import logging
from collections.abc import Mapping
from dataclasses import KW_ONLY
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from . import exceptions
from . import resolve_ties
from . import utils
from . import validate
from .conf import config
from .direction import Direction
from .models import Event
from .models import NullCut
from .models import _null_ac_sia
from .models import fmt
from .models.partitions import DirectedBipartition
from .serializable import Serializable
from .substrate import Substrate
from .substrate import _coerce_state_to_indices
from .substrate import _StateIndices
from .system import System

if TYPE_CHECKING:
    from pyphi.formalism.base import ActualCausationFormalism

__all__ = [
    "Transition",
    "account",
    "causal_nexus",
    "directed_account",
    "events",
    "extrinsic_events",
    "nexus",
    "sia",
    "transitions",
    "true_ces",
    "true_events",
]

log = logging.getLogger(__name__)


# The System surface that TransitionSystem delegates to its underlying
# System. This is an explicit allow-list: ``__getattr__`` (which fires only
# on attribute-lookup misses) delegates a name iff it appears here, and
# raises AttributeError otherwise. Names handled locally (dataclass fields,
# cached properties, AC-specific methods, IIT-formalism stubs) are found by
# normal attribute resolution before ``__getattr__`` is ever consulted, so
# they do not appear here.
#
# Allow-list rather than block-list by design: a new method added to
# ``System`` does NOT silently leak through TransitionSystem. In particular
# the IIT-formalism methods (sia, ces, find_mip, ...) are deliberately
# absent — they are stubbed locally to raise NotImplementedError, and any
# future IIT method is unsupported-by-default rather than silently returning
# a meaningless result computed over the background-conditioned system.
_DELEGATED_TO_SYSTEM: frozenset[str] = frozenset(
    {
        # TPM / structural surface:
        "cause_marginal",
        "effect_marginal",
        "background_conditioning",
        "_resolved_background_conditioning",
        "proper_cause_marginal",
        "proper_effect_marginal",
        "cm",
        "proper_cm",
        "connectivity_matrix",
        "node_labels",
        "nodes",
        "_index2node",
        "proper_state",
        "size",
        "tpm_size",
        "null_distinction",
        # Repertoire algebra:
        "cause_repertoire",
        "effect_repertoire",
        "repertoire",
        "unconstrained_cause_repertoire",
        "unconstrained_effect_repertoire",
        "unconstrained_repertoire",
        "expand_cause_repertoire",
        "expand_effect_repertoire",
        "expand_repertoire",
        "forward_cause_repertoire",
        "forward_effect_repertoire",
        "forward_repertoire",
        "forward_cause_probability",
        "forward_effect_probability",
        "forward_probability",
        "unconstrained_forward_cause_repertoire",
        "unconstrained_forward_effect_repertoire",
        "unconstrained_forward_repertoire",
        "cause_info",
        "effect_info",
        "cause_effect_info",
        "intrinsic_specification",
        "potential_purviews",
        "indices2nodes",
        "cache_info",
        "clear_caches",
        "to_networkx",
        # Labeled export (ToPandasMixin on System):
        "to_pandas",
    }
)


@dataclass(frozen=True, eq=False)
class TransitionSystem(Serializable):
    """A directional view of a state transition.

    Implements :class:`pyphi.protocols.SystemPublicInterface` by holding
    an underlying :class:`pyphi.system.System` (via
    :attr:`_underlying_system`) and delegating the protocol surface
    through :meth:`__getattr__`. The underlying System is constructed
    with ``external_indices = substrate.indices - cause_indices`` (or
    ``()`` when :attr:`noise_background` is True), so substrate units
    outside the cause set are fixed in their actual state as background
    conditions (Albantakis et al. 2019, Section 3.3, "Distinct
    Background Conditions"): their inputs to the transition are clamped
    at the observed before-state in both directions, matching the
    paper's causal model in which the background U is set to u
    throughout the transition. With :attr:`noise_background` the
    background inputs are instead marginalized uniformly.

    The mechanism-evaluation ``state`` is direction-aware:
    ``after_state`` for the CAUSE direction (Bayesian-inverting from the
    observed effect) and ``before_state`` for the EFFECT direction
    (forward conditioning on the observed cause). Two
    :class:`TransitionSystem` instances live inside each
    :class:`Transition`, one per direction.

    The underlying System is pinned to ``background_conditioning =
    "CONDITION_CURRENT_STATE"`` with ``background_state = before_state``,
    so the background units are held at their before-state values in both
    directions. Actual causation has one background rule, which is not
    configurable and is independent of the IIT-formalism
    ``background_conditioning`` option, so the pin keeps AC results
    identical regardless of that option's value.

    The shared System surface delegated to the underlying System is the
    explicit allow-list :data:`_DELEGATED_TO_SYSTEM`; everything else is
    handled locally or unsupported.
    """

    substrate: Substrate
    before_state: tuple[int, ...]
    after_state: tuple[int, ...]
    cause_indices: tuple[int, ...]
    effect_indices: tuple[int, ...]
    direction: Direction
    # ``None`` is replaced by the null cut in ``__post_init__``.
    partition: DirectedBipartition = field(default=None)  # pyright: ignore[reportAssignmentType]
    noise_background: bool = False

    def __post_init__(self) -> None:
        validate.state_length(self.before_state, self.substrate.size)
        validate.state_length(self.after_state, self.substrate.size)
        alphabet_sizes = self.substrate.factored_tpm.alphabet_sizes
        validate.node_states(self.before_state, alphabet_sizes)
        validate.node_states(self.after_state, alphabet_sizes)
        # A directional view takes positional states, including when decoded.
        # System interprets an untagged tuple as labels.
        object.__setattr__(self, "before_state", _StateIndices(self.before_state))
        object.__setattr__(self, "after_state", _StateIndices(self.after_state))
        coerce = self.substrate.node_labels.coerce_to_indices
        object.__setattr__(self, "cause_indices", coerce(self.cause_indices))
        object.__setattr__(self, "effect_indices", coerce(self.effect_indices))
        if self.partition is None:
            object.__setattr__(
                self, "partition", NullCut(self.node_indices, self.substrate.node_labels)
            )
        # The paper (Albantakis et al. 2019, Section 2.4) imposes only the
        # Realization axiom on a transition: p_u(after | before) > 0 over
        # the full system TPM. Subsystem forward-reachability on the
        # causally marginalized TPM (Eq. 2-4) has no paper basis — the
        # marginalized TPM is a tool for computing repertoires, not a
        # dynamical TPM with reachability semantics.

    @cached_property
    def node_indices(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.cause_indices) | set(self.effect_indices)))

    @property
    def subset(self) -> tuple[int, ...]:
        """The units of the system: the same as :attr:`node_indices`."""
        return self.node_indices

    @cached_property
    def state(self) -> tuple[int, ...]:
        return (
            self.after_state if self.direction == Direction.CAUSE else self.before_state
        )

    @cached_property
    def external_indices(self) -> tuple[int, ...]:
        if self.noise_background:
            return ()
        all_indices = set(self.substrate.node_indices)
        return tuple(sorted(all_indices - set(self.cause_indices)))

    @cached_property
    def background_state(self) -> tuple[int, ...]:
        """External units are conditioned at the observed before-state."""
        return self.before_state

    @cached_property
    def node_labels(self) -> Any:
        return self.substrate.node_labels

    @cached_property
    def proper_state(self) -> Any:
        return utils.state_of(self.node_indices, self.state)

    @cached_property
    def _underlying_system(self) -> Any:
        external = (
            ()
            if self.noise_background
            else tuple(
                sorted(set(self.substrate.node_indices) - set(self.cause_indices))
            )
        )
        with config.override(validate_system_states=False):
            return System(
                substrate=self.substrate,
                state=self.state,
                subset=self.node_indices,
                partition=self.partition,
                external_indices=external,
                background_conditioning="CONDITION_CURRENT_STATE",
                background_state=self.before_state,
            )

    @cached_property
    def partition_indices(self) -> tuple[int, ...]:
        return self.node_indices

    @cached_property
    def partition_node_labels(self) -> Any:
        return self.node_labels

    @cached_property
    def is_partitioned(self) -> bool:
        return not isinstance(self.partition, NullCut)

    @cached_property
    def partitioned_mechanisms(self) -> Any:
        return list(self.partition.all_cut_mechanisms())

    def apply_partition(self, partition: DirectedBipartition) -> "TransitionSystem":
        """Return a copy of this view with ``partition`` applied.

        Parameters
        ----------
        partition : DirectedBipartition
            The partition to apply.

        Returns
        -------
        TransitionSystem
            A new view, equal to this one except for its partition.
        """
        return replace(self, partition=partition)

    def partitioned_repertoire(
        self,
        direction: Direction,
        partition: Any,
        *,
        partitioned_repertoire_scheme: Any,
        **kw: Any,
    ) -> Any:
        """Compute the partitioned repertoire under the actual-causation scheme.

        The partitioned repertoire is the product of the per-part
        repertoires (Albantakis et al. 2019, Eq. 8 for the effect
        direction and Eq. 10 for the cause direction), dispatched through
        the ``partitioned_repertoire_scheme`` registry. This differs from
        :meth:`pyphi.system.System.partitioned_repertoire`, which applies a
        mechanism distance measure for IIT.
        """
        return partitioned_repertoire_scheme(self, direction, partition, **kw)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TransitionSystem):
            return NotImplemented
        return (
            self.substrate == other.substrate
            and self.before_state == other.before_state
            and self.after_state == other.after_state
            and self.cause_indices == other.cause_indices
            and self.effect_indices == other.effect_indices
            and self.direction == other.direction
            and self.partition == other.partition
            and self.noise_background == other.noise_background
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.substrate,
                self.before_state,
                self.after_state,
                self.cause_indices,
                self.effect_indices,
                self.direction,
                self.partition,
                self.noise_background,
            )
        )

    def __len__(self) -> int:
        return len(self.node_indices)

    def __str__(self) -> str:
        labels = self.node_labels.coerce_to_labels(self.node_indices)
        joined = ", ".join(str(label) for label in labels)
        return f"TransitionSystem({self.direction}, {joined})"

    def __getattr__(self, name: str) -> Any:
        """Delegate the shared System surface to the underlying System.

        Fires only on attribute-lookup misses. Delegates a name iff it is in
        the explicit :data:`_DELEGATED_TO_SYSTEM` allow-list; otherwise
        raises AttributeError. This keeps unsupported and future System
        methods (notably the IIT-formalism methods) from silently leaking
        through.
        """
        if name in _DELEGATED_TO_SYSTEM:
            return getattr(self._underlying_system, name)
        from pyphi.system import _RENAMED_ATTRIBUTES

        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        new = _RENAMED_ATTRIBUTES.get(name)
        if new is not None and hasattr(self, new):
            message += f". PyPhi 2.0 renamed it `{new}`"
        raise AttributeError(message)

    def sia(self, **kw: Any) -> Any:
        raise NotImplementedError(
            "TransitionSystem does not support IIT formalism dispatch. "
            "Use pyphi.actual.sia(transition) for actual-causation analysis."
        )

    def ces(self, **kw: Any) -> Any:
        raise NotImplementedError(
            "TransitionSystem does not support IIT ces. "
            "Use pyphi.actual.account(transition, direction) instead."
        )

    def distinctions(self, **kw: Any) -> Any:
        raise NotImplementedError(
            "TransitionSystem does not support IIT distinctions. "
            "Use pyphi.actual.account(transition, direction) instead."
        )

    def find_mip(
        self, direction: Direction, mechanism: Any, purview: Any, **kw: Any
    ) -> Any:
        raise NotImplementedError(
            "TransitionSystem does not expose IIT mechanism MIP search. "
            "Use Transition.find_mip(direction, mechanism, purview) instead."
        )

    def cause_mip(self, mechanism: Any, purview: Any, **kw: Any) -> Any:
        raise NotImplementedError("Use Transition.find_mip instead.")

    def effect_mip(self, mechanism: Any, purview: Any, **kw: Any) -> Any:
        raise NotImplementedError("Use Transition.find_mip instead.")

    def phi_cause_mip(self, mechanism: Any, purview: Any, **kw: Any) -> float:
        raise NotImplementedError("Use Transition.find_mip instead.")

    def phi_effect_mip(self, mechanism: Any, purview: Any, **kw: Any) -> float:
        raise NotImplementedError("Use Transition.find_mip instead.")

    def phi(self, mechanism: Any, purview: Any, **kw: Any) -> float:
        raise NotImplementedError("AC has no IIT-style phi. See pyphi.actual.")

    def find_mice(self, direction: Direction, mechanism: Any, **kw: Any) -> Any:
        raise NotImplementedError(
            "Use Transition.find_causal_link(direction, mechanism) instead."
        )

    def mic(self, mechanism: Any, **kw: Any) -> Any:
        raise NotImplementedError("Use Transition.find_actual_cause instead.")

    def mie(self, mechanism: Any, **kw: Any) -> Any:
        raise NotImplementedError("Use Transition.find_actual_effect instead.")

    def phi_max(self, mechanism: Any) -> float:
        raise NotImplementedError("AC has no IIT-style phi_max.")

    def distinction(self, mechanism: Any) -> Any:
        raise NotImplementedError("AC has no IIT distinctions.")

    def all_distinctions(self, **kw: Any) -> Any:
        raise NotImplementedError("AC has no IIT distinctions.")

    def evaluate_partition(
        self,
        direction: Direction,
        mechanism: Any,
        purview: Any,
        partition: Any,
        **kw: Any,
    ) -> Any:
        raise NotImplementedError("Use Transition.find_mip / Transition.repertoire.")

    @classmethod
    def from_indices(cls, *args: Any, **kw: Any) -> Any:
        raise NotImplementedError(
            "TransitionSystem is constructed from before_state and after_state."
        )

    def inactivate(self, *args: Any, **kw: Any) -> Any:
        raise NotImplementedError(
            "Inactivate the underlying Substrate before constructing a Transition."
        )

    def plot(self, *args: Any, **kw: Any) -> Any:
        raise NotImplementedError(
            "TransitionSystem has no IIT SIA repertoire plot; use Transition methods."
        )


@dataclass(frozen=True, eq=False)
class Transition(Serializable):
    """A state transition over a substrate, holding two TransitionSystem views.

    Implements the actual-causation framework of Albantakis, Marshall, Hoel,
    and Tononi (2019). The cause and effect analyses live in
    :class:`TransitionSystem` instances accessed via :attr:`cause_system` and
    :attr:`effect_system`, keyed by :class:`~pyphi.direction.Direction` in
    :attr:`system`.

    Parameters
    ----------
    substrate : Substrate
        The substrate the transition is defined over.
    before_state : tuple[int]
        The state of the substrate at time t-1.
    after_state : tuple[int]
        The state of the substrate at time t.
    cause_indices : tuple[int] or tuple[str]
        Indices (or labels) of nodes in the cause system.
    effect_indices : tuple[int] or tuple[str]
        Indices (or labels) of nodes in the effect system.
    partition : DirectedBipartition, optional
        The partition applied to this transition. Defaults to a
        :class:`NullCut` over the union of cause and effect indices.
    noise_background : bool, optional
        If ``True``, background conditions are noised instead of frozen.

    Raises
    ------
    TransitionUnreachableError
        If the effect occurrence has zero probability given the before
        state, violating the Realization principle of Albantakis et al.
        (2019), Section 2.4: p(v_t | v_{t−1}) > 0. The check applies the transition's
        own background semantics (frozen, or noised when
        ``noise_background`` is ``True``) and runs only for unpartitioned
        construction; a transition built with an explicit ``partition`` is
        a derived copy of an already-validated transition.
    """

    substrate: Substrate
    before_state: tuple[int, ...]
    after_state: tuple[int, ...]
    cause_indices: tuple[int, ...]
    effect_indices: tuple[int, ...]
    _: KW_ONLY
    # ``None`` is replaced by the null cut in ``__post_init__``.
    partition: DirectedBipartition = field(default=None)  # pyright: ignore[reportAssignmentType]
    noise_background: bool = False

    def __post_init__(self) -> None:
        unpartitioned = self.partition is None
        before = _coerce_state_to_indices(self.before_state, self.substrate.state_space)
        after = _coerce_state_to_indices(self.after_state, self.substrate.state_space)
        object.__setattr__(self, "before_state", before)
        object.__setattr__(self, "after_state", after)
        coerce = self.substrate.node_labels.coerce_to_indices
        object.__setattr__(self, "cause_indices", coerce(self.cause_indices))
        object.__setattr__(self, "effect_indices", coerce(self.effect_indices))
        if unpartitioned:
            object.__setattr__(
                self, "partition", NullCut(self.node_indices, self.substrate.node_labels)
            )
            if self.effect_indices and (
                self.probability(
                    Direction.EFFECT, self.cause_indices, self.effect_indices
                )
                <= 0.0
            ):
                raise exceptions.TransitionUnreachableError(
                    self.before_state, self.after_state
                )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Transition):
            return NotImplemented
        return (
            self.substrate == other.substrate
            and self.before_state == other.before_state
            and self.after_state == other.after_state
            and self.cause_indices == other.cause_indices
            and self.effect_indices == other.effect_indices
            and self.partition == other.partition
            and self.noise_background == other.noise_background
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.substrate,
                self.before_state,
                self.after_state,
                self.cause_indices,
                self.effect_indices,
                self.partition,
                self.noise_background,
            )
        )

    def __len__(self) -> int:
        return len(self.node_indices)

    @property
    def size(self) -> int:
        """int: Number of units in this transition."""
        return len(self.node_indices)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __repr__(self) -> str:
        return fmt.fmt_transition(self)

    def __str__(self) -> str:
        return repr(self)

    @cached_property
    def node_indices(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.cause_indices) | set(self.effect_indices)))

    @property
    def node_labels(self) -> Any:
        return self.substrate.node_labels

    @cached_property
    def cause_system(self) -> "TransitionSystem":
        return TransitionSystem(
            substrate=self.substrate,
            before_state=self.before_state,
            after_state=self.after_state,
            cause_indices=self.cause_indices,
            effect_indices=self.effect_indices,
            direction=Direction.CAUSE,
            partition=self.partition,
            noise_background=self.noise_background,
        )

    @cached_property
    def effect_system(self) -> "TransitionSystem":
        return TransitionSystem(
            substrate=self.substrate,
            before_state=self.before_state,
            after_state=self.after_state,
            cause_indices=self.cause_indices,
            effect_indices=self.effect_indices,
            direction=Direction.EFFECT,
            partition=self.partition,
            noise_background=self.noise_background,
        )

    @cached_property
    def system(self) -> Mapping[Direction, "TransitionSystem"]:
        return MappingProxyType(
            {
                Direction.CAUSE: self.cause_system,
                Direction.EFFECT: self.effect_system,
            }
        )

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name == "apply_cut":
            message += ". PyPhi 2.0 renamed it `apply_partition`"
        raise AttributeError(message)

    def apply_partition(self, partition: DirectedBipartition) -> "Transition":
        """Return a copy of this transition with ``partition`` applied.

        Parameters
        ----------
        partition : DirectedBipartition
            The partition to apply; its severed connections are removed from
            both the cause and the effect system.

        Returns
        -------
        Transition
            A new transition, equal to this one except for its partition.
        """
        return replace(self, partition=partition)

    def cause_repertoire(self, mechanism, purview):
        """Return the cause repertoire."""
        return self.repertoire(Direction.CAUSE, mechanism, purview)

    def effect_repertoire(self, mechanism, purview):
        """Return the effect repertoire."""
        return self.repertoire(Direction.EFFECT, mechanism, purview)

    def unconstrained_cause_repertoire(self, purview):
        """Return the unconstrained cause repertoire of the occurrence."""
        return self.cause_repertoire((), purview)

    def unconstrained_effect_repertoire(self, purview):
        """Return the unconstrained effect repertoire of the occurrence."""
        return self.effect_repertoire((), purview)

    def repertoire(self, direction, mechanism, purview):
        """Return the cause or effect repertoire for the given direction.

        Parameters
        ----------
        direction : Direction
            The temporal direction, selecting the cause or effect
            repertoire.
        mechanism : tuple[int]
            The mechanism to condition on.
        purview : tuple[int]
            The purview to compute the repertoire over.

        Raises
        ------
        ValueError
            If ``purview`` is not a subset of the purview indices, or
            ``mechanism`` is not a subset of the mechanism indices, for the
            given direction.
        """
        if type(mechanism) is not tuple:
            mechanism = self._coerce_units(mechanism)
        else:
            for _n in mechanism:
                if type(_n) is not int:
                    mechanism = self._coerce_units(mechanism)
                    break
        if type(purview) is not tuple:
            purview = self._coerce_units(purview)
        else:
            for _n in purview:
                if type(_n) is not int:
                    purview = self._coerce_units(purview)
                    break
        system = self.system[direction]
        node_labels = system.node_labels

        if not set(purview).issubset(self.purview_indices(direction)):
            raise ValueError(
                f"{fmt.fmt_mechanism(purview, node_labels)} is not a "
                f"{direction} purview in {self}"
            )

        if not set(mechanism).issubset(self.mechanism_indices(direction)):
            raise ValueError(
                f"{fmt.fmt_mechanism(mechanism, node_labels)} is not a "
                f"{direction} mechanism in {self}"
            )

        return system.repertoire(direction, mechanism, purview)

    def state_probability(
        self,
        direction,
        repertoire,
        purview,
    ):
        """Compute the probability of the purview in its current state given
        the repertoire.

        Collapses the dimensions of the repertoire that correspond to the
        purview nodes onto their state. All other dimensions are already
        singleton and thus receive 0 as the conditioning index.

        Parameters
        ----------
        direction : Direction
            The temporal direction (CAUSE or EFFECT).
        repertoire : numpy.ndarray
            The repertoire array to index into.
        purview : tuple[int | str]
            The purview nodes, as indices or labels.

        Returns
        -------
        float
            A single probability.
        """
        purview = self._coerce_units(purview)
        purview_state = self.purview_state(direction)
        system = self.system[direction]

        # Determine which nodes the repertoire dimensions correspond to.
        # If repertoire.ndim equals substrate size, dimensions are for all
        # substrate nodes. If repertoire.ndim equals system size, dimensions
        # are for system nodes.
        if repertoire.ndim == system.substrate.size:
            node_indices = system.substrate.node_indices
        else:
            node_indices = system.node_indices

        index = tuple(
            purview_state[node] if node in purview else 0 for node in node_indices
        )
        return repertoire[index]

    def probability(self, direction, mechanism, purview):
        """Probability that the purview is in its current state given the
        state of the mechanism.
        """
        if type(purview) is not tuple:
            purview = self._coerce_units(purview)
        repertoire = self.repertoire(direction, mechanism, purview)

        return self.state_probability(direction, repertoire, purview)

    def unconstrained_probability(self, direction, purview):
        """Unconstrained probability of the purview."""
        return self.probability(direction, (), purview)

    def purview_state(self, direction):
        """The state of the purview when we are computing coefficients in
        ``direction``.

        For example, if we are computing the cause coefficient of a mechanism
        in ``after_state``, the direction is ``CAUSE`` and the
        ``purview_state`` is ``before_state``.
        """
        return {Direction.CAUSE: self.before_state, Direction.EFFECT: self.after_state}[
            direction
        ]

    def mechanism_state(self, direction):
        """The state of the mechanism when computing coefficients in
        ``direction``.
        """
        return self.system[direction].state

    def mechanism_indices(self, direction):
        """The indices of nodes in the mechanism system."""
        return {
            Direction.CAUSE: self.effect_indices,
            Direction.EFFECT: self.cause_indices,
        }[direction]

    def purview_indices(self, direction):
        """The indices of nodes in the purview system."""
        return {
            Direction.CAUSE: self.cause_indices,
            Direction.EFFECT: self.effect_indices,
        }[direction]

    def _ratio(self, direction, mechanism, purview):
        # Use the pointwise mutual information
        from pyphi.formalism.actual_causation.compute import probability_distance

        if type(mechanism) is not tuple:
            mechanism = self._coerce_units(mechanism)
        if type(purview) is not tuple:
            purview = self._coerce_units(purview)
        return probability_distance(
            self.probability(direction, mechanism, purview),
            self.unconstrained_probability(direction, purview),
            measure="PMI",
        )

    def cause_ratio(self, mechanism, purview):
        """The cause ratio of the ``purview`` given ``mechanism``.

        Always evaluated with PMI (pointwise mutual information), per
        the 2019 Albantakis et al. formalism, independent of
        ``config.formalism.actual_causation.alpha_measure``.
        """
        return self._ratio(Direction.CAUSE, mechanism, purview)

    def effect_ratio(self, mechanism, purview):
        """The effect ratio of the ``purview`` given ``mechanism``.

        Always evaluated with PMI (pointwise mutual information), per
        the 2019 Albantakis et al. formalism, independent of
        ``config.formalism.actual_causation.alpha_measure``.
        """
        return self._ratio(Direction.EFFECT, mechanism, purview)

    def partitioned_repertoire(
        self,
        direction,
        partition,
        *,
        partitioned_repertoire_scheme=None,
    ):
        """Compute the repertoire over the partition in the given direction."""
        if partitioned_repertoire_scheme is None:
            from pyphi.formalism.actual_causation.compute import (
                partitioned_repertoire_schemes,
            )

            partitioned_repertoire_scheme = partitioned_repertoire_schemes[
                config.formalism.actual_causation.partitioned_repertoire_scheme
            ]
        return self.system[direction].partitioned_repertoire(
            direction,
            partition,
            partitioned_repertoire_scheme=partitioned_repertoire_scheme,
        )

    def partitioned_probability(
        self,
        direction,
        partition,
        *,
        partitioned_repertoire_scheme=None,
    ):
        """Compute the probability of the mechanism over the purview in
        the partition.
        """
        repertoire = self.partitioned_repertoire(
            direction,
            partition,
            partitioned_repertoire_scheme=partitioned_repertoire_scheme,
        )
        return self.state_probability(direction, repertoire, partition.purview)

    def _coerce_units(self, nodes):
        """Sorted node indices for ``nodes``, given as indices or labels."""
        if nodes is None:
            raise TypeError(
                "expected a sequence of node indices or labels, such as (0, 1) "
                "or ('A', 'B'); got None"
            )
        if type(nodes) is tuple:
            prev = -1
            size = self.substrate.size
            for n in nodes:
                if type(n) is not int or n <= prev or n >= size:
                    break
                prev = n
            else:
                return nodes
        return self.substrate.node_labels.coerce_to_indices(nodes)

    # MIP methods
    # =========================================================================

    # TODO: alias to `irreducible_cause/effect ratio?
    def find_mip(self, direction, mechanism, purview, *, allow_neg=False):
        """Find the ratio minimum information partition for a mechanism
        over a purview.

        Dispatches through the active actual-causation formalism
        (``config.formalism.actual_causation.version``).
        """
        coerce = self._coerce_units
        return _active_ac_formalism().evaluate_mechanism(
            self, direction, coerce(mechanism), coerce(purview), allow_neg=allow_neg
        )

    # Phi_max methods
    # =========================================================================

    def potential_purviews(self, direction, mechanism, purviews=None):
        """Return all purviews that could belong to the maximally irreducible
        cause (:class:`~pyphi.models.mice.MaximallyIrreducibleCause`) or
        effect (:class:`~pyphi.models.mice.MaximallyIrreducibleEffect`).

        Filters out trivially reducible purviews.

        Parameters
        ----------
        direction : Direction
            Either :const:`~pyphi.direction.Direction.CAUSE` or
            :const:`~pyphi.direction.Direction.EFFECT`.
        mechanism : tuple[int]
            The mechanism of interest.
        purviews : tuple[int], optional
            Subset of purviews to restrict the search to.
        """
        system = self.system[direction]
        return [
            purview
            for purview in system.potential_purviews(
                direction, mechanism, purviews=purviews
            )
            if set(purview).issubset(self.purview_indices(direction))
        ]

    def find_causal_link(self, direction, mechanism, purviews=None, *, allow_neg=False):
        """Return the maximally irreducible cause or effect ratio for a
        mechanism.

        Dispatches through the active actual-causation formalism
        (``config.formalism.actual_causation.version``).
        """
        coerce = self._coerce_units
        if purviews is not None:
            purviews = [coerce(purview) for purview in purviews]
        return _active_ac_formalism().evaluate_causal_link(
            self, direction, coerce(mechanism), purviews=purviews, allow_neg=allow_neg
        )

    def find_actual_cause(self, mechanism, purviews=None, *, allow_neg=False):
        """Return the actual cause of a mechanism."""
        return self.find_causal_link(
            Direction.CAUSE, mechanism, purviews, allow_neg=allow_neg
        )

    def find_actual_effect(self, mechanism, purviews=None, *, allow_neg=False):
        """Return the actual effect of a mechanism."""
        return self.find_causal_link(
            Direction.EFFECT, mechanism, purviews, allow_neg=allow_neg
        )

    def find_mice(self, *args, **kwargs):
        """Alias for :meth:`find_causal_link`."""
        return self.find_causal_link(*args, **kwargs)


# =============================================================================
# Accounts
# =============================================================================


def _active_ac_formalism() -> "ActualCausationFormalism":
    """Return the actual-causation formalism selected by config.

    Looks up ``ACTUAL_CAUSATION_FORMALISM_REGISTRY`` by
    ``config.formalism.actual_causation.version``. Imported lazily inside
    the function body to avoid an import cycle (mirroring
    :mod:`pyphi.formalism.queries`).
    """
    from pyphi.conf import config
    from pyphi.formalism.base import ACTUAL_CAUSATION_FORMALISM_REGISTRY

    return ACTUAL_CAUSATION_FORMALISM_REGISTRY[config.formalism.actual_causation.version]


def directed_account(
    transition,
    direction,
    *,
    mechanisms=None,
    purviews=None,
    allow_neg=False,
    parallel=None,
    progress=None,
):
    """Return every causal link of the specified direction.

    Dispatches through the active actual-causation formalism
    (``config.formalism.actual_causation.version``). Takes the options of
    :func:`account`. Passing ``Direction.BIDIRECTIONAL`` returns an
    :class:`~pyphi.models.Account`.
    """
    return _active_ac_formalism().evaluate_account(
        transition,
        direction,
        mechanisms=mechanisms,
        purviews=purviews,
        allow_neg=allow_neg,
        **_run_options(parallel, progress),
    )


def account(
    transition,
    direction=Direction.BIDIRECTIONAL,
    *,
    mechanisms=None,
    purviews=None,
    allow_neg=False,
    parallel=None,
    progress=None,
):
    """Return the set of all causal links for a :class:`Transition`.

    Dispatches through the active actual-causation formalism
    (``config.formalism.actual_causation.version``).

    Parameters
    ----------
    transition : Transition
        The transition to account for.
    direction : Direction, optional
        Cause, effect, or both (the default).
    mechanisms : iterable, optional
        The mechanisms to consider, given by index or label. ``None``
        considers every mechanism.
    purviews : iterable, optional
        The purviews to consider, given by index or label. ``None``
        considers every purview.
    allow_neg : bool, optional
        Include negative α in the purview search and retain nonzero links.
        Each partition search minimizes signed α and each purview search
        maximizes it. With PMI, comparing a zero probability to a positive
        one yields −∞, and the reverse comparison yields +∞.
    parallel : bool or None, optional
        Whether to evaluate the mechanisms in parallel. ``None`` defers to
        ``config.infrastructure.parallel``.
    progress : bool or None, optional
        Whether to show a progress bar. ``None`` defers to
        ``config.infrastructure.progress_bars``.

    Returns
    -------
    Account or DirectedAccount
        An :class:`~pyphi.models.Account` for a bidirectional call, or a
        :class:`~pyphi.models.DirectedAccount`.
    """
    return _active_ac_formalism().evaluate_account(
        transition,
        direction,
        mechanisms=mechanisms,
        purviews=purviews,
        allow_neg=allow_neg,
        **_run_options(parallel, progress),
    )


def _run_options(parallel, progress):
    """The ``parallel`` and ``progress`` options that were given."""
    return {
        name: value
        for name, value in (("parallel", parallel), ("progress", progress))
        if value is not None
    }


def sia(transition, direction=Direction.BIDIRECTIONAL, *, parallel=None, progress=None):
    """Return the minimal information partition of a transition in a specific
    direction.

    Dispatches through the active actual-causation formalism
    (``config.formalism.actual_causation.version``).

    Parameters
    ----------
    transition : Transition
        The transition to analyze.
    direction : Direction, optional
        Cause, effect, or both (the default).
    parallel : bool or None, optional
        Whether to evaluate the partitions in parallel. ``None`` defers to
        ``config.infrastructure.parallel``.
    progress : bool or None, optional
        Whether to show a progress bar. ``None`` defers to
        ``config.infrastructure.progress_bars``.

    Returns
    -------
    AcSystemIrreducibilityAnalysis
        The analysis of the transition.
    """
    return _active_ac_formalism().evaluate_system(
        transition, direction, **_run_options(parallel, progress)
    )


# =============================================================================
# Complexes
# =============================================================================


def transitions(substrate, before_state, after_state):
    """Return a generator over all realizable transitions of a substrate.

    Candidate cause sets are subsets of the units with outputs; candidate
    effect sets are subsets of the units with inputs. The observed state
    pair is validated eagerly: calling this function on an impossible
    pair raises immediately, before any iteration.

    Raises
    ------
    TransitionUnreachableError
        If ``p(after_state | before_state) = 0`` under the substrate
        dynamics (Albantakis et al. 2019, Realization).
    """
    before_state = _coerce_state_to_indices(before_state, substrate.state_space)
    after_state = _coerce_state_to_indices(after_state, substrate.state_space)
    validate.transition_states(substrate, before_state, after_state)

    def _generate():
        # Units without inputs are reducible effects; units without
        # outputs are reducible causes.
        possible_causes = np.where(np.sum(substrate.cm, 1) > 0)[0]
        possible_effects = np.where(np.sum(substrate.cm, 0) > 0)[0]
        for cause_subset in utils.powerset(possible_causes, nonempty=True):
            for effect_subset in utils.powerset(possible_effects, nonempty=True):
                # Safety net: with a validated pair and frozen background,
                # every candidate's effect occurrence has positive
                # probability, but construction may still raise for other
                # reachability reasons.
                with contextlib.suppress(exceptions.StateUnreachableError):
                    yield Transition(
                        substrate, before_state, after_state, cause_subset, effect_subset
                    )

    return _generate()


def nexus(substrate, before_state, after_state, direction=Direction.BIDIRECTIONAL):
    """Return a tuple of all irreducible nexus of the substrate.

    Raises
    ------
    TransitionUnreachableError
        If the observed state pair is impossible under the substrate
        dynamics.
    """
    validate.is_substrate(substrate)

    sias = (
        sia(transition, direction)
        for transition in transitions(substrate, before_state, after_state)
    )
    return tuple(sorted(filter(None, sias), reverse=True))


def causal_nexus(
    substrate, before_state, after_state, direction=Direction.BIDIRECTIONAL
):
    """Return the causal nexus of the substrate.

    Raises
    ------
    TransitionUnreachableError
        If the observed state pair is impossible under the substrate
        dynamics.
    """
    log.info("Calculating causal nexus...")
    result = nexus(substrate, before_state, after_state, direction)
    if result:
        context = resolve_ties.ResolutionContext(max_escalation_level="Determinism")
        outcome = resolve_ties.resolve_ac_nexus_tie(result, context=context)
        winner = outcome.resolved
        assert winner is not None, "causal-nexus cascade returned no winner"
        # Record only the α-cluster around the winning maximum; the cascade's
        # tied_set carries every candidate entering the resolving level.
        alphas = [s.alpha for s in result]
        alpha_ties = resolve_ties._tied_with_extremum(result, alphas, max(alphas))
        if len(alpha_ties) > 1:
            winner.set_ties(alpha_ties)
        result = winner
    else:
        null_transition = Transition(substrate, before_state, after_state, (), ())
        result = _null_ac_sia(null_transition, direction)

    log.info("Finished calculating causal nexus.")
    log.debug("RESULT: \n%s", result)
    return result


# =============================================================================
# True Causes
# =============================================================================


def _actual_causes(substrate, previous_state, current_state, nodes, mechanisms=None):
    log.info("Calculating true causes ...")
    transition = Transition(substrate, previous_state, current_state, nodes, nodes)

    return directed_account(transition, Direction.CAUSE, mechanisms=mechanisms)


def _actual_effects(substrate, current_state, next_state, nodes, mechanisms=None):
    log.info("Calculating true effects ...")
    transition = Transition(substrate, current_state, next_state, nodes, nodes)

    return directed_account(transition, Direction.EFFECT, mechanisms=mechanisms)


def events(
    substrate,
    previous_state,
    current_state,
    next_state,
    *,
    subset=None,
    mechanisms=None,
):
    """Find all events (mechanisms with actual causes and actual effects).

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    previous_state, current_state, next_state : tuple[int]
        The states of the substrate at ``t - 1``, ``t`` and ``t + 1``.
    subset : optional
        The units, by index or label, whose transitions are analyzed.
        ``None`` uses the whole substrate.
    mechanisms : iterable, optional
        The mechanisms to consider. ``None`` considers every mechanism over
        ``subset``.

    Returns
    -------
    tuple[Event]
        The events, ordered by mechanism.

    Raises
    ------
    TransitionUnreachableError
        If either observed pair of the state triplet
        (``previous_state`` → ``current_state`` or ``current_state`` →
        ``next_state``) is impossible under the substrate dynamics.
    """
    nodes = substrate.node_indices if subset is None else subset
    previous_state = _coerce_state_to_indices(previous_state, substrate.state_space)
    current_state = _coerce_state_to_indices(current_state, substrate.state_space)
    next_state = _coerce_state_to_indices(next_state, substrate.state_space)
    validate.transition_states(substrate, previous_state, current_state)
    validate.transition_states(substrate, current_state, next_state)
    actual_causes = _actual_causes(
        substrate, previous_state, current_state, nodes, mechanisms
    )
    actual_effects = _actual_effects(
        substrate, current_state, next_state, nodes, mechanisms
    )
    actual_mechanisms = {c.mechanism for c in actual_causes} & {
        c.mechanism for c in actual_effects
    }

    if not actual_mechanisms:
        return ()

    def index(actual_causes_or_effects):
        """Filter out unidirectional occurrences and return a dictionary keyed
        by the mechanism of the cause or effect.
        """
        return {
            o.mechanism: o
            for o in actual_causes_or_effects
            if o.mechanism in actual_mechanisms
        }

    actual_causes = index(actual_causes)
    actual_effects = index(actual_effects)

    return tuple(
        Event(actual_causes[m], actual_effects[m]) for m in sorted(actual_mechanisms)
    )


# TODO: do we need this? it's just a re-structuring of the `events` results
# TODO: rename to `actual_ces`?
def true_ces(system, previous_state, next_state):
    """Set of all sets of elements that have true causes and true effects.

    .. note::
        Since the true :class:`~pyphi.models.distinctions.Distinctions` is
        always about the full system, the background conditions don't
        matter and the system should be conditioned on the current state.
    """
    substrate = system.substrate
    nodes = system.node_indices
    state = system.state

    _events = events(substrate, previous_state, state, next_state, subset=nodes)

    if not _events:
        log.info("Finished calculating, no echo events.")
        return None

    result = tuple(
        [event.actual_cause for event in _events]
        + [event.actual_effect for event in _events]
    )
    log.info("Finished calculating true events.")
    log.debug("RESULT: \n%s", result)

    return result


def _complex_units(substrate, current_state, subset, maximal_complex):
    """The units of the maximal complex: given directly, or found."""
    if subset is not None and maximal_complex is not None:
        raise ValueError("give at most one of subset and maximal_complex")
    if subset is not None:
        return substrate.node_labels.coerce_to_indices(subset)
    if maximal_complex is None:
        maximal_complex = substrate.maximal_complex(current_state)
    return maximal_complex.node_indices


def true_events(
    substrate,
    previous_state,
    current_state,
    next_state,
    *,
    subset=None,
    maximal_complex=None,
):
    """Return all mechanisms that have true causes and true effects within the
    complex.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    previous_state : tuple[int]
        The state of the substrate at ``t - 1``.
    current_state : tuple[int]
        The state of the substrate at ``t``.
    next_state : tuple[int]
        The state of the substrate at ``t + 1``.
    subset : optional
        The units of the maximal complex, by index or label. ``None`` finds
        the maximal complex with :meth:`~pyphi.substrate.Substrate.maximal_complex`.
    maximal_complex : Complex, optional
        The maximal complex. Give at most one of ``subset`` and
        ``maximal_complex``.

    Returns
    -------
    tuple[Event]
        The true events in the maximal complex.

    Raises
    ------
    ValueError
        If both ``subset`` and ``maximal_complex`` are given.
    TransitionUnreachableError
        If either observed pair of the state triplet is impossible under
        the substrate dynamics.
    """
    nodes = _complex_units(substrate, current_state, subset, maximal_complex)
    return events(substrate, previous_state, current_state, next_state, subset=nodes)


def extrinsic_events(
    substrate,
    previous_state,
    current_state,
    next_state,
    *,
    subset=None,
    maximal_complex=None,
):
    """Set of all mechanisms that are in the maximal complex but which have true
    causes and effects within the entire substrate.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    previous_state : tuple[int]
        The state of the substrate at ``t - 1``.
    current_state : tuple[int]
        The state of the substrate at ``t``.
    next_state : tuple[int]
        The state of the substrate at ``t + 1``.
    subset : optional
        The units of the maximal complex, by index or label. ``None`` finds
        the maximal complex with :meth:`~pyphi.substrate.Substrate.maximal_complex`.
    maximal_complex : Complex, optional
        The maximal complex. Give at most one of ``subset`` and
        ``maximal_complex``.

    Returns
    -------
    tuple[Event]
        The extrinsic events in the maximal complex.

    Raises
    ------
    ValueError
        If both ``subset`` and ``maximal_complex`` are given.
    """
    mc_nodes = _complex_units(substrate, current_state, subset, maximal_complex)
    mechanisms = list(utils.powerset(mc_nodes, nonempty=True))
    return events(
        substrate, previous_state, current_state, next_state, mechanisms=mechanisms
    )
