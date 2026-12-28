# actual.py
"""Actual causation, the analysis of what caused what in an observed transition.

Implements the account of Albantakis et al. (2019). A :class:`Transition` is a
substrate observed in a state at time t−1 and in a state at time t, with the
units considered as causes and the units considered as effects. An
*occurrence* is a set of those units in its observed state. The quantities of
the paper, in bits, are:

- Cause information and effect information: how much one occurrence raises the
  probability of another (:meth:`Transition.cause_ratio`,
  :meth:`Transition.effect_ratio`).
- α, the integrated cause or effect information: the part of the cause or
  effect information that is lost under the minimum information partition
  (:meth:`Transition.find_mip`). The candidate with the largest α is the
  actual cause or the actual effect of an occurrence
  (:meth:`Transition.find_actual_cause`,
  :meth:`Transition.find_actual_effect`).
- 𝒜, the irreducibility of the causal account, which is the set of all actual
  causes and effects in the transition (:func:`account`, :func:`sia`).

:func:`causal_nexus` finds the transition within a substrate that has the
largest 𝒜.

If you use this module, please cite the following papers:

    Albantakis L, Marshall W, Hoel E, Tononi G (2019).
    What Caused What? A Quantitative Account of Actual Causation Using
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
from ._units import NonemptySubsets
from ._units import Seen
from ._units import coerce_units
from ._units import read_once
from ._units import unit_groups
from ._units import unit_pair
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
        "fingerprint",
        "unit_labels",
        "units",
        "_index2unit",
        "proper_state",
        "size",
        "tpm_size",
        "null_distinction",
        # Repertoire algebra:
        "cause_repertoire",
        "effect_repertoire",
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
        "indices2units",
        "cache_info",
        "clear_caches",
        "to_networkx",
        # Labeled export (ToPandasMixin on System):
        "to_pandas",
    }
)


@dataclass(frozen=True, eq=False)
class TransitionSystem(Serializable):
    """A transition seen in one direction, toward its causes or toward its effects.

    Each :class:`Transition` has two of these, ``cause_system`` and
    ``effect_system``. Use the methods of :class:`Transition` to analyze causes
    and effects, and this class to inspect what they are computed from, such as
    the TPMs (``cause_marginal`` and ``effect_marginal``) and the connectivity
    matrix (``cm``).

    Parameters
    ----------
    substrate : Substrate
        The substrate the transition is defined over.
    before_state : tuple[int, ...]
        The state of the substrate at time t−1.
    after_state : tuple[int, ...]
        The state of the substrate at time t.
    cause_indices : tuple of int or str
        The units at t−1 considered as causes, as indices or labels.
    effect_indices : tuple of int or str
        The units at t considered as effects, as indices or labels.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    partition : DirectedBipartition, optional
        The partition applied to the system. By default nothing is cut.
    noise_background : bool, optional
        Whether to average over the states of the background units with equal
        weight. By default they are held at their state in ``before_state``.

    Notes
    -----
    The background units are those outside ``cause_indices``. They are held at
    their state at t−1 in both directions, as the background variables of the
    paper's causal model are (Albantakis et al. 2019, Sections 2.1 and 3.3). The
    option ``config.formalism.iit.background_conditioning`` has no effect here.

    The methods of :class:`~pyphi.system.System` that belong to the IIT analysis
    of a system, such as ``sia``, ``ces`` and ``find_mip``, raise
    ``NotImplementedError``.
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
        object.__setattr__(self, "direction", validate._coerce_direction(self.direction))
        validate.state_length(self.before_state, self.substrate.size)
        validate.state_length(self.after_state, self.substrate.size)
        alphabet_sizes = self.substrate.factored_tpm.alphabet_sizes
        validate.unit_states(self.before_state, alphabet_sizes)
        validate.unit_states(self.after_state, alphabet_sizes)
        # A directional view takes positional states, including when decoded.
        # System interprets an untagged tuple as labels.
        object.__setattr__(self, "before_state", _StateIndices(self.before_state))
        object.__setattr__(self, "after_state", _StateIndices(self.after_state))
        cause, effect = unit_pair(
            self.substrate.unit_labels.coerce_to_indices,
            self.cause_indices,
            self.effect_indices,
        )
        object.__setattr__(self, "cause_indices", cause)
        object.__setattr__(self, "effect_indices", effect)
        if self.partition is None:
            object.__setattr__(
                self, "partition", NullCut(self.unit_indices, self.substrate.unit_labels)
            )
        # The paper (Albantakis et al. 2019, Section 2.4) imposes only the
        # Realization axiom on a transition: p_u(after | before) > 0 over
        # the full system TPM. Subsystem forward-reachability on the
        # causally marginalized TPM (Eq. 2-4) has no paper basis — the
        # marginalized TPM is a tool for computing repertoires, not a
        # dynamical TPM with reachability semantics.

    @cached_property
    def unit_indices(self) -> tuple[int, ...]:
        """The transition's units, the sorted union of its cause and effect units."""
        return tuple(sorted(set(self.cause_indices) | set(self.effect_indices)))

    @property
    def subset(self) -> tuple[int, ...]:
        """The units of the transition, equal to :attr:`unit_indices`."""
        return self.unit_indices

    @cached_property
    def state(self) -> tuple[int, ...]:
        """The observed state of the substrate that the repertoires are conditioned on.

        This is ``after_state`` in the cause direction and ``before_state`` in the
        effect direction.
        """
        return (
            self.after_state if self.direction == Direction.CAUSE else self.before_state
        )

    @cached_property
    def external_indices(self) -> tuple[int, ...]:
        """The background units, held at their state in ``before_state``.

        These are the units outside ``cause_indices``, so a unit considered only as
        an effect is one of them. Empty when ``noise_background`` is true.
        """
        if self.noise_background:
            return ()
        all_indices = set(self.substrate.unit_indices)
        return tuple(sorted(all_indices - set(self.cause_indices)))

    @cached_property
    def background_state(self) -> tuple[int, ...]:
        """The state the background units are held at, equal to ``before_state``."""
        return self.before_state

    @cached_property
    def unit_labels(self) -> Any:
        """The labels of the substrate's units."""
        return self.substrate.unit_labels

    @cached_property
    def proper_state(self) -> Any:
        """The states of the units in :attr:`unit_indices`, taken from :attr:`state`."""
        return utils.state_of(self.unit_indices, self.state)

    @cached_property
    def _underlying_system(self) -> System:
        with config.override(validate_system_states=False):
            return System(
                substrate=self.substrate,
                state=self.state,
                subset=self.unit_indices,
                partition=self.partition,
                external_indices=self.external_indices,
                background_conditioning="CONDITION_CURRENT_STATE",
                background_state=self.background_state,
            )

    @cached_property
    def partition_indices(self) -> tuple[int, ...]:
        """The units that a partition divides, equal to :attr:`unit_indices`."""
        return self.unit_indices

    @cached_property
    def partition_unit_labels(self) -> Any:
        """The labels used to display a partition, equal to :attr:`unit_labels`."""
        return self.unit_labels

    @cached_property
    def is_partitioned(self) -> bool:
        """Whether a partition has been applied to the transition."""
        return not isinstance(self.partition, NullCut)

    @cached_property
    def partitioned_mechanisms(self) -> tuple[tuple[int, ...], ...]:
        """The sets of units that the partition divides between its parts."""
        return tuple(self.partition.all_cut_mechanisms())

    def apply_partition(self, partition: DirectedBipartition) -> "TransitionSystem":
        """A copy of this system with a partition applied.

        Parameters
        ----------
        partition : DirectedBipartition
            The partition to apply, in place of the current one.

        Returns
        -------
        TransitionSystem
            A system equal to this one except for its partition.
        """
        return replace(self, partition=partition)

    def repertoire(
        self, direction: Direction, mechanism: Any, purview: Any, **kwargs: Any
    ) -> Any:
        """The cause or effect repertoire of a purview, given the state of a mechanism.

        Prefer :meth:`Transition.repertoire`, which also checks that the mechanism
        and the purview are on the right sides of the transition.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels.
        purview : tuple of int or str
            The purview's units, as indices or labels.
        **kwargs
            Passed to :meth:`pyphi.system.System.repertoire`.

        Returns
        -------
        numpy.ndarray
            The distribution over the purview's states, with one axis per substrate
            unit. The axes of units outside the purview have length 1.
        """
        direction = validate._coerce_direction(direction)
        # A cause likelihood can underflow before normalization restores
        # its scale. Let the kernel complete that recovery under any caller
        # setting, including np.errstate(under="raise").
        with np.errstate(under="ignore" if direction is Direction.CAUSE else None):
            return self._underlying_system.repertoire(
                direction, mechanism, purview, **kwargs
            )

    def partitioned_repertoire(
        self,
        direction: Direction,
        partition: Any,
        *,
        partitioned_repertoire_scheme: Any,
        **kw: Any,
    ) -> Any:
        """The repertoire of a purview when it and the mechanism are partitioned.

        Prefer :meth:`Transition.partitioned_repertoire`, which takes the scheme from
        the configuration.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        partition : JointPartition
            The partition of the mechanism and the purview.
        partitioned_repertoire_scheme : callable
            The rule that combines the parts, called with this system, the direction
            and the partition. The paper multiplies the repertoires of the parts
            (Albantakis et al. 2019, Eq. 10 for causes and Eq. 8 for effects).
        **kw
            Passed to the scheme.

        Returns
        -------
        numpy.ndarray
            The distribution over the purview's states.
        """
        return partitioned_repertoire_scheme(
            self, validate._coerce_direction(direction), partition, **kw
        )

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
        return len(self.unit_indices)

    def __str__(self) -> str:
        labels = self.unit_labels.coerce_to_labels(self.unit_indices)
        joined = ", ".join(str(label) for label in labels)
        return f"TransitionSystem({self.direction}, {joined})"

    def __getattr__(self, name: str) -> Any:
        """Read an attribute of the underlying system.

        Only the names in :data:`_DELEGATED_TO_SYSTEM` are read from it. Any other
        name that this class does not define raises ``AttributeError``.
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
        """Not defined here; use :func:`pyphi.actual.sia` instead.

        :meta private:
        """
        raise NotImplementedError(
            "TransitionSystem does not support IIT formalism dispatch. "
            "Use pyphi.actual.sia(transition) for actual-causation analysis."
        )

    def ces(self, **kw: Any) -> Any:
        """Not defined here; use :func:`pyphi.actual.account` instead.

        :meta private:
        """
        raise NotImplementedError(
            "TransitionSystem does not support IIT ces. "
            "Use pyphi.actual.account(transition, direction) instead."
        )

    def distinctions(self, **kw: Any) -> Any:
        """Not defined here; use :func:`pyphi.actual.account` instead.

        :meta private:
        """
        raise NotImplementedError(
            "TransitionSystem does not support IIT distinctions. "
            "Use pyphi.actual.account(transition, direction) instead."
        )

    def find_mip(
        self, direction: Direction, mechanism: Any, purview: Any, **kw: Any
    ) -> Any:
        """Not defined here; use :meth:`Transition.find_mip` instead.

        :meta private:
        """
        raise NotImplementedError(
            "TransitionSystem does not expose IIT mechanism MIP search. "
            "Use Transition.find_mip(direction, mechanism, purview) instead."
        )

    def cause_mip(self, mechanism: Any, purview: Any, **kw: Any) -> Any:
        """Not defined here; use :meth:`Transition.find_mip` instead.

        :meta private:
        """
        raise NotImplementedError("Use Transition.find_mip instead.")

    def effect_mip(self, mechanism: Any, purview: Any, **kw: Any) -> Any:
        """Not defined here; use :meth:`Transition.find_mip` instead.

        :meta private:
        """
        raise NotImplementedError("Use Transition.find_mip instead.")

    def phi_cause_mip(self, mechanism: Any, purview: Any, **kw: Any) -> float:
        """Not defined here; use :meth:`Transition.find_mip` instead.

        :meta private:
        """
        raise NotImplementedError("Use Transition.find_mip instead.")

    def phi_effect_mip(self, mechanism: Any, purview: Any, **kw: Any) -> float:
        """Not defined here; use :meth:`Transition.find_mip` instead.

        :meta private:
        """
        raise NotImplementedError("Use Transition.find_mip instead.")

    def phi(self, mechanism: Any, purview: Any, **kw: Any) -> float:
        """Not defined for a transition, whose causal strength is α rather than φ.

        :meta private:
        """
        raise NotImplementedError("AC has no IIT-style phi. See pyphi.actual.")

    def find_mice(self, direction: Direction, mechanism: Any, **kw: Any) -> Any:
        """Not defined here; use :meth:`Transition.find_causal_link` instead.

        :meta private:
        """
        raise NotImplementedError(
            "Use Transition.find_causal_link(direction, mechanism) instead."
        )

    def mic(self, mechanism: Any, **kw: Any) -> Any:
        """Not defined here; use :meth:`Transition.find_actual_cause` instead.

        :meta private:
        """
        raise NotImplementedError("Use Transition.find_actual_cause instead.")

    def mie(self, mechanism: Any, **kw: Any) -> Any:
        """Not defined here; use :meth:`Transition.find_actual_effect` instead.

        :meta private:
        """
        raise NotImplementedError("Use Transition.find_actual_effect instead.")

    def phi_max(self, mechanism: Any) -> float:
        """Not defined for a transition, whose causal strength is α rather than φ.

        :meta private:
        """
        raise NotImplementedError("AC has no IIT-style phi_max.")

    def distinction(self, mechanism: Any) -> Any:
        """Not defined for a transition, which has causal links instead of distinctions.

        :meta private:
        """
        raise NotImplementedError("AC has no IIT distinctions.")

    def all_distinctions(self, **kw: Any) -> Any:
        """Not defined for a transition, which has causal links instead of distinctions.

        :meta private:
        """
        raise NotImplementedError("AC has no IIT distinctions.")

    def evaluate_partition(
        self,
        direction: Direction,
        mechanism: Any,
        purview: Any,
        partition: Any,
        **kw: Any,
    ) -> Any:
        """Not defined here; use :meth:`Transition.find_mip` instead.

        :meta private:
        """
        raise NotImplementedError("Use Transition.find_mip / Transition.repertoire.")

    @classmethod
    def from_indices(cls, *args: Any, **kw: Any) -> Any:
        """Not defined for a transition; construct it from its two states instead.

        :meta private:
        """
        raise NotImplementedError(
            "TransitionSystem is constructed from before_state and after_state."
        )

    def inactivate(self, *args: Any, **kw: Any) -> Any:
        """Not defined for a transition; inactivate units of the substrate instead.

        :meta private:
        """
        raise NotImplementedError(
            "Inactivate the underlying Substrate before constructing a Transition."
        )

    def plot(self, *args: Any, **kw: Any) -> Any:
        """Not defined for a transition.

        :meta private:
        """
        raise NotImplementedError(
            "TransitionSystem has no IIT SIA repertoire plot; use Transition methods."
        )


@dataclass(frozen=True, eq=False)
class Transition(Serializable):
    """An observed transition of a substrate, for the analysis of actual causation.

    A transition consists of the state of a substrate at time t−1 and at time t,
    the units at t−1 considered as causes, and the units at t considered as
    effects. Pass it to :func:`account` for all of its actual causes and effects,
    or to :func:`sia` for 𝒜, its irreducibility as a whole. The methods here
    analyze one set of units at a time.

    The methods take a *mechanism*, the set of units whose cause or effect is
    sought, and a *purview*, a candidate for that cause or effect. Which units
    these can be depends on the direction:

    - ``Direction.CAUSE``: the mechanism is a set of effect units in its state at
      t, and the purview is a set of cause units in its state at t−1.
    - ``Direction.EFFECT``: the mechanism is a set of cause units in its state at
      t−1, and the purview is a set of effect units in its state at t.

    Parameters
    ----------
    substrate : Substrate
        The substrate the transition is defined over.
    before_state : tuple[int, ...]
        The state of the substrate at time t−1, one entry per unit.
    after_state : tuple[int, ...]
        The state of the substrate at time t, one entry per unit.
    cause_indices : tuple of int or str
        The units at t−1 considered as causes, as indices or labels.
    effect_indices : tuple of int or str
        The units at t considered as effects, as indices or labels.
    partition : DirectedBipartition, optional
        The partition applied to the transition. By default nothing is cut.
    noise_background : bool, optional
        Whether to average over the states of the background units (those outside
        ``cause_indices``) with equal weight. By default they are held at their
        state in ``before_state``, as in the paper.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If the observed state of the effect units is impossible given the state
        at t−1, which the principle of realization excludes (Albantakis et al.
        2019, Section 2.4). Not checked when ``partition`` is given.

    Examples
    --------
    An OR gate and an AND gate, each with both gates as inputs, are in the state
    (1, 0) at t−1 and at t (Albantakis et al. 2019, Fig. 5). That OR is ON raises
    the probability that it is ON next. The state of the pair also has an actual
    cause of its own, beyond the causes of each gate:

    >>> import pyphi
    >>> substrate = pyphi.examples.actual_causation_substrate()
    >>> gates = ("OR", "AND")
    >>> transition = pyphi.actual.Transition(substrate, (1, 0), (1, 0), gates, gates)
    >>> transition
    Transition([OR,AND] ━━▶ [OR,AND])
    >>> round(transition.effect_ratio(("OR",), ("OR",)), 3)
    0.415
    >>> link = transition.find_actual_cause(gates)
    >>> link.purview, round(link.alpha, 3)
    ((0, 1), 0.17)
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
        cause, effect = unit_pair(
            self.substrate.unit_labels.coerce_to_indices,
            self.cause_indices,
            self.effect_indices,
        )
        object.__setattr__(self, "cause_indices", cause)
        object.__setattr__(self, "effect_indices", effect)
        if unpartitioned:
            object.__setattr__(
                self, "partition", NullCut(self.unit_indices, self.substrate.unit_labels)
            )
            validate._transition_support(
                self.substrate.factored_tpm,
                before,
                after,
                effect,
                fixed=frozenset(cause) if self.noise_background else None,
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
        return len(self.unit_indices)

    @property
    def size(self) -> int:
        """The number of units in :attr:`unit_indices`."""
        return len(self.unit_indices)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __repr__(self) -> str:
        return fmt.fmt_transition(self)

    def __str__(self) -> str:
        return repr(self)

    @cached_property
    def unit_indices(self) -> tuple[int, ...]:
        """The transition's units, the sorted union of its cause and effect units."""
        return tuple(sorted(set(self.cause_indices) | set(self.effect_indices)))

    @property
    def unit_labels(self) -> Any:
        """The labels of the substrate's units."""
        return self.substrate.unit_labels

    @cached_property
    def cause_system(self) -> "TransitionSystem":
        """The transition in the cause direction, from which causes are computed."""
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
        """The transition in the effect direction, from which effects are computed."""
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
        """The cause and effect systems, keyed by :class:`~pyphi.direction.Direction`."""
        return MappingProxyType(
            {
                Direction.CAUSE: self.cause_system,
                Direction.EFFECT: self.effect_system,
            }
        )

    def __getstate__(self) -> dict[str, Any]:
        # The cached read-only view cannot be pickled; it is rebuilt on access.
        state = self.__dict__.copy()
        state.pop("system", None)
        return state

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name == "apply_cut":
            message += ". PyPhi 2.0 renamed it `apply_partition`"
        raise AttributeError(message)

    def apply_partition(self, partition: DirectedBipartition) -> "Transition":
        """A copy of this transition with a partition applied.

        Parameters
        ----------
        partition : DirectedBipartition
            The partition to apply, in place of the current one. The connections it
            cuts are removed from both the cause and the effect system.

        Returns
        -------
        Transition
            A transition equal to this one except for its partition.
        """
        return replace(self, partition=partition)

    def cause_repertoire(self, mechanism, purview):
        """The cause repertoire of a purview, a distribution over its states at t−1.

        This is π(Xₜ₋₁ | yₜ), the probability of each past state of the purview X given
        the observed state yₜ of the mechanism (Albantakis et al. 2019, Eq. 4).

        Parameters
        ----------
        mechanism : tuple of int or str
            Effect units, as indices or labels, taken in their state at t.
        purview : tuple of int or str
            Cause units, as indices or labels.

        Returns
        -------
        numpy.ndarray
            The distribution, with one axis per substrate unit. The axes of units
            outside the purview have length 1.
        """
        return self.repertoire(Direction.CAUSE, mechanism, purview)

    def effect_repertoire(self, mechanism, purview):
        """The effect repertoire of a purview, a distribution over its states at t.

        This is π(Yₜ | xₜ₋₁), the probability of each next state of the purview Y given
        the observed state xₜ₋₁ of the mechanism (Albantakis et al. 2019, Eq. 3).

        Parameters
        ----------
        mechanism : tuple of int or str
            Cause units, as indices or labels, taken in their state at t−1.
        purview : tuple of int or str
            Effect units, as indices or labels.

        Returns
        -------
        numpy.ndarray
            The distribution, with one axis per substrate unit. The axes of units
            outside the purview have length 1.
        """
        return self.repertoire(Direction.EFFECT, mechanism, purview)

    def unconstrained_cause_repertoire(self, purview):
        """The unconstrained cause repertoire of a purview, uniform over its past states.

        This is π(Xₜ₋₁), the cause repertoire when no mechanism is given (Albantakis
        et al. 2019, Eq. 5).

        Parameters
        ----------
        purview : tuple of int or str
            Cause units, as indices or labels.

        Returns
        -------
        numpy.ndarray
            The distribution, in the form that :meth:`cause_repertoire` returns.
        """
        return self.cause_repertoire((), purview)

    def unconstrained_effect_repertoire(self, purview):
        """The unconstrained effect repertoire of a purview, over its states at t.

        This is π(Yₜ), the effect repertoire when no mechanism is given: the states of
        the cause units at t−1 are averaged over with equal weight (Albantakis et al.
        2019, Eq. 6).

        Parameters
        ----------
        purview : tuple of int or str
            Effect units, as indices or labels.

        Returns
        -------
        numpy.ndarray
            The distribution, in the form that :meth:`effect_repertoire` returns.
        """
        return self.effect_repertoire((), purview)

    def repertoire(self, direction, mechanism, purview):
        """The cause or effect repertoire of a purview, given the state of a mechanism.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for :meth:`cause_repertoire`, ``EFFECT`` for
            :meth:`effect_repertoire`.
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels. An empty mechanism gives
            the unconstrained repertoire.
        purview : tuple of int or str
            The purview's units, as indices or labels.

        Returns
        -------
        numpy.ndarray
            The distribution over the purview's states, with one axis per substrate
            unit. The axes of units outside the purview have length 1.

        Raises
        ------
        ValueError
            If the mechanism or the purview is not on its side of the transition
            (see :class:`Transition`).
        """
        direction, mechanism, purview = self._repertoire_inputs(
            direction, mechanism, purview
        )
        return self.system[direction].repertoire(direction, mechanism, purview)

    def _repertoire_inputs(self, direction, mechanism, purview):
        """Normalize and check both domains for a distribution or a single state."""
        direction = validate._coerce_direction(direction)
        mechanism, purview = unit_pair(self._coerce_units, mechanism, purview)
        mechanisms, purviews = direction.order(self.cause_indices, self.effect_indices)
        if not set(purview).issubset(purviews):
            raise ValueError(
                f"{fmt.fmt_mechanism(purview, self.unit_labels)} is not a "
                f"{direction} purview in {self}"
            )

        if not set(mechanism).issubset(mechanisms):
            raise ValueError(
                f"{fmt.fmt_mechanism(mechanism, self.unit_labels)} is not a "
                f"{direction} mechanism in {self}"
            )

        return direction, mechanism, purview

    def state_probability(
        self,
        direction,
        repertoire,
        purview,
    ):
        """The probability that a repertoire gives to the observed state of its purview.

        Use this for a repertoire you already have. :meth:`probability` computes the
        probability directly.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` to take the purview's state at t−1, ``EFFECT`` to take its state
            at t.
        repertoire : numpy.ndarray
            The distribution, in the form that :meth:`repertoire` returns.
        purview : tuple of int or str
            The units of the distribution, as indices or labels.

        Returns
        -------
        float
            The entry of ``repertoire`` for the observed state. It can be 0 for a
            positive probability too small to be stored in the array;
            :meth:`probability` raises an error in that case.
        """
        purview = self._coerce_units(purview)
        purview_state = self.purview_state(direction)
        # The empty-purview repertoire is a single cell on every substrate.
        if not purview and repertoire.size == 1:
            return repertoire.item()
        system = self.system[direction]

        # Determine which nodes the repertoire dimensions correspond to.
        # If repertoire.ndim equals substrate size, dimensions are for all
        # substrate nodes. If repertoire.ndim equals system size, dimensions
        # are for system nodes.
        if repertoire.ndim == system.substrate.size:
            unit_indices = system.substrate.unit_indices
        else:
            unit_indices = system.unit_indices

        index = tuple(
            purview_state[node] if node in purview else 0 for node in unit_indices
        )
        return repertoire[index]

    def probability(self, direction, mechanism, purview):
        """The probability of the purview's observed state, given the mechanism's.

        This is π(xₜ₋₁ | yₜ) for a cause and π(yₜ | xₜ₋₁) for an effect.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels.
        purview : tuple of int or str
            The purview's units, as indices or labels. The probability of an empty
            purview is 1.

        Returns
        -------
        float

        Raises
        ------
        FloatingPointError
            If a positive probability falls below the normal float range. The cause or
            effect information and α can still be computed in that case.
        ValueError
            If the mechanism or the purview is not on its side of the transition
            (see :class:`Transition`).
        """
        from pyphi.formalism.actual_causation import _probability

        direction, mechanism, purview = self._repertoire_inputs(
            direction, mechanism, purview
        )
        return _probability.observed(
            self.system[direction]._underlying_system,
            direction,
            mechanism,
            purview,
            self.purview_state(direction),
        )

    def unconstrained_probability(self, direction, purview):
        """The probability of the purview's observed state when no mechanism is given.

        This is π(xₜ₋₁) for a cause and π(yₜ) for an effect. The cause or effect
        information compares it with :meth:`probability`.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        purview : tuple of int or str
            The purview's units, as indices or labels.

        Returns
        -------
        float
        """
        return self.probability(direction, (), purview)

    def purview_state(self, direction):
        """The observed state of the substrate at the time of the purview.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for ``before_state``, ``EFFECT`` for ``after_state``.
        """
        return (
            self.before_state
            if validate._coerce_direction(direction) is Direction.CAUSE
            else self.after_state
        )

    def mechanism_state(self, direction):
        """The observed state of the substrate at the time of the mechanism.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for ``after_state``, ``EFFECT`` for ``before_state``.
        """
        return self.system[validate._coerce_direction(direction)].state

    def mechanism_indices(self, direction):
        """The units that a mechanism can be made of.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for the effect units, ``EFFECT`` for the cause units.
        """
        return (
            self.effect_indices
            if validate._coerce_direction(direction) is Direction.CAUSE
            else self.cause_indices
        )

    def purview_indices(self, direction):
        """The units that a purview can be made of.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for the cause units, ``EFFECT`` for the effect units.
        """
        return (
            self.cause_indices
            if validate._coerce_direction(direction) is Direction.CAUSE
            else self.effect_indices
        )

    def _ratio(self, direction, mechanism, purview):
        # Use the pointwise mutual information
        from pyphi.formalism.actual_causation._probability import for_ratio
        from pyphi.formalism.actual_causation.compute import probability_distance

        mechanism, purview = unit_pair(self._coerce_units, mechanism, purview)
        return probability_distance(
            for_ratio(self.probability, direction, mechanism, purview),
            for_ratio(self.unconstrained_probability, direction, purview),
            measure="PMI",
        )

    def cause_ratio(self, mechanism, purview):
        """The cause information of a mechanism about a purview, in bits.

        This is log₂ of π(xₜ₋₁ | yₜ) / π(xₜ₋₁), which compares the probability of the
        purview's observed past state given the mechanism with its probability when
        no mechanism is given (``rho_c`` in Albantakis et al. 2019, Eq. 12). Positive
        cause information is necessary for the purview to be a cause of the mechanism,
        but not sufficient: α must be positive too (:meth:`find_mip`).

        Parameters
        ----------
        mechanism : tuple of int or str
            Effect units, as indices or labels, taken in their state at t.
        purview : tuple of int or str
            Cause units, as indices or labels, taken in their state at t−1.

        Returns
        -------
        float
            The cause information, which is the same for every setting of
            ``config.formalism.actual_causation.alpha_measure``. It is negative when
            the mechanism makes the purview's state less probable.
        """
        return self._ratio(Direction.CAUSE, mechanism, purview)

    def effect_ratio(self, mechanism, purview):
        """The effect information of a mechanism about a purview, in bits.

        This is log₂ of π(yₜ | xₜ₋₁) / π(yₜ), which compares the probability of the
        purview's observed next state given the mechanism with its probability when
        no mechanism is given (``rho_e`` in Albantakis et al. 2019, Eq. 11). Positive
        effect information is necessary for the purview to be an effect of the
        mechanism, but not sufficient: α must be positive too (:meth:`find_mip`).

        Parameters
        ----------
        mechanism : tuple of int or str
            Cause units, as indices or labels, taken in their state at t−1.
        purview : tuple of int or str
            Effect units, as indices or labels, taken in their state at t.

        Returns
        -------
        float
            The effect information, which is the same for every setting of
            ``config.formalism.actual_causation.alpha_measure``. It is negative when
            the mechanism makes the purview's state less probable.
        """
        return self._ratio(Direction.EFFECT, mechanism, purview)

    def partitioned_repertoire(
        self,
        direction,
        partition,
        *,
        partitioned_repertoire_scheme=None,
    ):
        """The repertoire of a purview when it and the mechanism are partitioned.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        partition : JointPartition
            The partition, which also says what the mechanism and the purview are.
        partitioned_repertoire_scheme : callable, optional
            The rule that combines the parts. By default, the one that
            ``config.formalism.actual_causation.partitioned_repertoire_scheme``
            selects. ``"PRODUCT"``, the initial setting, multiplies the repertoires
            of the parts (Albantakis et al. 2019, Eq. 10 for causes and Eq. 8 for
            effects).

        Returns
        -------
        numpy.ndarray
            The distribution over the purview's states, in the form that
            :meth:`repertoire` returns.
        """
        direction = validate._coerce_direction(direction)
        from pyphi.formalism.actual_causation.compute import _resolve_repertoire_scheme

        partitioned_repertoire_scheme = _resolve_repertoire_scheme(
            partitioned_repertoire_scheme
        )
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
        """The probability of the purview's observed state under a partition.

        α compares this with :meth:`probability`.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        partition : JointPartition
            The partition, which also says what the mechanism and the purview are.
        partitioned_repertoire_scheme : callable, optional
            The rule that combines the parts, as in :meth:`partitioned_repertoire`.

        Returns
        -------
        float

        Raises
        ------
        FloatingPointError
            If a positive probability falls below the normal float range. α can still
            be computed in that case.
        """
        from pyphi.formalism.actual_causation import _probability
        from pyphi.formalism.actual_causation.compute import (
            _partitioned_repertoire_product,
        )
        from pyphi.formalism.actual_causation.compute import _resolve_repertoire_scheme

        direction = validate._coerce_direction(direction)
        partitioned_repertoire_scheme = _resolve_repertoire_scheme(
            partitioned_repertoire_scheme
        )
        if partitioned_repertoire_scheme is _partitioned_repertoire_product:
            return _probability.partitioned(
                self.system[direction]._underlying_system,
                direction,
                partition,
                self.purview_state(direction),
            )
        repertoire = self.partitioned_repertoire(
            direction,
            partition,
            partitioned_repertoire_scheme=partitioned_repertoire_scheme,
        )
        return self.state_probability(direction, repertoire, partition.purview)

    def _coerce_units(self, nodes):
        """The sorted indices of some units, which are given as indices or labels."""
        return coerce_units(self.substrate, nodes)

    def _link_inputs(self, mechanism, purviews):
        if purviews is None:
            return self._coerce_units(mechanism), None
        seen: Seen = {}
        return self._coerce_units(read_once(mechanism, seen)), unit_groups(
            self._coerce_units, purviews, seen
        )

    def find_mip(self, direction, mechanism, purview, *, allow_neg=False):
        """The minimum information partition of a mechanism and a purview, with its α.

        The minimum information partition is the one that reduces the cause or effect
        information the least, and α is the reduction: the integrated cause
        information α_c or the integrated effect information α_e (Albantakis et al.
        2019, Eqs. 16 and 15).

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for α_c, ``EFFECT`` for α_e.
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels.
        purview : tuple of int or str
            The purview's units, as indices or labels.
        allow_neg : bool, optional
            Whether α can be negative. By default α is 0 when some partition does
            not lower the probability of the purview's state.

        Returns
        -------
        AcRepertoireIrreducibilityAnalysis
            Its ``alpha`` is α and its ``partition`` the minimum information
            partition. ``probability`` and ``partitioned_probability`` are the two
            probabilities compared; by default they are ``None`` when α is 0.
        """
        direction = validate._coerce_direction(direction)
        mechanism, purview = unit_pair(self._coerce_units, mechanism, purview)
        return _active_ac_formalism().evaluate_mechanism(
            self, direction, mechanism, purview, allow_neg=allow_neg
        )

    # Phi_max methods
    # =========================================================================

    def potential_purviews(self, direction, mechanism, purviews=None):
        """The candidate purviews in the search for an actual cause or effect.

        A purview is left out if its connections with the mechanism fall into separate
        groups. Then α is zero, or a purview unit has no connection with the mechanism
        and α is at least as large without it.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for candidate causes, ``EFFECT`` for candidate effects.
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels.
        purviews : iterable, optional
            Restricts the candidates to these, each a unit or a group of units, by
            index or label. By default every set of units on the purview's side of
            the transition is considered.

        Returns
        -------
        list[tuple[int, ...]]
            The candidates, ordered by size and then by unit indices.
        """
        direction = validate._coerce_direction(direction)
        mechanism, purviews = self._link_inputs(mechanism, purviews)
        return list(self._potential_purviews(direction, mechanism, purviews))

    def _potential_purviews(self, direction, mechanism, purviews):
        from .core import repertoire_algebra

        return repertoire_algebra.potential_purviews(
            self.system[direction]._underlying_system,
            direction,
            mechanism,
            purviews,
            purview_indices=self.purview_indices(direction),
        )

    def find_causal_link(self, direction, mechanism, purviews=None, *, allow_neg=False):
        """The actual cause or the actual effect of a mechanism.

        This is the purview with the largest α among the candidates (Albantakis et al.
        2019, Definitions 1 to 3). :func:`account` finds the links of all mechanisms
        at once.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` for the actual cause, ``EFFECT`` for the actual effect.
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels.
        purviews : iterable, optional
            The candidate purviews, each a unit or a group of units, by index or
            label. By default all of them are considered.
        allow_neg : bool, optional
            Whether α can be negative, as in :func:`account`.

        Returns
        -------
        CausalLink
            Its ``alpha`` is the strength of the link and its ``purview`` the actual
            cause or effect. When several purviews tie and none contains another,
            the cause or effect is indeterminate: ``extended_purview`` lists them
            all, and ``purview`` is the first by unit index, which gives it no
            causal priority. When the mechanism has no actual cause or effect, the
            link is false and its ``purview`` is ``None``.
        """
        direction = validate._coerce_direction(direction)
        mechanism, purviews = self._link_inputs(mechanism, purviews)
        return _active_ac_formalism().evaluate_causal_link(
            self, direction, mechanism, purviews=purviews, allow_neg=allow_neg
        )

    def find_actual_cause(self, mechanism, purviews=None, *, allow_neg=False):
        """The actual cause of a mechanism, in the state of the cause units at t−1.

        This is the purview with the largest α_c (Albantakis et al. 2019,
        Definition 1).

        Parameters
        ----------
        mechanism : tuple of int or str
            Effect units, as indices or labels, taken in their state at t.
        purviews : iterable, optional
            The candidate causes, each a unit or a group of units, by index or
            label. By default all of them are considered.
        allow_neg : bool, optional
            Whether α can be negative, as in :func:`account`.

        Returns
        -------
        CausalLink
            The actual cause, as :meth:`find_causal_link` describes it.
        """
        return self.find_causal_link(
            Direction.CAUSE, mechanism, purviews, allow_neg=allow_neg
        )

    def find_actual_effect(self, mechanism, purviews=None, *, allow_neg=False):
        """The actual effect of a mechanism, in the state of the effect units at t.

        This is the purview with the largest α_e (Albantakis et al. 2019,
        Definition 2).

        Parameters
        ----------
        mechanism : tuple of int or str
            Cause units, as indices or labels, taken in their state at t−1.
        purviews : iterable, optional
            The candidate effects, each a unit or a group of units, by index or
            label. By default all of them are considered.
        allow_neg : bool, optional
            Whether α can be negative, as in :func:`account`.

        Returns
        -------
        CausalLink
            The actual effect, as :meth:`find_causal_link` describes it.
        """
        return self.find_causal_link(
            Direction.EFFECT, mechanism, purviews, allow_neg=allow_neg
        )

    def find_mice(self, *args, **kwargs):
        """The same as :meth:`find_causal_link`, with the same arguments."""
        return self.find_causal_link(*args, **kwargs)


# =============================================================================
# Accounts
# =============================================================================


def _active_ac_formalism() -> "ActualCausationFormalism":
    """The actual-causation formalism that the configuration selects.

    This is the entry of ``ACTUAL_CAUSATION_FORMALISM_REGISTRY`` named by
    ``config.formalism.actual_causation.version``.
    """
    from pyphi.conf import config
    from pyphi.formalism.base import ACTUAL_CAUSATION_FORMALISM_REGISTRY

    return ACTUAL_CAUSATION_FORMALISM_REGISTRY[config.formalism.actual_causation.version]


def _sweep_formalism() -> "ActualCausationFormalism":
    """Reuse one algorithm selection if the registered formalism supports it."""
    formalism = _active_ac_formalism()
    bind = getattr(formalism, "_for_request", None)
    return formalism if bind is None else bind()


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
    """The causal links of a transition in one direction.

    This is :func:`account` with ``direction`` required.

    Parameters
    ----------
    transition : Transition
        The transition to analyze.
    direction : Direction
        ``CAUSE`` for the actual causes, ``EFFECT`` for the actual effects.
        ``BIDIRECTIONAL`` gives the whole account.
    mechanisms, purviews, allow_neg, parallel, progress
        As in :func:`account`.

    Returns
    -------
    DirectedAccount or Account
        A :class:`~pyphi.models.DirectedAccount`, or an
        :class:`~pyphi.models.Account` when ``direction`` is ``BIDIRECTIONAL``.
    """
    return account(
        transition,
        direction,
        mechanisms=mechanisms,
        purviews=purviews,
        allow_neg=allow_neg,
        parallel=parallel,
        progress=progress,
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
    """The causal account of a transition, the set of all its causal links.

    A causal link joins an occurrence to its actual cause or its actual effect.
    Its strength is α (Albantakis et al. 2019, Definitions 3 and 4).

    Parameters
    ----------
    transition : Transition
        The transition to analyze.
    direction : Direction, optional
        ``CAUSE`` for the actual causes only, ``EFFECT`` for the actual effects
        only. The default, ``BIDIRECTIONAL``, includes both.
    mechanisms : iterable, optional
        The occurrences whose causes and effects are sought, each a unit or a
        group of units, by index or label. By default all of them are.
    purviews : iterable, optional
        The candidate causes and effects, in the same form. By default all of
        them are considered.
    allow_neg : bool, optional
        Whether to include links with negative α, where an occurrence makes
        another less probable. The paper does not count these "preventative"
        causes and effects as causal links, but notes that their strength can be
        measured (Section 2.4). By default they are left out.
    parallel : bool, optional
        Whether to analyze the mechanisms in parallel. By default
        ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar. By default
        ``config.infrastructure.progress_bars`` decides.

    Returns
    -------
    Account or DirectedAccount
        A sequence of causal links: an :class:`~pyphi.models.Account` for both
        directions, or a :class:`~pyphi.models.DirectedAccount` for one.

    Notes
    -----
    With ``allow_neg``, α for each purview is still the smallest value over
    partitions, and each mechanism is linked to the purview with the largest α
    that is not zero.

    Examples
    --------
    The causal account in Fig. 6 of Albantakis et al. (2019), for an OR gate and
    an AND gate that are both in the state they were in before:

    >>> import pyphi
    >>> substrate = pyphi.examples.actual_causation_substrate()
    >>> gates = ("OR", "AND")
    >>> transition = pyphi.actual.Transition(substrate, (1, 0), (1, 0), gates, gates)
    >>> for link in pyphi.actual.account(transition):
    ...     print(link.direction, link.mechanism, link.purview, round(link.alpha, 3))
    CAUSE (0,) (0,) 0.415
    CAUSE (1,) (1,) 0.415
    CAUSE (0, 1) (0, 1) 0.17
    EFFECT (0,) (0,) 0.415
    EFFECT (1,) (1,) 0.415
    """
    direction = validate._coerce_direction(direction, allow_bi=True)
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
    """The irreducibility analysis of a transition, which gives 𝒜.

    𝒜 is the total α that the causal account of the transition loses under its
    minimum information partition (Albantakis et al. 2019, Appendix A). When it is
    positive, the causes and effects in the transition are not simply those of
    separate parts of it.

    Parameters
    ----------
    transition : Transition
        The transition to analyze.
    direction : Direction, optional
        ``CAUSE`` for 𝒜_c, over the actual causes only (Eq. A2). ``EFFECT`` for
        𝒜_e, over the actual effects only (Eq. A1). The default,
        ``BIDIRECTIONAL``, gives 𝒜, over both (Eq. A3).
    parallel : bool, optional
        Whether to evaluate the partitions in parallel. By default
        ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar. By default
        ``config.infrastructure.progress_bars`` decides.

    Returns
    -------
    AcSystemIrreducibilityAnalysis
        Its ``alpha`` is 𝒜, ``partition`` the minimum information partition,
        and ``account`` and ``partitioned_account`` the two causal accounts
        compared. 𝒜 is 0 when the transition has no causal links or its units are
        not all connected.
    """
    direction = validate._coerce_direction(direction, allow_bi=True)
    return _active_ac_formalism().evaluate_system(
        transition, direction, **_run_options(parallel, progress)
    )


# =============================================================================
# Complexes
# =============================================================================


def transitions(substrate, before_state, after_state):
    """Every transition within a substrate, for each choice of cause and effect units.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    before_state : tuple[int, ...]
        The state of the substrate at time t−1.
    after_state : tuple[int, ...]
        The state of the substrate at time t.

    Returns
    -------
    Iterator[Transition]
        A transition for each nonempty set of units with outputs, as causes, and
        each nonempty set of units with inputs, as effects. For *n* units there
        are up to (2ⁿ − 1)² of them.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If ``after_state`` is impossible given ``before_state``. This is raised
        by the call itself, before the first transition is requested.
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


def _nexus_candidates(substrate, before_state, after_state, direction):
    """The analyses of the transitions with positive 𝒜, each computed once."""
    validate.is_substrate(substrate)
    candidates = transitions(substrate, before_state, after_state)
    formalism = _sweep_formalism()
    analyses = (formalism.evaluate_system(t, direction) for t in candidates)
    return filter(None, analyses)


def nexus(substrate, before_state, after_state, direction=Direction.BIDIRECTIONAL):
    """All irreducible transitions within a substrate, from the largest 𝒜 down.

    A *nexus* is a transition with 𝒜 > 0 for some choice of cause and effect
    units. Comparing their 𝒜 identifies the sets of units whose causes and
    effects are most entangled (Albantakis et al. 2019, Appendix A). For only the
    transition with the largest 𝒜, use :func:`causal_nexus`.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    before_state : tuple[int, ...]
        The state of the substrate at time t−1.
    after_state : tuple[int, ...]
        The state of the substrate at time t.
    direction : Direction, optional
        The causal links that count toward 𝒜, as in :func:`sia`. By default both
        causes and effects do.

    Returns
    -------
    tuple[AcSystemIrreducibilityAnalysis, ...]
        One analysis per irreducible transition.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If ``after_state`` is impossible given ``before_state``.
    """
    direction = validate._coerce_direction(direction, allow_bi=True)
    candidates = _nexus_candidates(substrate, before_state, after_state, direction)
    return tuple(sorted(candidates, reverse=True))


def causal_nexus(
    substrate, before_state, after_state, direction=Direction.BIDIRECTIONAL
):
    """The transition with the largest 𝒜 within a substrate.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    before_state : tuple[int, ...]
        The state of the substrate at time t−1.
    after_state : tuple[int, ...]
        The state of the substrate at time t.
    direction : Direction, optional
        The causal links that count toward 𝒜, as in :func:`sia`. By default both
        causes and effects do.

    Returns
    -------
    AcSystemIrreducibilityAnalysis
        The analysis of the selected transition. When several have the largest
        𝒜, the one with the most units is selected, and then the first by its
        cause and effect indices; ``nexus_ties`` holds all of them. If no
        transition is irreducible, the analysis has 𝒜 = 0 and no units.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If ``after_state`` is impossible given ``before_state``.
    """
    log.info("Calculating causal nexus...")
    direction = validate._coerce_direction(direction, allow_bi=True)
    candidates = _nexus_candidates(substrate, before_state, after_state, direction)
    outcome = resolve_ties._resolve_ac_search(
        candidates, resolve_ties.resolve_ac_nexus_tie
    )
    if outcome is not None:
        result = outcome.resolved
        assert result is not None, "causal-nexus cascade returned no winner"
        result.set_nexus_ties(sorted(outcome.tied_set, reverse=True))
    else:
        null_transition = Transition(substrate, before_state, after_state, (), ())
        result = _null_ac_sia(null_transition, direction)

    log.info("Finished calculating causal nexus.")
    log.debug("RESULT: \n%s", result)
    return result


# =============================================================================
# True Causes
# =============================================================================


def events(
    substrate,
    previous_state,
    current_state,
    next_state,
    *,
    subset=None,
    mechanisms=None,
):
    """The mechanisms that have both an actual cause and an actual effect.

    An *event* is a set of units in its current state, together with its actual
    cause in the previous state and its actual effect in the next state.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    previous_state, current_state, next_state : tuple[int, ...]
        The states of the substrate at times t−1, t and t+1.
    subset : tuple of int or str, optional
        The units considered as mechanisms, causes and effects, by index or
        label. The others are held at their earlier state in each transition. By
        default all the units of the substrate are considered.
    mechanisms : iterable, optional
        The mechanisms to consider, each a unit or a group of units, by index or
        label. By default every set of units in ``subset`` is considered.

    Returns
    -------
    tuple[Event, ...]
        The events, ordered by mechanism.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If ``current_state`` is impossible given ``previous_state``, or
        ``next_state`` is impossible given ``current_state``.
    """
    seen: Seen = {}
    coerce = substrate.unit_labels.coerce_to_indices
    nodes = coerce(read_once(subset, seen))
    mechanisms = unit_groups(coerce, mechanisms, seen)
    previous_state = _coerce_state_to_indices(previous_state, substrate.state_space)
    current_state = _coerce_state_to_indices(current_state, substrate.state_space)
    next_state = _coerce_state_to_indices(next_state, substrate.state_space)
    validate.transition_states(substrate, previous_state, current_state)
    validate.transition_states(substrate, current_state, next_state)
    formalism = _sweep_formalism()
    past = Transition(substrate, previous_state, current_state, nodes, nodes)
    future = Transition(substrate, current_state, next_state, nodes, nodes)
    causes = formalism.evaluate_account(past, Direction.CAUSE, mechanisms=mechanisms)
    effects = formalism.evaluate_account(future, Direction.EFFECT, mechanisms=mechanisms)
    return tuple(
        Event(link, effects[link.mechanism])
        for link in sorted(causes, key=lambda c: c.mechanism)
        if link.mechanism in effects
    )


def true_ces(system, previous_state, next_state):
    """The actual causes and effects of every event within a system.

    These are the links of :func:`events` with the system's units as ``subset``
    and its state as the current state.

    Parameters
    ----------
    system : System
        The system to analyze. Only its substrate, units and state are used, not
        its partition or its background conditions.
    previous_state : tuple[int, ...]
        The state of the substrate before the system's state.
    next_state : tuple[int, ...]
        The state of the substrate after the system's state.

    Returns
    -------
    tuple[CausalLink, ...] or None
        The actual cause of each event, followed by the actual effect of each
        event. ``None`` if there are no events.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If one of the states is impossible given the state before it.
    """
    substrate = system.substrate
    nodes = system.unit_indices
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
        return substrate.unit_labels.coerce_to_indices(subset)
    if maximal_complex is None:
        maximal_complex = substrate.maximal_complex(current_state)
    return maximal_complex.unit_indices


def true_events(
    substrate,
    previous_state,
    current_state,
    next_state,
    *,
    subset=None,
    maximal_complex=None,
):
    """The events within the maximal complex of a substrate.

    An event is a mechanism with both an actual cause and an actual effect (see
    :func:`events`). Here all three consist of units of the maximal complex. For
    causes and effects outside it, use :func:`extrinsic_events`.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    previous_state, current_state, next_state : tuple[int, ...]
        The states of the substrate at times t−1, t and t+1.
    subset : tuple of int or str, optional
        The units of the maximal complex, by index or label, if they are known.
        By default :meth:`~pyphi.substrate.Substrate.maximal_complex` finds
        them for ``current_state``.
    maximal_complex : Complex, optional
        The maximal complex itself, as an alternative to ``subset``.

    Returns
    -------
    tuple[Event, ...]
        The events, ordered by mechanism.

    Raises
    ------
    ValueError
        If both ``subset`` and ``maximal_complex`` are given.
    pyphi.exceptions.TransitionUnreachableError
        If one of the states is impossible given the state before it.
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
    """The events of the maximal complex with causes and effects anywhere.

    An event is a mechanism with both an actual cause and an actual effect (see
    :func:`events`). Here the mechanism consists of units of the maximal complex,
    and its cause and effect can include any unit of the substrate. To keep them
    within the complex, use :func:`true_events`.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    previous_state, current_state, next_state : tuple[int, ...]
        The states of the substrate at times t−1, t and t+1.
    subset : tuple of int or str, optional
        The units of the maximal complex, by index or label, if they are known.
        By default :meth:`~pyphi.substrate.Substrate.maximal_complex` finds
        them for ``current_state``.
    maximal_complex : Complex, optional
        The maximal complex itself, as an alternative to ``subset``.

    Returns
    -------
    tuple[Event, ...]
        The events, ordered by mechanism.

    Raises
    ------
    ValueError
        If both ``subset`` and ``maximal_complex`` are given.
    pyphi.exceptions.TransitionUnreachableError
        If one of the states is impossible given the state before it.
    """
    mc_nodes = _complex_units(substrate, current_state, subset, maximal_complex)
    mechanisms = NonemptySubsets(mc_nodes)
    return events(
        substrate, previous_state, current_state, next_state, mechanisms=mechanisms
    )
