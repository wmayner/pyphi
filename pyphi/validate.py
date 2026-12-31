# validate.py
"""Methods for validating user input."""

from __future__ import annotations

import operator
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from . import exceptions
from .conf import config
from .direction import Direction

if TYPE_CHECKING:
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.models.partitions import _PartitionBase
    from pyphi.substrate import Substrate
    from pyphi.system import System

# pylint: disable=redefined-outer-name


def directions(directions: Iterable[Direction], **kwargs: bool) -> bool:
    """Validate each direction in an iterable.

    Parameters
    ----------
    directions : Iterable[Direction]
        Directions to validate.
    **kwargs
        Passed through to :func:`direction`.

    Returns
    -------
    bool
        ``True`` if every element is a valid
        :class:`~pyphi.direction.Direction`.
    """
    return all(direction(d, **kwargs) for d in directions)


def _coerce_direction(direction: Any, *, allow_bi: bool = False) -> Direction:
    """Canonicalize directions supplied as enum members or by value."""
    if direction is Direction.CAUSE or direction is Direction.EFFECT:
        return direction
    try:
        resolved = None if isinstance(direction, bool) else Direction(direction)
    except (TypeError, ValueError):
        resolved = None
    if resolved is None or (resolved is Direction.BIDIRECTIONAL and not allow_bi):
        allowed = (
            "Direction.CAUSE, Direction.EFFECT or Direction.BIDIRECTIONAL"
            if allow_bi
            else "Direction.CAUSE or Direction.EFFECT"
        )
        raise ValueError(f"direction must be {allowed}; got {direction!r}")
    return resolved


def direction(direction: Direction, allow_bi: bool = False) -> bool:
    """Validate that the given direction is one of the allowed constants.

    Parameters
    ----------
    direction : Direction
        Direction to validate.
    allow_bi : bool
        Whether the bidirectional arrow is also allowed.

    Returns
    -------
    bool
        ``True`` if the direction is valid.

    Raises
    ------
    ValueError
        If the direction is not one of the allowed constants.
    """
    _coerce_direction(direction, allow_bi=allow_bi)
    return True


def connectivity_matrix(cm: np.ndarray) -> bool:
    """Validate the given connectivity matrix."""
    # Special case for empty matrices.
    if cm.size == 0:
        return True
    if cm.ndim != 2:
        raise ValueError("Connectivity matrix must be 2-dimensional.")
    if cm.shape[0] != cm.shape[1]:
        raise ValueError("Connectivity matrix must be square.")
    if cm.dtype == np.bool_:
        return True
    if not np.all((cm == 1) | (cm == 0)):
        raise ValueError("Connectivity matrix must contain only binary values.")
    return True


def connectivity(cm: np.ndarray, factored_tpm: FactoredTPM) -> bool:
    """Validate that a connectivity matrix is not under-specified.

    An edge ``a -> b`` that the TPM implies (factor ``b`` depends on input
    ``a``) but ``cm`` omits would be silently marginalized out during node
    construction and excluded from purview search, under-counting phi. Such
    omissions are rejected. Over-specification (declaring an edge the TPM does
    not use) is permitted — it only widens the search.
    """
    inferred = factored_tpm.infer_cm()
    cm_arr = np.asarray(cm)
    missing = np.argwhere((inferred == 1) & (cm_arr == 0))
    if missing.size:
        edges = ", ".join(f"{int(a)} -> {int(b)}" for a, b in missing)
        raise ValueError(
            "Connectivity matrix is under-specified: the TPM implies "
            f"edge(s) {edges} that the connectivity matrix omits. These "
            "dependencies would be silently marginalized out, under-counting "
            "phi. Add the edge(s) to the connectivity matrix, or allow a "
            "permissive matrix with pyphi.config.validate_connectivity = False "
            "(or pyphi.config.override(validate_connectivity=False))."
        )
    return True


def unit_labels(unit_labels: Sequence[str], unit_indices: Sequence[int]) -> None:
    """Validate that there is one unique string label for each unique node index.

    Raises
    ------
    ValueError
        If a label is not a string, the labels and indices differ in length,
        a label or index is repeated, a label is empty, or an index is not a
        nonnegative integer.
    """
    not_text = [label for label in unit_labels if not isinstance(label, str)]
    if not_text:
        raise ValueError(
            f"node labels must be str; got {not_text!r}. An integer refers to "
            "a unit by its index, so labels are text, such as ('A', 'B')."
        )
    if len(unit_labels) != len(unit_indices):
        raise ValueError(f"Labels {unit_labels} must label every node {unit_indices}.")

    if len(unit_labels) != len(set(unit_labels)):
        raise ValueError(f"Labels {unit_labels} must be unique.")

    bad_indices = [
        idx
        for idx in unit_indices
        if isinstance(idx, bool)
        or not isinstance(idx, (int, np.integer))
        or int(idx) < 0
    ]
    if bad_indices:
        raise ValueError(
            f"Node indices must be non-negative integers; got {bad_indices!r}."
        )

    if len(unit_indices) != len(set(unit_indices)):
        raise ValueError(f"Node indices {unit_indices} must be unique.")


def substrate(n: Substrate) -> bool:
    """Validate a :class:`~pyphi.substrate.Substrate`.

    Checks the FactoredTPM and connectivity matrix.
    """
    from pyphi.core.tpm.factored import FactoredTPM

    factored = n.factored_tpm
    if not isinstance(factored, FactoredTPM):
        raise ValueError("substrate.factored_tpm must be a FactoredTPM")
    connectivity_matrix(n.cm)
    if n.cm.shape[0] != n.size:
        raise ValueError(
            "Connectivity matrix must be NxN, where N is the "
            "number of nodes in the substrate."
        )
    if config.infrastructure.validate_connectivity:
        connectivity(n.cm, factored)
    return True


def is_substrate(substrate: object) -> None:
    """Validate that the argument is a :class:`~pyphi.substrate.Substrate`."""
    from . import Substrate

    if not isinstance(substrate, Substrate):
        raise ValueError(
            "Input must be a Substrate (perhaps you passed a System instead?)"
        )


def state_index(value: Any) -> int:
    """Return the integer index of one state entry.

    Parameters
    ----------
    value : int or bool
        A positional index, including a NumPy integer or Boolean.

    Returns
    -------
    int
        The index as a Python integer. Boolean values denote positions
        zero and one so they cannot be interpreted as NumPy masks.

    Raises
    ------
    TypeError
        If the entry is neither a Boolean nor an integer index.
    """
    if type(value) is int:
        return value
    if isinstance(value, np.bool_):
        return int(value)
    return operator.index(value)


def state_indices(state: Sequence[int]) -> tuple[int, ...]:
    """Return a tuple of Python integer positions, preserving native tuples.

    Parameters
    ----------
    state : Sequence[int]
        State entries, in the order of the corresponding units.

    Returns
    -------
    tuple of int
        One integer per unit. Alphabet bounds are checked by
        :func:`unit_states` when the substrate is known.
    """
    if type(state) is tuple:
        for value in state:
            if type(value) is not int:
                break
        else:
            return state
    return tuple(map(state_index, state))


def unit_states(
    state: Sequence[int],
    alphabet_sizes: Sequence[int],
    units: Sequence[int] | None = None,
) -> None:
    """Check that each state entry is a valid index into its node's alphabet.

    Parameters
    ----------
    state : Sequence[int]
        Per-node state indices.
    alphabet_sizes : Sequence[int]
        Alphabet sizes for the whole substrate.
    units : Sequence[int], optional
        The units for which positions are given, in state order.
        If omitted, the state must cover the whole substrate.
    """
    if units is not None:
        if len(state) != len(units):
            raise ValueError(
                f"a state of {len(state)} entries was given with "
                f"{len(units)} units {units}; provide one entry per unit"
            )
    elif len(state) != len(alphabet_sizes):
        raise ValueError(
            f"State length {len(state)} does not match alphabet_sizes length "
            f"{len(alphabet_sizes)}."
        )
    for i, s in enumerate(state):
        k = alphabet_sizes[i if units is None else units[i]]
        if not (0 <= s < k):
            unit = i if units is None else units[i]
            raise ValueError(
                f"Invalid state: state[{i}]={s} is not in [0, {k}) for "
                f"unit {unit} with alphabet size {k}."
            )


def state_length(state: Sequence[int], size: int) -> bool:
    """Check that the state is a sequence with one entry per substrate unit."""
    if isinstance(state, (str, bytes, Mapping)) or not isinstance(
        state, (Sequence, np.ndarray)
    ):
        raise TypeError(
            "a state is a sequence with one entry per unit of the substrate, "
            f"such as {(1,) + (0,) * (size - 1)}; got {state!r}"
        )
    if len(state) != size:
        raise ValueError(
            f"state {tuple(state)} has {len(state)} entries but the substrate "
            f"has {size} units; a state has one entry per unit of the "
            "substrate, including the background units outside the candidate "
            "system"
        )
    return True


def transition_states(
    substrate: Any,
    before_state: Sequence[int],
    after_state: Sequence[int],
) -> None:
    """Raise if the observed state pair is impossible under the dynamics.

    Every unit's ``after_state`` must have nonzero probability given the
    full ``before_state``: the Realization principle of Albantakis et al.
    (2019) [1]_, Section 2.2, requires p(v_t | v_{t−1}) > 0 for a transition
    to be defined.

    Parameters
    ----------
    substrate : Substrate
        The substrate whose dynamics define transition probabilities.
    before_state : tuple[int]
        The state of the substrate at time t−1.
    after_state : tuple[int]
        The state of the substrate at time t.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If ``p(after_state | before_state) = 0`` under the substrate's
        factored TPM.
    ValueError
        If either state has the wrong length or is outside the alphabet.

    References
    ----------
    .. [1] Albantakis L, Marshall W, Hoel E, Tononi G. (2019).
       What caused what? A quantitative account of actual causation using
       dynamical causal networks. *Entropy*, 21 (5), 459.
       https://doi.org/10.3390/e21050459
    """
    factored = substrate.factored_tpm
    state_length(before_state, substrate.size)
    state_length(after_state, substrate.size)
    unit_states(before_state, factored.alphabet_sizes)
    unit_states(after_state, factored.alphabet_sizes)
    _transition_support(factored, before_state, after_state, range(factored.n_units))


def _transition_support(
    factored: FactoredTPM,
    before_state: Sequence[int],
    after_state: Sequence[int],
    effects: Iterable[int],
    *,
    fixed: frozenset[int] | None = None,
) -> None:
    """Check the observed outputs without forming a product or a repertoire.

    By default all inputs are fixed. With noised background, each receiver
    averages its omitted parents independently (Albantakis et al. 2019,
    Eq. 3). The average is positive iff any compatible entry is positive.
    """
    for unit in effects:
        if fixed is None:
            possible = factored._factor_at(unit, before_state)[after_state[unit]] > 0
        else:
            parents = factored.parents(unit)
            row = tuple(before_state[i] if i in fixed else slice(None) for i in parents)
            possible = np.any(
                factored.compact_factor(unit)[(*row, after_state[unit])] > 0
            )
        if not possible:
            raise exceptions.TransitionUnreachableError(
                tuple(before_state), tuple(after_state)
            )


def _state_in_image(tpm: Any, state: Sequence[int]) -> bool:
    """Whether some input gives every requested output positive probability."""
    from .core.tpm._support import has_predecessor

    return has_predecessor(tpm, state)


def state_reachable(system: System) -> None:
    """Raise :class:`~pyphi.exceptions.StateUnreachableForwardsError` if the
    state is unreachable.

    1. Substrate-level: the marginal probability
       ``P(state) = Σ_{s_t} ∏_i factor_i(s_t)[state[i]]`` must be positive
       under the substrate's joint factored TPM.
    2. Subsystem-level, under ``CONDITION_CURRENT_STATE`` only: the
       subsystem's component of the state must be producible with the
       background's past held at its current state. Some past state of the
       *subsystem* must transition to the subsystem's ``proper_state`` with
       nonzero probability.

    Under ``CAUSAL_MARGINALIZATION``, check 1 is sufficient: the
    background's past states are weighted by their probability given the
    current state (Albantakis et al. 2023, Eq. 4), so if some past universe
    state produces the current one, the cause TPM gives the system's state
    positive probability from that past state. Holding the background fixed
    on the cause side is the convention Albantakis et al. (2023) replaced
    because it makes reachable states unreachable (S2 Text, "Background
    Conditions").
    """
    substrate = system.substrate
    tpm = getattr(substrate, "factored_tpm", None)
    if tpm is None:
        tpm = substrate.joint_tpm()
    if not _state_in_image(tpm, system.state):
        raise exceptions.StateUnreachableForwardsError(system.state)

    # Subsystem-level: only when the background's past is held at its
    # current state.
    if (
        system._resolved_background_conditioning() == "CONDITION_CURRENT_STATE"
        and not _proper_state_in_image_of_conditioned_tpm(system)
    ):
        raise exceptions.StateUnreachableForwardsError(system.state)


def _proper_state_in_image_of_conditioned_tpm(system: System) -> bool:
    """Whether the subsystem's ``proper_state`` is in the image of the
    background-conditioned effect dynamics.

    ``proper_effect_marginal`` is a FactoredTPM with one factor per system
    output unit (background fixed at the external state, background input
    dims dropped). The state is in the image iff some system-input
    configuration assigns positive joint probability to ``proper_state`` —
    i.e. every system factor gives positive probability to its component
    of ``proper_state`` for that input. Works for any per-unit alphabet
    size.
    """
    proper = system.proper_effect_marginal
    proper_state = system.proper_state
    return _state_in_image(proper, proper_state)


def system_partition(partition: _PartitionBase, unit_indices: Sequence[int]) -> None:
    """Check that the partition covers only the given nodes."""
    if set(partition.indices) != set(unit_indices):
        raise ValueError(
            f"{partition} nodes are not equal to system nodes {unit_indices}"
        )


def system(s: System) -> bool:
    """Validate a :class:`~pyphi.system.System`.

    Checks its state and partition.
    """
    unit_states(s.state, s.substrate.factored_tpm.alphabet_sizes)
    system_partition(s.partition, s.partition_indices)
    if config.infrastructure.validate_system_states:
        state_reachable(s)
    return True


def relata(relata: Iterable[object] | None) -> None:
    """Validate a set of relata."""
    if not relata:
        raise ValueError("relata cannot be empty")


def non_overlapping(complexes: Iterable[Any]) -> bool:
    """Validate that complexes have pairwise-disjoint units (exclusion).

    The exclusion postulate requires that no unit belongs to more than one
    complex.

    Parameters
    ----------
    complexes : Iterable
        Objects exposing ``unit_indices``.

    Returns
    -------
    bool
        ``True`` if the complexes are pairwise node-disjoint.

    Raises
    ------
    ValueError
        If any two of ``complexes`` share a unit.
    """
    seen: set[int] = set()
    for c in complexes:
        units = set(c.unit_indices or ())
        overlap = units & seen
        if overlap:
            raise ValueError(
                f"Exclusion violated: unit(s) {sorted(overlap)} belong to more "
                f"than one complex."
            )
        seen.update(units)
    return True
