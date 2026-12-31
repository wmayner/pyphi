# validate.py
"""Checks of user input.

Each function raises an exception describing why its argument is invalid. A function
that returns a value returns it only if the argument is valid.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from . import exceptions
from .direction import Direction

if TYPE_CHECKING:
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.models.partitions import _PartitionBase
    from pyphi.system import System

# pylint: disable=redefined-outer-name


def _coerce_direction(direction: Any, *, allow_bi: bool = False) -> Direction:
    """Return a direction that is given as itself or as its integer value."""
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
    """Check that a value is a direction.

    Parameters
    ----------
    direction : Direction
        The value to check.
    allow_bi : bool, optional
        Whether to accept ``Direction.BIDIRECTIONAL``. The default is not to.

    Returns
    -------
    bool
        ``True``.

    Raises
    ------
    ValueError
        If the value is not an allowed direction.
    """
    _coerce_direction(direction, allow_bi=allow_bi)
    return True


def connectivity_matrix(cm: np.ndarray, n_units: int | None = None) -> bool:
    """Check that a connectivity matrix is square and that its entries are 0 or 1.

    Parameters
    ----------
    cm : numpy.ndarray
        The matrix.
    n_units : int, optional
        The number of units that it must describe. By default, any number.

    Returns
    -------
    bool
        ``True``.

    Raises
    ------
    ValueError
        If the matrix is not square, has other entries, or has a different number
        of units.
    """
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"the connectivity matrix must be square; got shape {cm.shape}")
    if n_units is not None and len(cm) != n_units:
        raise ValueError(
            f"the connectivity matrix has shape {cm.shape}, but the TPM describes "
            f"{n_units} units, so it needs shape {(n_units, n_units)}"
        )
    if not np.all((cm == 1) | (cm == 0)):
        raise ValueError("the connectivity matrix must contain only 0 and 1")
    return True


def connectivity(cm: np.ndarray, tpm: FactoredTPM) -> bool:
    """Check that a connectivity matrix has every connection that a TPM implies.

    The TPM implies a connection from unit ``i`` to unit ``j`` if the probabilities of
    unit ``j``'s next state depend on the state of unit ``i``. The matrix can have
    connections that the TPM does not use.

    Parameters
    ----------
    cm : numpy.ndarray
        The connectivity matrix.
    tpm : FactoredTPM
        The TPM.

    Returns
    -------
    bool
        ``True``.

    Raises
    ------
    ValueError
        If a connection is missing. The message lists the missing ones.
    """
    implied = tpm.infer_cm() == 1
    cm = np.asarray(cm)
    missing = np.argwhere(implied & (cm == 0))
    if missing.size:
        names = tpm.unit_labels or range(tpm.n_units)
        connections = ", ".join(f"{names[i]} -> {names[j]}" for i, j in missing)
        if np.any(implied & (cm.T == 0)):
            remedy = "Add them, or leave out `cm=`"
        else:
            remedy = "The transposed matrix has them all, so give `cm.T`"
        raise ValueError(
            f"Connectivity matrix is under-specified: it omits {connections}, which "
            "the TPM implies. cm[i][j] = 1 means that unit i is an input to unit j. "
            f"{remedy}. To average over the states of the omitted inputs instead, which "
            "gives the φ of another network, set "
            "pyphi.config.validate_connectivity = False."
        )
    return True


def unit_labels(unit_labels: Sequence[str], unit_indices: Sequence[int]) -> None:
    """Check that each unit has one label and that no two labels are equal.

    Parameters
    ----------
    unit_labels : sequence of str
        The labels.
    unit_indices : sequence of int
        The indices of the units, in the same order.

    Raises
    ------
    ValueError
        If a label is not a string or is empty, if a label or an index occurs twice, if
        two labels differ only in case (which encodes the state of a unit), if the
        number of labels does not match the number of units, or if an index is not a
        nonnegative integer.
    """
    not_text = [
        label for label in unit_labels if not isinstance(label, str) or not label
    ]
    if not_text:
        raise ValueError(
            f"unit labels must be nonempty strings; got {not_text!r}. An integer "
            "refers to a unit by its index, so labels are text, such as ('A', 'B')."
        )
    if len(unit_labels) != len(unit_indices):
        raise ValueError(
            f"each unit needs one label; got {len(unit_labels)} labels for "
            f"{len(unit_indices)} units: {tuple(unit_labels)}"
        )
    if len(unit_labels) != len(set(unit_labels)):
        raise ValueError(f"unit labels must be unique; got {tuple(unit_labels)}")
    if len(unit_labels) != len({label.casefold() for label in unit_labels}):
        raise ValueError(
            "unit labels must differ in more than their case, because PyPhi writes the "
            f"label of a unit in lower case when it is OFF; got {tuple(unit_labels)}"
        )
    bad_indices = [
        idx
        for idx in unit_indices
        if isinstance(idx, (bool, np.bool_))
        or not isinstance(idx, Integral)
        or int(idx) < 0
    ]
    if bad_indices:
        raise ValueError(
            f"unit indices must be non-negative integers; got {bad_indices!r}"
        )
    if len(unit_indices) != len(set(unit_indices)):
        raise ValueError(f"unit indices must be unique; got {tuple(unit_indices)}")


def is_substrate(substrate: object) -> None:
    """Check that a value is a :class:`~pyphi.substrate.Substrate`.

    Parameters
    ----------
    substrate : object
        The value to check.

    Raises
    ------
    ValueError
        If it is not, as when a :class:`~pyphi.system.System` is given instead.
    """
    from . import Substrate

    if not isinstance(substrate, Substrate):
        raise ValueError(
            "Input must be a Substrate (perhaps you passed a System instead?)"
        )


def state_index(value: Any) -> int:
    """Return the state of one unit as a Python integer.

    Parameters
    ----------
    value : int or bool
        The state, as an index. NumPy integers and booleans are accepted.

    Returns
    -------
    int
        The index. ``False`` and ``True`` become 0 and 1, because NumPy treats a
        boolean index as a mask.

    Raises
    ------
    TypeError
        If the value is neither an integer nor a boolean.
    """
    if type(value) is int:
        return value
    if isinstance(value, np.bool_):
        return int(value)
    return operator.index(value)


def state_indices(state: Sequence[int]) -> tuple[int, ...]:
    """Return the states of some units as a tuple of Python integers.

    Parameters
    ----------
    state : sequence of int
        The state of each unit, as an index.

    Returns
    -------
    tuple of int
        The same states. Whether each unit has that many states is not checked.

    Raises
    ------
    TypeError
        If an entry is neither an integer nor a boolean.
    """
    if type(state) is tuple:
        for value in state:
            if type(value) is not int:
                break
        else:
            return state
    return tuple(map(state_index, state))


def _unit_state(value: Any, states: Sequence[Any], unit: int) -> int:
    """Return the position of a unit's state, given as its position or its name."""
    if isinstance(value, str):
        if value in states:
            return states.index(value)
    elif value in range(len(states)):
        return int(value)
    names = ", ".join(map(repr, states))
    if isinstance(states[0], str):
        names += f", or by position 0 to {len(states) - 1}"
    raise ValueError(
        f"Invalid state: unit {unit} has no state {value!r}. Its states are {names}."
    )


def _coerce_state(
    state: Sequence[Any],
    state_space: Sequence[Sequence[Any]] | Mapping[int, Sequence[Any]],
    units: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Return the position of each unit's state in the unit's list of states.

    An integer is a position already, and a string is the name of a state.
    ``state_space`` has the states of every unit of the substrate. ``units`` are the
    units that ``state`` describes, in the same order. By default, it describes all.
    """
    if units is None:
        state_length(state, len(state_space))
        units = range(len(state_space))
    elif not _has_entries(state) or len(state) != len(units):
        raise ValueError(
            f"the state of units {tuple(units)} must have one entry per unit, "
            f"such as {(0,) * len(units)}; got {state!r}"
        )
    return tuple(
        [
            _unit_state(value, state_space[unit], unit)
            for value, unit in zip(state, units, strict=True)
        ]
    )


def _has_entries(state: object) -> bool:
    """Return whether a state is a sequence, and not a single string."""
    # The check is faster for the types that come before Sequence.
    return isinstance(state, (tuple, list, np.ndarray, Sequence)) and not isinstance(
        state, (str, bytes)
    )


def state_length(state: Sequence[int], size: int) -> bool:
    """Check that a state has one entry for each unit of a substrate.

    Parameters
    ----------
    state : sequence of int
        The state.
    size : int
        The number of units in the substrate.

    Returns
    -------
    bool
        ``True``.

    Raises
    ------
    TypeError
        If the state is not a sequence or an array, or is a string or a mapping.
    ValueError
        If it has the wrong length.
    """
    if not _has_entries(state):
        raise TypeError(
            "a state is a sequence with one entry per unit of the substrate, "
            f"such as {(1,) + (0,) * (size - 1)}; got {state!r}"
        )
    if len(state) != size:
        raise ValueError(
            f"state {tuple(state)} has {len(state)} entries but the substrate "
            f"has {size} units; a state has one entry per unit of the "
            "substrate, including the background units outside the candidate "
            "system, whose units are given as subset="
        )
    return True


def transition_states(
    substrate: Any,
    before_state: Sequence[int],
    after_state: Sequence[int],
) -> None:
    """Check that a substrate can go from one state to another in one step.

    Each unit's state in ``after_state`` must have a positive probability given
    ``before_state``. Actual causation is defined only for such transitions (Albantakis
    et al. 2019 [1]_, Section 2.2).

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    before_state : sequence of int or str
        The state of every unit at time t−1.
    after_state : sequence of int or str
        The state of every unit at time t.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If the transition is impossible.
    ValueError
        If a state has the wrong length, or a unit does not have that many states.

    References
    ----------
    .. [1] Albantakis L, Marshall W, Hoel E, Tononi G. (2019).
       What caused what? A quantitative account of actual causation using
       dynamical causal networks. *Entropy*, 21 (5), 459.
       https://doi.org/10.3390/e21050459
    """
    before_state = _coerce_state(before_state, substrate.state_space)
    after_state = _coerce_state(after_state, substrate.state_space)
    _transition_support(substrate, before_state, after_state, substrate.unit_indices)


def _transition_support(
    substrate: Any,
    before_state: Sequence[int],
    after_state: Sequence[int],
    effects: Iterable[int],
    *,
    fixed: frozenset[int] | None = None,
) -> None:
    """Raise an error unless each unit in ``effects`` can go to its later state.

    All inputs are held in their earlier states by default. If ``fixed`` is given, only
    the inputs in it are held, and each unit's probabilities are averaged over its other
    inputs (Albantakis et al. 2019, Eq. 2). The average is positive if any of its terms
    is.
    """
    factored = substrate.tpm
    impossible = []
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
            impossible.append(unit)
    if impossible:
        before_state, after_state = tuple(before_state), tuple(after_state)
        states = ", ".join(
            f"{substrate.unit_labels[unit]}={after_state[unit]}" for unit in impossible
        )
        raise exceptions.TransitionUnreachableError(
            before_state,
            after_state,
            f"The transition {before_state} -> {after_state} is impossible. These "
            f"states have zero probability given the first state: {states}.",
        )


def _state_in_image(tpm: FactoredTPM, state: Sequence[int]) -> bool:
    """Return whether some previous state can lead to a given state of all units."""
    from .core.tpm._support import has_predecessor

    return has_predecessor(tpm, state)


def state_reachable(system: System) -> None:
    """Check that the current state of a system can occur.

    At least one previous state of the whole substrate must lead to the substrate's
    current state with positive probability. If causes are computed with the background
    units in their current states
    (``background_conditioning="CONDITION_CURRENT_STATE"``), at least one previous state
    of the system's own units must also lead to the system's state while the background
    units are held there.

    Parameters
    ----------
    system : System
        The system.

    Raises
    ------
    pyphi.exceptions.StateUnreachableForwardsError
        If the state cannot occur.

    Notes
    -----
    A state that can occur in the substrate can become impossible when the background
    units are held in their current states. IIT 4.0 avoids this by averaging over the
    background units' previous states, given the current state of the substrate
    (Albantakis et al. 2023, Eq. 4 and S2 Text, "Background Conditions").
    """
    if not _state_in_image(system.substrate.tpm, system.state):
        raise exceptions.StateUnreachableForwardsError(system.state)

    # Subsystem-level: only when the background's past is held at its
    # current state.
    if (
        system._resolved_background_conditioning() == "CONDITION_CURRENT_STATE"
        and not _proper_state_in_image_of_conditioned_tpm(system)
    ):
        raise exceptions.StateUnreachableForwardsError(system.state)


def _proper_state_in_image_of_conditioned_tpm(system: System) -> bool:
    """Return whether a system's state can occur with the background held in its state.

    It can if some previous state of the system's units gives each of them a positive
    probability of its current state.
    """
    proper = system.proper_effect_marginal
    proper_state = system.proper_state
    return _state_in_image(proper, proper_state)


def system_partition(partition: _PartitionBase, unit_indices: Sequence[int]) -> None:
    """Check that a partition divides exactly the given units.

    Parameters
    ----------
    partition : DirectedBipartition or other system partition
        The partition.
    unit_indices : sequence of int
        The indices of the system's units.

    Raises
    ------
    TypeError
        If it is not a partition.
    ValueError
        If the partition contains any other unit or lacks one of these.
    """
    indices = getattr(partition, "indices", None)
    if indices is None:
        raise TypeError(
            "the partition of a system must be an object such as "
            f"pyphi.models.DirectedBipartition; got {partition!r}"
        )
    if set(indices) != set(unit_indices):
        raise ValueError(
            f"the partition is one of units {tuple(indices)}, but the "
            f"system consists of units {tuple(unit_indices)}"
        )


def non_overlapping(complexes: Iterable[Any]) -> bool:
    """Check that no unit belongs to more than one complex.

    The exclusion postulate of IIT requires this.

    Parameters
    ----------
    complexes : iterable
        The complexes, each with an attribute ``unit_indices``.

    Returns
    -------
    bool
        ``True``.

    Raises
    ------
    ValueError
        If two complexes share a unit.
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
