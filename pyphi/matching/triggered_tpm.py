"""How a system responds to each stimulus, as probabilities of its states."""

from __future__ import annotations

import itertools
import math
from dataclasses import KW_ONLY
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import numerics
from pyphi import utils
from pyphi import validate
from pyphi._units import as_integer
from pyphi.core.tpm.factored import _repair_roundoff
from pyphi.core.tpm.factored import first_improbable_entry
from pyphi.core.tpm.factored import probability_tolerance
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.labels import UnitLabels
from pyphi.models.pandas import ToPandasMixin
from pyphi.serializable import Serializable

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True, eq=False, repr=False)
class TriggeredTPM(Displayable, ToPandasMixin, Serializable):
    """The probability of each response of a system to each stimulus.

    This is Pr(Sₜ = s | ∂S_{t−τ} = x), where x is the state of the sensory
    interface at the stimulus and s the state of the system τ updates later. It
    gives the two probabilities that a triggering coefficient compares
    (Mayner, Juel & Tononi 2024, Section 2.3.1): :meth:`conditional_probability` p
    and :meth:`marginal_probability` q. Obtain it from
    :meth:`.PerceptualSystem.triggered_tpm`.

    Attributes
    ----------
    array : numpy.ndarray
        The probabilities. ``array[x + s]`` is the probability of system state
        ``s`` given stimulus ``x``, both tuples with one state per unit. There is
        one axis for each sensory unit, followed by one for each system unit.
    sensory_indices : tuple[int, ...]
        The units of the sensory interface, in the order of their axes.
    system_indices : tuple[int, ...]
        The units of the system, in the order of their axes.
    unit_labels : UnitLabels
        The labels of the substrate's units.
    """

    array: np.ndarray
    _: KW_ONLY
    sensory_indices: tuple[int, ...]
    system_indices: tuple[int, ...]
    unit_labels: UnitLabels

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __post_init__(self) -> None:
        sensory, system = _interface_indices(
            self.unit_labels, self.sensory_indices, self.system_indices
        )
        arr = np.array(self.array, order="C", dtype=float, copy=True)
        if arr.ndim != len(sensory) + len(system) or any(size < 1 for size in arr.shape):
            raise ValueError(
                "expected one nonempty response axis per sensory and system unit"
            )
        tolerance = probability_tolerance()
        if first_improbable_entry(arr, tolerance) is not None:
            raise ValueError("expected finite response probabilities in [0, 1]")
        rows = arr.reshape(-1, math.prod(arr.shape[len(sensory) :]))
        if not np.allclose(rows.sum(axis=-1), 1.0, atol=tolerance, rtol=0):
            raise ValueError("response probabilities must sum to one for each stimulus")
        arr = _repair_roundoff(rows).reshape(arr.shape)
        arr.flags.writeable = False
        object.__setattr__(self, "array", arr)
        object.__setattr__(self, "sensory_indices", sensory)
        object.__setattr__(self, "system_indices", system)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TriggeredTPM):
            return NotImplemented
        return (
            self.sensory_indices == other.sensory_indices
            and self.system_indices == other.system_indices
            and self.unit_labels == other.unit_labels
            and np.array_equal(self.array, other.array)
        )

    @property
    def sensory_alphabet_sizes(self) -> tuple[int, ...]:
        """The number of states of each unit of the sensory interface."""
        return tuple(self.array.shape[: len(self.sensory_indices)])

    @property
    def system_alphabet_sizes(self) -> tuple[int, ...]:
        """The number of states of each system unit."""
        return tuple(self.array.shape[len(self.sensory_indices) :])

    @cached_property
    def _system_pos(self) -> dict[int, int]:
        return {unit: pos for pos, unit in enumerate(self.system_indices)}

    @cached_property
    def _marginal_cache(self) -> dict[tuple[int, ...], np.ndarray]:
        return {}

    @property
    def stimuli(self) -> tuple[tuple[int, ...], ...]:
        """Every state of the sensory interface, in little-endian order."""
        return tuple(utils.all_states(self.sensory_alphabet_sizes))

    def row(self, stimulus: tuple[int, ...]) -> np.ndarray:
        """The probability of each system state in response to one stimulus.

        Parameters
        ----------
        stimulus : tuple[int, ...]
            The state of each unit of the sensory interface.

        Returns
        -------
        numpy.ndarray
            The distribution over system states, with one axis per system unit.
        """
        indices = validate.state_indices(stimulus)
        validate.unit_states(indices, self.sensory_alphabet_sizes)
        return self.array[indices]

    def argmax_states(self, stimulus: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        """The most probable responses to a stimulus, including all that are tied.

        Parameters
        ----------
        stimulus : tuple[int, ...]
            The state of each unit of the sensory interface.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            The system states whose probability equals the largest one up to
            ``config.numerics.precision``, in little-endian order.
        """
        row = self.row(stimulus)
        flat = row.ravel(order="F")
        tied = np.flatnonzero(numerics.eq_mask(flat, float(flat.max())))
        states = np.unravel_index(tied, row.shape, order="F")
        return tuple(tuple(int(v) for v in state) for state in zip(*states, strict=True))

    def argmax_state(self, stimulus: tuple[int, ...]) -> tuple[int, ...]:
        """The most probable response to a stimulus.

        Parameters
        ----------
        stimulus : tuple[int, ...]
            The state of each unit of the sensory interface.

        Returns
        -------
        tuple[int, ...]
            The state of each system unit. If several states tie, this is the first
            in little-endian order; :meth:`argmax_states` lists all of them.
        """
        return self.argmax_states(stimulus)[0]

    def _canonical_mechanism_state(
        self, mechanism: Any, state: Any
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Validate and sort ``(mechanism, state)`` pairs in unit-index order."""
        resolved = _coerce_ordered_indices(self.unit_labels, "mechanism", mechanism)
        sys_pos = self._system_pos
        if not all(m in sys_pos for m in resolved):
            raise ValueError(
                f"mechanism {resolved} is not a subset of system_indices "
                f"{self.system_indices}"
            )
        values = validate.state_indices(state)
        validate.unit_states(
            values, self.system_alphabet_sizes, tuple(sys_pos[m] for m in resolved)
        )
        pairs = sorted(zip(resolved, values, strict=True))
        return tuple(m for m, _ in pairs), tuple(s for _, s in pairs)

    def _marginalize_system(
        self, distribution: np.ndarray, mechanism: Any, state: Any
    ) -> float:
        """Return Pr(mechanism = state) from a distribution over the system axes.

        Sums out the system units not in ``mechanism``. Requires ``mechanism``
        to be a subset of ``system_indices`` (without duplicates) and ``state``
        to match its length; the (mechanism, state) pairs may be given in any
        order. Unit labels are accepted alongside integer indices.
        """
        canon_mech, canon_state = self._canonical_mechanism_state(mechanism, state)
        sys_pos = self._system_pos
        keep = {sys_pos[m] for m in canon_mech}
        sum_axes = tuple(a for a in range(len(self.system_indices)) if a not in keep)
        reduced = distribution.sum(axis=sum_axes) if sum_axes else distribution
        return float(reduced[canon_state])

    def conditional_probability(
        self, mechanism: Any, state: Any, stimulus: Any
    ) -> float:
        """p, the probability of a mechanism's state given a stimulus.

        Parameters
        ----------
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels.
        state : tuple[int, ...]
            The state of each unit in ``mechanism``, in the same order.
        stimulus : tuple[int, ...]
            The state of each unit of the sensory interface.

        Returns
        -------
        float
            Pr(Mₜ = m | ∂S_{t−τ} = x).
        """
        return self._marginalize_system(self.row(stimulus), mechanism, state)

    def marginal_probability(self, mechanism: Any, state: Any) -> float:
        """q, the probability of a mechanism's state averaged over all stimuli.

        Every stimulus has equal weight, whatever its probability in the environment
        (Mayner, Juel & Tononi 2024, Section 2.3.1).

        Parameters
        ----------
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels.
        state : tuple[int, ...]
            The state of each unit in ``mechanism``, in the same order.

        Returns
        -------
        float
            Pr(Mₜ = m).
        """
        canon_mech, canon_state = self._canonical_mechanism_state(mechanism, state)
        reduced = self._marginal_cache.get(canon_mech)
        if reduced is None:
            sys_pos = self._system_pos
            keep = {sys_pos[m] for m in canon_mech}
            sum_axes = tuple(a for a in range(len(self.system_indices)) if a not in keep)
            reduced = self._marginal.sum(axis=sum_axes) if sum_axes else self._marginal
            self._marginal_cache[canon_mech] = reduced
        return float(reduced[canon_state])

    @cached_property
    def _marginal(self) -> np.ndarray:
        """The system-state distribution under a uniform prior over stimuli."""
        return self.array.mean(axis=tuple(range(len(self.sensory_indices))))

    def _to_pandas(self) -> pd.DataFrame:
        """Labeled view: rows = stimulus states, columns = system states,
        values = Pr(s | x)."""
        import pandas as pd

        from pyphi.models.pandas import state_multiindex

        index = state_multiindex(
            self.unit_labels, self.sensory_indices, self.sensory_alphabet_sizes
        )
        columns = state_multiindex(
            self.unit_labels, self.system_indices, self.system_alphabet_sizes
        )
        # Both sensory and system axes are ordered little-endian (first unit
        # varying fastest), which matches Fortran-order reshape directly.
        data = self.array.reshape((len(index), len(columns)), order="F")
        return pd.DataFrame(data, index=index, columns=columns)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        n_stimuli = math.prod(self.sensory_alphabet_sizes)
        n_sys_states = math.prod(self.system_alphabet_sizes)
        sensory_labels = ", ".join(
            map(str, self.unit_labels.indices2labels(self.sensory_indices))
        )
        system_labels = ", ".join(
            map(str, self.unit_labels.indices2labels(self.system_indices))
        )
        rows = (
            Row("Sensory interface", f"{sensory_labels} {self.sensory_indices}"),
            Row("System units", f"{system_labels} {self.system_indices}"),
            Row("Stimuli", f"{n_stimuli} {self.sensory_alphabet_sizes}"),
            Row("System states", f"{n_sys_states} {self.system_alphabet_sizes}"),
        )
        return Description(
            title="TriggeredTPM",
            sections=(Section(rows=rows),),
            compact=f"TriggeredTPM({n_stimuli} stimuli × {n_sys_states} system states)",
        )


def _full_state(sensory_indices, system_indices, x, s_sys, n):
    full = [0] * n
    for i, xi in zip(sensory_indices, x, strict=True):
        full[i] = xi
    for i, si in zip(system_indices, s_sys, strict=True):
        full[i] = si
    return tuple(full)


def _coerce_ordered_indices(unit_labels, name: str, indices) -> tuple[int, ...]:
    """Resolve unit labels or indices to an integer tuple, preserving order."""
    if indices is None:
        raise TypeError(f"{name} must be a sequence of unit indices or labels")
    try:
        return unit_labels._ordered_indices(indices)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {name} (expected distinct units without duplicates): {exc}"
        ) from exc


def _interface_indices(labels, sensory_indices, system_indices):
    """Resolve and validate both axes before indexing the system factors."""
    sensory = _coerce_ordered_indices(labels, "sensory_indices", sensory_indices)
    system = _coerce_ordered_indices(labels, "system_indices", system_indices)
    if not sensory or not system:
        raise ValueError("system_indices and sensory_indices must be non-empty")
    if not set(sensory).isdisjoint(system):
        raise ValueError("system_indices and sensory_indices must be disjoint")
    _validate_sorted_indices("sensory_indices", sensory)
    _validate_sorted_indices("system_indices", system)
    return sensory, system


def _validate_sorted_indices(name: str, indices) -> None:
    """Raise unless ``indices`` is strictly increasing (sorted, no duplicates).

    Triggered-TPM axes and stimulus/state tuples are positional relative
    to these index tuples, so only the sorted form is unambiguous.
    """
    if not all(a < b for a, b in itertools.pairwise(indices)):
        raise ValueError(
            f"{name} must be strictly increasing (sorted, without "
            f"duplicates); got {tuple(indices)}"
        )


def _validate_sensory_interface(substrate, sensory_indices, system_indices) -> None:
    """Raise unless the sensory interface holds every input to the system.

    The sensory interface is the part of the environment with an effect on
    the system over one update, so an environment unit that the system's TPM
    depends on must belong to it. The triggered-TPM construction gives every
    environment unit outside the interface the state 0, which is harmless
    only when the system does not read that unit.

    Connections are those the TPM implies (``FactoredTPM.infer_cm``), not
    the declared connectivity matrix, which may list connections the TPM
    does not use.
    """
    inferred = np.asarray(substrate.factored_tpm.infer_cm())
    covered = set(sensory_indices) | set(system_indices)
    uncovered = [
        (int(source), int(target))
        for target in system_indices
        for source in np.flatnonzero(inferred[:, target])
        if int(source) not in covered
    ]
    if uncovered:
        labels = substrate.unit_labels
        edges = ", ".join(
            f"{labels[source]} -> {labels[target]}"
            for source, target in sorted(uncovered)
        )
        raise ValueError(
            "the sensory interface must contain every environment unit with a "
            f"connection into the system, but sensory_indices "
            f"{tuple(sensory_indices)} leaves out the source of: {edges}. Add "
            "those units to sensory_indices."
        )


def _factor_distributions_grid(
    factored_tpm: Any,
    sensory_indices: tuple[int, ...],
    system_indices: tuple[int, ...],
) -> list[np.ndarray]:
    """Per-system-unit conditional distributions over ``(stimuli, sys_states, k_i)``.

    For each system unit ``u``, slices axes outside sensory and system units at
    state 0, reorders axes to ``(*sensory_indices, *system_indices, next_state)``,
    reshapes sensory and system axes in little-endian (Fortran) order into
    ``(n_stimuli, n_sys_states, k_u)``.
    """
    sizes = factored_tpm.alphabet_sizes
    n = len(sizes)
    sensory_sizes = tuple(int(sizes[i]) for i in sensory_indices)
    system_sizes = tuple(int(sizes[i]) for i in system_indices)
    n_stimuli = math.prod(sensory_sizes)
    n_sys = math.prod(system_sizes)
    kept_order = (*sensory_indices, *system_indices)
    kept_set = set(kept_order)
    # After dropping non-kept axes via integer index 0, remaining axes appear
    # in ascending substrate index order.
    sorted_kept = sorted(kept_order)
    pos_after_slice = {u: pos for pos, u in enumerate(sorted_kept)}
    perm = (*(pos_after_slice[u] for u in kept_order), len(kept_order))
    target_shape = (*sensory_sizes, *system_sizes)

    grids: list[np.ndarray] = []
    for unit in system_indices:
        factor = factored_tpm.factor(unit)
        k_u = int(sizes[unit])
        # Slice every non-kept axis at 0 (axis may have length 1 when unit is
        # not a parent, so index 0 is always valid).
        idx = tuple(slice(None) if axis in kept_set else 0 for axis in range(n))
        sliced = factor[idx]
        # Transpose into (*sensory_indices, *system_indices, next_state) and
        # broadcast any unit-1 axes to the full sensory × system shape.
        transposed = sliced.transpose(perm)
        broadcast = np.broadcast_to(transposed, (*target_shape, k_u))
        # Reshape sensory and system axes in Fortran order so indices
        # 0..n_stimuli-1 and 0..n_sys-1 follow utils.all_states little-endian
        # order, keeping the trailing next-state axis intact.
        lead = np.moveaxis(broadcast, -1, 0)  # (k_u, *sensory, *system)
        grid = np.empty((n_stimuli, n_sys, k_u), dtype=float)
        for v in range(k_u):
            grid[:, :, v] = lead[v].reshape((n_stimuli, n_sys), order="F")
        grids.append(grid)
    return grids


def _joint_step_matrices(unit_grids: list[np.ndarray]) -> np.ndarray:
    """Build state-by-state system TPMs from per-unit next-state arrays.

    ``unit_grids[i]`` has shape ``(..., n_sys, k_i)``. Returns an array of
    shape ``(..., n_sys, n_sys)`` with next states in little-endian order
    (first system unit varying fastest), matching sequential outer products
    bit-for-bit.
    """
    lead_shape = unit_grids[0].shape[:-1]
    joint = np.ones((*lead_shape, 1), dtype=float)
    for grid in unit_grids:
        # New unit varies slower than all units already folded into ``joint``,
        # matching ``np.multiply.outer(distribution, joint).ravel()``.
        joint = (grid[..., :, None] * joint[..., None, :]).reshape(*lead_shape, -1)
    if joint.min() == 0:
        support = math.prod(np.count_nonzero(grid, axis=-1) for grid in unit_grids)
        if np.any(np.count_nonzero(joint, axis=-1) != support):
            raise FloatingPointError("A positive response probability underflowed")
    return joint


def _lagged(step: np.ndarray, t: int) -> np.ndarray:
    """The ``t``-step state-by-state TPM of a one-step one."""
    if t == 0:
        return np.eye(step.shape[0])
    result = np.linalg.matrix_power(step, t)
    if result.min() == 0 and not np.array_equal(
        result > 0, np.linalg.matrix_power(step > 0, t)
    ):
        raise FloatingPointError("A positive lagged response probability underflowed")
    return result


def _propagate(distribution: np.ndarray, transition: np.ndarray) -> np.ndarray:
    """Apply a transition and verify any zeros by Boolean reachability."""
    result = distribution @ transition
    if result.min() == 0 and not np.array_equal(
        result > 0, (distribution > 0) @ (transition > 0)
    ):
        raise FloatingPointError(
            "A positive propagated response probability underflowed"
        )
    return result


def _uniform_response(transition: np.ndarray) -> np.ndarray:
    """Average over initial states, retaining every attainable response."""
    result = transition.mean(axis=-2)
    if result.min() == 0 and np.any((result == 0) & np.any(transition, axis=-2)):
        raise FloatingPointError("A positive mean response probability underflowed")
    return result


def _response_rows(
    grids: list[np.ndarray],
    noised: np.ndarray | None,
    tau: int,
    clamp: int,
) -> np.ndarray:
    """Propagate a uniform row for short lags, square matrices for long ones."""
    n_stimuli, n_states = grids[0].shape[:2]
    # With 128 states the crossover was between 32 and 64 steps. At
    # 256 states it moved to 256 steps. Stay below the measured crossover.
    direct = n_states >= 128 and tau <= min(n_states, n_states**2 // 512)
    free = tau - clamp
    if not direct and noised is not None:
        noised = _lagged(noised, free)
    if not clamp:
        assert noised is not None
        row = _uniform_response(noised)
        if direct:
            for _ in range(free - 1):
                row = _propagate(row, noised)
        return np.broadcast_to(row, (n_stimuli, n_states))

    rows = np.empty((n_stimuli, n_states))
    if direct:
        for stimulus in range(n_stimuli):
            step = _joint_step_matrices([grid[stimulus] for grid in grids])
            row = _uniform_response(step)
            for _ in range(clamp - 1):
                row = _propagate(row, step)
            if noised is not None:
                for _ in range(free):
                    row = _propagate(row, noised)
            rows[stimulus] = row
    else:
        # Batch small matrices to amortize NumPy dispatch. Limit a block
        # to 128 KiB of transitions, or one matrix if it is larger.
        block = max(1, (1 << 14) // n_states**2)
        for start in range(0, n_stimuli, block):
            batch = slice(start, start + block)
            step = _joint_step_matrices([grid[batch] for grid in grids])
            clamped = _lagged(step, clamp)
            composed = clamped if noised is None else _propagate(clamped, noised)
            rows[batch] = _uniform_response(composed)
    return rows


def build_triggered_tpm(
    substrate, *, sensory_indices, system_indices, tau, tau_clamp
) -> TriggeredTPM:
    """The probability of each response of a system to each stimulus.

    :meth:`.PerceptualSystem.triggered_tpm` is the same calculation for a system
    that is already set up. The system starts in every state with equal
    probability. The sensory interface is held at the stimulus for ``tau_clamp``
    updates and replaced by noise for the rest of the ``tau`` updates.

    Parameters
    ----------
    substrate : Substrate
        The substrate, which contains the system and its environment.
    sensory_indices : tuple of int or str
        The units of the sensory interface, as indices or labels, in substrate
        order. They must include every unit outside the system that has a
        connection into it.
    system_indices : tuple of int or str
        The units of the system, as indices or labels, in substrate order.
    tau : int
        The delay between the stimulus and the response, in updates. At least 1.
    tau_clamp : int
        For how many updates the stimulus is held, from 0 to ``tau``.

    Returns
    -------
    TriggeredTPM
        One distribution over system states for each stimulus.

    Raises
    ------
    ValueError
        If ``tau`` or ``tau_clamp`` is out of range, if the units are out of
        order or overlap, or if a unit outside ``sensory_indices`` and the system
        has a connection into the system.

    Notes
    -----
    The paper defines only the case in which ``tau_clamp`` equals ``tau``.

    When ``tau_clamp`` is smaller, the interface is causally marginalized during
    the remaining updates: the next-state distribution of each system unit is
    averaged over the states of the interface separately, and the distributions
    are then multiplied. Two system units that read the same sensory unit
    therefore receive independent noise from it. If the sensory unit itself were
    random they would receive the same noise, and their states would be
    correlated.
    """
    tau = as_integer("tau", tau, minimum=1)
    tau_clamp = as_integer("tau_clamp", tau_clamp, minimum=0)
    if tau_clamp > tau:
        raise ValueError(f"require 0 <= tau_clamp <= tau; got {tau_clamp}, {tau}")
    sensory_indices, system_indices = _interface_indices(
        substrate.unit_labels, sensory_indices, system_indices
    )
    _validate_sensory_interface(substrate, sensory_indices, system_indices)
    factored_tpm = substrate.factored_tpm
    sizes = factored_tpm.alphabet_sizes
    sensory_sizes = tuple(int(sizes[i]) for i in sensory_indices)
    system_sizes = tuple(int(sizes[i]) for i in system_indices)
    n_stimuli = math.prod(sensory_sizes)

    unit_grids = _factor_distributions_grid(
        factored_tpm, sensory_indices, system_indices
    )
    free_steps = tau - tau_clamp
    noised = None
    if free_steps:
        averaged_grids = []
        for grid in unit_grids:
            acc = np.zeros_like(grid[0])
            for stimulus in grid:
                acc += stimulus
            acc /= n_stimuli
            # Match ON-only rounding where the complement is accurate.
            # Retain a directly summed small letter when subtraction loses it.
            off = 1.0 - acc[:, 1:].sum(axis=1)
            safe = np.abs(off - acc[:, 0]) <= (64 * np.finfo(float).eps) * acc[:, 0]
            acc[safe, 0] = off[safe]
            averaged_grids.append(acc)
        noised = _joint_step_matrices(averaged_grids)
    rows = _response_rows(unit_grids, noised, tau, tau_clamp)

    # ``rows`` is (stimuli, system states) with both in little-endian order
    # (first unit varying fastest), which is Fortran order over the axes.
    array = rows.reshape(sensory_sizes + system_sizes, order="F")
    return TriggeredTPM(
        array=np.ascontiguousarray(array),
        sensory_indices=tuple(sensory_indices),
        system_indices=tuple(system_indices),
        unit_labels=substrate.unit_labels,
    )
