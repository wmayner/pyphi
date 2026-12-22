"""The triggered TPM: the system's fixed-lag response to each stimulus."""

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
    """Pr(Sₜ = s | ∂S_{t−τ} = x), one distribution over system states per
    stimulus.

    Attributes
    ----------
    array : numpy.ndarray
        A read-only multidimensional array with one axis per unit, as long as
        the unit has states, ordered ``(sensory axes..., system axes...)``;
        ``array[x + s]`` is Pr(S = s | ∂S = x). Marginalizing a unit subset
        is a uniform axis sum.
    sensory_indices : tuple of int
        Substrate indices of the sensory-interface units, in axis order.
    system_indices : tuple of int
        Substrate indices of the system units, in axis order.
    unit_labels : UnitLabels
        Labels for the substrate units, for the labeled ``to_pandas`` view.
    """

    array: np.ndarray
    _: KW_ONLY
    sensory_indices: tuple[int, ...]
    system_indices: tuple[int, ...]
    unit_labels: UnitLabels

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __post_init__(self) -> None:
        arr = np.ascontiguousarray(self.array, dtype=float)
        arr.flags.writeable = False
        object.__setattr__(self, "array", arr)
        object.__setattr__(
            self, "sensory_indices", tuple(int(i) for i in self.sensory_indices)
        )
        object.__setattr__(
            self, "system_indices", tuple(int(i) for i in self.system_indices)
        )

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
        """The number of states of each sensory-interface unit."""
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
        """Every stimulus (state of the sensory interface), in little-endian
        order (first unit varying fastest)."""
        return tuple(utils.all_states(self.sensory_alphabet_sizes))

    def row(self, stimulus: tuple[int, ...]) -> np.ndarray:
        """The system-state distribution for one stimulus."""
        return self.array[tuple(stimulus)]

    def argmax_states(self, stimulus: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        """Every most-probable system state for a stimulus.

        A state is among the most probable when its probability equals the
        largest one up to ``config.numerics.precision``. States that are
        equally probable in exact arithmetic (two exchangeable units, for
        example) can differ in the last bit when computed, so an exact
        comparison would pick between them by rounding error.

        Returns
        -------
        tuple of tuple of int
            The tied states in little-endian order (first unit varying
            fastest); a single state when the maximum is unique.
        """
        row = self.row(stimulus)
        flat = row.ravel(order="F")
        tied = np.flatnonzero(numerics.eq_mask(flat, float(flat.max())))
        states = np.unravel_index(tied, row.shape, order="F")
        return tuple(tuple(int(v) for v in state) for state in zip(*states, strict=True))

    def argmax_state(self, stimulus: tuple[int, ...]) -> tuple[int, ...]:
        """The most-probable system state for a stimulus (the triggered state).

        Ties, decided up to ``config.numerics.precision``, resolve to the
        first tied state in little-endian state order; :meth:`argmax_states`
        returns all of them.
        """
        return self.argmax_states(stimulus)[0]

    def _canonical_mechanism_state(
        self, mechanism: Any, state: Any
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Validate and sort ``(mechanism, state)`` pairs in unit-index order."""
        resolved = _coerce_ordered_indices(self.unit_labels, "mechanism", mechanism)
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"duplicate units in mechanism {resolved}")
        sys_pos = self._system_pos
        if not all(m in sys_pos for m in resolved):
            raise ValueError(
                f"mechanism {resolved} is not a subset of system_indices "
                f"{self.system_indices}"
            )
        if len(state) != len(resolved):
            raise ValueError(f"state {state} length != mechanism {resolved} length")
        pairs = sorted(zip(resolved, state, strict=True))
        return tuple(m for m, _ in pairs), tuple(int(s) for _, s in pairs)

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
        """Pr(mechanism = state | ∂S = stimulus)."""
        return self._marginalize_system(self.row(stimulus), mechanism, state)

    def marginal_probability(self, mechanism: Any, state: Any) -> float:
        """Pr(mechanism = state), the uniform-prior marginal over stimuli."""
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
    if isinstance(indices, str):
        raise TypeError(
            f"{name} must be a sequence of unit indices or labels, such as "
            f"(0, 1) or ('A', 'B'); got {indices!r}"
        )
    resolved: list[int] = []
    for item in indices:
        if isinstance(item, str):
            try:
                resolved.append(int(unit_labels.label2index(item)))
            except (KeyError, ValueError):
                raise ValueError(
                    f"{name} {tuple(indices)!r} contains unknown unit label {item!r}"
                ) from None
        else:
            resolved.append(int(item))
    return tuple(resolved)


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
    return joint


def _lagged(step: np.ndarray, t: int) -> np.ndarray:
    """The ``t``-step state-by-state TPM of a one-step one."""
    if t == 0:
        return np.eye(step.shape[0])
    return np.linalg.matrix_power(step, t)


def build_triggered_tpm(
    substrate, *, sensory_indices, system_indices, tau, tau_clamp
) -> TriggeredTPM:
    """Construct the triggered TPM by clamp-then-noise evolution.

    Clamp the sensory interface to the stimulus for ``tau_clamp`` steps, then
    marginalize it for the remaining ``tau - tau_clamp`` steps; compose and
    average over the initial system state with equal weights. Units may have
    any number of states.

    Parameters
    ----------
    substrate : Substrate
        The full substrate.
    sensory_indices : tuple of int
        The sensory interface ∂S, strictly increasing. It must contain every
        environment unit with a connection into the system.
    system_indices : tuple of int
        The system units, strictly increasing.
    tau : int
        The lag at which the response is evaluated.
    tau_clamp : int
        The number of initial steps during which the interface is clamped.

    Returns
    -------
    TriggeredTPM
        One distribution over system states per stimulus.

    Raises
    ------
    ValueError
        If the index tuples are not strictly increasing, or an environment
        unit outside ``sensory_indices`` has a connection into the system.

    Notes
    -----
    With ``tau_clamp == tau`` the construction is that of the matching
    paper: condition on ∂S = x for τ steps and marginalize the initial
    system state. The paper defines only this case.

    With ``tau_clamp < tau`` the remaining steps *marginalize* the interface
    in the sense of causal marginalization: each system unit's next-state
    distribution is averaged over the interface states separately, and the
    joint transition is the product of those per-unit distributions. Each
    system unit therefore receives its own independent noise in place of its
    sensory input. This differs from letting the sensory units themselves
    run as uniform noise, under which two system units that read the same
    sensory unit would receive the same noise and their next states would be
    correlated.

    The one-step transitions are read from the substrate's per-unit factors
    without constructing the joint TPM of the full substrate.
    """
    sensory_indices = _coerce_ordered_indices(
        substrate.unit_labels, "sensory_indices", sensory_indices
    )
    system_indices = _coerce_ordered_indices(
        substrate.unit_labels, "system_indices", system_indices
    )
    _validate_sorted_indices("sensory_indices", sensory_indices)
    _validate_sorted_indices("system_indices", system_indices)
    _validate_sensory_interface(substrate, sensory_indices, system_indices)
    factored_tpm = substrate.factored_tpm
    sizes = factored_tpm.alphabet_sizes
    sensory_sizes = tuple(int(sizes[i]) for i in sensory_indices)
    system_sizes = tuple(int(sizes[i]) for i in system_indices)
    n_stimuli = math.prod(sensory_sizes)

    unit_grids = _factor_distributions_grid(
        factored_tpm, sensory_indices, system_indices
    )
    # Unclamped steps: each unit's distribution averaged over stimuli in
    # little-endian stimulus order, then state 0 completed to 1 - sum(rest) so
    # binary and k-ary sums match exact state-by-unit rounding.
    averaged_grids: list[np.ndarray] = []
    for grid in unit_grids:
        acc = np.zeros_like(grid[0])
        for s in range(n_stimuli):
            acc += grid[s]
        acc /= n_stimuli
        acc[:, 0] = 1.0 - acc[:, 1:].sum(axis=1)
        averaged_grids.append(acc)

    noised = _lagged(_joint_step_matrices(averaged_grids), tau - tau_clamp)
    clamped_steps = _joint_step_matrices(unit_grids)  # (n_stimuli, n_sys, n_sys)
    rows = []
    for s in range(n_stimuli):
        clamped = _lagged(clamped_steps[s], tau_clamp)
        composed = clamped @ noised
        rows.append(composed.mean(axis=0))  # marginalize initial system state

    # ``rows`` is (stimuli, system states) with both in little-endian order
    # (first unit varying fastest), which is Fortran order over the axes.
    array = np.array(rows).reshape(sensory_sizes + system_sizes, order="F")
    return TriggeredTPM(
        array=np.ascontiguousarray(array),
        sensory_indices=tuple(sensory_indices),
        system_indices=tuple(system_indices),
        unit_labels=substrate.unit_labels,
    )
