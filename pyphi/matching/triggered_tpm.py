"""The triggered TPM: the system's fixed-lag response to each stimulus."""

from __future__ import annotations

import itertools
from dataclasses import KW_ONLY
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from pyphi import numerics
from pyphi import utils
from pyphi.labels import NodeLabels


@dataclass(frozen=True)
class TriggeredTPM:
    """Pr(Sₜ = s | ∂S_{t−τ} = x), one distribution over system states per
    stimulus.

    Attributes
    ----------
    array : numpy.ndarray
        A multidimensional array with one axis per unit, as long as the
        unit has states, ordered ``(sensory axes..., system axes...)``;
        ``array[x + s]`` is Pr(S = s | ∂S = x). Marginalizing a unit subset
        is a uniform axis sum.
    sensory_indices : tuple of int
        Substrate indices of the sensory-interface units, in axis order.
    system_indices : tuple of int
        Substrate indices of the system units, in axis order.
    node_labels : NodeLabels
        Labels for the substrate units, for the labeled ``to_pandas`` view.
    """

    array: np.ndarray
    _: KW_ONLY
    sensory_indices: tuple[int, ...]
    system_indices: tuple[int, ...]
    node_labels: NodeLabels

    @property
    def sensory_alphabet_sizes(self) -> tuple[int, ...]:
        """The number of states of each sensory-interface unit."""
        return tuple(self.array.shape[: len(self.sensory_indices)])

    @property
    def system_alphabet_sizes(self) -> tuple[int, ...]:
        """The number of states of each system unit."""
        return tuple(self.array.shape[len(self.sensory_indices) :])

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

    def _marginalize_system(self, distribution, mechanism, state) -> float:
        """Return Pr(mechanism = state) from a distribution over the system axes.

        Sums out the system units not in ``mechanism``. Requires ``mechanism``
        to be a subset of ``system_indices`` (without duplicates) and ``state``
        to match its length; the (mechanism, state) pairs may be given in any
        order. Unit labels are accepted alongside integer indices.
        """
        mechanism = _coerce_ordered_indices(self.node_labels, "mechanism", mechanism)
        if len(set(mechanism)) != len(mechanism):
            raise ValueError(f"duplicate units in mechanism {mechanism}")
        if not set(mechanism) <= set(self.system_indices):
            raise ValueError(
                f"mechanism {mechanism} is not a subset of system_indices "
                f"{self.system_indices}"
            )
        if len(state) != len(mechanism):
            raise ValueError(f"state {state} length != mechanism {mechanism} length")
        # Canonicalize: sort the (mechanism, state) pairs together so the
        # axis bookkeeping below can assume increasing mechanism order.
        pairs = sorted(zip(mechanism, state, strict=True))
        mechanism = tuple(m for m, _ in pairs)
        state = tuple(s for _, s in pairs)
        keep = [self.system_indices.index(m) for m in mechanism]
        sum_axes = tuple(a for a in range(len(self.system_indices)) if a not in keep)
        reduced = distribution.sum(axis=sum_axes) if sum_axes else distribution
        # `mechanism` is sorted above and `system_indices` is validated sorted
        # at construction, so `keep` is increasing and the remaining axes are
        # already in mechanism order.
        return float(reduced[tuple(state)])

    def conditional_probability(self, mechanism, state, stimulus) -> float:
        """Pr(mechanism = state | ∂S = stimulus)."""
        return self._marginalize_system(self.row(stimulus), mechanism, state)

    def marginal_probability(self, mechanism, state) -> float:
        """Pr(mechanism = state), the uniform-prior marginal over stimuli."""
        return self._marginalize_system(self._marginal, mechanism, state)

    @cached_property
    def _marginal(self) -> np.ndarray:
        """The system-state distribution under a uniform prior over stimuli."""
        return self.array.mean(axis=tuple(range(len(self.sensory_indices))))

    def to_pandas(self) -> pd.DataFrame:
        """Labeled view: rows = stimulus states, columns = system states,
        values = Pr(s | x)."""
        from pyphi.models.pandas import state_multiindex

        index = state_multiindex(
            self.node_labels, self.sensory_indices, self.sensory_alphabet_sizes
        )
        columns = state_multiindex(
            self.node_labels, self.system_indices, self.system_alphabet_sizes
        )
        data = [[self.array[tuple(x) + tuple(s)] for s in columns] for x in index]
        return pd.DataFrame(data, index=index, columns=columns)


def _full_state(sensory_indices, system_indices, x, s_sys, n):
    full = [0] * n
    for i, xi in zip(sensory_indices, x, strict=True):
        full[i] = xi
    for i, si in zip(system_indices, s_sys, strict=True):
        full[i] = si
    return tuple(full)


def _coerce_ordered_indices(node_labels, name: str, indices) -> tuple[int, ...]:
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
                resolved.append(int(node_labels.label2index(item)))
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
        labels = substrate.node_labels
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


def _joint_distribution(distributions) -> np.ndarray:
    """The joint distribution of independent units, in little-endian order.

    ``distributions`` holds one distribution per unit; entry ``i`` of the
    result is the probability of the state whose little-endian index is
    ``i`` (first unit varying fastest).
    """
    joint = np.ones(1)
    for distribution in distributions:
        # The new unit varies slower than all the units before it.
        joint = np.multiply.outer(distribution, joint).ravel()
    return joint


def _unit_distributions(factored_tpm, sensory_indices, system_indices):
    """Each system unit's next-state distribution, by stimulus and system state.

    Returns
    -------
    dict
        ``{stimulus: [rows]}`` with one entry of ``rows`` per system state in
        little-endian order; each is an array ``(system units, largest
        alphabet)`` whose row ``i`` is the distribution of system unit ``i``
        (padded with zeros), given the stimulus on the sensory interface,
        that system state, and every other unit in state 0.
    """
    sizes = factored_tpm.alphabet_sizes
    n = len(sizes)
    system = list(system_indices)
    system_states = list(utils.all_states([sizes[i] for i in system_indices]))
    return {
        stimulus: [
            factored_tpm.row(
                _full_state(sensory_indices, system_indices, stimulus, state, n)
            )[system]
            for state in system_states
        ]
        for stimulus in utils.all_states([sizes[i] for i in sensory_indices])
    }


def _complete(units, system_sizes) -> np.ndarray:
    """Set each unit's probability of state 0 to the complement of the rest.

    An average of distributions sums to 1 only up to rounding; this makes
    each row sum to 1 as nearly as floats allow. For a two-state unit it is
    the state-by-node convention, in which the probability of state 0 is 1
    minus that of state 1.
    """
    units = units.copy()
    for i, size in enumerate(system_sizes):
        units[i, 0] = 1.0 - units[i, 1:size].sum()
    return units


def _state_by_state(rows, system_sizes) -> np.ndarray:
    """The state-by-state TPM over the system from per-unit distributions.

    ``rows`` holds, for each current system state in little-endian order,
    the padded next-state distribution of each system unit. Units are
    conditionally independent given the current state, so each row of the
    result is the product of the units' distributions.
    """
    return np.array(
        [
            _joint_distribution([units[i, :size] for i, size in enumerate(system_sizes)])
            for units in rows
        ]
    )


def _lagged(step, t) -> np.ndarray:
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

    The one-step transitions are read from the substrate's per-unit factors,
    one row per pair of stimulus and system state; the joint TPM of the
    substrate is never built.
    """
    sensory_indices = _coerce_ordered_indices(
        substrate.node_labels, "sensory_indices", sensory_indices
    )
    system_indices = _coerce_ordered_indices(
        substrate.node_labels, "system_indices", system_indices
    )
    _validate_sorted_indices("sensory_indices", sensory_indices)
    _validate_sorted_indices("system_indices", system_indices)
    _validate_sensory_interface(substrate, sensory_indices, system_indices)
    factored_tpm = substrate.factored_tpm
    sizes = factored_tpm.alphabet_sizes
    sensory_sizes = tuple(sizes[i] for i in sensory_indices)
    system_sizes = tuple(sizes[i] for i in system_indices)

    units = _unit_distributions(factored_tpm, sensory_indices, system_indices)
    # Unclamped steps: each unit's distribution averaged over the stimuli.
    averaged = [
        _complete(sum(rows[state] for rows in units.values()) / len(units), system_sizes)
        for state in range(len(next(iter(units.values()))))
    ]
    noised = _lagged(_state_by_state(averaged, system_sizes), tau - tau_clamp)
    rows = []
    for stimulus_rows in units.values():
        clamped = _lagged(_state_by_state(stimulus_rows, system_sizes), tau_clamp)
        composed = clamped @ noised
        rows.append(composed.mean(axis=0))  # marginalize initial system state

    # ``rows`` is (stimuli, system states) with both in little-endian order
    # (first unit varying fastest), which is Fortran order over the axes.
    array = np.array(rows).reshape(sensory_sizes + system_sizes, order="F")
    return TriggeredTPM(
        array=np.ascontiguousarray(array),
        sensory_indices=tuple(sensory_indices),
        system_indices=tuple(system_indices),
        node_labels=substrate.node_labels,
    )
