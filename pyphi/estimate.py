"""Estimate substrates from observed transitions, with epistemic uncertainty.

The TPM that IIT requires is interventional — ``p(next | do(current))``
under a uniform perturbation of all current states — so what data can
legitimately provide depends on how the data was produced. The caller must
assert the ``regime``:

- ``"perturbational"``: each transition is an independent trial in which the
  current state was set by intervention. When the trials cover the state
  space, the estimand is identified and estimation is a counting problem.
- ``"observational"``: transitions come from a passively recorded
  trajectory. Treating them as interventional assumes the recorded dynamics
  are the causal dynamics (no unobserved driver, correct units and grain,
  stationarity) — assumptions about the world that the data cannot verify.
  States the trajectory never visits are *unidentified*, not merely
  unsampled: substrates that differ only on unvisited rows produce
  identical data and can have materially different φₛ. The
  :class:`CoverageReport` records exactly which rows the data constrained.

Estimation is per-unit counting with a conjugate symmetric Dirichlet prior
on each unit's next-state distribution at every current state (default
Jeffreys, ``a = 1/2``). For a binary unit this is a Beta prior on its ON
probability, one per cell of the state-by-unit TPM; units with more states
are declared with the ``alphabet`` argument of :func:`estimate_substrate`.
The result is a :class:`SubstratePosterior` — a distribution over
substrates, never a single point estimate: φₛ of a posterior-mean TPM
conflates epistemic uncertainty with genuine indeterminism, so it is biased
wherever the data is merely uninformative. The direction of the bias
depends on the formalism and on the substrate. The prior pulls every
next-state distribution of the mean TPM toward the uniform one (every cell
toward 1/2, for binary units). For a deterministic substrate that is
integrated under IIT 4.0 as published in 2023, this lowers φₛ; under the
2026 formalism a deterministic substrate can have φₛ = 0, and the same
smoothing then raises φₛ above zero. Individual posterior draws are off the
true TPM in the same way, so the draws of :func:`phi_posterior` share the
direction of the bias.
"""

from __future__ import annotations

import math
import operator
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from functools import partial
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from . import convert
from . import exceptions
from . import numerics
from ._units import as_integer
from ._workflow import append_provenance_section
from ._workflow import materialize_state
from ._workflow import materialize_subset
from ._workflow import run_batch
from ._workflow import scientific_config
from ._workflow import selection_margins as _selection_margins
from .conf import config
from .conf import presets
from .conf._helpers import ON_UNREACHABLE_MODES
from .conf._helpers import check_on_unreachable
from .conf._helpers import check_parallel_flag
from .conf._helpers import check_progress_flag
from .conf.snapshot import ConfigSnapshot
from .display import Description
from .display import Displayable
from .display import Row
from .display import Section
from .display import system_phi_label
from .display.numbers import format_value
from .models.pandas import ToPandasMixin
from .provenance import HasProvenance
from .provenance import Provenance
from .serializable import Serializable
from .substrate import Substrate
from .substrate import irreducible_sias
from .substrate import maximal_complex
from .substrate import reachable_systems
from .system import System

REGIMES = ("perturbational", "observational")

#: What :func:`phi_posterior` does with a draw in which the state is unreachable.
ON_UNREACHABLE = ON_UNREACHABLE_MODES


def _labels(labels: Sequence[str] | None) -> tuple[str, ...] | None:
    return None if labels is None else tuple(labels)


def _as_integer(name: str, value: Any, minimum: int) -> int:
    """Return ``value`` as a Python ``int``, checked against ``minimum``."""
    return as_integer(name, value, minimum=minimum)


def _as_threshold(name: str, value: Any, upper: float = math.inf) -> float:
    """Return ``value`` as a float in ``[0, upper]``; NaN is rejected."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number, got {value!r}") from None
    if not 0.0 <= number <= upper:
        bound = "nonnegative" if upper == math.inf else f"in [0, {upper:g}]"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return number


def _as_alphabet(alphabet: int | Sequence[int] | None, n_units: int) -> tuple[int, ...]:
    """Return the number of states of each unit.

    ``None`` makes every unit binary, an integer gives every unit that many
    states, and a sequence gives one size per unit.
    """
    if alphabet is None:
        return (2,) * n_units
    try:
        # A sequence raises TypeError here and is handled below.
        uniform = operator.index(alphabet)  # pyright: ignore[reportArgumentType]
    except TypeError:
        uniform = None
    if uniform is not None:
        sizes = (uniform,) * n_units
    else:
        try:
            # An integer was handled above; a non-iterable raises TypeError.
            sizes = tuple(operator.index(size) for size in alphabet)  # pyright: ignore[reportGeneralTypeIssues]
        except TypeError:
            raise TypeError(
                "alphabet must be an integer or a sequence of integers, got "
                f"{alphabet!r}"
            ) from None
        if len(sizes) != n_units:
            raise ValueError(
                f"alphabet must hold one size per unit: got {len(sizes)} sizes "
                f"for {n_units} units"
            )
    if any(size < 2 for size in sizes):
        raise ValueError(
            f"every unit needs at least 2 states; got alphabet {alphabet!r}"
        )
    return sizes


def _index_to_state(index: int, alphabet: Sequence[int]) -> tuple[int, ...]:
    """Decode a little-endian row index into a state tuple.

    The first unit is the least significant digit of the mixed-radix index
    whose radices are the units' alphabet sizes.
    """
    state = []
    for size in alphabet:
        index, digit = divmod(index, size)
        state.append(digit)
    return tuple(state)


def _state_strides(alphabet: Sequence[int]) -> NDArray[np.int64]:
    """The weight of each unit's state in the little-endian row index."""
    strides = [1]
    for size in alphabet[:-1]:
        strides.append(strides[-1] * size)
    return np.array(strides, dtype=np.int64)


def _frozen(array: ArrayLike) -> NDArray[np.float64]:
    """Return a read-only float copy of ``array``."""
    out = np.array(array, dtype=np.float64)
    out.flags.writeable = False
    return out


def _draw_dirichlet(
    rng: np.random.Generator, alpha: NDArray[np.float64], n_samples: int | None = None
) -> NDArray[np.float64]:
    """Draw one unit's next-state distributions from its Dirichlet posteriors.

    Parameters
    ----------
    rng : numpy.random.Generator
        The generator to draw from.
    alpha : numpy.ndarray
        Dirichlet parameters, shape ``(n_states, k)``: one row per current
        state, one column per next state of the unit.
    n_samples : int or None, optional
        Number of independent draws; ``None`` draws once, without a leading
        sample axis.

    Returns
    -------
    numpy.ndarray
        Probabilities of shape ``(n_states, k)``, or ``(n_samples, n_states, k)``.

    Notes
    -----
    The draw breaks a stick of length 1 from the last state down: the share
    of state ``v`` in what the states above it left over is
    ``Beta(α_v, α_0 + … + α_{v−1})``, and state 0 takes the remainder. This
    is the Dirichlet distribution exactly, and for two states it is the
    single draw ``p(1) ~ Beta(α_1, α_0)``. Beta draws stay accurate for
    small parameters, where normalizing independent Gamma draws divides
    zero by zero.
    """
    n_states, k = alpha.shape
    lead = () if n_samples is None else (n_samples,)
    below = np.cumsum(alpha, axis=1)
    probabilities = np.empty((*lead, n_states, k))
    remaining: Any = 1.0
    for value in range(k - 1, 0, -1):
        share = rng.beta(alpha[:, value], below[:, value - 1], size=(*lead, n_states))
        probabilities[..., value] = remaining * share
        remaining = remaining * (1.0 - share)
    probabilities[..., 0] = remaining
    return probabilities


def _total_variation(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Total-variation distance between distributions on the last axis.

    For distributions over two states this is the absolute difference of the
    probabilities of state 1, computed from those alone.
    """
    if first.shape[-1] == 2:
        return np.abs(first[..., 1] - second[..., 1])
    return 0.5 * np.abs(first - second).sum(axis=-1)


@dataclass(frozen=True, eq=False, repr=False)
class CoverageReport(Displayable, ToPandasMixin, Serializable):
    """Which current states the data constrained, and how often.

    In the perturbational regime, uncovered states mark where more trials
    are needed. In the observational regime they are stronger: the dynamics
    at an unvisited state are unidentified by the data, so any downstream
    quantity that depends on those TPM rows rests on the prior alone.

    Attributes
    ----------
    counts : numpy.ndarray
        Number of observed transitions out of each current state,
        indexed by little-endian state index (the first unit varies
        fastest); shape ``(n_states,)``.
    n_units : int
        Number of units in the substrate.
    alphabet : tuple[int, ...]
        Number of states of each unit. Left empty at construction, every
        unit is binary; the attribute always holds one size per unit.

    Raises
    ------
    ValueError
        If ``alphabet`` does not hold one size of at least 2 per unit, or
        ``counts`` does not hold one entry per current state.
    """

    counts: NDArray[np.int64]
    n_units: int
    alphabet: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        given = self.alphabet
        alphabet = _as_alphabet(
            None if isinstance(given, tuple) and not given else given, self.n_units
        )
        object.__setattr__(self, "alphabet", alphabet)
        shape = np.shape(self.counts)
        if shape != (self.n_states,):
            raise ValueError(
                f"counts must hold one entry per current state: {self.n_units} "
                f"units with alphabet {alphabet} have {self.n_states} states, "
                f"but counts has shape {shape}"
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoverageReport):
            return NotImplemented
        return (
            self.n_units == other.n_units
            and self.alphabet == other.alphabet
            and np.array_equal(self.counts, other.counts)
        )

    @property
    def n_states(self) -> int:
        """Total number of current states: the product of the alphabet sizes."""
        return math.prod(self.alphabet)

    @property
    def uncovered_states(self) -> tuple[tuple[int, ...], ...]:
        """States (as little-endian tuples) with zero observed transitions."""
        return tuple(
            _index_to_state(int(i), self.alphabet)
            for i in np.flatnonzero(self.counts == 0)
        )

    @property
    def fraction_covered(self) -> float:
        """Fraction of current states with at least one observation."""
        return float(np.count_nonzero(self.counts)) / self.n_states

    @property
    def is_complete(self) -> bool:
        """Whether every current state was observed at least once."""
        return bool(np.all(self.counts > 0))

    def _to_pandas(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "state": [
                    _index_to_state(i, self.alphabet) for i in range(self.n_states)
                ],
                "count": self.counts.astype(int),
            }
        )

    def to_pandas(self) -> pd.DataFrame:
        """Long-format DataFrame with one row per state: ``state``, ``count``."""
        return super().to_pandas()

    def plot(self, **kwargs: Any) -> Any:
        """Plot state coverage with :func:`pyphi.visualize.plot_coverage`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_coverage`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_coverage`.
        """
        from pyphi.visualize import plot_coverage

        return plot_coverage(self, **kwargs)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        covered = int(np.count_nonzero(self.counts))
        total = int(self.counts.sum())
        pct = format_value(100.0 * self.fraction_covered)
        med = format_value(float(np.median(self.counts)))
        rows = [
            Row("Units", self.n_units),
            Row("Covered states", f"{covered} / {self.n_states} ({pct}%)"),
            Row("Transitions", total),
            Row(
                "Count min / med / max",
                f"{int(self.counts.min())} / {med} / {int(self.counts.max())}",
            ),
        ]
        n_uncovered = self.n_states - covered
        if n_uncovered:
            uncovered = self.uncovered_states
            shown = ", ".join(str(s) for s in uncovered[:3])
            detail = (
                ", ".join(str(s) for s in uncovered)
                if n_uncovered <= 4
                else f"{shown}, … ({n_uncovered} total)"
            )
            rows.append(Row("Uncovered", detail))
        return Description(
            title="CoverageReport",
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"CoverageReport({covered}/{self.n_states} states covered,"
                f" {total} transitions)"
            ),
        )


@dataclass(frozen=True, eq=False, init=False, repr=False)
class SubstratePosterior(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """Posterior distribution over substrates given observed transitions.

    Each unit's next-state distribution at each current state carries an
    independent Dirichlet posterior. For unit ``i`` at current state ``s``,
    the probabilities ``p(unit i = v at t+1 | current state s)`` of its
    next states ``v`` are distributed as ``Dirichlet(alpha[i][s])``, with
    one parameter per next state. Rows follow the little-endian state order
    (the first unit varies fastest).

    For a binary unit the Dirichlet is a Beta distribution over the
    probability that the unit is ON:
    ``Beta(alpha[i][s, 1], alpha[i][s, 0])``. A posterior whose units are
    all binary can be given, and read, as the two arrays :attr:`alpha_on`
    and :attr:`alpha_off`.

    Draw concrete substrates with :meth:`sample`; every existing PyPhi
    computation applies to the samples unchanged.

    Parameters
    ----------
    alpha_on : ArrayLike or None, optional
        Beta ``a`` parameters of an all-binary posterior, shape
        ``(2**n, n)``: entry ``(s, i)`` belongs to unit ``i`` being ON after
        current state ``s``. Given together with ``alpha_off``, in place of
        ``alpha``.
    alpha_off : ArrayLike or None, optional
        Beta ``b`` parameters of an all-binary posterior, shape
        ``(2**n, n)``.
    alpha : Sequence[ArrayLike] or None, optional
        Dirichlet parameters, one array per unit, of shape
        ``(n_states, k_i)`` for a unit with ``k_i`` states. Given in place
        of ``alpha_on`` and ``alpha_off``.

    Attributes
    ----------
    alpha : tuple of numpy.ndarray
        Dirichlet parameters, one read-only array per unit, of shape
        ``(n_states, k_i)``.
    regime : str
        The caller's assertion about how the data was produced
        (``"perturbational"`` or ``"observational"``).
    prior : float
        The symmetric prior pseudocount added to every parameter.
    coverage : CoverageReport
        Per-state observation counts (see :class:`CoverageReport`).
    unit_labels : Sequence[str] or None
        Optional labels passed through to sampled substrates.
    provenance : Provenance
        Environment record captured at estimation time.

    Raises
    ------
    TypeError
        If the parameters are given both as ``alpha`` and as ``alpha_on``
        and ``alpha_off``, or as neither.
    ValueError
        If the parameter arrays do not have the shapes above, or the number
        of rows is not the number of current states.
    """

    alpha: tuple[NDArray[np.float64], ...]
    regime: str
    prior: float
    coverage: CoverageReport
    unit_labels: Sequence[str] | None
    provenance: Provenance  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(
        self,
        alpha_on: ArrayLike | None = None,
        alpha_off: ArrayLike | None = None,
        *,
        regime: str,
        prior: float,
        coverage: CoverageReport,
        unit_labels: Sequence[str] | None,
        provenance: Provenance,
        alpha: Sequence[ArrayLike] | None = None,
    ) -> None:
        binary_form = alpha_on is not None and alpha_off is not None
        if (alpha is None) != binary_form or (alpha_on is None) != (alpha_off is None):
            raise TypeError(
                "give the posterior parameters either as alpha (one array per "
                "unit) or as alpha_on and alpha_off together (binary units)"
            )
        if alpha is None:
            on = np.asarray(alpha_on, dtype=np.float64)
            off = np.asarray(alpha_off, dtype=np.float64)
            if on.ndim != 2 or on.shape != off.shape:
                raise ValueError(
                    "alpha_on and alpha_off must be (2**n, n) arrays of equal "
                    f"shape; got shapes {on.shape} and {off.shape}"
                )
            alpha = [np.stack([off[:, i], on[:, i]], axis=1) for i in range(on.shape[1])]
        parameters = tuple(_frozen(unit) for unit in alpha)
        if not parameters:
            raise ValueError("a posterior needs at least one unit")
        if any(unit.ndim != 2 or unit.shape[1] < 2 for unit in parameters):
            raise ValueError(
                "each unit's parameters must be an (n_states, k) array with k >= "
                f"2 next states; got shapes {[unit.shape for unit in parameters]}"
            )
        n_states = math.prod(unit.shape[1] for unit in parameters)
        if any(unit.shape[0] != n_states for unit in parameters):
            raise ValueError(
                "each unit's parameters must have one row per current state: the "
                f"alphabet {tuple(unit.shape[1] for unit in parameters)} has "
                f"{n_states} states, but the arrays have "
                f"{[unit.shape[0] for unit in parameters]} rows"
            )
        object.__setattr__(self, "alpha", parameters)
        object.__setattr__(self, "regime", regime)
        object.__setattr__(self, "prior", prior)
        object.__setattr__(self, "coverage", coverage)
        object.__setattr__(self, "unit_labels", unit_labels)
        object.__setattr__(self, "provenance", provenance)

    def __eq__(self, other: object) -> bool:
        # ``provenance`` records when and where the estimate ran, so it is
        # left out.
        if not isinstance(other, SubstratePosterior):
            return NotImplemented
        return (
            self.alphabet == other.alphabet
            and all(
                np.array_equal(mine, theirs)
                for mine, theirs in zip(self.alpha, other.alpha, strict=True)
            )
            and self.regime == other.regime
            and self.prior == other.prior
            and self.coverage == other.coverage
            and _labels(self.unit_labels) == _labels(other.unit_labels)
        )

    @property
    def alphabet(self) -> tuple[int, ...]:
        """Number of states of each unit."""
        return tuple(unit.shape[1] for unit in self.alpha)

    @property
    def is_binary(self) -> bool:
        """Whether every unit has exactly two states."""
        return all(size == 2 for size in self.alphabet)

    @property
    def n_units(self) -> int:
        """Number of units in the substrate."""
        return len(self.alpha)

    @property
    def n_states(self) -> int:
        """Total number of current states."""
        return self.alpha[0].shape[0]

    def _to_pandas(self) -> pd.DataFrame:
        labels = (
            [str(x) for x in self.unit_labels]
            if self.unit_labels is not None
            else [str(i) for i in range(self.n_units)]
        )
        rows = []
        for s_idx in range(self.n_states):
            state = _index_to_state(s_idx, self.alphabet)
            count = int(self.coverage.counts[s_idx])
            for u_idx, unit_alpha in enumerate(self.alpha):
                row = unit_alpha[s_idx]
                total = float(row.sum())
                for next_state, a_val in enumerate(row):
                    rows.append(
                        {
                            "state": state,
                            "unit": labels[u_idx],
                            "next_state": next_state,
                            "alpha": float(a_val),
                            "mean": float(a_val) / total,
                            "count": count,
                            "prior": self.prior,
                            "prior_only": count == 0,
                            "regime": self.regime,
                        }
                    )
        return pd.DataFrame(rows)

    def to_pandas(self) -> pd.DataFrame:
        """Long-format DataFrame of per-unit Dirichlet parameters and means.

        One row per ``(state, unit, next_state)`` with columns ``state``,
        ``unit``, ``next_state``, ``alpha``, ``mean``, ``count``, ``prior``,
        ``prior_only`` and ``regime``.
        """
        return super().to_pandas()

    def _describe(self, verbosity: int) -> Description:
        covered = int(np.count_nonzero(self.coverage.counts))
        total_obs = int(self.coverage.counts.sum())
        state_space = "binary" if self.is_binary else f"alphabets {self.alphabet}"
        rows = [
            Row("Units", self.n_units),
            Row("State space", state_space),
            Row("Regime", self.regime),
            Row("Prior", self.prior),
            Row(
                "Coverage",
                f"{covered} / {self.coverage.n_states} states ({total_obs} transitions)",
            ),
        ]
        if self.unit_labels is not None:
            rows.insert(1, Row("Labels", ", ".join(str(x) for x in self.unit_labels)))
        sections = [Section(rows=tuple(rows))]
        return Description(
            title="SubstratePosterior",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=(
                f"SubstratePosterior({self.n_units} units, {self.regime},"
                f" {covered}/{self.coverage.n_states} states covered)"
            ),
        )

    def _require_binary(self, name: str) -> None:
        if not self.is_binary:
            raise ValueError(
                f"{name} is defined only when every unit is binary, and this "
                f"posterior's units have {self.alphabet} states; use alpha, "
                "which holds each unit's Dirichlet parameters"
            )

    @cached_property
    def _beta_parameters(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(alpha_on, alpha_off)`` of an all-binary posterior, read-only."""
        on = np.stack([unit[:, 1] for unit in self.alpha], axis=1)
        off = np.stack([unit[:, 0] for unit in self.alpha], axis=1)
        on.flags.writeable = False
        off.flags.writeable = False
        return on, off

    @property
    def alpha_on(self) -> NDArray[np.float64]:
        """Beta ``a`` parameters of an all-binary posterior, shape ``(2**n, n)``.

        Entry ``(s, i)`` is ``alpha[i][s, 1]``: cell ``(s, i)`` of the
        state-by-unit TPM is ``Beta(alpha_on[s, i], alpha_off[s, i])`` over
        ``p(unit i is ON at t+1 | current state s)``. Read-only.

        Raises
        ------
        ValueError
            If some unit is not binary.
        """
        self._require_binary("alpha_on")
        return self._beta_parameters[0]

    @property
    def alpha_off(self) -> NDArray[np.float64]:
        """Beta ``b`` parameters of an all-binary posterior, shape ``(2**n, n)``.

        Entry ``(s, i)`` is ``alpha[i][s, 0]``. Read-only.

        Raises
        ------
        ValueError
            If some unit is not binary.
        """
        self._require_binary("alpha_off")
        return self._beta_parameters[1]

    def _substrate(self, probabilities: Sequence[NDArray[np.float64]]) -> Substrate:
        """The substrate with the given next-state distributions.

        ``probabilities`` holds one ``(n_states, k_i)`` array per unit, rows
        in little-endian state order.
        """
        alphabet = self.alphabet
        n = self.n_units
        # A C-order reshape of the little-endian row index puts the last unit
        # on the first axis; the transpose restores unit order.
        unit_order = (*reversed(range(n)), n)
        factors = [
            p.reshape((*reversed(alphabet), p.shape[1])).transpose(unit_order)
            for p in probabilities
        ]
        return Substrate(
            marginals=factors, alphabet=alphabet, unit_labels=self.unit_labels
        )

    def sample(
        self, *, seed: int | None = None, rng: np.random.Generator | None = None
    ) -> Substrate:
        """Draw one substrate from the posterior.

        Every unit's next-state distribution at every current state is
        drawn independently from its Dirichlet posterior (for a binary
        unit, its ON probability from the Beta posterior); exactly one of
        ``seed`` or ``rng`` must be given.

        Parameters
        ----------
        seed : int or None, optional
            Seed for a fresh, isolated ``np.random.default_rng``.
        rng : numpy.random.Generator or None, optional
            An existing generator to draw from (advances its state).

        Returns
        -------
        Substrate
            An ordinary :class:`~pyphi.substrate.Substrate`.

        Raises
        ------
        TypeError
            If neither or both of ``seed`` and ``rng`` are given.
        """
        if (seed is None) == (rng is None):
            raise TypeError("give exactly one of seed and rng")
        if rng is None:
            rng = np.random.default_rng(seed)
        if self.is_binary:
            p_on = rng.beta(self.alpha_on, self.alpha_off)
            return Substrate(
                tpm=convert.to_multidimensional(p_on), unit_labels=self.unit_labels
            )
        return self._substrate([_draw_dirichlet(rng, unit) for unit in self.alpha])

    def mean_substrate(self) -> Substrate:
        """The posterior-mean substrate: every distribution at its Dirichlet mean.

        The mean of ``Dirichlet(α)`` gives next state ``v`` the probability
        ``α_v / (α_0 + … + α_{k−1})``; for a binary unit this is the Beta
        mean of its ON probability.

        A reference point, not an estimator: φₛ of the mean substrate
        conflates epistemic uncertainty with the substrate's own
        indeterminism, so it must not be reported as an estimate of φₛ. It
        can lie below or above the true φₛ, depending on the formalism and
        the substrate (see the module docstring). Its role is to anchor
        reference computations such as the selection margins and the
        complex-identity screen of :func:`phi_posterior`.
        """
        if self.is_binary:
            p_on = self.alpha_on / (self.alpha_on + self.alpha_off)
            return Substrate(
                tpm=convert.to_multidimensional(p_on), unit_labels=self.unit_labels
            )
        return self._substrate(
            [unit / unit.sum(axis=1, keepdims=True) for unit in self.alpha]
        )

    def edge_probability(
        self, *, n_samples: int, seed: int, threshold: float
    ) -> NDArray[np.float64]:
        r"""Fraction of posterior draws in which one unit's response varies
        with another unit's state by more than a threshold.

        Entry ``(a, b)`` is the fraction of posterior samples in which unit
        ``b``'s estimated conditional varies by more than ``threshold`` along
        input axis ``a`` — that is, the largest total-variation distance
        between unit ``b``'s next-state distributions at any two current
        states differing only in unit ``a`` exceeds ``threshold``. For a
        binary unit ``b`` the total-variation distance is the absolute
        difference in ``p(b = ON | current)``. This is a graded analogue of a
        connectivity matrix. It is not the posterior probability that a
        causal edge ``a -> b`` exists; see the Notes for two ways it departs
        from one.

        The exact-equality oracle :meth:`FactoredTPM.infer_cm` cannot serve
        here: on any continuously-estimated TPM every factor varies along
        every axis by sampling noise, so it saturates to fully connected.
        This method replaces that oracle for estimated substrates by asking
        how *much* a factor varies, at a caller-chosen scale.

        ``threshold`` has no default: the scale below which a dependence is
        treated as absent is a modeling choice the caller must make.

        Parameters
        ----------
        n_samples : int
            Number of posterior draws to average over; at least 1.
        seed : int
            Seed for a fresh, isolated generator driving all draws
            (required; the statistic is otherwise irreproducible). A
            nonnegative integer.
        threshold : float
            Variation above which an input axis counts as an edge, as a
            total-variation distance (in ``[0, 1]``); on the ``p(ON)``
            scale for a binary unit.

        Returns
        -------
        numpy.ndarray
            An ``(n, n)`` array of edge-firing fractions in ``[0, 1]``.

        Raises
        ------
        TypeError
            If ``n_samples`` or ``seed`` is not an integer, or ``threshold``
            is not a number.
        ValueError
            If ``n_samples`` is less than 1, ``seed`` is negative, or
            ``threshold`` is outside ``[0, 1]``.

        Warns
        -----
        PyPhiWarning
            If some current states were never observed.

        Notes
        -----
        *Unobserved states.* A row of the TPM with no observations is drawn
        from the prior alone. Two prior draws differ by more than a moderate
        threshold with high probability (about 0.67 for a threshold of 0.2
        under the Jeffreys prior on a binary unit), so every edge that has
        an unobserved row among its contexts receives a large entry whatever
        the truth. With incomplete coverage the entries describe the prior
        as much as the data.

        *Number of contexts.* The statistic is a maximum over the settings
        of the other units (``2**(n - 1)`` of them for binary units) and,
        for a source unit with more than two states, over its pairs of
        states. If one distance exceeds the threshold with probability q by
        sampling noise alone, the maximum over M comparisons does so with
        probability 1 − (1 − q)ᴹ. For a fixed number of trials per state
        and a fixed threshold, the entries of units with no true dependence
        therefore grow with the number of units and of states: more trials
        per state, or a larger threshold, are needed to keep them near zero.
        """
        n_samples = _as_integer("n_samples", n_samples, 1)
        seed = _as_integer("seed", seed, 0)
        threshold = _as_threshold("threshold", threshold, upper=1.0)
        if not self.coverage.is_complete:
            from .warnings import PyPhiWarning

            unobserved = len(self.coverage.uncovered_states)
            warnings.warn(
                f"{unobserved} of {self.coverage.n_states} current states were "
                "never observed; their rows are drawn from the prior alone, "
                "which makes the entries of edge_probability large whatever "
                "the true connectivity.",
                PyPhiWarning,
                stacklevel=2,
            )
        n = self.n_units
        alphabet = self.alphabet
        rng = np.random.default_rng(seed)
        prob = np.zeros((n, n))
        if self.is_binary:
            # Binary fast path: total variation equals |p(1) - q(1)|, so there
            # is no need to allocate a (1 - p_on, p_on) stack per unit.
            p_on = rng.beta(
                self.alpha_on, self.alpha_off, size=(n_samples, self.n_states, n)
            )
            for b in range(n):
                grid = p_on[..., b].reshape((n_samples, *reversed(alphabet)))
                for a in range(n):
                    along = (slice(None),) * (n - a)
                    distance = np.abs(grid[(*along, 0)] - grid[(*along, 1)])
                    largest = distance.reshape(n_samples, -1).max(axis=1)
                    prob[a, b] = (largest > threshold).mean()
            return prob

        draws = [_draw_dirichlet(rng, unit, n_samples) for unit in self.alpha]
        for b, distributions in enumerate(draws):
            # Expose each input unit as its own axis. Under little-endian row
            # order and C-order reshape, reshaped state axis
            # ``1 + (n - 1 - a)`` = ``n - a`` carries input unit ``a``.
            grid = distributions.reshape((n_samples, *reversed(alphabet), alphabet[b]))
            for a in range(n):
                along = (slice(None),) * (n - a)
                largest = np.zeros(n_samples)
                for first, second in combinations(range(alphabet[a]), 2):
                    distance = _total_variation(
                        grid[(*along, first)], grid[(*along, second)]
                    )
                    # Max over the remaining n-1 state axes -> (n_samples,).
                    largest = np.maximum(
                        largest, distance.reshape(n_samples, -1).max(axis=1)
                    )
                prob[a, b] = (largest > threshold).mean()
        return prob

    def plot(self, *, kind: str = "coverage", **kwargs: Any) -> Any:
        """Plot state coverage or posterior edge probabilities.

        Parameters
        ----------
        kind : {"coverage", "edge_probability"}, optional
            ``"coverage"`` (default) plots :attr:`coverage` via
            :func:`pyphi.visualize.plot_coverage`. ``"edge_probability"``
            computes :meth:`edge_probability` (requiring ``n_samples``,
            ``seed``, and ``threshold``) and draws it via
            :func:`pyphi.visualize.plot_edge_probability`.
        **kwargs : Any
            Forwarded to the underlying plot function (and to
            :meth:`edge_probability` for ``n_samples``, ``seed``, and
            ``threshold`` when ``kind="edge_probability"``).

        Returns
        -------
        Any
            The Plotly figure.

        Raises
        ------
        ValueError
            If ``kind`` is not ``"coverage"`` or ``"edge_probability"``.
        """
        if kind == "coverage":
            return self.coverage.plot(**kwargs)
        if kind == "edge_probability":
            from pyphi.visualize import plot_edge_probability

            edge_keys = ("n_samples", "seed", "threshold")
            edge_kwargs = {k: kwargs.pop(k) for k in edge_keys if k in kwargs}
            matrix = self.edge_probability(**edge_kwargs)
            kwargs.setdefault("unit_labels", self.unit_labels)
            return plot_edge_probability(matrix, **kwargs)
        raise ValueError(
            f"unknown kind {kind!r}; expected 'coverage' or 'edge_probability'"
        )


@dataclass(frozen=True, eq=False, repr=False)
class PhiPosterior(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """Posterior distribution over φₛ, propagated from a substrate posterior.

    The distribution is generically a mixture: a point mass at zero from
    samples whose candidate system is reducible (the system does not exist
    as one entity), and a continuous density over the φₛ values of the
    irreducible samples. Because the mixture's mean describes no possible
    system, ``float()`` refuses; summarize with :meth:`p_above`,
    :meth:`quantiles`, :meth:`conditional_quantiles`, or the raw
    :attr:`samples`.

    Each sample is the system integrated information φₛ (``sia.phi``) of the
    candidate system given by ``subset`` (the whole substrate by default),
    not of the maximal complex of that draw and not the structure
    integrated information Φ.

    A draw can make the analyzed state unreachable: a drawn probability
    rounds to exactly 0 or 1 once a posterior parameter is small, and the
    drawn TPM then gives the state no predecessor. φₛ is undefined for such
    a draw and its sample is ``nan``. Every summary here is taken over the
    remaining draws, and :attr:`p_unreachable` reports how many were set
    aside.

    Attributes
    ----------
    samples : numpy.ndarray
        Per-draw φₛ values, shape ``(n_samples,)``; ``nan`` where the
        candidate system's state is unreachable in the draw.
    complex_samples : tuple[tuple[int, ...], ...]
        Per-draw unit indices of the maximal complex; ``()`` when no
        candidate system of that draw is both reachable and irreducible.
        Empty (no entries) when the complex search was screened, because
        no draw's complex was then determined; see ``reference_complex``.
    state : tuple[int, ...]
        The analyzed substrate state.
    subset : tuple[int, ...] or None
        Unit indices of the candidate system, or ``None`` for the
        whole substrate.
    seed : int
        Seed that drove all draws.
    regime : str
        The causal assertion carried from the substrate posterior
        (``"perturbational"`` or ``"observational"``).
    coverage : CoverageReport
        The substrate posterior's :class:`CoverageReport`.
    provenance : Provenance
        Environment record captured at computation time, with the wall
        time of the computation; its ``estimator`` field carries the
        substrate posterior's record.
    screen_margin : float or None
        The margin threshold passed to :func:`phi_posterior`;
        ``None`` when screening was off.
    screened : bool
        Whether the margin screen engaged (the complex-identity margin
        cleared the threshold), so that the per-draw search for the
        maximal complex was skipped.
    reference_margins : dict[str, float | None] or None
        The selection margins of the reference maximal complex at the
        posterior mean, recorded whenever a threshold was given — the
        audit trail for why the screen engaged or refused. Keys:
        ``"partition"``, ``"cause_state"``, ``"effect_state"``, and
        ``"complex"``, the margin of the complex identity itself: the gap
        between the φₛ of the best irreducible candidate system and that of
        the runner-up, or the best candidate's own φₛ when there is no
        runner-up; ``None`` when no candidate system is irreducible.
    complex_phi_samples : numpy.ndarray or None
        Per-draw φₛ of the draw's maximal complex, ``0.0`` where there is
        none; ``None`` when the complex search was screened.
    reference_complex : tuple[int, ...] or None
        Unit indices of the maximal complex of the posterior-mean
        substrate (``()`` if it has none), recorded whenever a threshold
        was given. This is one complex of one substrate. It is not a
        posterior distribution over complexes, including when the screen
        engaged.
    mean_margins : dict[str, float | None] or None
        The selection margins of the candidate system at the posterior-mean
        substrate, with keys ``"partition"``, ``"cause_state"`` and
        ``"effect_state"``. A value is ``None`` where the SIA reports no
        such margin: the formalism defines none, the selection has no
        competitor (a candidate system of one unit has a single
        partition), or the search over partitions stopped early, at a
        partition over which φₛ is zero. ``None`` if the state is
        unreachable there. See :attr:`effectively_tied`.
    config : ConfigSnapshot or None
        The configuration the draws were computed under, including the
        formalism. ``None`` on a result that does not record it.
    """

    samples: NDArray[np.float64]
    complex_samples: tuple[tuple[int, ...], ...]
    state: tuple[int, ...]
    subset: tuple[int, ...] | None
    seed: int
    regime: str
    coverage: CoverageReport
    provenance: Provenance  # pyright: ignore[reportIncompatibleVariableOverride]
    screen_margin: float | None = None
    screened: bool = False
    reference_margins: dict[str, float | None] | None = None
    complex_phi_samples: NDArray[np.float64] | None = None
    reference_complex: tuple[int, ...] | None = None
    mean_margins: dict[str, float | None] | None = None
    config: ConfigSnapshot | None = None

    # The sample array is mutable, so a posterior has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        # Two posteriors are equal when they hold the same draws from the same
        # inputs under the same formalism and precision; ``provenance``
        # records when and where they ran, so it is left out, as are the
        # infrastructure settings of ``config``.
        if not isinstance(other, PhiPosterior):
            return NotImplemented
        return (
            np.array_equal(self.samples, other.samples, equal_nan=True)
            and self.complex_samples == other.complex_samples
            and self.state == other.state
            and self.subset == other.subset
            and self.seed == other.seed
            and self.regime == other.regime
            and self.coverage == other.coverage
            and self.screen_margin == other.screen_margin
            and self.screened == other.screened
            and self.reference_margins == other.reference_margins
            and _optional_array_equal(
                self.complex_phi_samples, other.complex_phi_samples
            )
            and self.reference_complex == other.reference_complex
            and self.mean_margins == other.mean_margins
            and self._formalism_and_numerics() == other._formalism_and_numerics()
        )

    def _formalism_and_numerics(self) -> tuple[Any, Any] | None:
        """The layers of ``config`` that determine the values computed."""
        return scientific_config(self.config)

    def _tolerance(self) -> float:
        """The tolerance below which a φₛ value counts as zero.

        Taken from the precision the draws were computed under where the
        result records it, so that a summary does not change with the
        configuration active when it is read.
        """
        source = config if self.config is None else self.config
        return 10.0 ** -int(source.numerics.precision)

    def _to_pandas(self) -> pd.DataFrame:
        n = len(self.samples)
        estimator = self.provenance.estimator or {}
        uncovered = self.coverage.uncovered_states
        complexes = (
            list(self.complex_samples) if len(self.complex_samples) == n else [None] * n
        )
        complex_phi = (
            np.full(n, np.nan)
            if self.complex_phi_samples is None
            else self.complex_phi_samples
        )
        return pd.DataFrame(
            {
                "draw": range(n),
                "phi": self.samples,
                "complex": complexes,
                "complex_phi": complex_phi,
                "state": [self.state] * n,
                "subset": [self.subset] * n,
                "seed": self.seed,
                "regime": self.regime,
                "prior": estimator.get("prior"),
                "model": estimator.get("model"),
                "assumes_causal_dynamics": self.regime == "observational",
                "uncovered_states": [uncovered] * n,
                "prior_only_rows": len(uncovered),
                "screened": self.screened,
                "formalism": self.config.formalism.iit.version if self.config else None,
                "precision": self.config.numerics.precision if self.config else None,
            }
        )

    def to_pandas(self) -> pd.DataFrame:
        """Return one row per draw.

        Returns
        -------
        pandas.DataFrame
            Columns ``draw`` (the draw's index), ``phi`` (the φₛ sample,
            ``nan`` for an unreachable draw), ``complex`` (the units of the
            draw's maximal complex) and ``complex_phi`` (its φₛ). The last
            two are ``None`` and ``nan`` throughout when the complex search
            was screened or the result does not record them.
        """
        return super().to_pandas()

    def _describe(self, verbosity: int) -> Description:
        n = len(self.samples)
        phi = system_phi_label(self.config)
        p_positive = format_value(self.p_positive)
        rows = [
            Row("Draws", n),
            Row("State", self.state),
            Row("Subset", "whole substrate" if self.subset is None else self.subset),
            Row("Regime", self.regime),
        ]
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        rows += [Row("Seed", self.seed), Row(f"Draws with {phi} > 0", p_positive)]
        n_unreachable = int(np.count_nonzero(self.unreachable))
        if n_unreachable:
            rows.append(Row("Unreachable draws", f"{n_unreachable} of {n}"))
        conditional = self.conditional_quantiles([0.05, 0.5, 0.95])
        if conditional is not None:
            low, median, high = (format_value(q) for q in conditional)
            rows.append(
                Row(f"Median where {phi} > 0", f"{median} (90%: {low} to {high})")
            )
        rows.append(Row("Screened", self.screened))
        margin = self._smallest_mean_margin()
        if margin is not None:
            note = ""
            if self.effectively_tied:
                note = " (tied)"
            elif margin < self._spread():
                note = " (smaller than the spread of the draws)"
            rows.append(Row("Smallest margin at mean", format_value(margin) + note))
        sections = [Section(rows=tuple(rows))]
        return Description(
            title="PhiPosterior",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=f"PhiPosterior({n} draws, {phi} > 0 in {p_positive})",
        )

    @property
    def unreachable(self) -> NDArray[np.bool_]:
        """Per-draw mask of the draws in which the state is unreachable.

        ``True`` where the drawn substrate gives the candidate system's
        state no predecessor, so that φₛ is undefined (``nan`` in
        :attr:`samples`).
        """
        return np.isnan(self.samples)

    @property
    def p_unreachable(self) -> float:
        """Fraction of draws in which the analyzed state is unreachable.

        These draws arise when a posterior parameter is small enough for a
        drawn probability to round to exactly 0 or 1: a small prior, or
        unobserved states under a small prior. The other summaries leave
        them out, so a value well above zero means those summaries describe
        only part of the posterior.
        """
        return float(np.mean(self.unreachable))

    def _reachable(self) -> NDArray[np.float64]:
        """The φₛ samples of the draws in which the state is reachable."""
        return self.samples[~self.unreachable]

    @property
    def p_positive(self) -> float:
        """Fraction of the reachable draws with φₛ > 0.

        φₛ counts as positive when it exceeds the numerical tolerance the
        draws were computed under. ``nan`` if no draw is reachable.

        This is not a test of integration and does not estimate the
        probability that the system is integrated. A reducible substrate
        lies on the boundary of the set of substrates with φₛ = 0, and
        whether a draw near it has φₛ > 0 depends on the direction of the
        draw's deviation, not on its size. The fraction therefore does not
        tend to zero as data accumulates, though the φₛ values of the draws
        do. :meth:`p_above` asks the question at a scale the caller sets.
        """
        return self.p_above(self._tolerance())

    def p_above(self, threshold: float) -> float:
        """Fraction of the reachable draws with φₛ greater than ``threshold``.

        Parameters
        ----------
        threshold : float
            The φₛ value a draw must exceed. It has no default: the scale
            below which integration is treated as absent is a modeling
            choice, as for ``threshold`` in
            :meth:`SubstratePosterior.edge_probability`. Nonnegative.

        Returns
        -------
        float
            The fraction, or ``nan`` if no draw is reachable.

        Raises
        ------
        TypeError
            If ``threshold`` is not a number.
        ValueError
            If ``threshold`` is negative or ``nan``.
        """
        threshold = _as_threshold("threshold", threshold)
        reachable = self._reachable()
        if reachable.size == 0:
            return math.nan
        return float(np.mean(reachable > threshold))

    def quantiles(self, qs: Sequence[float]) -> NDArray[np.float64]:
        """Quantiles of the full mixture (zeros included) over reachable draws.

        ``nan`` for every quantile if no draw is reachable.
        """
        reachable = self._reachable()
        if reachable.size == 0:
            return np.full(np.shape(qs), np.nan)
        return np.quantile(reachable, qs)

    def conditional_quantiles(self, qs: Sequence[float]) -> NDArray[np.float64] | None:
        """Quantiles of φₛ over the reachable draws in which it is positive.

        Returns ``None`` when no sample is positive.
        """
        reachable = self._reachable()
        positive = reachable[reachable > self._tolerance()]
        if positive.size == 0:
            return None
        return np.quantile(positive, qs)

    @property
    def complex_identity(self) -> dict[tuple[int, ...], float] | None:
        """Fraction of draws in which each unit set is the maximal complex.

        The key ``()`` collects the draws with no maximal complex. ``None``
        when the complex search was screened: no draw's complex was then
        determined, and :attr:`reference_complex` holds the single identity
        the screen relied on.

        Like :attr:`p_positive`, the fractions count a complex with any
        φₛ > 0, however small; :meth:`complex_identity_above` applies a
        threshold.
        """
        if self.screened or len(self.complex_samples) != len(self.samples):
            return None
        total = len(self.complex_samples)
        return {
            units: count / total
            for units, count in Counter(self.complex_samples).items()
        }

    def complex_identity_above(
        self, threshold: float
    ) -> dict[tuple[int, ...], float] | None:
        """Fraction of draws in which each unit set is a maximal complex with
        φₛ greater than ``threshold``.

        A draw whose maximal complex has φₛ at or below the threshold counts
        under the key ``()``, with the draws that have no complex: the
        maximal complex has the largest φₛ of the draw's candidates, so no
        other candidate exceeds the threshold either.

        Parameters
        ----------
        threshold : float
            The φₛ value a complex must exceed; nonnegative. See
            :meth:`p_above`.

        Returns
        -------
        dict[tuple[int, ...], float] or None
            The fractions, or ``None`` when the complex search was screened.

        Raises
        ------
        TypeError
            If ``threshold`` is not a number.
        ValueError
            If ``threshold`` is negative or ``nan``, or the result does not
            record the φₛ of each draw's complex.
        """
        threshold = _as_threshold("threshold", threshold)
        if self.complex_identity is None:
            return None
        if self.complex_phi_samples is None:
            raise ValueError(
                "this result does not record the φₛ of each draw's maximal "
                "complex (complex_phi_samples is None), so no threshold can "
                "be applied to it"
            )
        total = len(self.complex_samples)
        counts = Counter(
            units if value > threshold else ()
            for units, value in zip(
                self.complex_samples, self.complex_phi_samples, strict=True
            )
        )
        return {units: count / total for units, count in counts.items()}

    @property
    def effectively_tied(self) -> bool | None:
        """Whether a selection of the candidate system is tied at the
        posterior-mean substrate.

        ``True`` when the margin of the partition or of the specified cause
        or effect state (:attr:`mean_margins`) is zero up to the numerical
        tolerance the draws were computed under. ``None`` when the margins
        were not recorded.

        φₛ can be discontinuous at a tie: under IIT 4.0 as published in
        2023, a tied partition selection can give a φₛ that an arbitrarily
        small change of the TPM halves. Posterior draws are almost never
        exactly on the tie, so near one the draws need not centre on the
        true φₛ however much data there is. A margin that is small against
        the spread of the draws is the same warning in weaker form.
        """
        if self.mean_margins is None:
            return None
        tolerance = self._tolerance()
        return any(
            margin is not None and abs(margin) <= tolerance
            for margin in self.mean_margins.values()
        )

    def _smallest_mean_margin(self) -> float | None:
        """The smallest selection margin at the posterior mean, if any."""
        margins = [
            margin for margin in (self.mean_margins or {}).values() if margin is not None
        ]
        return min(margins) if margins else None

    def _spread(self) -> float:
        """Standard deviation of the reachable φₛ draws (0 for fewer than 2)."""
        reachable = self._reachable()
        return float(np.std(reachable, ddof=1)) if reachable.size > 1 else 0.0

    def plot(self, **kwargs: Any) -> Any:
        """Plot this posterior with :func:`pyphi.visualize.plot_phi_posterior`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_phi_posterior`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_phi_posterior`.
        """
        from pyphi.visualize import plot_phi_posterior

        return plot_phi_posterior(self, **kwargs)

    def __float__(self) -> float:
        detail = ""
        if not self.coverage.is_complete:
            n = len(self.coverage.uncovered_states)
            detail = (
                f" {n} of {self.coverage.n_states} states were never"
                " observed, so the underlying TPM is unconstrained there"
                " (uncovered states are unidentified, not merely unsampled)."
            )
        raise TypeError(
            "A PhiPosterior is a distribution over φₛ (generically a mixture"
            " of a point mass at zero and a continuous density) and cannot"
            " be summarized by one float. Use .p_above(threshold),"
            " .quantiles(qs), .conditional_quantiles(qs), or .samples." + detail
        )


def _optional_array_equal(a: NDArray | None, b: NDArray | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return np.array_equal(a, b, equal_nan=True)


def _eval_posterior_draw(
    sample: Substrate,
    *,
    state: tuple[int, ...],
    units: tuple[int, ...] | None,
    screened: bool,
    on_unreachable: str,
) -> tuple[float, tuple[int, ...] | None, float | None]:
    """Evaluate one posterior draw: its φₛ and (unless screened) maximal complex.

    When ``screened`` is ``False``, the maximal-complex search already computes
    the SIA for the winner and every overlapping irreducible candidate
    (including the whole substrate whenever any subcomplex wins). Reusing that
    value avoids evaluating the largest candidate's SIA twice per draw.
    """
    target_units = tuple(range(len(sample))) if units is None else units
    if screened:
        try:
            sia = System(sample, state, subset=target_units).sia()
            return float(sia.phi), None, None
        except exceptions.StateUnreachableError:
            if on_unreachable == "raise":
                raise
            return math.nan, None, None

    target_system: System | None = None
    try:
        target_system = System(sample, state, subset=target_units)
    except exceptions.StateUnreachableError:
        if on_unreachable == "raise":
            raise

    try:
        complex_ = maximal_complex(sample, state)
    except exceptions.StateUnreachableError:
        # No candidate system is reachable in this draw.
        if on_unreachable == "raise":
            raise
        if target_system is None:
            return math.nan, (), 0.0
        return float(target_system.sia().phi), (), 0.0

    complex_units = tuple(int(i) for i in complex_.unit_indices)
    complex_phi = float(complex_.phi) if complex_ else 0.0
    if target_system is None:
        return math.nan, complex_units, complex_phi

    phi: float | None = None
    if complex_ and complex_units == target_units:
        phi = complex_phi
    elif complex_:
        for candidate in complex_.excluded:
            if candidate.unit_indices == target_units and candidate.phi is not None:
                phi = float(candidate.phi)
                break
    if phi is None:
        phi = float(target_system.sia().phi)
    return phi, complex_units, complex_phi


def phi_posterior(
    posterior: SubstratePosterior,
    state: tuple[int, ...],
    *,
    n_samples: int,
    seed: int,
    subset: Sequence[int] | None = None,
    formalism: str | None = None,
    screen_margin: float | None = None,
    on_unreachable: str = "skip",
    parallel: bool | None = None,
    progress: bool | None = None,
) -> PhiPosterior:
    """Propagate a substrate posterior through the SIA by Monte Carlo.

    Each draw samples one substrate from ``posterior``, computes the SIA of
    the candidate system, and finds the maximal complex. A single generator
    seeded with ``seed`` drives every draw.

    Parameters
    ----------
    posterior : SubstratePosterior
        The substrate posterior to propagate.
    state : tuple[int, ...]
        The substrate state to analyze.
    n_samples : int
        Number of Monte Carlo draws; at least 1.
    seed : int
        Seed for the draws (required; saved on the result). A nonnegative
        integer.
    subset : Sequence[int | str] or None, optional
        Units of the candidate system, by index or label; ``None`` uses the
        whole substrate. The result records the unit indices.
    formalism : str or None, optional
        Leave unset to compute IIT under the active configuration. Pass an
        earlier version's name only to reproduce published results; it
        applies to every draw of this call, as in :func:`pyphi.analyze`.
    screen_margin : float or None, optional
        Margin threshold for the complex-identity screen; ``None``
        (default) disables it. Nonnegative. When given, the maximal complex
        of the posterior-mean substrate is computed once and recorded as
        ``reference_complex``. If that reference complex exists and the
        complex-identity margin is greater than the threshold by more than
        ``config.numerics.precision`` allows for rounding, the
        per-draw search for the maximal complex is skipped. The margin is
        the gap between the φₛ of the best irreducible candidate system at
        the mean and that of the runner-up; with no runner-up it is the
        winner's own φₛ, its gap to having no complex at all. The reference
        SIA's internal margins are recorded on the result for audit but
        do not gate the screen: a tied partition or specified state
        within the winner does not contest which units win. The per-draw
        SIA (and hence every φₛ sample) is always computed in full, and
        the draw stream is identical to the unscreened run.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a draw in which the analyzed state is unreachable.
        ``"skip"`` (default) skips evaluating that draw, stores ``nan`` as
        its φₛ (counted in :attr:`PhiPosterior.p_unreachable`), and goes on;
        ``"raise"`` lets :class:`~pyphi.exceptions.StateUnreachableError`
        end the call.
    parallel : bool or None, optional
        Evaluate draws in parallel; ``None`` (default) follows
        ``config.infrastructure.parallel``. Draws are sampled from the same
        seeded generator regardless, so parallel and sequential runs return
        identical samples.
    progress : bool or None, optional
        Show a progress bar over the draws; ``None`` (default) follows
        ``config.infrastructure.progress_bars``.

    Returns
    -------
    PhiPosterior
        The per-draw φₛ values and complex identities.

    Raises
    ------
    TypeError
        If ``n_samples`` or ``seed`` is not an integer, ``screen_margin``
        is not a number, or ``parallel`` / ``progress`` is not a bool or
        ``None``.
    ValueError
        If ``n_samples`` is less than 1, ``seed`` or ``screen_margin`` is
        negative, or ``on_unreachable`` is not a known option.
    StateUnreachableError
        If a draw makes the state unreachable and ``on_unreachable`` is
        ``"raise"``.

    Notes
    -----
    The screen is a compute heuristic, not a bound: margins at the
    posterior mean say nothing about a draw far from the mean. A screened
    result therefore reports no distribution over complexes
    (``complex_identity`` is ``None``); it reports the one reference
    complex the screen relied on. The threshold is a
    modeling choice about the scale at which a selection counts as safely
    untied, which the caller must make. Use
    screening after the posterior is tight, or after an unscreened pilot.

    The SIA of the candidate system at the posterior-mean substrate is
    always computed, at the cost of one more draw, and its selection
    margins are recorded as ``mean_margins``. See
    :attr:`PhiPosterior.effectively_tied` for what a small margin implies.

    A Beta draw is exactly 0 or 1 once one of its parameters is small.
    Floating-point numbers are about 10⁻¹⁶ apart just below 1, and a draw
    falls within that distance of 1 with probability about (10⁻¹⁶)ᵃ for a
    small parameter a: about 3% at a = 0.1 and 70% at a = 0.01. Such
    parameters arise from a prior that small. The same holds for the
    probabilities of a unit with more than two states, which are drawn as
    products of Beta draws. A draw in which enough cells are exact can leave
    the state without a predecessor. Setting those draws aside conditions
    the summaries on the draws that kept the state reachable, so
    :attr:`PhiPosterior.p_unreachable` should be read alongside them.
    """
    n_samples = _as_integer("n_samples", n_samples, 1)
    seed = _as_integer("seed", seed, 0)
    state = tuple(int(unit) for unit in materialize_state(state))
    if len(state) != posterior.n_units:
        raise ValueError(
            f"state must have one entry per unit: got {len(state)} entries "
            f"for {posterior.n_units} units"
        )
    for unit_idx, (value, size) in enumerate(
        zip(state, posterior.alphabet, strict=True)
    ):
        if not 0 <= value < size:
            raise ValueError(
                f"state[{unit_idx}]={value} is outside unit {unit_idx}'s "
                f"alphabet range(0, {size})"
            )
    subset_arg = materialize_subset(subset)
    if screen_margin is not None:
        screen_margin = _as_threshold("screen_margin", screen_margin)
    on_unreachable_mode = check_on_unreachable(on_unreachable)
    assert on_unreachable_mode is not None
    parallel_flag = check_parallel_flag(parallel)
    progress_flag = check_progress_flag(progress)
    with presets.use(formalism):
        return _phi_posterior(
            posterior,
            state,
            n_samples,
            seed,
            subset_arg,
            screen_margin,
            on_unreachable_mode,
            parallel_flag,
            progress_flag,
        )


def _phi_posterior(
    posterior: SubstratePosterior,
    state: tuple[int, ...],
    n_samples: int,
    seed: int,
    subset: Sequence[int] | None,
    screen_margin: float | None,
    on_unreachable: str,
    parallel: bool | None,
    progress: bool | None,
) -> PhiPosterior:
    """Propagate a substrate posterior under the active configuration."""
    start = time.perf_counter()
    caller_config = config.snapshot()

    mean = posterior.mean_substrate()
    units: tuple[int, ...] | None = None
    if subset is not None:
        units = tuple(int(i) for i in mean.unit_labels.coerce_to_indices(subset))
    target_units = tuple(range(len(mean))) if units is None else units

    # The candidate system at the posterior mean: its selection margins show
    # whether the draws surround a tie, where φₛ can be discontinuous. When
    # screening is enabled, reuse the reference maximal complex's SIA and
    # excluded candidates instead of re-evaluating the powerset a second time.
    mean_margins: dict[str, float | None] | None = None
    screened = False
    reference_margins = None
    reference_complex: tuple[int, ...] | None = None
    with config.override(parallel=False, progress_bars=False):
        if screen_margin is not None:
            try:
                reference = maximal_complex(mean, state)
            except exceptions.StateUnreachableError:
                reference = None
            if reference is not None:
                reference_complex = tuple(int(i) for i in reference.unit_indices)
                reference_margins = _selection_margins(reference.sia)
                # The identity the screen relies on is *which candidate system* is
                # the maximal complex, so the gate must also cover that selection:
                # the φ_s gap between the top two irreducible candidates (overlapping
                # candidates included — any of them coming within the threshold of
                # the winner contests the identity). A lone candidate competes with
                # there being no complex, so its margin is its own φ_s.
                if reference:
                    candidate_phis = [float(reference.phi)] + [
                        float(c.phi) for c in reference.excluded if c.phi is not None
                    ]
                    complement = tuple(
                        i
                        for i in mean.causally_significant_units
                        if i not in reference_complex
                    )
                    if complement:
                        disjoint = list(
                            reachable_systems(mean, state, subset=complement)
                        )
                        if disjoint:
                            candidate_phis.extend(
                                float(sia.phi)
                                for sia in irreducible_sias(
                                    mean, state, candidates=disjoint
                                )
                            )
                    candidate_phis.sort(reverse=True)
                else:
                    # numerics: exact — reported margin (caller-owned raw threshold).
                    candidate_phis = sorted(
                        (float(sia.phi) for sia in irreducible_sias(mean, state)),
                        reverse=True,
                    )
                runner_up = candidate_phis[1] if len(candidate_phis) > 1 else 0.0
                reference_margins["complex"] = (
                    max(0.0, candidate_phis[0] - runner_up) if candidate_phis else None
                )
                # Only the complex-identity margin gates the screen: the object
                # relied on is the winning unit set, and internal ties within the
                # winner (a tied MIP or specified state) do not contest which
                # units win. The winner's own margins are recorded for audit.
                # The margin must exceed the threshold beyond the numerical
                # tolerance: two candidates with equal φ_s can differ by rounding,
                # and that difference must not clear a threshold of zero.
                complex_margin = reference_margins["complex"]
                screened = (
                    bool(reference)
                    and complex_margin is not None
                    and numerics.lt(screen_margin, complex_margin)
                )
                if reference and reference_complex == target_units:
                    mean_margins = _selection_margins(reference.sia)

        if mean_margins is None:
            try:
                mean_margins = _selection_margins(
                    System(mean, state, subset=target_units).sia()
                )
            except exceptions.StateUnreachableError:
                mean_margins = None

    rng = np.random.default_rng(seed)
    # Sample from the exact seeded RNG stream in parent order so parallel and
    # sequential runs evaluate the identical sequence of substrates; sequential
    # execution streams draws lazily in O(1) substrate memory.
    drawn = (posterior.sample(rng=rng) for _ in range(n_samples))
    worker = partial(
        _eval_posterior_draw,
        state=state,
        units=units,
        screened=screened,
        on_unreachable=on_unreachable,
    )
    outcomes = run_batch(
        worker,
        drawn,
        total=n_samples,
        parallel=parallel,
        progress=progress,
        desc="Sampling φₛ posterior",
        chunksize=1,
    )

    phis = [phi for phi, _, _ in outcomes]
    complexes = [] if screened else [c for _, c, _ in outcomes if c is not None]
    complex_phis = [] if screened else [cp for _, _, cp in outcomes if cp is not None]
    return PhiPosterior(
        samples=np.array(phis, dtype=np.float64),
        complex_samples=tuple(complexes),
        state=state,
        subset=units,
        seed=seed,
        regime=posterior.regime,
        coverage=posterior.coverage,
        provenance=Provenance.capture(
            seed=seed,
            wall_time=time.perf_counter() - start,
            estimator={
                **(posterior.provenance.estimator or {}),
                "prior": posterior.prior,
            },
        ),
        screen_margin=screen_margin,
        screened=screened,
        reference_margins=reference_margins,
        complex_phi_samples=(
            None if screened else np.array(complex_phis, dtype=np.float64)
        ),
        reference_complex=reference_complex,
        mean_margins=mean_margins,
        config=caller_config,
    )


def _split_transition_data(data: Any) -> tuple[NDArray[Any], NDArray[Any]]:
    """Split a ``(T, n)`` trajectory or ``(current, next)`` pair into arrays."""
    if isinstance(data, np.ndarray):
        return data[:-1], data[1:]
    if isinstance(data, (tuple, list)) and len(data) == 2:
        first, second = np.asarray(data[0]), np.asarray(data[1])
        if (
            first.ndim == 2
            or second.ndim == 2
            or (isinstance(data[0], np.ndarray) and isinstance(data[1], np.ndarray))
        ):
            return first, second
    trajectory = np.asarray(data)
    return trajectory[:-1], trajectory[1:]


def estimate_substrate(
    data: (ArrayLike | tuple[NDArray[np.integer], NDArray[np.integer]]),
    *,
    regime: str,
    prior: float = 0.5,
    unit_labels: Sequence[str] | None = None,
    model: str = "counts",
    alphabet: int | Sequence[int] | None = None,
) -> SubstratePosterior:
    """Estimate a posterior over substrates from transition data.

    Parameters
    ----------
    data : array-like or tuple[numpy.ndarray, numpy.ndarray]
        Either a pair ``(current, next)`` of integer arrays, each of
        shape ``(T, n)`` with one transition per row (the natural form
        for perturbational trials), or a single ``(T, n)`` trajectory —
        an array or sequence of states such as :meth:`Substrate.simulate`
        returns — whose transitions are the consecutive state pairs (the
        natural form for observational recordings). Both
        forms are accepted under both regimes. Each value is the index of
        a unit's state: 0 or 1 for a binary unit, and ``0, …, k − 1`` for
        a unit declared with ``k`` states in ``alphabet``.
    regime : {"perturbational", "observational"}
        Required assertion about how the data was produced:
        ``"perturbational"`` (current states set by intervention) or
        ``"observational"`` (passively recorded trajectory; see the
        module docstring for the identifiability caveat).
    prior : float, optional
        Symmetric Dirichlet prior pseudocount added to every next state of
        every unit at every current state (default Jeffreys, ``1/2``); for
        a binary unit, the symmetric Beta prior on each TPM cell. Must be
        positive and finite. A prior of 0.1 or less makes posterior draws
        contain cells that are exactly 0 or 1, increasingly often as it
        shrinks, and such draws can make a state unreachable; see
        :attr:`PhiPosterior.p_unreachable`.
    unit_labels : Sequence[str] or None, optional
        Optional labels for the substrate units, one per unit.
    model : str, optional
        Estimation model; only ``"counts"`` is implemented.
    alphabet : int or Sequence[int] or None, optional
        Number of states of the units: ``None`` (default) makes every unit
        binary, an integer gives every unit that many states, and a
        sequence gives one size per unit, as for
        :class:`~pyphi.substrate.Substrate`. The sizes cannot be read off
        the data: a unit with three states whose recording shows only two
        of them looks binary.

    Returns
    -------
    SubstratePosterior
        An independent Dirichlet posterior over every unit's next state at
        every current state (a Beta posterior over every TPM cell, for
        binary units), with a :class:`CoverageReport`.

    Raises
    ------
    TypeError
        If ``alphabet`` is not an integer or a sequence of integers.
    ValueError
        If ``regime`` is not a known regime, ``prior`` is not positive and
        finite, the data is not a ``(T, n)`` trajectory or pair of such
        arrays with at least one unit, ``alphabet`` does not give one size
        of at least 2 per unit, a data value is not a state index of its
        unit, or ``unit_labels`` does not hold one label per unit.
    NotImplementedError
        If ``model`` is not ``"counts"``.

    Notes
    -----
    The Dirichlet distribution is conjugate to the categorical likelihood
    of a unit's next state, so the posterior parameters are the prior
    pseudocount plus the number of observed transitions from the current
    state into each next state. With two states the Dirichlet is the Beta
    distribution, and the posterior of a binary unit is
    ``Beta(prior + count_on, prior + count_off)`` over its ON probability.
    The pseudocount 1/2 is the Jeffreys prior for any number of states.
    """
    if model != "counts":
        raise NotImplementedError(f"model={model!r}; only 'counts' is implemented")
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    try:
        prior = float(prior)
    except (TypeError, ValueError):
        raise ValueError(f"prior must be a number, got {prior!r}") from None
    if not (prior > 0 and math.isfinite(prior)):
        raise ValueError(f"prior must be positive and finite, got {prior}")

    current, next_ = _split_transition_data(data)
    if current.ndim != 2 or current.shape != next_.shape:
        raise ValueError(
            "data must be a (T, n) trajectory or a pair of (T, n) arrays "
            f"of equal shape; got shapes {current.shape} and {next_.shape}"
        )
    n = current.shape[1]
    sizes = _as_alphabet(alphabet, n)
    for i, size in enumerate(sizes):
        valid = np.isin(current[:, i], range(size)) & np.isin(next_[:, i], range(size))
        if valid.all():
            continue
        if alphabet is None:
            raise ValueError(
                "data values must be 0 or 1 when every unit is binary (the "
                f"default), but unit {i} has other values; give the number of "
                "states of each unit with alphabet= to estimate units with "
                "more than two states"
            )
        raise ValueError(
            f"data values of unit {i} must be state indices in range({size}) "
            f"(alphabet {sizes}), but it has other values"
        )
    if n < 1:
        raise ValueError(
            f"data must have at least one unit (column); got shape {current.shape}"
        )
    if unit_labels is not None:
        unit_labels = tuple(unit_labels)
        if len(unit_labels) != n:
            raise ValueError(
                f"unit_labels must hold one label per unit: got "
                f"{len(unit_labels)} labels for {n} units"
            )
    n_states = math.prod(sizes)
    # Little-endian row index of each current state: the first unit is the
    # least significant digit, with the units' alphabet sizes as radices.
    rows = current.astype(np.int64) @ _state_strides(sizes)
    parameters = []
    for i, size in enumerate(sizes):
        counts = np.zeros((n_states, size))
        np.add.at(counts, (rows, next_[:, i].astype(np.int64)), 1.0)
        parameters.append(counts + prior)
    row_counts = np.bincount(rows, minlength=n_states)

    coverage = CoverageReport(counts=row_counts, n_units=n, alphabet=sizes)
    n_states_observed = int(np.count_nonzero(coverage.counts))
    estimator: dict[str, Any] = {
        "regime": regime,
        "model": model,
        "prior": float(prior),
        "n_transitions": int(coverage.counts.sum()),
        "n_states_observed": n_states_observed,
        "n_states_total": coverage.n_states,
        "uncovered_state_count": coverage.n_states - n_states_observed,
    }
    if any(size != 2 for size in sizes):
        # Recorded for units with more than two states only: a record
        # without this entry describes binary units.
        estimator["alphabet"] = list(sizes)
    return SubstratePosterior(
        alpha=parameters,
        regime=regime,
        prior=prior,
        coverage=coverage,
        unit_labels=unit_labels,
        provenance=Provenance.capture(estimator=estimator),
    )
