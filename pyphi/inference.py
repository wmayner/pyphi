"""Estimate a substrate and its φₛ from observed states.

:func:`estimate_substrate` takes a recording of the units' states, or the results
of an experiment, and estimates the probability of each transition. The result
is a :class:`SubstratePosterior`, a probability distribution that also says how
uncertain each probability is. :func:`phi_posterior` carries this uncertainty over
to φₛ: it draws many substrates from the distribution and computes φₛ for each.

Do not compute φₛ from a single estimated substrate, such as the most probable or
the average one. Its value can be far from the true one, and nothing would show
it. See :doc:`/howto/estimate-from-data` for a guide.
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
from . import validate
from ._substrate_search import irreducible_sias
from ._substrate_search import maximal_complex
from ._units import as_integer
from ._workflow import run_batch
from ._workflow import scientific_config
from .conf import config
from .conf import presets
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
from .exceptions import WorkLimitExceeded
from .labels import UnitLabels
from .models.fmt import fmt_units
from .models.pandas import ToPandasMixin
from .provenance import HasProvenance
from .provenance import Provenance
from .serializable import Serializable
from .substrate import Substrate
from .substrate import reachable_systems
from .system import System
from .warnings import PyPhiWarning

REGIMES = ("perturbational", "observational")

# How many entries the tables of an estimate can have. They take up to 16 bytes each.
_MAX_TABLE_ENTRIES = 2**28


def _selection_margins(sia: Any) -> dict[str, float | None]:
    """How far the selected partition and system states are from changing.

    A margin is None if there was no other candidate. IIT 3.0 has none.
    """
    record = sia._pandas_record()
    return {
        name: record.get(f"{name}_margin")
        for name in ("partition", "cause_state", "effect_state")
    }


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
    The probability of the last state is drawn first, then that of the state before
    it as a share of what is left, and so on. The share of state ``v`` is
    ``Beta(α_v, α_0 + … + α_{v−1})``, and state 0 takes the remainder. This is
    exactly the Dirichlet distribution, and for two states it is the single draw
    ``p(1) ~ Beta(α_1, α_0)``. Beta draws stay accurate for small parameters, where
    normalizing independent Gamma draws divides zero by zero.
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
    """How often each current state was observed.

    This is the ``coverage`` of a :class:`SubstratePosterior`. If a state was never
    observed, the data say nothing about the transitions from it, and their
    estimated probabilities come from the prior alone.

    Attributes
    ----------
    counts : numpy.ndarray
        The number of observed transitions from each state, in little-endian order
        (the first unit changes fastest).
    n_units : int
        The number of units.
    alphabet : tuple of int
        The number of states of each unit.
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

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    @property
    def n_states(self) -> int:
        """The number of possible states of the substrate."""
        return math.prod(self.alphabet)

    @property
    def uncovered_states(self) -> tuple[tuple[int, ...], ...]:
        """The states that were never observed."""
        return tuple(
            _index_to_state(int(i), self.alphabet)
            for i in np.flatnonzero(self.counts == 0)
        )

    @property
    def fraction_covered(self) -> float:
        """The fraction of the possible states that were observed at least once."""
        return float(np.count_nonzero(self.counts)) / self.n_states

    @property
    def is_complete(self) -> bool:
        """Whether every possible state was observed at least once."""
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
        """Return a table with one row per state.

        The columns are ``state`` and ``count``.
        """
        return super().to_pandas()

    def plot(self, **kwargs: Any) -> Any:
        """Plot how often each state was observed.

        Parameters
        ----------
        **kwargs : Any
            Options of :func:`pyphi.visualize.plot_coverage`.

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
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
    """The probability distribution of a substrate, given observed transitions.

    Returned by :func:`estimate_substrate`. Use :func:`phi_posterior` to compute φₛ from
    it, :meth:`sample` to draw single substrates, and :meth:`edge_probability` to see
    which units affect each other.

    For each current state, the probabilities of a unit's next states have a
    Dirichlet distribution. For a binary unit, this is a Beta distribution of its
    probability of being ON (see :attr:`alpha_on`). The distributions for different
    units and different current states are independent.

    Attributes
    ----------
    alpha : tuple of numpy.ndarray
        The parameters of the Dirichlet distributions. There is one array per unit,
        with one row per current state, in little-endian order (the first unit
        changes fastest), and one column per next state of the unit. Each parameter
        is the prior plus the number of times that the transition was observed.
    regime : str
        How the data were produced: ``"perturbational"`` or ``"observational"``.
    prior : float
        The number added to every count.
    coverage : CoverageReport
        How often each current state was observed.
    unit_labels : sequence of str or None
        The labels of the units.
    provenance : Provenance
        The software, the machine and the settings of the estimate.

    Notes
    -----
    A distribution that was obtained in another way can be used too. Construct the
    object from its parameters, together with the other attributes. The parameters
    are given as ``alpha`` or, for binary units, as two arrays ``alpha_on`` and
    ``alpha_off`` with one row per current state and one column per unit.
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

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    @property
    def alphabet(self) -> tuple[int, ...]:
        """The number of states of each unit."""
        return tuple(unit.shape[1] for unit in self.alpha)

    @property
    def is_binary(self) -> bool:
        """Whether every unit has exactly two states."""
        return all(size == 2 for size in self.alphabet)

    @property
    def n_units(self) -> int:
        """The number of units."""
        return len(self.alpha)

    @property
    def n_states(self) -> int:
        """The number of possible states of the substrate."""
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
        """Return a table of the estimated transition probabilities.

        There is one row for each combination of a current state (``state``), a unit
        (``unit``) and a next state of that unit (``next_state``). The other columns
        are:

        - ``mean``: the estimated probability of the transition (the posterior mean).
        - ``count``: the number of observed transitions from the current state.
        - ``prior_only``: whether there were none. ``mean`` then comes from the prior.
        - ``alpha``: the parameter of the Dirichlet distribution.
        - ``prior`` and ``regime``: the arguments of :func:`estimate_substrate`.
        """
        return super().to_pandas()

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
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
            labels = UnitLabels(self.unit_labels, range(self.n_units))
            rows.insert(1, Row("Labels", labels.label_string(None)))
        sections = [Section(rows=tuple(rows))]
        return Description(
            title="SubstratePosterior",
            sections=tuple(sections),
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
        """The first Beta parameter of each unit's probability of being ON.

        This is the prior plus the number of transitions in which the unit was ON next.
        The array has one row per current state and one column per unit. Each
        probability has the distribution ``Beta(alpha_on, alpha_off)``, whose mean is
        ``alpha_on / (alpha_on + alpha_off)``.

        Raises
        ------
        ValueError
            If some unit is not binary.
        """
        self._require_binary("alpha_on")
        return self._beta_parameters[0]

    @property
    def alpha_off(self) -> NDArray[np.float64]:
        """The second Beta parameter of each unit's probability of being ON.

        This is the prior plus the number of transitions in which the unit was OFF next.
        See :attr:`alpha_on`.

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
        """Draw one substrate at random from the distribution.

        To compute φₛ for many draws, use :func:`phi_posterior`. Give either ``seed`` or
        ``rng``.

        Parameters
        ----------
        seed : int, optional
            The seed of the random numbers. The same seed gives the same substrate.
        rng : numpy.random.Generator, optional
            A random number generator to use instead. Use one generator to draw several
            different substrates.

        Returns
        -------
        Substrate
            A substrate with the drawn transition probabilities.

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
        """Return the substrate with the average of each transition probability.

        Do not report its φₛ as an estimate. Averaging treats uncertainty about a
        probability as if it were randomness in the substrate: a unit about which
        nothing is known becomes one that is ON half of the time. The result can be
        below or above the true φₛ. Use :func:`phi_posterior` instead.

        Returns
        -------
        Substrate
            The substrate at the posterior mean.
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
        """Return the probability that one unit affects another by more than a threshold.

        There is one value for each pair of units: the fraction of substrates drawn from
        the distribution in which the effect exceeds the threshold. A threshold is needed
        because two estimated probabilities are never exactly equal, so that every unit
        appears to affect every other at least slightly.

        Parameters
        ----------
        n_samples : int
            The number of draws, at least 1.
        seed : int
            The seed of the random numbers, at least 0.
        threshold : float
            The value to exceed, between 0 and 1. The effect of unit ``a`` on unit ``b``
            is the largest change in the probability of ``b`` being ON that results from
            changing ``a`` alone, over all states of the other units. If ``b`` has more
            than two states, it is the largest total variation distance between the
            distributions of its next state.

        Returns
        -------
        numpy.ndarray
            A square array. The row is the unit that affects, and the column is the unit
            that is affected.

        Raises
        ------
        TypeError
            If ``n_samples`` or ``seed`` is not an integer, or ``threshold`` is not a
            number.
        ValueError
            If an argument is out of range.

        Warns
        -----
        PyPhiWarning
            If some states were never observed.

        Notes
        -----
        An entry can be large although there is no connection, for two reasons:

        - Some states were never observed. The probabilities for them are drawn from the
          prior and differ widely: with the default prior and binary units, by more than
          0.2 in about two thirds of the draws.
        - There are few observations per state. The effect is the largest of many
          differences, one for each state of the other units, and a random error in any
          of them is enough. The number of differences doubles with each binary unit, so
          larger substrates need more observations per state or a higher threshold.
        """
        n_samples = _as_integer("n_samples", n_samples, 1)
        seed = _as_integer("seed", seed, 0)
        threshold = _as_threshold("threshold", threshold, upper=1.0)
        if not self.coverage.is_complete:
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
        """Plot how often each state was observed, or which units affect each other.

        Parameters
        ----------
        kind : {"coverage", "edge_probability"}, optional
            ``"coverage"`` (the default) shows the number of observations of each state.
            ``"edge_probability"`` shows the result of :meth:`edge_probability`, and
            needs its arguments ``n_samples``, ``seed`` and ``threshold``.
        **kwargs : Any
            These arguments, and options of :func:`pyphi.visualize.plot_coverage` or
            :func:`pyphi.visualize.plot_edge_probability`.

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.

        Raises
        ------
        ValueError
            If ``kind`` is unknown.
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
    """φₛ of a system in many substrates that are compatible with the data.

    Returned by :func:`phi_posterior`. :meth:`quantiles` gives an interval for φₛ, and
    :meth:`p_above` the probability that it exceeds a value. Often φₛ is exactly 0 in
    some of the draws and spread over positive values in the others. A single number
    would describe neither, so ``float()`` raises an error.

    Before relying on an interval, compare ``mean_margins`` with its width (see the
    notes of :func:`phi_posterior`).

    Attributes
    ----------
    samples : numpy.ndarray
        φₛ of the system in each draw. ``NaN`` if the state cannot be reached in that
        draw. The summaries of φₛ leave these draws out (see :attr:`p_unreachable`).
    complex_samples : tuple of tuple of int
        The units of the maximal complex in each draw, or ``()`` if there is none.
        This can be another set of units than the system. Empty if ``screened``.
    complex_phi_samples : numpy.ndarray or None
        φₛ of the maximal complex in each draw, or 0 if there is none. ``None`` if
        ``screened``.
    state : tuple of int
        The state of the substrate.
    subset : tuple of int or None
        The units of the system, or ``None`` for the whole substrate.
    seed : int
        The seed of the draws.
    regime : str
        How the data were produced: ``"perturbational"`` or ``"observational"``.
    coverage : CoverageReport
        How often each state was observed in the data.
    mean_margins : dict of str to float or None
        How far the next best ``"partition"``, ``"cause_state"`` and
        ``"effect_state"`` were from being selected, for the system in the average
        substrate. An entry is ``None`` if there is no margin to report, for example
        because there was only one candidate or the search stopped early. The whole
        attribute is ``None`` if the state cannot be reached there.
    screen_margin : float or None
        The argument of :func:`phi_posterior`.
    screened : bool
        Whether the search for the maximal complex was skipped in the draws.
    reference_complex : tuple of int or None
        The maximal complex of the average substrate, or ``()`` if it has none.
        ``None`` if ``screen_margin`` was not given, or the state cannot be reached
        there.
    reference_margins : dict of str to float or None
        The margins of that complex, as in ``mean_margins``, and an entry
        ``"complex"``: by how much its φₛ exceeds that of the next best system, or
        its own φₛ if there is no other. The search is skipped if this is larger than
        ``screen_margin``. ``None`` in the same cases as ``reference_complex``.
    unit_labels : tuple of str or None
        The labels of all units of the substrate.
    config : ConfigSnapshot or None
        The configuration of the analyses.
    provenance : Provenance
        The software, the machine, the running time and the settings of the estimate.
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
    unit_labels: tuple[str, ...] | None = None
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
            and self.unit_labels == other.unit_labels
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
        return numerics.tolerance(source.numerics.precision)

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
        """Return a table with one row per draw.

        The columns that differ between draws are:

        - ``draw``: the number of the draw.
        - ``phi``: φₛ of the system, or ``NaN`` if the state cannot be reached.
        - ``complex`` and ``complex_phi``: the units of the maximal complex and its φₛ.
          Empty if ``screened``.

        The others repeat how the values were obtained, so that tables from several
        analyses can be combined: ``state``, ``subset``, ``seed``, ``regime``,
        ``prior``, ``model``, ``assumes_causal_dynamics`` (whether the regime is
        ``"observational"``), ``uncovered_states`` and their number
        ``prior_only_rows``, ``screened``, ``formalism`` and ``precision``.

        Returns
        -------
        pandas.DataFrame
            The table.
        """
        return super().to_pandas()

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        n = len(self.samples)
        phi = system_phi_label(self.config)
        p = self.p_positive
        p_positive = "unknown" if math.isnan(p) else f"{p:.1%}"
        all_units = range(len(self.state))
        labels = UnitLabels(self.unit_labels, all_units) if self.unit_labels else None
        rows = [
            Row("Draws", n),
            Row("System", fmt_units(self.subset or all_units, labels)),
            Row("State", self.state),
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
            sections=tuple(sections),
            compact=f"PhiPosterior({n} draws, {phi} > 0 in {p_positive})",
        )

    @property
    def unreachable(self) -> NDArray[np.bool_]:
        """Whether the state cannot be reached, for each draw.

        φₛ is not defined for these draws.
        """
        return np.isnan(self.samples)

    @property
    def p_unreachable(self) -> float:
        """The fraction of draws in which the state cannot be reached.

        The summaries of φₛ leave these draws out. If the fraction is well above 0, they
        describe only a part of the distribution. This happens with a small ``prior``
        (see the notes of :func:`phi_posterior`).
        """
        return float(np.mean(self.unreachable))

    def _reachable(self) -> NDArray[np.float64]:
        """The φₛ samples of the draws in which the state is reachable."""
        return self.samples[~self.unreachable]

    @property
    def p_positive(self) -> float:
        """The fraction of draws with φₛ > 0.

        Do not use this to decide whether the system is integrated. If the true φₛ is 0
        because a connection is missing, the estimated probabilities still show a weak
        one, and φₛ > 0 in many of the draws however much data there is. More data only
        make these values smaller. Use :meth:`p_above` with the smallest φₛ that matters
        to you.

        ``NaN`` if the state cannot be reached in any draw. Values up to the numerical
        precision of the analysis count as 0.
        """
        return self.p_above(self._tolerance())

    def p_above(self, threshold: float) -> float:
        """Return the fraction of draws in which φₛ exceeds a threshold.

        This estimates the probability that φₛ exceeds it, given the data and the
        assumptions of :func:`estimate_substrate`.

        Parameters
        ----------
        threshold : float
            The value to exceed, at least 0. Choose the smallest φₛ that matters to you.

        Returns
        -------
        float
            The fraction, or ``NaN`` if the state cannot be reached in any draw.

        Raises
        ------
        TypeError
            If ``threshold`` is not a number.
        ValueError
            If ``threshold`` is negative or ``NaN``.
        """
        threshold = _as_threshold("threshold", threshold)
        reachable = self._reachable()
        if reachable.size == 0:
            return math.nan
        return float(np.mean(reachable > threshold))

    def quantiles(self, qs: Sequence[float]) -> NDArray[np.float64]:
        """Return quantiles of φₛ over all draws, including those with φₛ = 0.

        For example, ``quantiles([0.05, 0.5, 0.95])`` gives the median and the limits of
        a 90% interval.

        Parameters
        ----------
        qs : sequence of float
            The probabilities, between 0 and 1.

        Returns
        -------
        numpy.ndarray
            One value for each probability. ``NaN`` if the state cannot be reached in
            any draw.
        """
        reachable = self._reachable()
        if reachable.size == 0:
            return np.full(np.shape(qs), np.nan)
        return np.quantile(reachable, qs)

    def conditional_quantiles(self, qs: Sequence[float]) -> NDArray[np.float64] | None:
        """Return quantiles of φₛ over the draws with φₛ > 0.

        Report them together with :attr:`p_positive`, because they ignore the draws with
        φₛ = 0.

        Parameters
        ----------
        qs : sequence of float
            The probabilities, between 0 and 1.

        Returns
        -------
        numpy.ndarray or None
            One value for each probability, or ``None`` if no draw has φₛ > 0.
        """
        reachable = self._reachable()
        positive = reachable[reachable > self._tolerance()]
        if positive.size == 0:
            return None
        return np.quantile(positive, qs)

    @property
    def complex_identity(self) -> dict[tuple[int, ...], float] | None:
        """The fraction of draws in which each set of units is the maximal complex.

        The keys are tuples of unit indices. ``()`` stands for the draws without a
        complex. A complex counts however small its φₛ is, so
        :meth:`complex_identity_above` is often more informative. ``None`` if the search
        was skipped (``screened``).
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
        """Return how often each set of units is a maximal complex above a threshold.

        Parameters
        ----------
        threshold : float
            The value that φₛ of the complex must exceed, at least 0.

        Returns
        -------
        dict of tuple of int to float, or None
            The fraction of draws for each set of unit indices. ``()`` stands for the
            draws in which no complex exceeds the threshold. ``None`` if the search was
            skipped (``screened``).

        Raises
        ------
        TypeError
            If ``threshold`` is not a number.
        ValueError
            If ``threshold`` is negative or ``NaN``, or φₛ of the complexes was not
            recorded.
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
        """Whether two partitions or two specified states tie in the average substrate.

        This is ``True`` if one of the ``mean_margins`` is 0 at the numerical precision
        of the analysis, and ``None`` if they were not recorded.

        φₛ can jump at a tie. For example, an arbitrarily small change can halve it where
        two partitions tie. The draws are almost never exactly at the tie, so they can
        all differ from the true φₛ, however much data there is. A small margin has the
        same effect unless there are very many observations.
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
        """Plot the distribution of φₛ and how often each complex occurs.

        Parameters
        ----------
        **kwargs : Any
            Options of :func:`pyphi.visualize.plot_phi_posterior`, such as a
            ``threshold`` to mark.

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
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
    """Compute φₛ for many substrates drawn from an estimate, to show its uncertainty.

    Each draw is a substrate that is compatible with the data, drawn according to its
    probability. The system is analyzed in every draw, so the spread of φₛ shows how
    well the data determine it. The maximal complex of each draw is found as well.

    Parameters
    ----------
    posterior : SubstratePosterior
        The estimate, from :func:`estimate_substrate`.
    state : sequence
        The state of the substrate to analyze.
    n_samples : int
        The number of draws, at least 1. More draws describe the same distribution
        more exactly, but do not make up for missing data. With 1000 draws, a
        fraction such as :meth:`PhiPosterior.p_above` is accurate to about ±0.03.
    seed : int
        The seed of the draws, at least 0. The same seed gives the same result.
    subset : sequence of int or str, optional
        The units of the system, as indices or labels. By default, the whole
        substrate.
    formalism : str, optional
        The version of IIT, such as ``"IIT_4_0_2023"``. By default, the active
        configuration is used.
    screen_margin : float, optional
        Skip the search for the maximal complex, which usually takes most of the
        time, if there is little doubt about the result. The search is then done
        once, in the average substrate. If φₛ of the complex found exceeds that of
        every other system by more than ``screen_margin``, the draws are not
        searched. φₛ of the system is computed in every draw in any case. By default,
        every draw is searched.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a draw in which the state cannot be reached: record ``NaN``
        and continue (the default), or raise an error.
    parallel : bool, optional
        Whether to analyze the draws in parallel processes. This does not change the
        result. By default, ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``config.infrastructure.progress_bars`` decides.

    Returns
    -------
    PhiPosterior
        φₛ in each draw (``samples``), with methods that summarize them, and how often
        each set of units is the maximal complex (``complex_identity``).

    Raises
    ------
    TypeError
        If ``posterior`` is not an estimate, ``n_samples`` or ``seed`` is not an
        integer, or ``screen_margin`` is not a number.
    ValueError
        If an argument is unknown or out of range, or ``state`` or ``subset`` does
        not fit the substrate.
    StateUnreachableError
        If the state cannot be reached in some draw and ``on_unreachable`` is
        ``"raise"``.

    Notes
    -----
    **When an interval can mislead.** φₛ can jump where another partition or another
    specified state is selected. If the true substrate is close to such a point,
    many draws lie on the other side of it, and an interval can miss the true φₛ
    even with a lot of data. To check this, compare ``mean_margins`` in the result
    with the spread of φₛ. If a margin is smaller, report the margin and the whole
    distribution rather than an interval.

    With few observations, the values are also biased, because the prior pulls every
    probability towards the middle (1/2 for binary units). φₛ can then be too low or
    too high, depending on the substrate and the version of IIT.

    **Screening.** The average substrate does not show how much the maximal complex
    varies between draws. Use ``screen_margin`` only when there are enough data, or
    after a short run without it. ``complex_identity`` is then ``None``, and
    ``reference_complex`` contains the complex that was found.

    **Small priors.** With a prior of 0.1 or less, some of the drawn probabilities are
    exactly 0 or 1 at the precision of the computer. If a unit always did the same
    after some state in 10 to 1000 observations, this happens in 3 to 5% of the draws
    for a prior of 0.1, and in 70 to 75% for 0.01. It can make the state unreachable.
    See :attr:`PhiPosterior.p_unreachable`.

    Examples
    --------
    Unit A copies unit B with 10% errors, and B copies A with 25% errors. The
    substrate is estimated from a recording of 1000 states:

    >>> import pyphi
    >>> tpm = [[0.1, 0.25], [0.1, 0.75], [0.9, 0.25], [0.9, 0.75]]
    >>> substrate = pyphi.Substrate(tpm)
    >>> recording = substrate.simulate((1, 1), timesteps=1000, seed=0)
    >>> posterior = estimate_substrate(recording, regime="observational")
    >>> result = phi_posterior(posterior, (1, 1), n_samples=50, seed=0)
    >>> result.quantiles([0.05, 0.5, 0.95]).round(2)
    array([0.37, 0.42, 0.47])

    The true value is within this interval:

    >>> round(pyphi.analyze(substrate, (1, 1), compute="sia").phi, 2)
    0.39
    """
    if not isinstance(posterior, SubstratePosterior):
        raise TypeError(
            "posterior must be a SubstratePosterior, from estimate_substrate; "
            f"got {type(posterior).__name__}"
        )
    n_samples = _as_integer("n_samples", n_samples, 1)
    seed = _as_integer("seed", seed, 0)
    state = validate._coerce_state(state, [range(k) for k in posterior.alphabet])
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
            subset,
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
        unit_labels=tuple(mean.unit_labels),
        config=caller_config,
    )


def _transitions(data: Any) -> tuple[NDArray[Any], NDArray[Any]]:
    """Return the current and the next states, with a row for each transition."""
    if isinstance(data, tuple) and len(data) == 2:
        current, following = np.asarray(data[0]), np.asarray(data[1])
        if (
            current.ndim == 2
            or following.ndim == 2
            or (isinstance(data[0], np.ndarray) and isinstance(data[1], np.ndarray))
        ):
            if current.ndim != 2 or current.shape != following.shape:
                raise ValueError(
                    "the current and the next states must be two arrays of equal "
                    "shape, with a row for each transition and a column for each "
                    f"unit; got shapes {current.shape} and {following.shape}"
                )
            return current, following
    several = isinstance(data, list) and bool(data) and np.ndim(data[0]) == 2
    recordings = [np.asarray(part) for part in (data if several else [data])]
    shapes = [recording.shape for recording in recordings]
    if len(shapes[0]) != 2 or any(shape[1:] != shapes[0][1:] for shape in shapes):
        raise ValueError(
            "a recording must have a row for each time step and a column for each "
            "unit, and several recordings must be a list of such arrays; got "
            f"arrays of shape {', '.join(map(str, dict.fromkeys(shapes)))}"
        )
    return (
        np.concatenate([recording[:-1] for recording in recordings]),
        np.concatenate([recording[1:] for recording in recordings]),
    )


def estimate_substrate(
    data: (
        ArrayLike | list[ArrayLike] | tuple[NDArray[np.integer], NDArray[np.integer]]
    ),
    *,
    regime: str,
    prior: float = 0.5,
    unit_labels: Sequence[str] | None = None,
    model: str = "counts",
    alphabet: int | Sequence[int] | None = None,
) -> SubstratePosterior:
    """Estimate the transition probabilities of a substrate from observed states.

    The estimate counts how often each state was followed by each state of every
    unit. It is a probability distribution, not a single substrate, so that later
    results can show how uncertain they are. Pass it to :func:`phi_posterior` to
    compute φₛ.

    Parameters
    ----------
    data : array_like, list of array_like, or tuple of two arrays
        The observed states, in one of three forms:

        - A recording: one array with a row for each time step and a column for each
          unit. Each row is taken as the state that follows the row above it.
        - Several recordings of the same units: a list of such arrays. Their lengths
          can differ. The first state of a recording is not taken to follow the last
          state of another. Use this too for the parts of a recording with gaps.
        - Separate transitions: a tuple ``(current, next)`` of two such arrays. Row
          ``t`` of ``next`` is the state that followed row ``t`` of ``current``. Use
          this for trials.

        The values are state numbers: 0 (OFF) or 1 (ON) for a binary unit. Convert a
        continuous signal to states first. Missing values are not allowed.
    regime : {"perturbational", "observational"}
        How the data were produced. ``"perturbational"`` means that the units were
        set to each current state in an experiment. ``"observational"`` means that
        they were recorded without intervention. This does not change the estimate.
        It is recorded in every result, because it decides what the result can show
        (see Notes).
    prior : float, optional
        The number added to every count, which must be positive. The default, 1/2,
        is the Jeffreys prior. The larger the prior, the more observations it takes to
        move a probability away from the middle. With 0.1 or less, the state can be
        unreachable in some draws (see :func:`phi_posterior`).
    unit_labels : sequence of str, optional
        A label for each unit.
    model : str, optional
        The method of estimation. Only ``"counts"`` is available.
    alphabet : int or sequence of int, optional
        The number of states of each unit, or one number for all of them. By default,
        2. It must be given if a unit has more, even if the data show only two of its
        states.

    Returns
    -------
    SubstratePosterior
        The estimated probabilities and their uncertainty, with a report of how often
        each state was observed (``coverage``).

    Raises
    ------
    TypeError
        If ``alphabet`` does not contain integers.
    ValueError
        If ``regime`` is unknown, ``prior`` is not positive and finite, the arrays do
        not have the shape described above, there is no transition, a value is missing
        or not a state of its unit, or ``alphabet`` or ``unit_labels`` does not fit the
        number of units.
    WorkLimitExceeded
        If there are too many units for a table over all their states: more than 22
        binary ones.
    NotImplementedError
        If ``model`` is not ``"counts"``.

    Notes
    -----
    **Model.** The next state depends only on the current state, and in the same way
    throughout the data. Given the current state, the next states of the units are
    independent of each other, as in every :class:`~pyphi.substrate.Substrate`. Each
    unit then has an unknown probability distribution over its next states for every
    current state. These distributions have independent symmetric Dirichlet priors
    with the parameter ``prior``, and observing a transition adds 1 to its parameter.
    For a binary unit, the probability of being ON after a given state has the
    distribution ``Beta(prior + n_on, prior + n_off)``, where ``n_on`` and ``n_off``
    are the numbers of times that the unit was ON and OFF after that state.

    **What the data can show.** IIT asks what the units do after they have been *set*
    to a state. An experiment that sets them measures this directly. A recording
    shows the same probabilities only if nothing outside it affects both the current
    state and the next, which the data cannot confirm. The estimated uncertainty
    comes from the limited number of observations. It does not include doubts about
    this, about the model, or about the choice of units, states and time step.

    **States that were not observed.** Nothing is known about what follows them, and φₛ
    can depend on it strongly. ``coverage.uncovered_states`` lists them. The number of
    states doubles with each binary unit, and each state needs its own observations.

    Examples
    --------
    Two binary units are set to each of their four states in 25 trials. Each unit
    always takes the state that the other had:

    >>> import numpy as np
    >>> current = np.array([[0, 0], [1, 0], [0, 1], [1, 1]] * 25)
    >>> following = current[:, ::-1]
    >>> posterior = estimate_substrate((current, following), regime="perturbational")

    The estimated probability that each unit (column) is ON after each state (row):

    >>> (posterior.alpha_on / (posterior.alpha_on + posterior.alpha_off)).round(2)
    array([[0.02, 0.02],
           [0.02, 0.98],
           [0.98, 0.02],
           [0.98, 0.98]])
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

    current, next_ = _transitions(data)
    n = current.shape[1]
    if n < 1:
        raise ValueError(
            f"data must have at least one unit (column); got shape {current.shape}"
        )
    if not len(current):
        raise ValueError(
            "data must have at least one transition; a recording needs at least two rows"
        )
    sizes = _as_alphabet(alphabet, n)
    n_states = math.prod(sizes)
    n_entries = n_states * sum(sizes)
    if n_entries > _MAX_TABLE_ENTRIES:
        raise WorkLimitExceeded(
            "table entries",
            n_entries,
            _MAX_TABLE_ENTRIES,
            f"Each column of the data is a unit, so there are {n} units, and each has "
            "a table with a row for every state of all of them. If the units are in "
            "the rows, transpose the data. Otherwise, choose fewer units.",
        )
    for i, size in enumerate(sizes):
        observed = np.concatenate([current[:, i], next_[:, i]])
        if pd.isna(observed).any():
            raise ValueError(
                f"unit {i} has missing values; leave out the transitions that "
                "contain them, and give the others as a tuple (current, next)"
            )
        if np.isin(observed, range(size)).all():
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
    if unit_labels is not None:
        unit_labels = tuple(unit_labels)
        if len(unit_labels) != n:
            raise ValueError(
                f"unit_labels must hold one label per unit: got "
                f"{len(unit_labels)} labels for {n} units"
            )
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
