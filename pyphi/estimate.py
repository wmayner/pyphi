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

Estimation is per-unit counting with a conjugate symmetric Beta prior on
every cell of the state-by-node TPM (default Jeffreys, ``a = 1/2``). The
result is a :class:`SubstratePosterior` — a distribution over substrates,
never a single point estimate: φₛ of a posterior-mean TPM conflates
epistemic uncertainty with genuine indeterminism, so it is biased wherever
the data is merely uninformative. The direction of the bias depends on the
formalism and on the substrate. The prior pulls every cell of the mean TPM
toward 1/2. For a deterministic substrate that is integrated under IIT 4.0
as published in 2023, this lowers φₛ; under the 2026 formalism a
deterministic substrate can have φₛ = 0, and the same smoothing then raises
φₛ above zero. Individual posterior draws are off the true TPM in the same
way, so the draws of :func:`phi_posterior` share the direction of the bias.
"""

from __future__ import annotations

import math
import operator
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyphi._progress import tqdm

from . import convert
from . import exceptions
from . import numerics
from .analysis import analyze
from .conf import config
from .conf import fallback
from .conf import presets
from .conf.snapshot import ConfigSnapshot
from .display import Description
from .display import Displayable
from .display import Row
from .display import Section
from .display import system_phi_label
from .display.numbers import format_value
from .provenance import Provenance
from .serializable import Serializable
from .substrate import Substrate
from .substrate import irreducible_sias
from .substrate import maximal_complex

REGIMES = ("perturbational", "observational")

#: What :func:`phi_posterior` does with a draw in which the state is unreachable.
ON_UNREACHABLE = ("record", "raise")


def _labels(labels: Sequence[str] | None) -> tuple[str, ...] | None:
    return None if labels is None else tuple(labels)


def _as_integer(name: str, value: Any, minimum: int) -> int:
    """Return ``value`` as a Python ``int``, checked against ``minimum``."""
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {number}")
    return number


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


def _index_to_state(index: int, n_units: int) -> tuple[int, ...]:
    """Decode a little-endian row index into a binary state tuple."""
    return tuple((index >> i) & 1 for i in range(n_units))


@dataclass(frozen=True, eq=False)
class CoverageReport(Serializable):
    """Which current states the data constrained, and how often.

    In the perturbational regime, uncovered states mark where more trials
    are needed. In the observational regime they are stronger: the dynamics
    at an unvisited state are unidentified by the data, so any downstream
    quantity that depends on those TPM rows rests on the prior alone.

    Attributes
    ----------
    counts
        Number of observed transitions out of each current state,
        indexed by little-endian state index; shape ``(2**n_units,)``.
    n_units
        Number of units in the substrate.
    """

    counts: NDArray[np.int64]
    n_units: int

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoverageReport):
            return NotImplemented
        return self.n_units == other.n_units and np.array_equal(
            self.counts, other.counts
        )

    @property
    def n_states(self) -> int:
        """Total number of current states."""
        return 2**self.n_units

    @property
    def uncovered_states(self) -> tuple[tuple[int, ...], ...]:
        """States (as little-endian tuples) with zero observed transitions."""
        return tuple(
            _index_to_state(int(i), self.n_units)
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

    def to_pandas(self) -> pd.DataFrame:
        """Long-format DataFrame with one row per state: ``state``, ``count``."""
        return pd.DataFrame(
            {
                "state": [
                    _index_to_state(i, self.n_units) for i in range(self.n_states)
                ],
                "count": self.counts.astype(int),
            }
        )


@dataclass(frozen=True, eq=False)
class SubstratePosterior(Serializable):
    """Posterior distribution over substrates given observed transitions.

    Each cell of the state-by-node TPM carries an independent Beta
    posterior: cell ``(s, i)`` is ``Beta(alpha_on[s, i], alpha_off[s, i])``
    over ``p(unit i is ON at t+1 | current state s)``. Rows follow the
    little-endian state order.

    Draw concrete substrates with :meth:`sample`; every existing PyPhi
    computation applies to the samples unchanged.

    Attributes
    ----------
    alpha_on
        Beta ``a`` parameters, shape ``(2**n, n)``.
    alpha_off
        Beta ``b`` parameters, shape ``(2**n, n)``.
    regime
        The caller's assertion about how the data was produced
        (``"perturbational"`` or ``"observational"``).
    prior
        The symmetric Beta prior pseudocount added to every cell.
    coverage
        Per-state observation counts (see :class:`CoverageReport`).
    node_labels
        Optional labels passed through to sampled substrates.
    provenance
        Environment record captured at estimation time.
    """

    alpha_on: NDArray[np.float64]
    alpha_off: NDArray[np.float64]
    regime: str
    prior: float
    coverage: CoverageReport
    node_labels: Sequence[str] | None
    provenance: Provenance

    def __eq__(self, other: object) -> bool:
        # ``provenance`` records when and where the estimate ran, so it is
        # left out.
        if not isinstance(other, SubstratePosterior):
            return NotImplemented
        return (
            np.array_equal(self.alpha_on, other.alpha_on)
            and np.array_equal(self.alpha_off, other.alpha_off)
            and self.regime == other.regime
            and self.prior == other.prior
            and self.coverage == other.coverage
            and _labels(self.node_labels) == _labels(other.node_labels)
        )

    @property
    def n_units(self) -> int:
        """Number of units in the substrate."""
        return self.alpha_on.shape[1]

    @property
    def n_states(self) -> int:
        """Total number of current states."""
        return self.alpha_on.shape[0]

    def sample(
        self, *, seed: int | None = None, rng: np.random.Generator | None = None
    ) -> Substrate:
        """Draw one substrate from the posterior.

        Every TPM cell is drawn independently from its Beta posterior;
        exactly one of ``seed`` or ``rng`` must be given.

        Parameters
        ----------
        seed
            Seed for a fresh, isolated ``np.random.default_rng``.
        rng
            An existing generator to draw from (advances its state).

        Returns
        -------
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
        p_on = rng.beta(self.alpha_on, self.alpha_off)
        return Substrate(
            tpm=convert.to_multidimensional(p_on), node_labels=self.node_labels
        )

    def mean_substrate(self) -> Substrate:
        """The posterior-mean substrate: every TPM cell at its Beta mean.

        A reference point, not an estimator: φₛ of the mean substrate
        conflates epistemic uncertainty with the substrate's own
        indeterminism, so it must not be reported as an estimate of φₛ. It
        can lie below or above the true φₛ, depending on the formalism and
        the substrate (see the module docstring). Its role is to anchor
        reference computations such as the selection margins and the
        complex-identity screen of :func:`phi_posterior`.
        """
        p_on = self.alpha_on / (self.alpha_on + self.alpha_off)
        return Substrate(
            tpm=convert.to_multidimensional(p_on), node_labels=self.node_labels
        )

    def edge_probability(
        self, *, n_samples: int, seed: int, threshold: float
    ) -> NDArray[np.float64]:
        r"""Fraction of posterior draws in which one unit's response varies
        with another unit's state by more than a threshold.

        Entry ``(a, b)`` is the fraction of posterior samples in which unit
        ``b``'s estimated conditional varies by more than ``threshold`` along
        input axis ``a`` — that is, the maximum absolute difference in
        ``p(b = ON | current)`` between any two current states differing only
        in unit ``a`` exceeds ``threshold``. This is a graded analogue of a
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
        n_samples
            Number of posterior draws to average over; at least 1.
        seed
            Seed for a fresh, isolated generator driving all draws
            (required; the statistic is otherwise irreproducible). A
            nonnegative integer.
        threshold
            Variation above which an input axis counts as an edge,
            on the ``p(ON)`` scale (in ``[0, 1]``).

        Returns
        -------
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
        under the Jeffreys prior), so every edge that has an unobserved row
        among its contexts receives a large entry whatever the truth. With
        incomplete coverage the entries describe the prior as much as the
        data.

        *Number of contexts.* The statistic is a maximum over the
        ``2**(n - 1)`` settings of the other units. If one difference exceeds
        the threshold with probability q by sampling noise alone, the
        maximum over M contexts does so with probability 1 − (1 − q)ᴹ. For a
        fixed number of trials per state and a fixed threshold, the entries
        of units with no true dependence therefore grow with the number of
        units: more trials per state, or a larger threshold, are needed to
        keep them near zero.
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
        # All draws at once: shape (n_samples, 2**n, n).
        p_on = np.random.default_rng(seed).beta(
            self.alpha_on, self.alpha_off, size=(n_samples, self.n_states, n)
        )
        # Expose each input bit as its own axis. Under little-endian row order
        # and C-order reshape, reshaped state axis ``1 + (n - 1 - a)`` = ``n - a``
        # carries input bit ``a``.
        grid = p_on.reshape((n_samples, *([2] * n), n))
        prob = np.zeros((n, n))
        for a in range(n):
            axis = n - a
            diff = np.abs(grid.take(0, axis=axis) - grid.take(1, axis=axis))
            # Max over the remaining n-1 state axes -> (n_samples, n_target).
            max_diff = diff.max(axis=tuple(range(1, n)))
            prob[a] = (max_diff > threshold).mean(axis=0)
        return prob


@dataclass(frozen=True, eq=False, repr=False)
class PhiPosterior(Displayable, Serializable):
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

    A draw can make the analyzed state unreachable: a Beta draw rounds to
    exactly 0 or 1 once a posterior parameter is small, and the drawn TPM
    then gives the state no predecessor. φₛ is undefined for such a draw and
    its sample is ``nan``. Every summary here is taken over the remaining
    draws, and :attr:`p_unreachable` reports how many were set aside.

    Attributes
    ----------
    samples
        Per-draw φₛ values, shape ``(n_samples,)``; ``nan`` where the
        candidate system's state is unreachable in the draw.
    complex_samples
        Per-draw unit indices of the maximal complex; ``()`` when no
        candidate system of that draw is both reachable and irreducible.
        Empty (no entries) when the complex search was screened, because
        no draw's complex was then determined; see ``reference_complex``.
    state
        The analyzed substrate state.
    subset
        Unit indices of the candidate system, or ``None`` for the
        whole substrate.
    seed
        Seed that drove all draws.
    regime
        The causal assertion carried from the substrate posterior
        (``"perturbational"`` or ``"observational"``).
    coverage
        The substrate posterior's :class:`CoverageReport`.
    provenance
        Environment record captured at computation time, with the wall
        time of the computation; its ``estimator`` field carries the
        substrate posterior's record.
    screen_margin
        The margin threshold passed to :func:`phi_posterior`;
        ``None`` when screening was off.
    screened
        Whether the margin screen engaged (the complex-identity margin
        cleared the threshold), so that the per-draw search for the
        maximal complex was skipped.
    reference_margins
        The selection margins of the reference maximal complex at the
        posterior mean, recorded whenever a threshold was given — the
        audit trail for why the screen engaged or refused. Keys:
        ``"partition"``, ``"cause_state"``, ``"effect_state"``, and
        ``"complex"`` (the gap between the φₛ of the best irreducible
        candidate system and that of the runner-up, or zero when there is
        no runner-up — the margin of the complex identity itself).
    complex_phi_samples
        Per-draw φₛ of the draw's maximal complex, ``0.0`` where there is
        none; ``None`` when the complex search was screened.
    reference_complex
        Unit indices of the maximal complex of the posterior-mean
        substrate (``()`` if it has none), recorded whenever a threshold
        was given. This is one complex of one substrate. It is not a
        posterior distribution over complexes, including when the screen
        engaged.
    mean_margins
        The selection margins of the candidate system at the posterior-mean
        substrate, with keys ``"partition"``, ``"cause_state"`` and
        ``"effect_state"``; a value is ``None`` where the formalism defines
        no such margin. ``None`` if the state is unreachable there. See
        :attr:`effectively_tied`.
    config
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
    provenance: Provenance
    screen_margin: float | None = None
    screened: bool = False
    reference_margins: dict[str, float | None] | None = None
    complex_phi_samples: NDArray[np.float64] | None = None
    reference_complex: tuple[int, ...] | None = None
    mean_margins: dict[str, float | None] | None = None
    config: ConfigSnapshot | None = None

    # The sample array is mutable, so a posterior has no hash.
    __hash__ = None  # type: ignore[assignment]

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
            and self.coverage.n_units == other.coverage.n_units
            and np.array_equal(self.coverage.counts, other.coverage.counts)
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
        if self.config is None:
            return None
        return (self.config.formalism, self.config.numerics)

    def _tolerance(self) -> float:
        """The tolerance below which a φₛ value counts as zero.

        Taken from the precision the draws were computed under where the
        result records it, so that a summary does not change with the
        configuration active when it is read.
        """
        source = config if self.config is None else self.config
        return 10.0 ** -int(source.numerics.precision)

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
        n = len(self.samples)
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
            }
        )

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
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
        return Description(
            title="PhiPosterior",
            sections=(Section(rows=tuple(rows)),),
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
        Beta draw to round to exactly 0 or 1: a small prior, or unobserved
        states under a small prior. The other summaries leave them out, so
        a value well above zero means those summaries describe only part
        of the posterior.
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
        threshold
            The φₛ value a draw must exceed. It has no default: the scale
            below which integration is treated as absent is a modeling
            choice, as for ``threshold`` in
            :meth:`SubstratePosterior.edge_probability`. Nonnegative.

        Returns
        -------
        The fraction, or ``nan`` if no draw is reachable.

        Raises
        ------
        ValueError
            If ``threshold`` is negative or not a number.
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
        threshold
            The φₛ value a complex must exceed; nonnegative. See
            :meth:`p_above`.

        Returns
        -------
        The fractions, or ``None`` when the complex search was screened.

        Raises
        ------
        ValueError
            If ``threshold`` is negative or not a number, or the result does
            not record the φₛ of each draw's complex.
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


def _selection_margins(sia: Any) -> dict[str, float | None]:
    """The selection margins of a SIA, as plain floats.

    A margin the formalism does not define (IIT 3.0 has no specified-state
    margins) is ``None``.
    """
    from .direction import Direction

    def _opt(value: Any) -> float | None:
        return None if value is None else float(value)

    state_margins = getattr(sia, "state_margins", None) or {}
    return {
        "partition": _opt(getattr(sia, "partition_margin", None)),
        "cause_state": _opt(state_margins.get(Direction.CAUSE)),
        "effect_state": _opt(state_margins.get(Direction.EFFECT)),
    }


def phi_posterior(
    posterior: SubstratePosterior,
    state: tuple[int, ...],
    *,
    n_samples: int,
    seed: int,
    subset: Sequence[int] | None = None,
    formalism: str | None = None,
    screen_margin: float | None = None,
    on_unreachable: str = "record",
    progress: bool | None = None,
) -> PhiPosterior:
    """Propagate a substrate posterior through the SIA by Monte Carlo.

    Each draw samples one substrate from ``posterior``, computes the SIA of
    the candidate system, and finds the maximal complex. A single generator
    seeded with ``seed`` drives every draw.

    Parameters
    ----------
    posterior
        The substrate posterior to propagate.
    state
        The substrate state to analyze.

    Other Parameters
    ----------------
    n_samples
        Number of Monte Carlo draws; at least 1.
    seed
        Seed for the draws (required; saved on the result). A nonnegative
        integer.
    subset
        Units of the candidate system, by index or label; ``None`` uses the
        whole substrate. The result records the unit indices.
    formalism
        Leave unset to compute IIT under the active configuration. Pass an
        earlier version's name only to reproduce published results; it
        applies to every draw of this call, as in :func:`pyphi.analyze`.
    screen_margin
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
    on_unreachable
        What to do with a draw in which the analyzed state is unreachable.
        ``"record"`` (default) stores ``nan`` as that draw's φₛ and goes
        on; ``"raise"`` lets the
        :class:`~pyphi.exceptions.StateUnreachableError` end the call.
    progress
        Show a progress bar over the draws; ``None`` (default) follows
        ``config.infrastructure.progress_bars``.

    Returns
    -------
    A :class:`PhiPosterior` over the per-draw φₛ values and complex
    identities.

    Raises
    ------
    TypeError
        If ``n_samples`` or ``seed`` is not an integer.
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
    parameters arise from a prior that small. A draw in which enough cells
    are exact can leave the state without a predecessor. Setting those
    draws aside conditions the summaries on the draws that kept the state
    reachable, so :attr:`PhiPosterior.p_unreachable` should be read
    alongside them.
    """
    n_samples = _as_integer("n_samples", n_samples, 1)
    seed = _as_integer("seed", seed, 0)
    state = tuple(int(unit) for unit in state)
    if screen_margin is not None:
        screen_margin = _as_threshold("screen_margin", screen_margin)
    if on_unreachable not in ON_UNREACHABLE:
        raise ValueError(
            f"on_unreachable must be one of {ON_UNREACHABLE}, got {on_unreachable!r}"
        )
    with presets.use(formalism):
        return _phi_posterior(
            posterior,
            state,
            n_samples,
            seed,
            subset,
            screen_margin,
            on_unreachable,
            progress,
        )


def _phi_posterior(
    posterior: SubstratePosterior,
    state: tuple[int, ...],
    n_samples: int,
    seed: int,
    subset: Sequence[int] | None,
    screen_margin: float | None,
    on_unreachable: str,
    progress: bool | None,
) -> PhiPosterior:
    """Propagate a substrate posterior under the active configuration."""
    start = time.perf_counter()
    mean = posterior.mean_substrate()
    units: tuple[int, ...] | None = None
    if subset is not None:
        units = tuple(int(i) for i in mean.node_labels.coerce_to_indices(subset))

    # The candidate system at the posterior mean: its selection margins show
    # whether the draws surround a tie, where φₛ can be discontinuous.
    try:
        mean_margins = _selection_margins(
            analyze(mean, state, subset=units, compute="sia")
        )
    except exceptions.StateUnreachableError:
        mean_margins = None

    screened = False
    reference_margins = None
    reference_complex: tuple[int, ...] | None = None
    if screen_margin is not None:
        reference = maximal_complex(mean, state)
        reference_complex = tuple(int(i) for i in reference.node_indices)
        reference_margins = _selection_margins(reference.sia)
        # The identity the screen relies on is *which candidate system* is
        # the maximal complex, so the gate must also cover that selection:
        # the φ_s gap between the top two irreducible candidates (overlapping
        # candidates included — any of them coming within the threshold of
        # the winner contests the identity). A lone candidate competes with
        # there being no complex, so its margin is its own φ_s.
        # numerics: exact — reported margin (caller-owned raw threshold).
        candidate_phis = sorted(
            (float(sia.phi) for sia in irreducible_sias(mean, state)), reverse=True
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

    rng = np.random.default_rng(seed)
    draws = range(n_samples)
    if fallback(progress, config.infrastructure.progress_bars):
        draws = tqdm(draws, desc="Sampling φₛ posterior")
    phis = []
    complexes = []
    complex_phis = []
    for _ in draws:
        sample = posterior.sample(rng=rng)
        try:
            sia = analyze(sample, state, subset=units, compute="sia")
            phis.append(float(sia.phi))
        except exceptions.StateUnreachableError:
            if on_unreachable == "raise":
                raise
            phis.append(math.nan)
        if screened:
            continue
        try:
            complex_ = maximal_complex(sample, state)
            complexes.append(tuple(int(i) for i in complex_.node_indices))
            complex_phis.append(float(complex_.phi) if complex_ else 0.0)
        except exceptions.StateUnreachableError:
            # No candidate system is reachable in this draw.
            if on_unreachable == "raise":
                raise
            complexes.append(())
            complex_phis.append(0.0)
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
            estimator=posterior.provenance.estimator,
        ),
        screen_margin=screen_margin,
        screened=screened,
        reference_margins=reference_margins,
        complex_phi_samples=(
            None if screened else np.array(complex_phis, dtype=np.float64)
        ),
        reference_complex=reference_complex,
        mean_margins=mean_margins,
        config=config.snapshot(),
    )


def estimate_substrate(
    data: NDArray[np.integer] | tuple[NDArray[np.integer], NDArray[np.integer]],
    *,
    regime: str,
    prior: float = 0.5,
    node_labels: Sequence[str] | None = None,
    model: str = "counts",
) -> SubstratePosterior:
    """Estimate a posterior over substrates from binary transition data.

    Parameters
    ----------
    data
        Either a pair ``(current, next)`` of integer arrays, each of
        shape ``(T, n)`` with one transition per row (the natural form
        for perturbational trials), or a single integer array of shape
        ``(T, n)`` — a trajectory whose transitions are the consecutive
        row pairs (the natural form for observational recordings). Both
        forms are accepted under both regimes; values must be 0/1.

    Other Parameters
    ----------------
    regime
        Required assertion about how the data was produced:
        ``"perturbational"`` (current states set by intervention) or
        ``"observational"`` (passively recorded trajectory; see the
        module docstring for the identifiability caveat).
    prior
        Symmetric Beta prior pseudocount added to every TPM cell
        (default Jeffreys, ``1/2``). Must be positive and finite. A prior
        of 0.1 or less makes posterior draws contain cells that are exactly
        0 or 1, increasingly often as it shrinks, and such draws can make a
        state unreachable; see :attr:`PhiPosterior.p_unreachable`.
    node_labels
        Optional labels for the substrate units, one per unit.
    model
        Estimation model; only ``"counts"`` is implemented.

    Returns
    -------
    A :class:`SubstratePosterior` with independent Beta posteriors over
    every TPM cell and a :class:`CoverageReport`.

    Raises
    ------
    ValueError
        If ``regime`` is not a known regime, ``prior`` is not positive and
        finite, the data is not a ``(T, n)`` binary trajectory or pair of
        such arrays with at least one unit, or ``node_labels`` does not
        hold one label per unit.
    NotImplementedError
        If ``model`` is not ``"counts"``.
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

    if isinstance(data, np.ndarray):
        trajectory = np.asarray(data)
        current, next_ = trajectory[:-1], trajectory[1:]
    else:
        current, next_ = (np.asarray(a) for a in data)
    if current.ndim != 2 or current.shape != next_.shape:
        raise ValueError(
            "data must be a (T, n) trajectory or a pair of (T, n) arrays "
            f"of equal shape; got shapes {current.shape} and {next_.shape}"
        )
    if not (np.isin(current, (0, 1)).all() and np.isin(next_, (0, 1)).all()):
        raise ValueError("estimation is binary-only; data values must be 0 or 1")

    n = current.shape[1]
    if n < 1:
        raise ValueError(
            f"data must have at least one unit (column); got shape {current.shape}"
        )
    if node_labels is not None:
        node_labels = tuple(node_labels)
        if len(node_labels) != n:
            raise ValueError(
                f"node_labels must hold one label per unit: got "
                f"{len(node_labels)} labels for {n} units"
            )
    # Little-endian row index of each current state.
    rows = current.astype(np.int64) @ (1 << np.arange(n))
    counts_on = np.zeros((2**n, n))
    counts_off = np.zeros((2**n, n))
    np.add.at(counts_on, rows, next_)
    np.add.at(counts_off, rows, 1 - next_)
    row_counts = np.bincount(rows, minlength=2**n)

    coverage = CoverageReport(counts=row_counts, n_units=n)
    n_states_observed = int(np.count_nonzero(coverage.counts))
    estimator = {
        "regime": regime,
        "model": model,
        "prior": float(prior),
        "n_transitions": int(coverage.counts.sum()),
        "n_states_observed": n_states_observed,
        "n_states_total": coverage.n_states,
        "uncovered_state_count": coverage.n_states - n_states_observed,
    }
    return SubstratePosterior(
        alpha_on=counts_on + prior,
        alpha_off=counts_off + prior,
        regime=regime,
        prior=prior,
        coverage=coverage,
        node_labels=node_labels,
        provenance=Provenance.capture(estimator=estimator),
    )
