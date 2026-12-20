"""Matching: the expected differentiation gap between world and noise."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from dataclasses import field
from functools import partial
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import numerics
from pyphi._workflow import append_provenance_section
from pyphi._workflow import as_integer
from pyphi._workflow import run_batch
from pyphi.conf import config
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.serializable import Serializable

from .differentiation import Differentiation

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    import pandas as pd

    from pyphi.conf.snapshot import ConfigSnapshot

    from ._overlap import ValueBlock
    from .perception import Perception

#: Upper limit on the number of array elements one step of the expectation
#: over sequences holds (components × stimuli × window lengths).
_EXPECTATION_ELEMENTS = 2**21


def _dp_for_mask(
    mask: int,
    *,
    ordered_perceptions: tuple[Perception, ...],
) -> float:
    """Compute ``D_p`` for the stimuli selected by bitmask ``mask``."""
    selected: list[Perception] = []
    bits = mask
    while bits:
        lsb = bits & -bits
        selected.append(ordered_perceptions[lsb.bit_length() - 1])
        bits ^= lsb
    return Differentiation(tuple(selected)).perceptual_differentiation


@dataclass(frozen=True, repr=False)
class MatchingResult(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """The result of a matching computation (Eq. 21).

    Carries everything needed to reproduce the value: the seed, the sampling
    parameters, and the per-trial perceptual differentiation of the world and
    noise sequences.

    Attributes
    ----------
    value : float
        The matching estimate: the mean of ``world_differentiation`` minus the
        mean of ``noise_differentiation``.
    seed : int
        The seed of the RNG used to draw the sequences.
    n_trials : int
        The number of paired world/noise sequences sampled.
    k : int
        The length of each sampled stimulus sequence.
    world_differentiation : tuple of float
        Per-trial perceptual differentiation of the world sequences. When the
        maximum was taken over window lengths, each value is the trial's mean
        over all windows of the winning length.
    noise_differentiation : tuple of float
        Per-trial perceptual differentiation of the noise sequences, computed
        as for ``world_differentiation``.
    window_length : int or None
        The winning window length when the maximum was taken over contiguous
        subsequences; ``None`` when the full sequence was used.
    gap_by_length : dict of int to float, or None
        The estimated gap for each window length from 2 to ``k`` when the
        maximum was taken over contiguous subsequences; ``None`` when the
        full sequence was used. ``value`` is its largest entry.
    config : ConfigSnapshot or None
        Configuration snapshot active when matching ran. Excluded from
        equality and hashing so metadata never disrupts reproducibility checks.
    provenance : Provenance or None
        Execution environment and timing metadata. Excluded from equality and
        hashing.
    """

    value: float
    seed: int
    n_trials: int
    k: int
    world_differentiation: tuple[float, ...]
    noise_differentiation: tuple[float, ...]
    window_length: int | None = None
    gap_by_length: dict[int, float] | None = field(default=None, hash=False)
    config: ConfigSnapshot | None = field(default=None, compare=False, hash=False)
    provenance: Provenance | None = field(default=None, compare=False, hash=False)

    @property
    def differences(self) -> tuple[float, ...]:
        """Per-trial paired differences, world minus noise."""
        return tuple(
            world - noise
            for world, noise in zip(
                self.world_differentiation, self.noise_differentiation, strict=True
            )
        )

    @property
    def standard_error(self) -> float:
        """Standard error of ``value``, from the paired per-trial differences.

        The sample standard deviation of the per-trial differences (world
        minus noise) divided by the square root of the number of trials;
        ``nan`` for a single trial. The world and noise sequences of a trial
        share their random numbers, so the difference is the unit of
        observation.

        When the maximum was taken over window lengths, this is the standard
        error of the estimate for the winning length alone. It does not
        include the uncertainty of the selection, and ``value`` is then
        biased upward, because the largest of several noisy estimates
        exceeds on average the largest of the quantities they estimate. The
        bias shrinks as 1/√``n_trials``.
        """
        if self.n_trials < 2:
            return math.nan
        differences = np.asarray(self.differences, dtype=float)
        return float(differences.std(ddof=1) / math.sqrt(self.n_trials))

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary of built-in types.

        The dictionary holds every field and the standard error, and can be
        written with ``json.dumps``; the keys of ``gap_by_length`` become
        strings there, as JSON requires.
        """
        return {
            "value": float(self.value),
            "standard_error": self.standard_error,
            "seed": int(self.seed),
            "n_trials": int(self.n_trials),
            "k": int(self.k),
            "window_length": self.window_length,
            "gap_by_length": (
                None if self.gap_by_length is None else dict(self.gap_by_length)
            ),
            "world_differentiation": list(self.world_differentiation),
            "noise_differentiation": list(self.noise_differentiation),
        }

    def _to_pandas(self) -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame(
            {
                "trial": range(self.n_trials),
                "world_differentiation": self.world_differentiation,
                "noise_differentiation": self.noise_differentiation,
                "difference": self.differences,
            }
        )

    def to_pandas(self) -> pd.DataFrame:
        """Return the per-trial values as a DataFrame, one row per trial.

        Returns
        -------
        pandas.DataFrame
            Columns ``trial`` (0-based), ``world_differentiation``,
            ``noise_differentiation`` and ``difference`` (world minus noise).
            The mean of ``difference`` is ``value``.
        """
        return self._to_pandas()

    def _describe(self, verbosity: int) -> Description:
        se = self.standard_error
        val_str = (
            f"{format_value(self.value)} ± {format_value(se)}"
            if math.isfinite(se)
            else format_value(self.value)
        )
        rows = [
            Row("Matching M", val_str),
            Row("Trials", self.n_trials),
            Row("Sequence length k", self.k),
            Row("Seed", self.seed),
        ]
        if self.window_length is not None:
            rows.append(Row("Winning window length", self.window_length))
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        sections = [Section(rows=tuple(rows))]
        if self.gap_by_length:
            ordered = sorted(self.gap_by_length.items())
            sections.append(
                Section(
                    label="Gap by window length",
                    body=(
                        capped_table(
                            ("Length", "Gap"),
                            ordered,
                            lambda item: (item[0], item[1]),
                            total=len(ordered),
                        ),
                    ),
                )
            )
        return Description(
            title="MatchingResult",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=f"MatchingResult(M={val_str}, trials={self.n_trials}, k={self.k})",
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot this matching result with :func:`pyphi.visualize.plot_matching`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_matching`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_matching`.
        """
        from pyphi.visualize import plot_matching

        return plot_matching(self, **kwargs)


@dataclass(frozen=True, repr=False)
class ExactMatchingResult(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """The exact value of matching (Eq. 21) for independent stimuli.

    Attributes
    ----------
    value : float
        Matching: ``world_differentiation`` minus ``noise_differentiation``.
    k : int
        The length of the stimulus sequences.
    world_differentiation : float
        The expected perceptual differentiation of a world sequence of the
        reported length (``window_length``, or ``k`` for the full sequence).
    noise_differentiation : float
        The expected perceptual differentiation of a noise sequence of that
        length.
    window_length : int or None
        The window length with the largest expected gap when the maximum was
        taken over contiguous subsequences; ``None`` when the full sequence
        was used.
    gap_by_length : dict of int to float, or None
        The expected gap for each window length from 2 to ``k`` when the
        maximum was taken over contiguous subsequences; ``None`` when the
        full sequence was used. ``value`` is its largest entry.
    config : ConfigSnapshot or None
        Configuration snapshot active when matching ran.
    provenance : Provenance or None
        Execution environment and timing metadata.
    """

    value: float
    k: int
    world_differentiation: float
    noise_differentiation: float
    window_length: int | None = None
    gap_by_length: dict[int, float] | None = field(default=None, hash=False)
    config: ConfigSnapshot | None = field(default=None, compare=False, hash=False)
    provenance: Provenance | None = field(default=None, compare=False, hash=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary of built-in types.

        The dictionary can be written with ``json.dumps``; the keys of
        ``gap_by_length`` become strings there, as JSON requires.
        """
        return {
            "value": float(self.value),
            "k": int(self.k),
            "world_differentiation": float(self.world_differentiation),
            "noise_differentiation": float(self.noise_differentiation),
            "window_length": self.window_length,
            "gap_by_length": (
                None if self.gap_by_length is None else dict(self.gap_by_length)
            ),
        }

    def _to_pandas(self) -> pd.DataFrame:
        if self.gap_by_length is not None:
            rows = [
                {
                    "window_length": int(length),
                    "gap": float(gap),
                    "is_winning": length == self.window_length,
                }
                for length, gap in sorted(self.gap_by_length.items())
            ]
            return records_to_frame(rows, columns=["window_length", "gap", "is_winning"])
        return records_to_frame(
            [
                {
                    "k": int(self.k),
                    "world_differentiation": float(self.world_differentiation),
                    "noise_differentiation": float(self.noise_differentiation),
                    "value": float(self.value),
                }
            ]
        )

    def _describe(self, verbosity: int) -> Description:
        rows = [
            Row("Exact matching M", self.value),
            Row("World E[D_p]", self.world_differentiation),
            Row("Noise E[D_p]", self.noise_differentiation),
            Row("Sequence length k", self.k),
        ]
        if self.window_length is not None:
            rows.append(Row("Winning window length", self.window_length))
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        sections = [Section(rows=tuple(rows))]
        if self.gap_by_length:
            ordered = sorted(self.gap_by_length.items())
            sections.append(
                Section(
                    label="Gap by window length",
                    body=(
                        capped_table(
                            ("Length", "Gap"),
                            ordered,
                            lambda item: (item[0], item[1]),
                            total=len(ordered),
                        ),
                    ),
                )
            )
        return Description(
            title="ExactMatchingResult",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=f"ExactMatchingResult(M={format_value(self.value)}, k={self.k})",
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot this exact matching result with :func:`pyphi.visualize.plot_matching`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_matching`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_matching`.
        """
        from pyphi.visualize import plot_matching

        return plot_matching(self, **kwargs)


def _expected_largest(values, probabilities, lengths) -> np.ndarray:
    """E[largest value among the stimuli of a sequence], one row per component.

    Parameters
    ----------
    values : numpy.ndarray
        ``(components, stimuli)``: the non-negative value of each component
        for each of the listed stimuli.
    probabilities : numpy.ndarray
        The probability of each listed stimulus, of the shape of ``values``.
        The remaining probability belongs to stimuli for which the
        component's value is 0.
    lengths : numpy.ndarray
        The sequence lengths.

    Returns
    -------
    numpy.ndarray
        ``(components, lengths)``.

    Notes
    -----
    The largest value among L independent draws is at most v exactly when
    every draw is, so with F the distribution function of one draw's value,
    the expectation is the sum over the ranked values v₁ ≤ … ≤ v_n of
    ``v_j · (F(v_j)^L − F(v_{j−1})^L)``. The difference of powers is
    evaluated as ``F(v_j)^L · (1 − (1 − p_j / F(v_j))^L)``, with p_j the
    probability at rank j, which loses no digits when p_j is small.
    """
    order = np.argsort(values, axis=1, kind="stable")
    ranked = np.take_along_axis(values, order, axis=1)
    mass = np.take_along_axis(probabilities, order, axis=1)
    reached = np.cumsum(mass, axis=1)
    elsewhere = np.maximum(1.0 - reached[:, -1:], 0.0)
    reached = np.minimum(elsewhere + reached, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(reached > 0.0, mass / reached, 0.0)
        log_rest = np.log1p(-np.minimum(share, 1.0))
        gained = np.power(reached[..., None], lengths) * -np.expm1(
            log_rest[..., None] * lengths
        )
    return np.einsum("rc,rcn->rn", ranked, gained)


def expected_differentiation(
    richness, blocks: Iterable[ValueBlock], probabilities, lengths
) -> np.ndarray:
    """Expected perceptual differentiation of sequences of independent stimuli.

    Parameters
    ----------
    richness : array_like of float
        The perceptual richness of the structure each stimulus triggers: the
        summed perception values of all its components.
    blocks : Iterable
        The components that two or more structures hold, as blocks
        ``(columns, values, multiplicity)``: ``values[r, c]`` is the
        perception value of component ``r`` in the structure of stimulus
        ``columns[c]`` (or ``columns[r, c]``), 0 where that structure does
        not hold it, and every row counts ``multiplicity`` times.
    probabilities : array_like of float
        The probability of each stimulus, or several such distributions as
        rows.
    lengths : array_like of int
        The sequence lengths, each at least 1.

    Returns
    -------
    numpy.ndarray
        The expectation for each length; with several distributions, one row
        per distribution.

    Notes
    -----
    The perceptual differentiation of a sequence (Eq. 19) is the sum over
    components of the largest perception value among the structures its
    stimuli trigger, so it depends on the sequence only through the set of
    stimuli that occur, and its expectation is a sum over components. A
    component that one structure alone holds contributes its value times the
    probability that the structure's stimulus s occurs in a sequence of
    length L, 1 − (1 − π_s)^L;
    summed over a structure's components that is its richness less the
    values of its shared components. A shared component contributes the
    expectation of the largest of its values among L draws
    (:func:`_expected_largest`). The cost does not grow with the number of
    sequences, m^L for m stimuli.
    """
    richness = np.asarray(richness, dtype=float)
    lengths = np.asarray(lengths, dtype=float).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float)
    distributions = np.atleast_2d(probabilities)
    with np.errstate(divide="ignore"):
        log_absent = np.log1p(-np.minimum(distributions, 1.0))
    # Pr(stimulus s occurs in a sequence of length L), by distribution.
    occurs = -np.expm1(log_absent[..., None] * lengths)
    parts: list[list[list[float]]] = [
        [[] for _ in lengths] for _ in range(len(distributions))
    ]
    for which, by_length in enumerate(parts):
        weighted = richness[:, None] * occurs[which]
        for position, terms in enumerate(by_length):
            terms.extend(weighted[:, position].tolist())

    def add(columns, values, weights) -> None:
        """Add what a set of components contributes beyond the richness terms."""
        step = max(1, _EXPECTATION_ELEMENTS // max(values.shape[1] * len(lengths), 1))
        for first in range(0, len(values), step):
            rows = slice(first, first + step)
            for which, by_length in enumerate(parts):
                # The expected largest value, less the terms already counted
                # in the richness of each structure that holds the component.
                excess = _expected_largest(
                    values[rows], distributions[which][columns[rows]], lengths
                ) - np.einsum("rc,rcn->rn", values[rows], occurs[which][columns[rows]])
                totals = np.ascontiguousarray((weights[rows, None] * excess).T).sum(
                    axis=1
                )
                for position, terms in enumerate(by_length):
                    terms.append(float(totals[position]))

    # Blocks of equal width are joined before they are evaluated: structures
    # that share little yield many blocks of a few components each.
    pending: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    waiting: dict[int, int] = {}

    def flush(width: int) -> None:
        columns, values, weights = (
            np.concatenate(part) for part in zip(*pending.pop(width), strict=True)
        )
        waiting.pop(width)
        add(columns, values, weights)

    for block_columns, block_values, multiplicity in blocks:
        values = np.asarray(block_values, dtype=float)
        if not values.size:
            continue
        width = values.shape[1]
        pending.setdefault(width, []).append(
            (
                np.broadcast_to(block_columns, values.shape),
                values,
                np.full(len(values), float(multiplicity)),
            )
        )
        waiting[width] = waiting.get(width, 0) + values.size
        if waiting[width] * len(lengths) >= _EXPECTATION_ELEMENTS:
            flush(width)
    for width in list(pending):
        flush(width)
    result = np.array([[math.fsum(terms) for terms in by_length] for by_length in parts])
    return result if probabilities.ndim > 1 else result[0]


def _cumulative_distribution(distribution, stimuli) -> np.ndarray:
    """The cumulative distribution over ``stimuli`` that sequences are drawn from.

    Its last value is set to 1, so the last stimulus takes whatever
    probability rounding left over; the total was validated.
    """
    cumulative = np.cumsum([distribution.get(s, 0.0) for s in stimuli])
    cumulative[-1] = 1.0
    return cumulative


def _sampling_probabilities(distribution, stimuli) -> np.ndarray:
    """The probability with which each stimulus is drawn from ``distribution``."""
    cumulative = _cumulative_distribution(distribution, stimuli)
    return np.maximum(np.diff(cumulative, prepend=0.0), 0.0)


@dataclass(frozen=True, repr=False)
class MatchingAnalysis(Displayable, ToPandasMixin, Serializable):
    """Matching between a system and a world distribution over stimuli.

    Matching (Eq. 21) is the expected excess of perceptual differentiation that
    a complex's environment evokes over what random noise evokes.

    Attributes
    ----------
    perceptions : Mapping[tuple[int, ...], Perception]
        Maps each stimulus to the perceptual structure it triggers.
    world_distribution : Mapping[tuple[int, ...], float]
        The probability of each stimulus in the world; must sum to 1 and every
        stimulus with positive probability must appear in ``perceptions``.

    Notes
    -----
    The noise distribution is uniform over all stimuli that have a perceptual
    structure (the structureless world).
    """

    perceptions: Mapping[tuple[int, ...], Perception]
    world_distribution: Mapping[tuple[int, ...], float]

    def __post_init__(self) -> None:
        if not self.perceptions:
            raise ValueError("perceptions must contain at least one stimulus")
        missing = set(self.world_distribution) - set(self.perceptions)
        if missing:
            raise ValueError(
                f"world stimuli without a perceptual structure: {sorted(missing)}"
            )
        probabilities = list(self.world_distribution.values())
        if any(p < 0 for p in probabilities):
            raise ValueError("world probabilities must be nonnegative")
        total = float(sum(probabilities))
        if not numerics.eq(total, 1.0):
            raise ValueError(f"world probabilities must sum to 1 (got {total})")

    @property
    def noise_distribution(self) -> dict[tuple[int, ...], float]:
        """The structureless world: uniform over stimuli with a structure."""
        stimuli = sorted(self.perceptions)
        return {stimulus: 1.0 / len(stimuli) for stimulus in stimuli}

    def matching(
        self,
        *,
        seed: int,
        n_trials: int,
        k: int,
        subsequence_max: bool = False,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> MatchingResult:
        """Estimate matching M (Eq. 21) by seeded Monte Carlo sampling.

        Each trial samples a length-``k`` world sequence (i.i.d. from
        ``world_distribution``) and a length-``k`` noise sequence (i.i.d. from
        ``noise_distribution``) and compares their perceptual differentiation.
        The two sequences are drawn from common random numbers (the same
        uniform deviates mapped through each distribution's inverse CDF), so the
        comparison is paired: identical distributions yield identical sequences
        and a gap of exactly zero.

        Parameters
        ----------
        seed : int
            Seed for the isolated ``numpy`` RNG; recorded in the result. A
            non-negative integer.
        n_trials : int
            Number of paired world/noise sequences to sample. Must be >= 1.
        k : int
            Length of each stimulus sequence. Must be >= 1.
        subsequence_max : bool, optional
            If False (default), the gap is computed over the full sequence
            (Eq. 21 with ``(a, b) = (1, k)``), a lower bound on the
            maximized quantity. If True, the gap is estimated for every
            window length from 2 to ``k`` (Eq. 21 maximizes over windows
            ``(a, b)`` with ``a < b``, so ``k`` must be at least 2) and the
            largest is returned, recording the winning length; equal gaps
            resolve to the shortest length.
        parallel : bool or None, optional
            Evaluate unique stimulus sets in parallel when ``True``; ``None``
            follows configuration.
        progress : bool or None, optional
            Show progress bar across unique stimulus sets; ``None`` follows
            configuration.

        Returns
        -------
        MatchingResult
            The estimate, its inputs, and the per-trial world and noise
            differentiation values.

        Raises
        ------
        TypeError
            If ``seed``, ``n_trials`` or ``k`` is not an integer.
        ValueError
            If ``seed`` is negative, ``n_trials`` or ``k`` is less than 1, or
            ``subsequence_max`` is true and ``k`` is less than 2.

        Notes
        -----
        Eq. 21 takes the maximum over windows of the *expected* gap. This
        method does the same with each expectation replaced by a mean over
        trials: the maximum is taken once, over the trial means. It is not
        the mean over trials of each trial's own largest window gap, which
        is a different and larger quantity.

        Stimuli are drawn independently from one distribution at every
        position, so the expected gap of a window depends only on its length,
        and the maximum over windows is a maximum over lengths. The gap for a
        length is therefore estimated from all windows of that length
        together: each trial contributes its mean over them. Choosing
        between windows of one length would only select on sampling noise.

        The full-sequence estimate is unbiased. The maximum over lengths is
        biased upward, as the maximum of several noisy estimates is, by an
        amount that shrinks as 1/√``n_trials``;
        :attr:`MatchingResult.standard_error` does not include that
        selection.
        """
        start_time = time.perf_counter()
        seed = as_integer("seed", seed, minimum=0)
        n_trials = as_integer("n_trials", n_trials, minimum=1)
        k = as_integer("k", k, minimum=1)
        if subsequence_max and k < 2:
            raise ValueError(
                "subsequence_max requires k >= 2: Eq. 21 maximizes over "
                "windows (a, b) with a < b"
            )
        rng = np.random.default_rng(seed)
        stimuli = sorted(self.perceptions)
        ordered_perceptions = tuple(self.perceptions[s] for s in stimuli)
        world_cdf = _cumulative_distribution(self.world_distribution, stimuli)
        noise_cdf = _cumulative_distribution(self.noise_distribution, stimuli)
        deviates = rng.random((n_trials, k))
        world_rows: list[list[int]] = np.searchsorted(
            world_cdf, deviates, side="right"
        ).tolist()
        noise_rows: list[list[int]] = np.searchsorted(
            noise_cdf, deviates, side="right"
        ).tolist()

        # D_p of a sequence depends only on its set of distinct stimuli, encoded
        # as an integer bitmask for O(1) incremental window updates and hashing.
        unique_masks: dict[int, None] = {}
        world_masks: dict[int, list[list[int]]] = {}
        noise_masks: dict[int, list[list[int]]] = {}
        world_full: list[int] = []
        noise_full: list[int] = []

        if subsequence_max:
            world_masks = {
                length: [[] for _ in range(n_trials)] for length in range(2, k + 1)
            }
            noise_masks = {
                length: [[] for _ in range(n_trials)] for length in range(2, k + 1)
            }
            for rows_src, masks_dst in (
                (world_rows, world_masks),
                (noise_rows, noise_masks),
            ):
                for t in range(n_trials):
                    seq = rows_src[t]
                    for start in range(k - 1):
                        mask = 1 << seq[start]
                        for end in range(start + 1, k):
                            mask |= 1 << seq[end]
                            length = end - start + 1
                            masks_dst[length][t].append(mask)
                            unique_masks[mask] = None
        else:
            for rows_src, dst in ((world_rows, world_full), (noise_rows, noise_full)):
                for seq in rows_src:
                    mask = 0
                    for idx in seq:
                        mask |= 1 << idx
                    dst.append(mask)
                    unique_masks[mask] = None

        mask_list = list(unique_masks)
        worker = partial(_dp_for_mask, ordered_perceptions=ordered_perceptions)
        dp_values = run_batch(
            worker,
            mask_list,
            parallel=parallel,
            progress=progress,
            desc="Evaluating stimulus sets",
        )
        dp_by_mask = dict(zip(mask_list, dp_values, strict=True))

        def gap(world: tuple[float, ...], noise: tuple[float, ...]) -> float:
            return float(np.mean(np.asarray(world) - np.asarray(noise)))

        window_length = None
        gap_by_length = None
        if subsequence_max:
            by_length: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}
            for length in range(2, k + 1):
                n_windows = k - length + 1
                w_trials = tuple(
                    math.fsum(dp_by_mask[m] for m in world_masks[length][t]) / n_windows
                    for t in range(n_trials)
                )
                n_trials_vals = tuple(
                    math.fsum(dp_by_mask[m] for m in noise_masks[length][t]) / n_windows
                    for t in range(n_trials)
                )
                by_length[length] = (w_trials, n_trials_vals)
            gap_by_length = {
                length: gap(*values) for length, values in by_length.items()
            }
            # ``max`` returns the first maximum, here the shortest length.
            window_length = max(gap_by_length, key=gap_by_length.__getitem__)
            world, noise = by_length[window_length]
        else:
            world = tuple(dp_by_mask[m] for m in world_full)
            noise = tuple(dp_by_mask[m] for m in noise_full)

        return MatchingResult(
            value=gap(world, noise),
            seed=seed,
            n_trials=n_trials,
            k=k,
            world_differentiation=world,
            noise_differentiation=noise,
            window_length=window_length,
            gap_by_length=gap_by_length,
            config=config.snapshot(),
            provenance=Provenance.capture(
                wall_time=time.perf_counter() - start_time, seed=seed
            ),
        )

    def exact_matching(
        self, *, k: int, subsequence_max: bool = False
    ) -> ExactMatchingResult:
        """Compute matching M (Eq. 21) exactly, without sampling.

        The value :meth:`matching` estimates: the expected perceptual
        differentiation of a sequence of ``k`` stimuli drawn independently
        from ``world_distribution``, less that of a sequence drawn from
        ``noise_distribution``.

        Parameters
        ----------
        k : int
            Length of each stimulus sequence. Must be >= 1.
        subsequence_max : bool, optional
            If False (default), the gap is that of the full sequence. If
            True, the gap is computed for every window length from 2 to
            ``k`` and the largest is returned, with the winning length;
            equal gaps resolve to the shortest length. ``k`` must then be
            at least 2.

        Returns
        -------
        ExactMatchingResult
            The value and the two expectations it is the difference of.

        Raises
        ------
        TypeError
            If ``k`` is not an integer.
        ValueError
            If ``k`` is less than 1, or ``subsequence_max`` is true and
            ``k`` is less than 2.

        Notes
        -----
        The perceptual differentiation of a sequence depends only on the set
        of stimuli in it, and is a sum over components of the largest
        perception value among them, so its expectation over the m^k
        sequences of m stimuli is a sum over components
        (:func:`expected_differentiation`). The cost is that of one
        perceptual differentiation of all the stimuli together, whatever the
        sequence length: with closed-form relation summaries, the richness of
        each structure and the relations among distinctions that two or more
        structures share (:attr:`Differentiation.perceptual_differentiation`).

        Stimuli are independent across positions, so the expected gap of a
        window depends only on its length, and the maximum over windows of
        Eq. 21 is a maximum over lengths. Unlike the largest of several
        sampled estimates, it has no selection bias.

        Which components of different structures are the same one is decided
        once, among the structures of all stimuli; see
        :class:`Differentiation`. :meth:`matching` decides it among the
        structures of each sequence, which can differ only for φ values
        within ``config.numerics.precision`` of one another.

        The world distribution is the one :meth:`matching` draws from: the
        last stimulus, in sorted order, takes whatever probability rounding
        left over in the given values.
        """
        start_time = time.perf_counter()
        k = as_integer("k", k, minimum=1)
        if subsequence_max and k < 2:
            raise ValueError(
                "subsequence_max requires k >= 2: Eq. 21 maximizes over "
                "windows (a, b) with a < b"
            )
        stimuli = sorted(self.perceptions)
        # A structure listed under several stimuli is one structure, with
        # their summed probability.
        unique = {id(self.perceptions[s]): self.perceptions[s] for s in stimuli}
        structures, richness, blocks = Differentiation(
            tuple(unique.values())
        )._value_blocks()
        index = {id(structure): i for i, structure in enumerate(structures)}
        distributions = np.zeros((2, len(structures)))
        for row, distribution in enumerate(
            (self.world_distribution, self.noise_distribution)
        ):
            probabilities = _sampling_probabilities(distribution, stimuli)
            for stimulus, probability in zip(stimuli, probabilities, strict=True):
                distributions[row, index[id(self.perceptions[stimulus])]] += probability
        lengths = list(range(2, k + 1)) if subsequence_max else [k]
        world, noise = expected_differentiation(
            richness, blocks, distributions, lengths
        ).tolist()
        gaps = [w - n for w, n in zip(world, noise, strict=True)]
        window_length = None
        gap_by_length = None
        best = 0
        if subsequence_max:
            gap_by_length = dict(zip(lengths, gaps, strict=True))
            # ``max`` returns the first maximum, here the shortest length.
            best = max(range(len(gaps)), key=gaps.__getitem__)
            window_length = lengths[best]
        return ExactMatchingResult(
            value=gaps[best],
            k=k,
            world_differentiation=world[best],
            noise_differentiation=noise[best],
            window_length=window_length,
            gap_by_length=gap_by_length,
            config=config.snapshot(),
            provenance=Provenance.capture(wall_time=time.perf_counter() - start_time),
        )

    def _to_pandas(self) -> pd.DataFrame:
        """One row per stimulus with world/noise probability and perceptual richness."""
        stimuli = sorted(self.perceptions)
        noise_dist = self.noise_distribution
        rows = [
            {
                "stimulus": s,
                "world_probability": float(self.world_distribution.get(s, 0.0)),
                "noise_probability": float(noise_dist[s]),
                "richness": float(self.perceptions[s].richness)
                if hasattr(self.perceptions[s], "richness")
                else math.nan,
            }
            for s in stimuli
        ]
        return records_to_frame(
            rows,
            columns=[
                "stimulus",
                "world_probability",
                "noise_probability",
                "richness",
            ],
        )

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        n_stimuli = len(self.perceptions)
        support = sum(1 for p in self.world_distribution.values() if p > 0)
        rows = (
            Row("Stimuli", n_stimuli),
            Row("World support", f"{support} / {n_stimuli}"),
        )
        return Description(
            title="MatchingAnalysis",
            sections=(Section(rows=rows),),
            compact=f"MatchingAnalysis({n_stimuli} stimuli, world support={support})",
        )


def matching(
    perceptions: Mapping[tuple[int, ...], Perception],
    world_distribution: Mapping[tuple[int, ...], float],
    *,
    seed: int,
    n_trials: int,
    k: int,
    subsequence_max: bool = False,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> MatchingResult:
    """Estimate matching M (Eq. 21) by seeded Monte Carlo sampling.

    Parameters
    ----------
    perceptions : Mapping[tuple[int, ...], Perception]
        Maps each stimulus to the perceptual structure it triggers.
    world_distribution : Mapping[tuple[int, ...], float]
        The probability of each stimulus in the world.
    seed : int
        Seed for the isolated NumPy RNG.
    n_trials : int
        Number of paired world/noise sequences to sample.
    k : int
        Length of each stimulus sequence.
    subsequence_max : bool, optional
        Whether to maximize over window lengths from 2 to ``k``.
    parallel : bool or None, optional
        Evaluate unique stimulus sets in parallel when ``True``.
    progress : bool or None, optional
        Show progress bar across unique stimulus sets.

    Returns
    -------
    MatchingResult
        The estimate, per-trial differentiation arrays, and metadata.

    See Also
    --------
    MatchingAnalysis.matching : The method this calls.
    """
    return MatchingAnalysis(
        perceptions=perceptions, world_distribution=world_distribution
    ).matching(
        seed=seed,
        n_trials=n_trials,
        k=k,
        subsequence_max=subsequence_max,
        parallel=parallel,
        progress=progress,
    )


def exact_matching(
    perceptions: Mapping[tuple[int, ...], Perception],
    world_distribution: Mapping[tuple[int, ...], float],
    *,
    k: int,
    subsequence_max: bool = False,
) -> ExactMatchingResult:
    """Compute matching M (Eq. 21) exactly, without sampling.

    Parameters
    ----------
    perceptions : Mapping[tuple[int, ...], Perception]
        Maps each stimulus to the perceptual structure it triggers.
    world_distribution : Mapping[tuple[int, ...], float]
        The probability of each stimulus in the world.
    k : int
        Length of each stimulus sequence.
    subsequence_max : bool, optional
        Whether to take the largest gap over window lengths from 2 to ``k``
        instead of the gap of the full sequence.

    Returns
    -------
    ExactMatchingResult
        The value and the two expectations it is the difference of.

    See Also
    --------
    MatchingAnalysis.exact_matching : The method this calls, with the
        details of the computation.
    """
    return MatchingAnalysis(
        perceptions=perceptions, world_distribution=world_distribution
    ).exact_matching(k=k, subsequence_max=subsequence_max)
