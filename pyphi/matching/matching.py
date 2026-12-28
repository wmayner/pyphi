"""Matching, the perceptual differentiation due to an environment beyond chance."""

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
from pyphi._units import as_integer
from pyphi._workflow import append_provenance_section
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
    """An estimate of matching M from randomly drawn stimulus sequences.

    :func:`~pyphi.matching.matching` returns this.

    Attributes
    ----------
    value : float
        The estimate of M: the mean of ``world_differentiation`` minus the mean of
        ``noise_differentiation``.
    seed : int
        The seed the sequences were drawn with.
    n_trials : int
        The number of trials. Each has one world sequence and one noise sequence.
    k : int
        The number of stimuli in each sequence.
    world_differentiation : tuple[float, ...]
        The perceptual differentiation D_p of the world sequence of each trial. If
        windows were searched, each value is the mean D_p over the trial's windows
        of the length ``window_length``.
    noise_differentiation : tuple[float, ...]
        The same for the noise sequence of each trial.
    window_length : int or None
        The window length that gave the largest estimate (the shortest, if
        several did), or ``None`` if whole sequences were used.
    gap_by_length : dict[int, float] or None
        The estimate for each window length from 2 to ``k``, or ``None`` if whole
        sequences were used.
    config : ConfigSnapshot or None
        The configuration at the time. Not compared by ``==``.
    provenance : Provenance or None
        The software versions, machine and running time. Not compared by ``==``.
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
        """The difference in D_p between world and noise in each trial."""
        return tuple(
            world - noise
            for world, noise in zip(
                self.world_differentiation, self.noise_differentiation, strict=True
            )
        )

    @property
    def standard_error(self) -> float:
        """The standard error of ``value``.

        This is the standard deviation of :attr:`differences` divided by the square
        root of the number of trials, or ``nan`` for a single trial. If windows were
        searched, it does not include the uncertainty about which window length is
        best, and ``value`` is biased upward, by an amount that shrinks at least as fast
        as 1/√``n_trials``.
        """
        if self.n_trials < 2:
            return math.nan
        differences = np.asarray(self.differences, dtype=float)
        return float(differences.std(ddof=1) / math.sqrt(self.n_trials))

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary that ``json.dumps`` can write.

        It holds the standard error and every field except ``config`` and
        ``provenance``. JSON turns the keys of ``gap_by_length`` into strings.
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
        """Return a table of the trials.

        Returns
        -------
        pandas.DataFrame
            One row per trial, with the columns ``trial``,
            ``world_differentiation``, ``noise_differentiation`` and ``difference``.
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
        """Plot the result with :func:`pyphi.visualize.plot_matching`.

        Parameters
        ----------
        **kwargs
            Passed to :func:`pyphi.visualize.plot_matching`.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        from pyphi.visualize import plot_matching

        return plot_matching(self, **kwargs)


@dataclass(frozen=True, repr=False)
class ExactMatchingResult(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """Matching M as an exact expected value.

    :func:`~pyphi.matching.exact_matching` returns this.

    Attributes
    ----------
    value : float
        M: ``world_differentiation`` minus ``noise_differentiation``.
    k : int
        The number of stimuli in a sequence.
    world_differentiation : float
        The expected perceptual differentiation D_p of a world sequence. If
        windows were searched, the sequence has ``window_length`` stimuli instead
        of ``k``.
    noise_differentiation : float
        The same for a noise sequence.
    window_length : int or None
        The window length with the largest value (the shortest, if several have
        it), or ``None`` if the whole sequence was used.
    gap_by_length : dict[int, float] or None
        The value for each window length from 2 to ``k``, or ``None`` if the whole
        sequence was used.
    config : ConfigSnapshot or None
        The configuration at the time. Not compared by ``==``.
    provenance : Provenance or None
        The software versions, machine and running time. Not compared by ``==``.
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
        """Return the result as a dictionary that ``json.dumps`` can write.

        It holds every field except ``config`` and ``provenance``. JSON turns the keys
        of ``gap_by_length`` into strings.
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
        """Plot the result with :func:`pyphi.visualize.plot_matching`.

        Parameters
        ----------
        **kwargs
            Passed to :func:`pyphi.visualize.plot_matching`.

        Returns
        -------
        plotly.graph_objects.Figure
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

    :func:`~pyphi.matching.exact_matching` applies this to the world and to noise.

    Parameters
    ----------
    richness : array_like of float
        The perceptual richness of the structure that each stimulus triggers.
    blocks : Iterable
        The distinctions and relations that two or more structures have in common,
        as blocks ``(columns, values, multiplicity)``. ``values[r, c]`` is the
        perception value of component ``r`` in the structure of stimulus
        ``columns[c]`` (or ``columns[r, c]``), and 0 where that structure lacks
        it. Every row counts ``multiplicity`` times.
    probabilities : array_like of float
        The probability of each stimulus, or several such distributions as rows.
    lengths : array_like of int
        The sequence lengths, each at least 1.

    Returns
    -------
    numpy.ndarray
        The expected value for each length. With several distributions there is
        one row for each.

    Notes
    -----
    The perceptual differentiation of a sequence is the sum over components of the
    largest perception value among the structures its stimuli trigger (Mayner,
    Juel & Tononi 2024, Eq. 19), so its expected value is also a sum over
    components. A component of one structure alone contributes its value times
    1 − (1 − π)^L, the probability that the structure's stimulus, of probability π,
    occurs in a sequence of length L. A shared component contributes the expected
    largest of its values among L draws. No sequences are enumerated.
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
    """The perceptions of a system together with a world to match them against.

    :func:`~pyphi.matching.exact_matching` and :func:`~pyphi.matching.matching` do
    the same in one call. The table from ``to_pandas()`` lists the probability of
    each stimulus in the world and in noise, and the perceptual richness that it
    triggers.

    Parameters
    ----------
    perceptions : Mapping[tuple[int, ...], Perception]
        The perception that each stimulus triggers, from
        :meth:`.PerceptualSystem.perceptions`. Noise is uniform over these stimuli.
    world_distribution : Mapping[tuple[int, ...], float]
        The probability of each stimulus in the world. Stimuli left out have
        probability 0.

    Raises
    ------
    ValueError
        If ``perceptions`` is empty or lacks a stimulus of the world, or if the
        probabilities are negative or do not sum to 1.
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
        """The probability of each stimulus in noise, equal for all of them."""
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
        """Matching M, estimated from randomly drawn stimulus sequences.

        :func:`pyphi.matching.matching` explains the estimate and its parameters.

        Parameters
        ----------
        seed : int
            The seed of the random number generator, at least 0.
        n_trials : int
            The number of pairs of sequences to draw, at least 1.
        k : int
            The number of stimuli in each sequence, at least 1.
        subsequence_max : bool, optional
            Whether to take the largest estimate over windows of 2 to ``k``
            consecutive stimuli. By default whole sequences are used.
        parallel : bool, optional
            Whether to compute in parallel. By default the configuration decides.
        progress : bool, optional
            Whether to show a progress bar. By default the configuration decides.

        Returns
        -------
        MatchingResult
            The estimate, its standard error and the values for each trial.

        Raises
        ------
        TypeError
            If ``seed``, ``n_trials`` or ``k`` is not an integer.
        ValueError
            If one of them is too small, or if ``subsequence_max`` is true and ``k``
            is less than 2.
        WorkLimitExceeded
            If the structures have too many relations in common, as explained in
            :attr:`.Differentiation.perceptual_differentiation`.

        Notes
        -----
        The world and the noise sequence of a trial are obtained from the same random
        numbers. If the world is itself uniform, the two sequences are therefore
        identical and the estimate is exactly 0.

        Eq. 21 maximizes the *expected* difference over windows. The expected
        difference depends only on a window's length, because the stimuli are drawn
        independently from one distribution. With ``subsequence_max``, the mean over
        trials is therefore computed for each length, from all windows of that length,
        and the largest mean is returned. This differs from the mean of each trial's
        own largest difference, which is at least as large. The largest of several
        estimates is still biased upward, by an amount that shrinks at least as fast as
        1/√``n_trials``. The estimate for whole sequences is unbiased.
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
        """Matching M, as an exact expected value.

        :func:`pyphi.matching.exact_matching` explains M and the parameters.

        Parameters
        ----------
        k : int
            The number of stimuli in a sequence, at least 1.
        subsequence_max : bool, optional
            Whether to take the largest value over windows of 2 to ``k`` consecutive
            stimuli. By default the whole sequence is used.

        Returns
        -------
        ExactMatchingResult
            M and the two expected values it is the difference of.

        Raises
        ------
        TypeError
            If ``k`` is not an integer.
        ValueError
            If ``k`` is less than 1, or if ``subsequence_max`` is true and ``k`` is
            less than 2.
        WorkLimitExceeded
            If the structures have more than about a billion relations in common.

        Notes
        -----
        The perceptual differentiation of a sequence depends only on the set of
        stimuli in it, and is a sum over distinctions and relations. Its expected
        value is therefore a sum of the same kind, and no sequences are enumerated.
        The cost is about that of the perceptual differentiation of all the stimuli
        together (:attr:`Differentiation.perceptual_differentiation`), whatever the
        value of ``k``.
        """
        start_time = time.perf_counter()
        k = as_integer("k", k, minimum=1)
        if subsequence_max and k < 2:
            raise ValueError(
                "subsequence_max requires k >= 2: Eq. 21 maximizes over "
                "windows (a, b) with a < b"
            )
        stimuli = sorted(self.perceptions)
        structures, richness, blocks = Differentiation(
            tuple(self.perceptions[s] for s in stimuli)
        )._value_blocks()
        # A structure that several stimuli trigger has their summed probability.
        distributions = [
            np.bincount(
                structures, _sampling_probabilities(distribution, stimuli), len(richness)
            )
            for distribution in (self.world_distribution, self.noise_distribution)
        ]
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
        rows = [
            Row("Stimuli", n_stimuli),
            Row("World support", f"{support} / {n_stimuli}"),
        ]
        tied = sum(p._n_tied_responses > 0 for p in self.perceptions.values())
        if tied:
            rows.append(Row("Stimuli with tied responses", tied))
        return Description(
            title="MatchingAnalysis",
            sections=(Section(rows=tuple(rows)),),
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
    """Matching M between a system and a world, estimated from random sequences.

    In each of ``n_trials`` trials, a sequence of ``k`` stimuli is drawn from the
    world and another from noise, in which every stimulus is equally likely. The
    estimate is the mean difference between the perceptual differentiation D_p
    that the two trigger (Mayner, Juel & Tononi 2024, Eq. 21). The paper's
    simulations use 32 trials with sequences of 4 stimuli (Section 3.8).

    For the value of M, prefer :func:`exact_matching`, which has no sampling
    error. Use this function to see how D_p varies from one sequence to another,
    or how precise an estimate a given number of trials allows, as in an
    experiment.

    Parameters
    ----------
    perceptions : Mapping[tuple[int, ...], Perception]
        The perception that each stimulus triggers, from
        :meth:`.PerceptualSystem.perceptions`.
    world_distribution : Mapping[tuple[int, ...], float]
        The probability of each stimulus in the world, as in
        :func:`exact_matching`.
    seed : int
        The seed of the random number generator. The same seed gives the same
        sequences.
    n_trials : int
        The number of pairs of sequences to draw.
    k : int
        The number of stimuli in each sequence. They are drawn independently.
    subsequence_max : bool, optional
        Whether to take the largest estimate over windows of 2 to ``k``
        consecutive stimuli, as Eq. 21 does. The largest of several estimates is
        biased upward. By default whole sequences are used, and the estimate is
        unbiased.
    parallel : bool, optional
        Whether to compute in parallel. By default the configuration decides.
    progress : bool, optional
        Whether to show a progress bar. By default the configuration decides.

    Returns
    -------
    MatchingResult
        ``value`` is the estimate and ``standard_error`` its standard error.
        ``world_differentiation`` and ``noise_differentiation`` hold D_p for each
        trial.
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
    """Matching M between a system and a world, as an exact expected value.

    M is the perceptual differentiation D_p that a sequence of stimuli from the
    world triggers in the system, less that of a sequence of noise, in which every
    stimulus is equally likely. Both are expected values over all sequences of
    ``k`` stimuli (Mayner, Juel & Tononi 2024, Eq. 21). When M is positive, the
    world triggers richer and more diverse structures in the system than chance
    does.

    There is no sampling error, and the cost does not depend on ``k``. Use
    :func:`matching` instead for the values of individual sequences.

    Each stimulus counts with its perception in ``perceptions``, which is that of
    the most probable response. The paper also averages over the other responses
    that the system can give. The two differ more, the noisier the system is.

    Parameters
    ----------
    perceptions : Mapping[tuple[int, ...], Perception]
        The perception that each stimulus triggers, from
        :meth:`.PerceptualSystem.perceptions`. Noise is uniform over these
        stimuli, so leave none out.
    world_distribution : Mapping[tuple[int, ...], float]
        The probability of each stimulus in the world. The probabilities must sum
        to 1, and stimuli left out have probability 0. For binary sensory units,
        :func:`segment`, :func:`noise`, :func:`superpose` and the other generators
        in :mod:`pyphi.matching` make such a mapping.
    k : int
        The number of stimuli in a sequence. They are drawn independently.
    subsequence_max : bool, optional
        Whether to take the largest value over windows of 2 to ``k`` consecutive
        stimuli, as Eq. 21 does. By default the whole sequence is used, which
        gives a lower bound on that maximum. The paper expects the two to be equal
        at practical sequence lengths (Section 2.5), but in a system with few
        stimuli they can differ.

    Returns
    -------
    ExactMatchingResult
        ``value`` is M. ``world_differentiation`` and ``noise_differentiation``
        are the two expected values.
    """
    return MatchingAnalysis(
        perceptions=perceptions, world_distribution=world_distribution
    ).exact_matching(k=k, subsequence_max=subsequence_max)
