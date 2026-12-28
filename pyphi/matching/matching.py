"""Matching, the perceptual differentiation due to an environment beyond chance."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pyphi import numerics
from pyphi._units import as_integer
from pyphi._workflow import append_provenance_section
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
    from collections.abc import Iterator
    from collections.abc import Mapping

    import pandas as pd

    from pyphi.conf.snapshot import ConfigSnapshot

    from ._overlap import ValueBlock
    from .perception import Perception

#: Upper limit on the number of array elements that one step of a calculation holds.
_ELEMENTS = 2**21


@dataclass(frozen=True, repr=False)
class MatchingResult(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """Matching M between a system and a world.

    :meth:`.MatchingAnalysis.exact_matching` returns M itself.
    :meth:`.MatchingAnalysis.matching` returns an estimate from randomly drawn sequences
    of stimuli. Only the estimate has a seed and values for each trial.

    Attributes
    ----------
    value : float
        M: ``world_differentiation`` minus ``noise_differentiation``.
    k : int
        The number of stimuli in a sequence.
    world_differentiation : float
        The expected perceptual differentiation D_p of a world sequence. For an
        estimate, it is the mean over the trials. If windows were searched, it is the
        value for windows of the length ``window_length``.
    noise_differentiation : float
        The same for a noise sequence.
    window_length : int or None
        The window length with the largest value (the shortest, if several have it),
        or ``None`` if whole sequences were used.
    gap_by_length : dict[int, float] or None
        The value for each window length from 2 to ``k``, or ``None`` if whole
        sequences were used.
    seed : int or None
        The seed the sequences were drawn with, or ``None`` if M is exact.
    world_by_trial : tuple[float, ...]
        D_p of the world sequence of each trial. If windows were searched, each value
        is the mean D_p over the trial's windows of the length ``window_length``. Empty
        if M is exact.
    noise_by_trial : tuple[float, ...]
        The same for the noise sequence of each trial.
    config : ConfigSnapshot or None
        The configuration that the structures were computed with, or ``None`` if it was
        not the same for all of them. Not compared by ``==``.
    provenance : Provenance or None
        The software versions, machine and running time. Not compared by ``==``.
    """

    value: float
    k: int
    world_differentiation: float
    noise_differentiation: float
    window_length: int | None = None
    gap_by_length: dict[int, float] | None = field(default=None, hash=False)
    seed: int | None = None
    world_by_trial: tuple[float, ...] = ()
    noise_by_trial: tuple[float, ...] = ()
    config: ConfigSnapshot | None = field(default=None, compare=False, hash=False)
    provenance: Provenance | None = field(default=None, compare=False, hash=False)

    @property
    def n_trials(self) -> int:
        """The number of trials, each with one world and one noise sequence.

        It is 0 if M is exact.
        """
        return len(self.world_by_trial)

    @property
    def differences(self) -> tuple[float, ...]:
        """The difference in D_p between world and noise in each trial."""
        trials = zip(self.world_by_trial, self.noise_by_trial, strict=True)
        return tuple(world - noise for world, noise in trials)

    @property
    def standard_error(self) -> float:
        """The standard error of ``value``, which is 0 if M is exact.

        For an estimate, this is the standard deviation of :attr:`differences` divided
        by the square root of the number of trials, or ``nan`` for a single trial. If
        windows were searched, it does not include the uncertainty about which window
        length is best, and ``value`` is biased upward, by an amount that shrinks at
        least as fast as 1/√``n_trials``.
        """
        if self.seed is None:
            return 0.0
        if self.n_trials < 2:
            return math.nan
        return float(np.std(self.differences, ddof=1) / math.sqrt(self.n_trials))

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary that ``json.dumps`` can write.

        It holds the standard error, the number of trials and every field except
        ``config`` and ``provenance``. JSON turns the keys of ``gap_by_length`` into
        strings.
        """
        return {
            "value": self.value,
            "standard_error": self.standard_error,
            "k": self.k,
            "world_differentiation": self.world_differentiation,
            "noise_differentiation": self.noise_differentiation,
            "window_length": self.window_length,
            "gap_by_length": (
                None if self.gap_by_length is None else dict(self.gap_by_length)
            ),
            "seed": self.seed,
            "n_trials": self.n_trials,
            "world_by_trial": list(self.world_by_trial),
            "noise_by_trial": list(self.noise_by_trial),
        }

    def to_pandas(self) -> pd.DataFrame:
        """Return a table of the trials, of the window lengths, or of the values.

        Returns
        -------
        pandas.DataFrame
            For an estimate, one row per trial, with the columns ``trial``,
            ``world_differentiation``, ``noise_differentiation`` and ``difference``. If
            M is exact, one row per window length, with the columns ``window_length``,
            ``gap`` and ``is_winning``. If whole sequences were used, a single row with
            ``k``, ``world_differentiation``, ``noise_differentiation`` and ``value``.
        """
        return self._to_pandas()

    def _to_pandas(self) -> pd.DataFrame:
        if self.n_trials:
            values = zip(
                self.world_by_trial, self.noise_by_trial, self.differences, strict=True
            )
            names = ("world_differentiation", "noise_differentiation", "difference")
            rows = [
                {"trial": trial, **dict(zip(names, row, strict=True))}
                for trial, row in enumerate(values)
            ]
        elif self.gap_by_length is not None:
            rows = [
                {
                    "window_length": length,
                    "gap": gap,
                    "is_winning": length == self.window_length,
                }
                for length, gap in sorted(self.gap_by_length.items())
            ]
        else:
            names = ("k", "world_differentiation", "noise_differentiation", "value")
            rows = [{name: getattr(self, name) for name in names}]
        return records_to_frame(rows)

    def _describe(self, verbosity: int) -> Description:
        value = format_value(self.value)
        if self.n_trials > 1:
            value += f" ± {format_value(self.standard_error)}"
        rows = [
            Row("Exact matching M" if self.seed is None else "Matching M", value),
            Row("World D_p", self.world_differentiation),
            Row("Noise D_p", self.noise_differentiation),
            Row("Sequence length k", self.k),
        ]
        if self.seed is not None:
            rows += [Row("Trials", self.n_trials), Row("Seed", self.seed)]
        if self.window_length is not None:
            rows.append(Row("Winning window length", self.window_length))
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        sections = [Section(rows=tuple(rows))]
        if self.gap_by_length:
            table = capped_table(
                ("Length", "Gap"),
                sorted(self.gap_by_length.items()),
                lambda item: item,
                total=len(self.gap_by_length),
            )
            sections.append(Section(label="Gap by window length", body=(table,)))
        trials = f", trials={self.n_trials}" if self.n_trials else ""
        return Description(
            title="MatchingResult",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=f"MatchingResult(M={value}, k={self.k}{trials})",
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


def _joined(
    blocks: Iterable[ValueBlock], limit: int
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield the blocks of a :class:`.PooledStructures` in portions of a fitting size.

    Structures that have little in common yield many blocks of a few components each.
    These are joined if they have the same width.

    Yields
    ------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The columns, the values and the multiplicity of a number of components, one row
        for each. There are at most ``limit`` values, or a single row.
    """

    def portions(parts) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        columns, values, multiplicities = map(np.concatenate, zip(*parts, strict=True))
        step = max(1, limit // values.shape[1])
        for first in range(0, len(values), step):
            rows = slice(first, first + step)
            yield columns[rows], values[rows], multiplicities[rows]

    waiting: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    size: Counter[int] = Counter()
    for columns, values, multiplicity in blocks:
        width = values.shape[1]
        waiting.setdefault(width, []).append(
            (
                np.broadcast_to(columns, values.shape),
                values,
                np.full(len(values), float(multiplicity)),
            )
        )
        size[width] += values.size
        if size[width] >= limit:
            size[width] = 0
            yield from portions(waiting.pop(width))
    for parts in waiting.values():
        yield from portions(parts)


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
    lengths = np.asarray(lengths, dtype=float).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float)
    distributions = np.atleast_2d(probabilities)
    with np.errstate(divide="ignore"):
        log_absent = np.log1p(-np.minimum(distributions, 1.0))
    # Pr(stimulus s occurs in a sequence of length L), by distribution.
    occurs = -np.expm1(log_absent[..., None] * lengths)
    # The terms of each distribution and length.
    terms = [np.asarray(richness, dtype=float)[:, None] * occurs]
    for columns, values, multiplicities in _joined(blocks, _ELEMENTS // len(lengths)):
        totals = []
        for probability, occurring in zip(distributions, occurs, strict=True):
            # The expected largest value, less the terms already counted in the
            # richness of each structure that holds the component.
            excess = _expected_largest(
                values, probability[columns], lengths
            ) - np.einsum("rc,rcn->rn", values, occurring[columns])
            # Contiguous rows are summed pairwise, which keeps rounding errors small.
            by_length = np.ascontiguousarray((multiplicities[:, None] * excess).T)
            totals.append(by_length.sum(axis=1))
        terms.append(np.array(totals)[:, None])
    result = np.apply_along_axis(math.fsum, 1, np.concatenate(terms, axis=1))
    return result if probabilities.ndim > 1 else result[0]


def differentiation_of_sets(
    richness, blocks: Iterable[ValueBlock], held: np.ndarray
) -> np.ndarray:
    """Perceptual differentiation of each of several sets of structures.

    Parameters
    ----------
    richness, blocks
        As for :func:`expected_differentiation`.
    held : numpy.ndarray
        Boolean, with one entry per structure along the last axis: whether the set
        holds the structure.

    Returns
    -------
    numpy.ndarray
        The value for each set, in the shape of ``held`` without its last axis.
    """
    # The distinct sets. Packed into bytes, a set is sorted as a single value.
    packed = np.packbits(held, axis=-1)
    _, first, which = np.unique(
        packed.view(f"V{packed.shape[-1]}").ravel(),
        return_index=True,
        return_inverse=True,
    )
    sets = held.reshape(-1, held.shape[-1])[first]
    terms = [np.where(sets, richness, 0.0)]
    for columns, values, multiplicities in _joined(blocks, _ELEMENTS // len(sets)):
        inside = np.where(sets[:, columns], values, 0.0)
        excess = inside.sum(axis=2) - inside.max(axis=2)
        terms.append(-(multiplicities * excess).sum(axis=1, keepdims=True))
    totals = np.apply_along_axis(math.fsum, 1, np.concatenate(terms, axis=1))
    return totals[which].reshape(held.shape[:-1])


@dataclass(frozen=True, repr=False)
class MatchingAnalysis(Displayable, ToPandasMixin, Serializable):
    """The perceptions of a system together with a world to match them against.

    :meth:`exact_matching` gives matching M as an exact expected value, and
    :meth:`matching` an estimate from random sequences of stimuli. The table from
    ``to_pandas()`` lists the probability of each stimulus in the world and in noise,
    and the perceptual richness that it triggers.

    Parameters
    ----------
    perceptions : Mapping[tuple[int, ...], Perception]
        The perception that each stimulus triggers, from
        :meth:`.PerceptualSystem.perceptions`. Noise is uniform over these stimuli, so
        leave none out.
    world_distribution : Mapping[tuple[int, ...], float]
        The probability of each stimulus in the world. The probabilities must sum to 1,
        and stimuli left out have probability 0. For binary sensory units,
        :func:`segment`, :func:`noise`, :func:`superpose` and the other generators in
        :mod:`pyphi.matching` make such a mapping.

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

    def exact_matching(self, *, k: int, subsequence_max: bool = False) -> MatchingResult:
        """Matching M, as an exact expected value.

        M is the perceptual differentiation D_p that a sequence of stimuli from the
        world triggers in the system, less that of a sequence of noise, in which every
        stimulus is equally likely. Both are expected values over all sequences of
        ``k`` stimuli (Mayner, Juel & Tononi 2024, Eq. 21). When M is positive, the
        world triggers richer and more diverse structures in the system than chance
        does.

        There is no sampling error, and the cost does not depend on ``k``. Use
        :meth:`matching` instead for the values of individual sequences.

        Each stimulus counts with its perception in ``perceptions``, which is that of
        the most probable response. The paper also averages over the other responses
        that the system can give. The two differ more, the noisier the system is.

        Parameters
        ----------
        k : int
            The number of stimuli in a sequence, at least 1. They are drawn
            independently.
        subsequence_max : bool, optional
            Whether to take the largest value over windows of 2 to ``k`` consecutive
            stimuli, as Eq. 21 does. By default the whole sequence is used, which gives
            a lower bound on that maximum. The paper expects the two to be equal at
            practical sequence lengths (Section 2.5), but in a system with few stimuli
            they can differ.

        Returns
        -------
        MatchingResult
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
        return self._matching(k, subsequence_max)

    def matching(
        self, *, seed: int, n_trials: int, k: int, subsequence_max: bool = False
    ) -> MatchingResult:
        """Matching M, estimated from randomly drawn sequences of stimuli.

        In each of ``n_trials`` trials, a sequence of ``k`` stimuli is drawn from the
        world and another from noise, in which every stimulus is equally likely. The
        estimate is the mean difference between the perceptual differentiation D_p
        that the two trigger (Mayner, Juel & Tononi 2024, Eq. 21). The paper's
        simulations use 32 trials with sequences of 4 stimuli (Section 3.8).

        For the value of M, prefer :meth:`exact_matching`, which has no sampling error
        and takes about as long. Use this method to see how D_p varies from one
        sequence to another, or how precise an estimate a given number of trials
        allows, as in an experiment.

        Parameters
        ----------
        seed : int
            The seed of the random number generator, at least 0. The same seed gives
            the same sequences.
        n_trials : int
            The number of pairs of sequences to draw, at least 1.
        k : int
            The number of stimuli in each sequence, at least 1. They are drawn
            independently.
        subsequence_max : bool, optional
            Whether to take the largest estimate over windows of 2 to ``k`` consecutive
            stimuli, as Eq. 21 does. By default whole sequences are used.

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
            If the structures have more than about a billion relations in common.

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
        return self._matching(
            k,
            subsequence_max,
            seed=as_integer("seed", seed, minimum=0),
            n_trials=as_integer("n_trials", n_trials, minimum=1),
        )

    def _matching(
        self,
        k: int,
        subsequence_max: bool,
        *,
        seed: int | None = None,
        n_trials: int = 0,
    ) -> MatchingResult:
        """Matching M: the expected value, or an estimate if there is a seed."""
        start_time = time.perf_counter()
        k = as_integer("k", k, minimum=1)
        if subsequence_max and k < 2:
            raise ValueError(
                "subsequence_max requires k >= 2: Eq. 21 maximizes over "
                "windows (a, b) with a < b"
            )
        lengths = list(range(2, k + 1)) if subsequence_max else [k]
        stimuli = sorted(self.perceptions)
        column, richness, blocks = Differentiation(
            tuple(self.perceptions[stimulus] for stimulus in stimuli)
        )._value_blocks()
        probabilities = np.array(
            [
                [distribution.get(stimulus, 0.0) for stimulus in stimuli]
                for distribution in (self.world_distribution, self.noise_distribution)
            ]
        )
        # The first axis of ``means`` and ``by_trial`` is for the world and for noise.
        if seed is None:
            # A structure that several stimuli trigger has their summed probability.
            probabilities = [
                np.bincount(column, p, len(richness)) for p in probabilities
            ]
            means = expected_differentiation(richness, blocks, probabilities, lengths)
            by_trial = np.empty((2, len(lengths), 0))
        else:
            cumulative = np.cumsum(probabilities, axis=1)
            cumulative /= cumulative[:, -1:]
            deviates = np.random.default_rng(seed).random((n_trials, k))
            drawn = [np.searchsorted(c, deviates, side="right") for c in cumulative]
            # Which structure each stimulus of a sequence triggers, and then which
            # structures the windows trigger, one length after another.
            triggered = np.eye(len(richness), dtype=bool)[np.array(column)[drawn]]
            windows = [
                sliding_window_view(triggered, length, axis=2).any(axis=-1)
                for length in lengths
            ]
            values = differentiation_of_sets(
                richness, blocks, np.concatenate(windows, axis=2)
            )
            ends = np.cumsum([k - length + 1 for length in lengths])
            by_trial = np.stack(
                [part.mean(axis=2) for part in np.split(values, ends[:-1], axis=2)],
                axis=1,
            )
            means = by_trial.mean(axis=2)
        gaps = (means[0] - means[1]).tolist()
        # The first maximum is that of the shortest length.
        best = gaps.index(max(gaps))
        world, noise = means[:, best].tolist()
        configurations = {p.ces.config for p in self.perceptions.values()}
        world_by_trial, noise_by_trial = map(tuple, by_trial[:, best].tolist())
        return MatchingResult(
            value=gaps[best],
            k=k,
            world_differentiation=world,
            noise_differentiation=noise,
            window_length=lengths[best] if subsequence_max else None,
            gap_by_length=(
                dict(zip(lengths, gaps, strict=True)) if subsequence_max else None
            ),
            seed=seed,
            world_by_trial=world_by_trial,
            noise_by_trial=noise_by_trial,
            config=configurations.pop() if len(configurations) == 1 else None,
            provenance=Provenance.capture(
                wall_time=time.perf_counter() - start_time, seed=seed
            ),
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
