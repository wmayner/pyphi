"""Matching: the expected differentiation gap between world and noise."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import numerics

from .differentiation import Differentiation

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

    from .perception import Perception


def _as_integer(name: str, value: Any, minimum: int) -> int:
    """Return ``value`` as a Python ``int``, checked against ``minimum``."""
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer (got {value!r})") from None
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum} (got {number})")
    return number


@dataclass(frozen=True)
class MatchingResult:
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
    """

    value: float
    seed: int
    n_trials: int
    k: int
    world_differentiation: tuple[float, ...]
    noise_differentiation: tuple[float, ...]
    window_length: int | None = None
    gap_by_length: dict[int, float] | None = field(default=None, hash=False)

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

    def to_pandas(self) -> pd.DataFrame:
        """Return the per-trial values as a DataFrame, one row per trial.

        Returns
        -------
        pandas.DataFrame
            Columns ``trial`` (0-based), ``world_differentiation``,
            ``noise_differentiation`` and ``difference`` (world minus noise).
            The mean of ``difference`` is ``value``.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "trial": range(self.n_trials),
                "world_differentiation": self.world_differentiation,
                "noise_differentiation": self.noise_differentiation,
                "difference": self.differences,
            }
        )


@dataclass(frozen=True)
class MatchingAnalysis:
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

    def __post_init__(self):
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
        seed = _as_integer("seed", seed, 0)
        n_trials = _as_integer("n_trials", n_trials, 1)
        k = _as_integer("k", k, 1)
        if subsequence_max and k < 2:
            raise ValueError(
                "subsequence_max requires k >= 2: Eq. 21 maximizes over "
                "windows (a, b) with a < b"
            )
        rng = np.random.default_rng(seed)
        stimuli = sorted(self.perceptions)
        world_cdf = np.cumsum([self.world_distribution.get(s, 0.0) for s in stimuli])
        noise_cdf = np.cumsum(list(self.noise_distribution.values()))
        # Guard against round-off in the final bin; the totals were validated.
        world_cdf[-1] = noise_cdf[-1] = 1.0
        deviates = rng.random((n_trials, k))
        world_sequences = np.searchsorted(world_cdf, deviates, side="right")
        noise_sequences = np.searchsorted(noise_cdf, deviates, side="right")

        # D_p of a sequence depends only on its set of distinct stimuli.
        cache: dict[frozenset[int], float] = {}

        def differentiation_of(indices) -> float:
            key = frozenset(int(i) for i in indices)
            if key not in cache:
                cache[key] = Differentiation(
                    tuple(self.perceptions[stimuli[i]] for i in sorted(key))
                ).perceptual_differentiation
            return cache[key]

        def per_trial(sequences, length: int) -> tuple[float, ...]:
            """Each trial's mean D_p over all windows of one length."""
            starts = range(k - length + 1)
            return tuple(
                math.fsum(
                    differentiation_of(sequences[t, start : start + length])
                    for start in starts
                )
                / len(starts)
                for t in range(n_trials)
            )

        def gap(world, noise) -> float:
            return float(np.mean(np.asarray(world) - np.asarray(noise)))

        window_length = None
        gap_by_length = None
        if subsequence_max:
            by_length = {
                length: (
                    per_trial(world_sequences, length),
                    per_trial(noise_sequences, length),
                )
                for length in range(2, k + 1)
            }
            gap_by_length = {
                length: gap(*values) for length, values in by_length.items()
            }
            # ``max`` returns the first maximum, here the shortest length.
            window_length = max(gap_by_length, key=gap_by_length.__getitem__)
            world, noise = by_length[window_length]
        else:
            world = per_trial(world_sequences, k)
            noise = per_trial(noise_sequences, k)

        return MatchingResult(
            value=gap(world, noise),
            seed=seed,
            n_trials=n_trials,
            k=k,
            world_differentiation=world,
            noise_differentiation=noise,
            window_length=window_length,
            gap_by_length=gap_by_length,
        )
