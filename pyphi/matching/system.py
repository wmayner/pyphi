"""PerceptualSystem: a system embedded in an environment via a sensory interface."""

from __future__ import annotations

from dataclasses import KW_ONLY
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from typing import Any

from pyphi._workflow import as_integer
from pyphi._workflow import run_batch
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.serializable import Serializable

from .matching import ExactMatchingResult
from .matching import MatchingAnalysis
from .matching import MatchingResult
from .perception import Perception
from .triggered_tpm import TriggeredTPM
from .triggered_tpm import _coerce_ordered_indices
from .triggered_tpm import _full_state
from .triggered_tpm import _validate_sensory_interface
from .triggered_tpm import _validate_sorted_indices
from .triggered_tpm import build_triggered_tpm

if TYPE_CHECKING:
    import pandas as pd

    from pyphi.scope import CESScope
    from pyphi.substrate import Substrate


def _unfold_one_perception(
    item: tuple[tuple[int, ...], tuple[int, ...]],
    *,
    substrate: Substrate,
    sensory_indices: tuple[int, ...],
    system_indices: tuple[int, ...],
    triggered_tpm: TriggeredTPM,
    scope: CESScope | None = None,
) -> Perception:
    """Unfold one stimulus's triggered CES into a :class:`Perception`.

    Module-level and picklable so :meth:`PerceptualSystem.perceptions` can
    dispatch stimuli across worker processes via :func:`pyphi._workflow.run_batch`.
    Uses :meth:`System.from_indices` so substrates with custom ``state_space``
    labels receive positional state indices directly.
    """
    from pyphi.system import System

    stimulus, triggered_state = item
    state = _full_state(
        sensory_indices,
        system_indices,
        stimulus,
        triggered_state,
        len(substrate.node_indices),
    )
    ces = System.from_indices(substrate, state, subset=system_indices).ces(scope=scope)
    return Perception(ces=ces, triggered_tpm=triggered_tpm, stimulus=stimulus)


@dataclass(frozen=True, repr=False)
class PerceptualSystem(Displayable, ToPandasMixin, Serializable):
    """A system S within a substrate U, coupled to its environment E = U∖S
    through a sensory interface ∂S ⊆ E.

    Produces the fixed-lag triggered TPM and the triggered response state for
    each stimulus (a state of the sensory interface ∂S). Units may have any
    number of states.

    The sensory interface is the part of the environment that has an effect
    on S over one update step, so that the next state of S depends only on
    its own current state and the current state of ∂S (Mayner, Juel & Tononi
    2024, section 2.1). Every environment unit with a connection into the
    system must therefore be listed in ``sensory_indices``. An environment
    unit without such a connection may be left out; its state has no effect
    on the system.

    The index arguments are keyword-only, as on :func:`build_triggered_tpm`
    and :class:`TriggeredTPM`, so the two tuples cannot be swapped silently.

    Attributes
    ----------
    substrate : Substrate
        The full substrate U.
    system_indices : tuple of int
        Indices of the units composing the system S.
    sensory_indices : tuple of int
        Indices of the sensory interface ∂S. Must be non-empty, disjoint
        from ``system_indices``, and contain every environment unit that the
        system's TPM depends on; the environment E is the units outside S.

    Raises
    ------
    ValueError
        If the indices are out of range, empty, overlapping or unsorted, or
        if an environment unit outside ``sensory_indices`` has a connection
        into the system. Connections are those the TPM implies, whatever the
        declared connectivity matrix lists.
    """

    substrate: Substrate
    _: KW_ONLY
    system_indices: tuple[int, ...]
    sensory_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        system_indices = _coerce_ordered_indices(
            self.substrate.node_labels, "system_indices", self.system_indices
        )
        sensory_indices = _coerce_ordered_indices(
            self.substrate.node_labels, "sensory_indices", self.sensory_indices
        )
        object.__setattr__(self, "system_indices", system_indices)
        object.__setattr__(self, "sensory_indices", sensory_indices)
        node_indices = set(self.substrate.node_indices)
        system = set(self.system_indices)
        sensory = set(self.sensory_indices)
        if not system <= node_indices:
            raise ValueError(f"system_indices {self.system_indices} not in substrate")
        if not sensory <= node_indices:
            raise ValueError(f"sensory_indices {self.sensory_indices} not in substrate")
        if not system or not sensory:
            raise ValueError("system_indices and sensory_indices must be non-empty")
        if system & sensory:
            raise ValueError(
                "system_indices and sensory_indices must be disjoint; "
                f"got overlap {sorted(system & sensory)}"
            )
        _validate_sorted_indices("system_indices", self.system_indices)
        _validate_sorted_indices("sensory_indices", self.sensory_indices)
        _validate_sensory_interface(
            self.substrate, self.sensory_indices, self.system_indices
        )

    @property
    def environment_indices(self) -> tuple[int, ...]:
        system = set(self.system_indices)
        return tuple(i for i in self.substrate.node_indices if i not in system)

    @property
    def node_labels(self):
        return self.substrate.node_labels

    @staticmethod
    def _validate_tau(tau: Any, tau_clamp: Any) -> tuple[int, int]:
        tau_i = as_integer("tau", tau, minimum=1)
        clamp_i = as_integer("tau_clamp", tau_clamp, minimum=0)
        if clamp_i > tau_i:
            raise ValueError(f"require 0 <= tau_clamp <= tau; got {clamp_i}, {tau_i}")
        return tau_i, clamp_i

    def triggered_tpm(self, *, tau: int, tau_clamp: int) -> TriggeredTPM:
        """The fixed-lag response distribution Pr(Sₜ | ∂S_{t−τ} = x).

        Parameters
        ----------
        tau : int
            The lag τ >= 1 at which the stimulus's effect is evaluated.
        tau_clamp : int
            The number of initial steps for which the sensory interface is held
            at the stimulus before being marginalized. Must satisfy
            ``0 <= tau_clamp <= tau``.

        Returns
        -------
        TriggeredTPM
            One system-state distribution per stimulus.

        Notes
        -----
        ``tau_clamp == tau`` is the procedure of the matching paper, which
        defines no other case. With ``tau_clamp < tau``, each system unit
        receives independent noise in place of its sensory input during the
        unclamped steps; see :func:`build_triggered_tpm`.
        """
        tau_i, clamp_i = self._validate_tau(tau, tau_clamp)
        return build_triggered_tpm(
            self.substrate,
            sensory_indices=self.sensory_indices,
            system_indices=self.system_indices,
            tau=tau_i,
            tau_clamp=clamp_i,
        )

    def triggered_states(self, *, tau: int, tau_clamp: int) -> dict:
        """Mapping ``{stimulus: response_state}`` over all stimuli.

        The response state is the most-probable (argmax) system state for each
        stimulus, the triggered state the Φ-structure computation consumes.
        When several states are equally probable up to
        ``config.numerics.precision``, the first in little-endian order is
        used; :meth:`TriggeredTPM.argmax_states` lists all of them.
        """
        ttpm = self.triggered_tpm(tau=tau, tau_clamp=tau_clamp)
        return {x: ttpm.argmax_state(x) for x in ttpm.stimuli}

    def triggered_state(
        self, stimulus: Any, *, tau: int, tau_clamp: int
    ) -> tuple[int, ...]:
        """The response state (argmax system state) for a single stimulus."""
        ttpm = self.triggered_tpm(tau=tau, tau_clamp=tau_clamp)
        return ttpm.argmax_state(tuple(stimulus))

    def perceptions(
        self,
        *,
        tau: int,
        tau_clamp: int,
        formalism: Any = None,
        scope: CESScope | None = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> dict[tuple[int, ...], Perception]:
        """The perceptual structure each stimulus triggers.

        For every stimulus x, the system's Φ-structure is unfolded in the
        state x triggers (:meth:`triggered_state`), with the sensory
        interface in state x and every other environment unit in state 0
        (those units have no connection into the system).

        Parameters
        ----------
        tau : int
            The lag τ >= 1 at which the stimulus's effect is evaluated.
        tau_clamp : int
            The number of initial steps for which the sensory interface is
            held at the stimulus; see :meth:`triggered_tpm`.
        formalism : str, mapping, or None, optional
            The formalism to unfold under, as for
            :meth:`pyphi.substrate.Substrate.ces`; the configured one when
            ``None``.
        scope : CESScope or None, optional
            Optional scope restricting mechanisms and purviews evaluated during
            each stimulus's CES unfolding.
        parallel : bool or None, optional
            Unfold stimuli in parallel when ``True``; ``None`` follows
            configuration.
        progress : bool or None, optional
            Show progress bar across stimuli; ``None`` follows configuration.

        Returns
        -------
        dict
            ``{stimulus: Perception}`` over all stimuli, in little-endian
            order.

        Notes
        -----
        One Φ-structure is unfolded per stimulus, of which there are as many
        as the sensory interface has states.
        """
        ttpm = self.triggered_tpm(tau=tau, tau_clamp=tau_clamp)
        items = [(stimulus, ttpm.argmax_state(stimulus)) for stimulus in ttpm.stimuli]
        worker = partial(
            _unfold_one_perception,
            substrate=self.substrate,
            sensory_indices=self.sensory_indices,
            system_indices=self.system_indices,
            triggered_tpm=ttpm,
            scope=scope,
        )
        unfolded = run_batch(
            worker,
            items,
            formalism=formalism,
            parallel=parallel,
            progress=progress,
            desc="Unfolding perceptions",
            chunksize=1,
        )
        return {p.stimulus: p for p in unfolded}

    def matching(
        self,
        world_distribution: Any,
        *,
        tau: int,
        tau_clamp: int,
        seed: int,
        n_trials: int,
        k: int,
        subsequence_max: bool = False,
        formalism: Any = None,
        scope: CESScope | None = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> MatchingResult:
        """Estimate matching M (Eq. 21) between the system and a world by
        seeded Monte Carlo sampling.

        Unfolds the perceptual structures (:meth:`perceptions`) and delegates
        to :meth:`MatchingAnalysis.matching`.
        """
        perceptions = self.perceptions(
            tau=tau,
            tau_clamp=tau_clamp,
            formalism=formalism,
            scope=scope,
            parallel=parallel,
            progress=progress,
        )
        return MatchingAnalysis(
            perceptions=perceptions,
            world_distribution=world_distribution,
        ).matching(
            seed=seed,
            n_trials=n_trials,
            k=k,
            subsequence_max=subsequence_max,
            parallel=parallel,
            progress=progress,
        )

    def exact_matching(
        self,
        world_distribution: Any,
        *,
        tau: int,
        tau_clamp: int,
        k: int,
        subsequence_max: bool = False,
        formalism: Any = None,
        scope: CESScope | None = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> ExactMatchingResult:
        """Matching M (Eq. 21) between the system and a world, without sampling.

        Unfolds the structure each stimulus triggers (:meth:`perceptions`)
        and computes the expected gap in perceptual differentiation between
        sequences of ``k`` stimuli drawn independently from
        ``world_distribution`` and from the uniform distribution over all
        stimuli.

        Parameters
        ----------
        world_distribution : Mapping[tuple[int, ...], float]
            The probability of each stimulus in the world.
        tau : int
            The lag τ >= 1 at which the stimulus's effect is evaluated.
        tau_clamp : int
            The number of initial steps for which the sensory interface is
            held at the stimulus; see :meth:`triggered_tpm`.
        k : int
            Length of each stimulus sequence.
        subsequence_max : bool, optional
            Whether to take the largest gap over window lengths from 2 to
            ``k`` instead of the gap of the full sequence.
        formalism : str, mapping, or None, optional
            The formalism to unfold under; the configured one when ``None``.
        scope : CESScope or None, optional
            Optional scope restricting mechanisms and purviews evaluated during
            each stimulus's CES unfolding.
        parallel : bool or None, optional
            Unfold stimuli in parallel when ``True``; ``None`` follows
            configuration.
        progress : bool or None, optional
            Show progress bar across stimuli; ``None`` follows configuration.

        Returns
        -------
        ExactMatchingResult
            The value and the two expectations it is the difference of.

        See Also
        --------
        pyphi.matching.MatchingAnalysis.exact_matching : The computation,
            given the perceptual structures.
        """
        return MatchingAnalysis(
            perceptions=self.perceptions(
                tau=tau,
                tau_clamp=tau_clamp,
                formalism=formalism,
                scope=scope,
                parallel=parallel,
                progress=progress,
            ),
            world_distribution=world_distribution,
        ).exact_matching(k=k, subsequence_max=subsequence_max)

    def _to_pandas(self) -> pd.DataFrame:
        """One row per substrate unit with its role (system, sensory, environment)."""
        system_set = set(self.system_indices)
        sensory_set = set(self.sensory_indices)
        sizes = self.substrate.factored_tpm.alphabet_sizes
        rows = []
        for idx in self.substrate.node_indices:
            role = (
                "system"
                if idx in system_set
                else ("sensory" if idx in sensory_set else "environment")
            )
            rows.append(
                {
                    "node": int(idx),
                    "label": str(self.node_labels[idx]),
                    "role": role,
                    "alphabet_size": int(sizes[idx]),
                }
            )
        return records_to_frame(rows, columns=["node", "label", "role", "alphabet_size"])

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        labels = self.node_labels
        sys_str = ", ".join(map(str, labels.indices2labels(self.system_indices)))
        sens_str = ", ".join(map(str, labels.indices2labels(self.sensory_indices)))
        rows = (
            Row("Substrate units", self.substrate.size),
            Row("System units", f"{sys_str} {self.system_indices}"),
            Row("Sensory interface", f"{sens_str} {self.sensory_indices}"),
            Row("Environment units", self.environment_indices),
        )
        return Description(
            title="PerceptualSystem",
            sections=(Section(rows=rows),),
            compact=(
                f"PerceptualSystem(system={self.system_indices}, "
                f"sensory={self.sensory_indices})"
            ),
        )
