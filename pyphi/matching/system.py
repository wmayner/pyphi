"""A system that receives stimuli from its environment through a sensory interface."""

from __future__ import annotations

from dataclasses import KW_ONLY
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from typing import Any

from pyphi._workflow import run_batch
from pyphi.conf import config
from pyphi.core.tpm._support import has_predecessor
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.exceptions import StateUnreachableForwardsError
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.serializable import Serializable

from .matching import ExactMatchingResult
from .matching import MatchingAnalysis
from .matching import MatchingResult
from .perception import Perception
from .triggered_tpm import TriggeredTPM
from .triggered_tpm import _full_state
from .triggered_tpm import _interface_indices
from .triggered_tpm import _validate_sensory_interface
from .triggered_tpm import build_triggered_tpm

if TYPE_CHECKING:
    import pandas as pd

    from pyphi.scope import CESScope
    from pyphi.substrate import Substrate
    from pyphi.system import System


def _check_response_has_causes(system: System, sensory_indices: tuple[int, ...]) -> None:
    """Check that some previous state can have led to the response to a stimulus.

    The sensory units are held at the stimulus, so it doesn't matter by itself whether
    they could take that state without being held. It does if the background's past is
    inferred from the current state of the substrate, as in IIT 4.0.

    Raises
    ------
    StateUnreachableForwardsError
        If no previous state can.
    """
    state = system.state
    stimulus = tuple(state[i] for i in sensory_indices)
    response = system.proper_state
    if system._resolved_background_conditioning() == "CONDITION_CURRENT_STATE":
        if not has_predecessor(system.proper_effect_marginal, response):
            raise StateUnreachableForwardsError(
                state,
                f"The response {response} to stimulus {stimulus} cannot occur while the "
                "sensory units are held at the stimulus, which the configuration "
                "assumes for the causes. Hold them until the response, with tau_clamp "
                "equal to tau.",
            )
        return
    tpm = system.substrate.factored_tpm
    if has_predecessor(tpm, state):
        return
    # Name the units that are never in their state. If each of them can be, but not
    # all of them at once, name them all.
    outside = system.external_indices
    never = [i for i in outside if not tpm.compact_factor(i)[..., state[i]].any()]
    named = never or outside
    message = (
        f"No previous state of the substrate leads to stimulus {stimulus} and its "
        f"response {response}, because of the transition probabilities of "
        f"{', '.join(system.unit_labels.coerce_to_labels(named))}: they never give the "
        f"state {tuple(state[i] for i in named)}"
        f"{'' if never else ' together with this response'}. "
    )
    if not set(named) <= set(sensory_indices):
        message += (
            "Units that belong neither to the system nor to the sensory interface "
            "are put in state 0. "
        )
    message += (
        "These probabilities matter although the stimulus is imposed, because the "
        "causes of the response are inferred from the current state of all units. "
        "Let each of these units take every state with a positive probability."
    )
    raise StateUnreachableForwardsError(state, message)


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
        len(substrate.unit_indices),
    )
    # The stimulus is imposed, so the usual check of the state doesn't apply.
    with config.override(validate_system_states=False):
        system = System.from_indices(substrate, state, subset=system_indices)
    _check_response_has_causes(system, sensory_indices)
    ces = system.ces(scope=scope)
    return Perception(ces=ces, triggered_tpm=triggered_tpm, stimulus=stimulus)


@dataclass(frozen=True, repr=False)
class PerceptualSystem(Displayable, ToPandasMixin, Serializable):
    """A system and the sensory interface through which its environment affects it.

    This is the starting point for an analysis of perception or matching. The
    *system* S is a set of units of a substrate, and every other unit is its
    environment. The *sensory interface* ∂S is the part of the environment that
    affects the system within one update (Mayner, Juel & Tononi 2024, Section
    2.1). A *stimulus* is a state of the sensory interface.

    Parameters
    ----------
    substrate : Substrate
        The substrate, which contains both the system and its environment. Units
        can have any number of states.
    system_indices : tuple of int or str
        The units of the system, as indices or labels, in substrate order.
    sensory_indices : tuple of int or str
        The units of the sensory interface, as indices or labels, in substrate
        order. They must include every unit outside the system that has a
        connection into it. A stimulus is a tuple with the state of each of these
        units, in this order.

    Raises
    ------
    ValueError
        If either set of units is empty or out of order, if they overlap, or if
        a unit outside both of them has a connection into the system. The
        connections are those that the TPM implies.

    Notes
    -----
    The methods take two durations, counted in updates of the substrate. ``tau``
    is the delay τ between a stimulus and the response to it. ``tau_clamp`` is how
    long the sensory interface is held at the stimulus. In the paper it is held
    for the whole delay, so set both to the same number. The paper advises
    choosing the τ at which the stimulus is most effective (Section 2.3.1).

    Whether the system is a complex is not checked. The paper identifies meaning
    and experience with the cause-effect structure of a complex only.

    Examples
    --------
    Units A and B each receive input from their own sensory unit, X or Y, and
    excite each other. The stimuli are the four states of X and Y:

    >>> import numpy as np
    >>> from pyphi.matching import PerceptualSystem, exact_matching
    >>> from pyphi.substrate_generator import build_substrate
    >>> weights = np.zeros((4, 4))
    >>> weights[0, 2] = weights[1, 3] = 1  # X to A, and Y to B
    >>> weights[2, 3] = weights[3, 2] = 1  # A to B, and B to A
    >>> substrate = build_substrate(
    ...     "sigmoid", weights, determinism=1, unit_labels=["X", "Y", "A", "B"]
    ... )
    >>> system = PerceptualSystem(
    ...     substrate, system_indices=["A", "B"], sensory_indices=["X", "Y"]
    ... )
    >>> perceptions = system.perceptions(tau=2, tau_clamp=2)
    >>> {x: round(p.richness, 2) for x, p in perceptions.items()}
    {(0, 0): 0.67, (1, 0): 0.34, (0, 1): 0.34, (1, 1): 0.67}

    The system matches a world in which X and Y are always in the same state, and
    not one in which they are always in different states:

    >>> same = {(0, 0): 0.5, (1, 1): 0.5}
    >>> different = {(1, 0): 0.5, (0, 1): 0.5}
    >>> round(exact_matching(perceptions, same, k=4).value, 2)
    0.17
    >>> round(exact_matching(perceptions, different, k=4).value, 2)
    -0.46
    """

    substrate: Substrate
    _: KW_ONLY
    system_indices: tuple[int, ...]
    sensory_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        sensory, system = _interface_indices(
            self.substrate.unit_labels, self.sensory_indices, self.system_indices
        )
        object.__setattr__(self, "system_indices", system)
        object.__setattr__(self, "sensory_indices", sensory)
        _validate_sensory_interface(
            self.substrate, self.sensory_indices, self.system_indices
        )

    @property
    def environment_indices(self) -> tuple[int, ...]:
        """The units outside the system, including those of the sensory interface."""
        system = set(self.system_indices)
        return tuple(i for i in self.substrate.unit_indices if i not in system)

    @property
    def unit_labels(self):
        """The labels of the substrate's units."""
        return self.substrate.unit_labels

    def triggered_tpm(self, *, tau: int, tau_clamp: int) -> TriggeredTPM:
        """The probability of each response of the system to each stimulus.

        Parameters
        ----------
        tau : int
            The delay τ between the stimulus and the response, in updates. At least 1.
        tau_clamp : int
            For how many updates the sensory interface is held at the stimulus,
            counted from its onset and at most ``tau``. In the paper it is held for
            the whole delay (``tau_clamp`` equal to ``tau``).

        Returns
        -------
        TriggeredTPM
            Pr(Sₜ = s | ∂S_{t−τ} = x) for every system state s and stimulus x.

        Notes
        -----
        If ``tau_clamp`` is less than ``tau``, each system unit receives independent
        noise in place of its sensory input for the remaining updates; see
        :func:`~pyphi.matching.build_triggered_tpm`.
        """
        return build_triggered_tpm(
            self.substrate,
            sensory_indices=self.sensory_indices,
            system_indices=self.system_indices,
            tau=tau,
            tau_clamp=tau_clamp,
        )

    def triggered_states(self, *, tau: int, tau_clamp: int) -> dict:
        """The most probable response of the system to each stimulus.

        :meth:`perceptions` unfolds the system's cause-effect structure in these
        states.

        Parameters
        ----------
        tau : int
            The delay between the stimulus and the response, in updates.
        tau_clamp : int
            For how many updates the stimulus is held; see :meth:`triggered_tpm`.

        Returns
        -------
        dict[tuple[int, ...], tuple[int, ...]]
            The system state for each stimulus. If several states are equally
            probable, up to ``config.numerics.precision``, it is the first in
            little-endian order; :meth:`.TriggeredTPM.argmax_states` lists all of
            them.
        """
        ttpm = self.triggered_tpm(tau=tau, tau_clamp=tau_clamp)
        return {x: ttpm.argmax_state(x) for x in ttpm.stimuli}

    def triggered_state(
        self, stimulus: Any, *, tau: int, tau_clamp: int
    ) -> tuple[int, ...]:
        """The most probable response of the system to one stimulus.

        Parameters
        ----------
        stimulus : tuple[int, ...]
            The state of each unit of the sensory interface.
        tau : int
            The delay between the stimulus and the response, in updates.
        tau_clamp : int
            For how many updates the stimulus is held; see :meth:`triggered_tpm`.

        Returns
        -------
        tuple[int, ...]
            The system state, chosen as in :meth:`triggered_states`.
        """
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
        """The perception that each stimulus triggers in the system.

        For each stimulus, the system's cause-effect structure is unfolded in the
        system's most probable response, with the sensory interface in the state of
        the stimulus. To compare several worlds, compute the perceptions once and pass
        them to :func:`exact_matching` for each world.

        Parameters
        ----------
        tau : int
            The delay between the stimulus and the response, in updates.
        tau_clamp : int
            For how many updates the stimulus is held; see :meth:`triggered_tpm`.
        formalism : str or Mapping, optional
            The version of IIT to unfold the structures under, as for
            :meth:`pyphi.substrate.Substrate.ces`. By default the active
            configuration is used.
        scope : CESScope, optional
            Restricts which mechanisms and purviews are evaluated. By default all of
            them are.
        parallel : bool, optional
            Whether to unfold the structures in parallel. By default the
            configuration decides.
        progress : bool, optional
            Whether to show a progress bar. By default the configuration decides.

        Returns
        -------
        dict[tuple[int, ...], Perception]
            One perception for each stimulus, in little-endian order.

        Raises
        ------
        ~pyphi.exceptions.StateUnreachableError
            If no previous state of the substrate leads to a stimulus and its response,
            because of the transition probabilities of the units outside the system.

        Notes
        -----
        One structure is unfolded for every state of the sensory interface, so the
        cost doubles with each additional binary sensory unit.

        The structures are unfolded as for any system. In IIT 4.0, the previous state
        of the units outside the system is inferred from the current state of the
        substrate (Albantakis et al. 2023, Eq. 4). So the transition probabilities of
        the sensory units affect the system's causes, although a clamped unit does not
        follow them. The same is true for the units that belong neither to the system
        nor to the interface, which are put in state 0. Neither matters with
        ``background_conditioning="CONDITION_CURRENT_STATE"``, which holds all of them
        in their current state, or under IIT 3.0.

        The paper defines perceptual richness P(x, y) for a stimulus x and the
        response y that occurred (Eq. 13). Taking the most probable response for y is
        a choice made here. If several responses are equally probable, it is the first
        in little-endian order, and the card of the perception shows how many others
        there are.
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
        """Matching M between the system and a world, estimated from random sequences.

        This computes the perceptions and passes them to
        :func:`pyphi.matching.matching`, which explains the estimate.
        :meth:`exact_matching` gives M without sampling error.

        Parameters
        ----------
        world_distribution : Mapping[tuple[int, ...], float]
            The probability of each stimulus in the world.
        tau : int
            The delay between the stimulus and the response, in updates.
        tau_clamp : int
            For how many updates the stimulus is held; see :meth:`triggered_tpm`.
        seed : int
            The seed of the random number generator.
        n_trials : int
            The number of pairs of sequences to draw.
        k : int
            The number of stimuli in each sequence.
        subsequence_max : bool, optional
            Whether to take the largest estimate over windows of 2 to ``k``
            consecutive stimuli. By default whole sequences are used.
        formalism, scope
            As in :meth:`perceptions`.
        parallel : bool, optional
            Whether to compute in parallel. By default the configuration decides.
        progress : bool, optional
            Whether to show progress bars. By default the configuration decides.

        Returns
        -------
        MatchingResult
            The estimate, its standard error and the values for each trial.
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
        """Matching M between the system and a world, as an exact expected value.

        This computes the perceptions and passes them to
        :func:`pyphi.matching.exact_matching`, which explains M. To compare several
        worlds, call :meth:`perceptions` once and that function for each world.

        Parameters
        ----------
        world_distribution : Mapping[tuple[int, ...], float]
            The probability of each stimulus in the world.
        tau : int
            The delay between the stimulus and the response, in updates.
        tau_clamp : int
            For how many updates the stimulus is held; see :meth:`triggered_tpm`.
        k : int
            The number of stimuli in a sequence.
        subsequence_max : bool, optional
            Whether to take the largest value over windows of 2 to ``k`` consecutive
            stimuli. By default the whole sequence is used.
        formalism, scope, parallel, progress
            As in :meth:`perceptions`.

        Returns
        -------
        ExactMatchingResult
            M and the two expected values it is the difference of.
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
        for idx in self.substrate.unit_indices:
            role = (
                "system"
                if idx in system_set
                else ("sensory" if idx in sensory_set else "environment")
            )
            rows.append(
                {
                    "unit": int(idx),
                    "label": str(self.unit_labels[idx]),
                    "role": role,
                    "alphabet_size": int(sizes[idx]),
                }
            )
        return records_to_frame(rows, columns=["unit", "label", "role", "alphabet_size"])

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        label = self.unit_labels.label_string
        system = label(self.system_indices)
        sensory = label(self.sensory_indices)
        rows = (
            Row("Substrate units", self.substrate.size),
            Row("System units", system),
            Row("Sensory interface", sensory),
            Row("Environment units", label(self.environment_indices)),
        )
        return Description(
            title="PerceptualSystem",
            sections=(Section(rows=rows),),
            compact=f"PerceptualSystem(system={system}, sensory={sensory})",
        )
