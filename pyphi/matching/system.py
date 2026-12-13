"""PerceptualSystem: a system embedded in an environment via a sensory interface."""

from __future__ import annotations

from dataclasses import KW_ONLY
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .matching import ExactMatchingResult
from .matching import MatchingAnalysis
from .perception import Perception
from .triggered_tpm import TriggeredTPM
from .triggered_tpm import _coerce_ordered_indices
from .triggered_tpm import _full_state
from .triggered_tpm import _validate_sensory_interface
from .triggered_tpm import _validate_sorted_indices
from .triggered_tpm import build_triggered_tpm

if TYPE_CHECKING:
    from pyphi.substrate import Substrate


@dataclass(frozen=True)
class PerceptualSystem:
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

    def __post_init__(self):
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
    def _validate_tau(tau, tau_clamp):
        if not isinstance(tau, int) or not isinstance(tau_clamp, int):
            raise ValueError("tau and tau_clamp must be integers")
        if tau < 1:
            raise ValueError(f"tau must be >= 1; got {tau}")
        if not 0 <= tau_clamp <= tau:
            raise ValueError(f"require 0 <= tau_clamp <= tau; got {tau_clamp}, {tau}")

    def triggered_tpm(self, *, tau, tau_clamp) -> TriggeredTPM:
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
        self._validate_tau(tau, tau_clamp)
        return build_triggered_tpm(
            self.substrate,
            sensory_indices=self.sensory_indices,
            system_indices=self.system_indices,
            tau=tau,
            tau_clamp=tau_clamp,
        )

    def triggered_states(self, *, tau, tau_clamp) -> dict:
        """Mapping ``{stimulus: response_state}`` over all stimuli.

        The response state is the most-probable (argmax) system state for each
        stimulus, the triggered state the Φ-structure computation consumes.
        When several states are equally probable up to
        ``config.numerics.precision``, the first in little-endian order is
        used; :meth:`TriggeredTPM.argmax_states` lists all of them.
        """
        ttpm = self.triggered_tpm(tau=tau, tau_clamp=tau_clamp)
        return {x: ttpm.argmax_state(x) for x in ttpm.stimuli}

    def triggered_state(self, stimulus, *, tau, tau_clamp) -> tuple[int, ...]:
        """The response state (argmax system state) for a single stimulus."""
        ttpm = self.triggered_tpm(tau=tau, tau_clamp=tau_clamp)
        return ttpm.argmax_state(tuple(stimulus))

    def perceptions(
        self, *, tau, tau_clamp, formalism=None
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
        n = len(self.substrate.node_indices)
        result = {}
        for stimulus in ttpm.stimuli:
            state = _full_state(
                self.sensory_indices,
                self.system_indices,
                stimulus,
                ttpm.argmax_state(stimulus),
                n,
            )
            ces = self.substrate.ces(
                state=state, subset=self.system_indices, formalism=formalism
            )
            result[stimulus] = Perception(ces=ces, triggered_tpm=ttpm, stimulus=stimulus)
        return result

    def exact_matching(
        self,
        world_distribution,
        *,
        tau,
        tau_clamp,
        k,
        subsequence_max=False,
        formalism=None,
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
                tau=tau, tau_clamp=tau_clamp, formalism=formalism
            ),
            world_distribution=world_distribution,
        ).exact_matching(k=k, subsequence_max=subsequence_max)
