"""Systems whose units are macro units.

:meth:`MacroSystem.from_micro` computes the cause and effect TPMs of the macro
units from the substrate of their micro units. The rest of the analysis is the
same as for a system of micro units.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from dataclasses import field
from functools import cached_property
from typing import Any

import numpy as np

from pyphi import exceptions
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.macro.tpm import _macro_tpms
from pyphi.macro.tpm import _normalize_history
from pyphi.macro.tpm import _validate_units
from pyphi.macro.units import MacroUnit
from pyphi.substrate import Substrate
from pyphi.system import System


def _require_marginalized_background() -> None:
    """Raise an error unless the configured treatment of the background is supported.

    The cause TPM of a system of macro units weights the states of the background before
    the update window by their probability given the observed state (Marshall et al.
    2026, Eq. 34). This corresponds to ``CAUSAL_MARGINALIZATION``. There is no
    counterpart that fixes the background at its current state.
    """
    from pyphi.conf import config as _config

    convention = _config.formalism.iit.background_conditioning
    if _config.formalism.iit.version == "IIT_3_0":
        raise ValueError(
            "the intrinsic-units macro framework is not defined for IIT_3_0: "
            "its construction marginalizes the cause-side background (Marshall "
            "et al. 2026, Eq. 34), and IIT 3.0 conditions the background on "
            "its current state"
        )
    if convention != "CAUSAL_MARGINALIZATION":
        raise ValueError(
            "the intrinsic-units macro construction marginalizes the cause-side "
            "background (Marshall et al. 2026, Eq. 34) and has no version for "
            f"background_conditioning={convention!r}; set "
            "config.formalism.iit.background_conditioning to "
            "'CAUSAL_MARGINALIZATION' to build macro systems or search grains"
        )


def _macro_state(units, history):
    state = []
    for unit in units:
        window = tuple(
            tuple(s[u] for u in unit.micro_constituents)
            for s in history[len(history) - unit.micro_grain :]
        )
        state.append(unit.state_from(window))
    return tuple(state)


def _micro_labels(substrate: Substrate, units) -> tuple[str, ...] | None:
    """Each unit's micro constituents' labels, joined; ``None`` when two
    units would share a label."""
    labels = tuple(
        "".join(substrate.unit_labels.coerce_to_labels(unit.micro_constituents))
        for unit in units
    )
    return labels if len(set(labels)) == len(labels) else None


@dataclass(frozen=True, eq=False)
class MacroSystem(System):
    """A candidate system whose units are macro units.

    Create one with :meth:`from_micro`. It has the methods of
    :class:`~pyphi.system.System`, such as ``sia()`` for φₛ and ``ces()`` for the
    cause-effect structure.

    Attributes
    ----------
    macro_units : tuple[MacroUnit, ...]
        The units of the system.
    micro_substrate : Substrate
        The substrate of the micro units.
    micro_history : tuple[tuple[int, ...], ...]
        The states of ``micro_substrate`` that give the macro units their current state,
        oldest first.
    macro_cause_marginal : FactoredTPM
        The same as :attr:`cause_marginal`.

    Notes
    -----
    The attributes that it shares with :class:`~pyphi.system.System` are about the macro
    units. ``substrate`` has one binary unit for each macro unit and the effect TPM of
    the macro units, and ``state`` is their current state. No unit is external, because
    the two TPMs already take the background of micro units into account.
    """

    macro_units: tuple[MacroUnit, ...] = ()
    micro_substrate: Substrate | None = None
    micro_history: tuple[tuple[int, ...], ...] = ()
    macro_cause_marginal: FactoredTPM | None = field(default=None, repr=False)

    def __post_init__(self, subset: Any) -> None:
        if self.micro_substrate is None or not self.macro_units:
            raise TypeError("MacroSystem must be constructed via MacroSystem.from_micro")
        super().__post_init__(subset)

    @classmethod
    def from_micro(
        cls,
        substrate: Substrate,
        macro_units,
        micro_history,
        unit_labels=None,
    ) -> MacroSystem:
        """Create a system of macro units from the substrate of their micro units.

        The TPMs of the macro units are computed as in Marshall et al. (2026), Eqs.
        26-42 (see :mod:`pyphi.macro.tpm`). The micro units that are not in any macro
        unit are the background.

        Parameters
        ----------
        substrate : Substrate
            The substrate of the micro units, all of which must be binary.
        macro_units : sequence of MacroUnit
            The units of the system. To include a micro unit, use
            :func:`~pyphi.macro.units.micro_unit`. No two units can have a micro
            constituent or an apportioned background unit in common (Eq. 19).
        micro_history : sequence
            The states of the whole substrate at successive updates, oldest first and
            ending with the current state. As many are needed as the largest
            :attr:`~pyphi.macro.units.MacroUnit.micro_grain` among the units. If that is
            1, the current state by itself is enough.
        unit_labels : sequence of str, optional
            Labels for the macro units. By default, each one gets the labels of its
            micro constituents, joined together, such as ``"AB"``. If two units would
            get the same label, the default labels of a new substrate are used instead.

        Returns
        -------
        MacroSystem
            The system, in the state that ``micro_history`` gives its units.

        Raises
        ------
        ValueError
            If the substrate is not binary, the units cannot form a system in it, or
            ``micro_history`` is too short. Also if the configuration sets IIT 3.0, or a
            ``background_conditioning`` other than ``"CAUSAL_MARGINALIZATION"``. Macro
            units are not defined for these.
        pyphi.exceptions.TransitionUnreachableError
            If a state in ``micro_history`` cannot follow the one before it.
        pyphi.exceptions.StateUnreachableError
            If no earlier state could have led to the first one used of
            ``micro_history``, or to the current state of the macro units.

        Examples
        --------
        Two units that are rarely 1 unless both were 1 before, and a macro unit that is
        1 when either of them is:

        >>> import numpy as np
        >>> import pyphi
        >>> from pyphi.macro import MacroSystem, MacroUnit, coarse_grain
        >>> tpm = np.array([[0.05, 0.05], [0.05, 0.06], [0.06, 0.05], [0.95, 0.95]])
        >>> substrate = pyphi.Substrate(tpm, unit_labels=["A", "B"])
        >>> either = MacroUnit((0, 1), update_grain=1, mapping=coarse_grain(2, [1, 2]))
        >>> system = MacroSystem.from_micro(substrate, [either], (0, 0))

        The macro unit has a higher φₛ than the system of the two micro units:

        >>> round(float(system.sia().phi), 3)
        0.148
        >>> round(float(pyphi.System(substrate, (0, 0)).sia().phi), 3)
        0.005
        """
        _require_marginalized_background()
        macro_units = tuple(macro_units)
        _validate_units(substrate, macro_units)
        history = _normalize_history(macro_units, substrate, micro_history)
        cause_marginal, effect_marginal = _macro_tpms(substrate, macro_units, history)
        if unit_labels is None:
            unit_labels = _micro_labels(substrate, macro_units)
        # A macro unit depends on another only where either TPM varies with
        # it; declaring every edge would hide a system that is not strongly
        # connected, which the micro analysis reports as reducible.
        cm = np.maximum(effect_marginal.infer_cm(), cause_marginal.infer_cm())
        macro_substrate = Substrate.from_factored(
            effect_marginal, cm=cm, unit_labels=unit_labels
        )
        return cls(
            substrate=macro_substrate,
            state=_macro_state(macro_units, history),
            macro_units=macro_units,
            micro_substrate=substrate,
            micro_history=history,
            macro_cause_marginal=cause_marginal,
        )

    def _validate_state_reachable(self) -> None:
        """Raise if no prior macro state can produce the current macro state.

        The check runs on the cause TPM, which weights the pre-window
        background by its posterior (Marshall et al. 2026, Eq. 34). The effect
        TPM that backs the synthetic substrate holds the background at its
        current state (Eq. 33), which would make some reachable states look
        unreachable. Uses Boolean variable elimination so small positive factor
        entries never underflow into a false reachability error.
        """
        from pyphi import validate

        if not validate._state_in_image(self.cause_marginal, self.state):
            raise exceptions.StateUnreachableForwardsError(self.state)

    @property
    # A macro system's cause TPM is one FactoredTPM, not ``CauseMarginals``.
    def cause_marginal(self) -> FactoredTPM:  # pyright: ignore[reportIncompatibleMethodOverride]
        """The cause TPM of the macro units.

        It differs from the effect TPM in how it treats the background. The states of
        the background before the update window are weighted by their probability given
        the observed state (Marshall et al. 2026, Eq. 34), while the effect TPM fixes
        the background at its current state (Eq. 33).
        """
        assert self.macro_cause_marginal is not None
        return self.macro_cause_marginal

    @property
    def proper_cause_marginal(self) -> FactoredTPM:
        """The same as :attr:`cause_marginal`, because no unit is external."""
        return self.cause_marginal

    @cached_property
    def _effective_cm(self) -> Any:
        """Macro systems infer ``cm`` from both cause and effect marginals."""
        return self.cm

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MacroSystem):
            # A plain System over the macro substrate is a different analysis
            # (the macro construction overrides the cause TPM), so it is never
            # equal. Returning NotImplemented here would fall back to
            # System.__eq__, which compares only the shared fields and reports
            # equality with a different hash and a different phi. Python tries
            # the subclass's __eq__ first in both comparison directions, so
            # answering False here keeps the comparison symmetric.
            if isinstance(other, System):
                return False
            return NotImplemented
        return (
            self.micro_substrate == other.micro_substrate
            and self.macro_units == other.macro_units
            and self.micro_history == other.micro_history
            and self.partition == other.partition
        )

    def __hash__(self) -> int:
        cached = self.__dict__.get("_hash")
        if cached is None:
            cached = hash(
                (
                    self.micro_substrate,
                    self.macro_units,
                    self.micro_history,
                    self.partition,
                )
            )
            object.__setattr__(self, "_hash", cached)
        return cached

    @cached_property
    def _fingerprint(self) -> bytes:
        """blake2b-256 digest of the macro system's kernel inputs.

        The inherited :attr:`System._fingerprint` is unsound for a macro
        system: it hashes only the (effect-marginal) macro substrate and would
        conflate two groupings that share an effect marginal but differ in their
        cause marginal. This digests both derived marginals the kernel reads —
        the effect-side macro substrate and the overridden cause marginal
        (:attr:`macro_cause_marginal`) — plus the state, indices, and partition,
        so equal fingerprint implies identical repertoires.
        """
        assert self.macro_cause_marginal is not None
        ccm = self.macro_cause_marginal
        h = hashlib.blake2b(digest_size=32)
        h.update(self.substrate._fingerprint)
        h.update(repr(ccm.alphabet_sizes).encode())
        for i in range(ccm.n_units):
            h.update((ccm.factor(i) + 0.0).tobytes())
        h.update(repr(tuple(self.state)).encode())
        h.update(repr(tuple(self.unit_indices)).encode())
        h.update(repr(tuple(self.external_indices)).encode())
        h.update(repr(tuple(sorted(self.partition.indices))).encode())
        h.update(repr(sorted(self.partition.removed_edges())).encode())
        return h.digest()
