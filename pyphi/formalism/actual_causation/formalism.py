"""The class that defines actual causation for the configuration."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING
from typing import ClassVar

from pyphi.direction import Direction

from . import compute

if TYPE_CHECKING:
    from pyphi.actual import Transition
    from pyphi.models import Account
    from pyphi.models import AcRepertoireIrreducibilityAnalysis
    from pyphi.models import AcSystemIrreducibilityAnalysis
    from pyphi.models import CausalLink


class AC2019Formalism:
    """Actual causation as defined by Albantakis et al. (2019).

    :mod:`pyphi.actual` uses it when ``config.formalism.actual_causation.version`` is
    ``"AC_2019"``, which is the only built-in version. To change part of the
    definition, subclass it and register an instance (see
    :class:`~pyphi.formalism.base.FormalismRegistry`).

    Notes
    -----
    ``config.formalism.actual_causation.alpha_measure`` can be ``"PMI"``, the
    definition in the paper, or ``"WPMI"``.
    """

    name: ClassVar[str] = "AC_2019"
    compatible_measures: ClassVar[frozenset[str]] = frozenset({"PMI", "WPMI"})

    def evaluate_account(
        self,
        transition: Transition,
        direction: Direction = Direction.BIDIRECTIONAL,
        *,
        mechanisms: Iterable[tuple[int, ...]] | None = None,
        purviews: Iterable[tuple[int, ...]] | None = None,
        allow_neg: bool = False,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Account:
        """Return the causal account of a transition.

        Parameters
        ----------
        transition : Transition
            The transition.
        direction : Direction
            ``Direction.CAUSE`` for the actual causes only, ``Direction.EFFECT`` for
            the actual effects only. By default, both.
        mechanisms : Iterable[tuple[int, ...]], optional
            The unit indices of each occurrence to consider. All of them by default.
        purviews : Iterable[tuple[int, ...]], optional
            The unit indices of each purview to consider. All of them by default.
        allow_neg, parallel, progress
            As in :func:`pyphi.actual.account`.

        Returns
        -------
        Account or DirectedAccount
            The irreducible causal links, in both directions or in one.
        """
        return compute._account(
            transition,
            direction,
            mechanisms=mechanisms,
            purviews=purviews,
            allow_neg=allow_neg,
            parallel=parallel,
            progress=progress,
        )

    def evaluate_system(
        self,
        transition: Transition,
        direction: Direction = Direction.BIDIRECTIONAL,
        *,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> AcSystemIrreducibilityAnalysis:
        """Return the irreducibility analysis of a transition, with its 𝒜.

        Parameters
        ----------
        transition : Transition
            The transition.
        direction : Direction
            ``Direction.CAUSE`` to consider the actual causes only,
            ``Direction.EFFECT`` for the actual effects only. By default, both.
        parallel, progress
            As in :func:`pyphi.actual.sia`.

        Returns
        -------
        AcSystemIrreducibilityAnalysis
            The analysis for the minimum information partition.
        """
        return compute._sia(transition, direction, parallel=parallel, progress=progress)

    def evaluate_mechanism(
        self,
        transition: Transition,
        direction: Direction,
        mechanism: tuple[int, ...],
        purview: tuple[int, ...],
        *,
        allow_neg: bool = False,
    ) -> AcRepertoireIrreducibilityAnalysis:
        """Return the irreducibility analysis of an occurrence over a purview.

        Parameters
        ----------
        transition : Transition
            The transition.
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The unit indices of the occurrence.
        purview : tuple[int, ...]
            The unit indices of the purview.
        allow_neg : bool, optional
            Whether α can be negative. By default it cannot.

        Returns
        -------
        AcRepertoireIrreducibilityAnalysis
            The analysis for the minimum information partition.
        """
        return compute._find_mip(transition, direction, mechanism, purview, allow_neg)

    def evaluate_causal_link(
        self,
        transition: Transition,
        direction: Direction,
        mechanism: tuple[int, ...],
        *,
        purviews: Iterable[tuple[int, ...]] | None = None,
        allow_neg: bool = False,
    ) -> CausalLink:
        """Return the actual cause or effect of an occurrence.

        Parameters
        ----------
        transition : Transition
            The transition.
        direction : Direction
            ``Direction.CAUSE`` for the actual cause, ``Direction.EFFECT`` for the
            actual effect.
        mechanism : tuple[int, ...]
            The unit indices of the occurrence.
        purviews : Iterable[tuple[int, ...]], optional
            The unit indices of each purview to consider. All of them by default.
        allow_neg : bool, optional
            Whether α can be negative. By default it cannot.

        Returns
        -------
        CausalLink
            The link to the purview with the largest α. It is false if there is no
            actual cause or effect.
        """
        return compute._find_causal_link(
            transition, direction, mechanism, purviews, allow_neg
        )
