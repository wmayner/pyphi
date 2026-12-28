"""The class that defines actual causation for the configuration."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import TypedDict

from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism.base import check_measure_compatible
from pyphi.measures.protocols import DistributionMeasure
from pyphi.protocols import MechanismPartitionScheme
from pyphi.protocols import RepertoireProvider

from . import compute

if TYPE_CHECKING:
    from pyphi.actual import Transition
    from pyphi.models import Account
    from pyphi.models import AcRepertoireIrreducibilityAnalysis
    from pyphi.models import AcSystemIrreducibilityAnalysis
    from pyphi.models import CausalLink


class _Algorithms(TypedDict):
    """The measure and partition rules used throughout one analysis."""

    alpha_measure: DistributionMeasure
    mechanism_partition_scheme: MechanismPartitionScheme
    partitioned_repertoire_scheme: Callable[[RepertoireProvider, Direction, Any], Any]


def _resolve_ac_measures(
    formalism: Any,
    *,
    alpha_measure_name: str | None = None,
    partitioned_repertoire_scheme_name: str | None = None,
    mechanism_partition_scheme_name: str | None = None,
) -> _Algorithms:
    """Return the measure and partition rules for an analysis, as functions.

    Each is taken from the configuration unless its name is given. They are looked up
    once, and the functions themselves are passed to parallel workers. Raises
    ``MeasureNotCompatibleError`` if the formalism does not accept the measure.
    """
    from pyphi.measures.distribution import resolve_actual_causation_measure

    ac = config.formalism.actual_causation
    alpha_name = (
        alpha_measure_name if alpha_measure_name is not None else ac.alpha_measure
    )
    check_measure_compatible(
        formalism,
        alpha_name,
        fix="Fix: set pyphi.config['actual_causation.alpha_measure'] to one of those.",
    )

    pr_name = (
        partitioned_repertoire_scheme_name
        if partitioned_repertoire_scheme_name is not None
        else ac.partitioned_repertoire_scheme
    )
    mp_name = (
        mechanism_partition_scheme_name
        if mechanism_partition_scheme_name is not None
        else ac.mechanism_partition_scheme
    )
    return {
        "mechanism_partition_scheme": compute.partition_types[mp_name],
        "alpha_measure": resolve_actual_causation_measure(alpha_name),
        "partitioned_repertoire_scheme": compute.partitioned_repertoire_schemes[pr_name],
    }


@dataclass(frozen=True)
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
    uses_system_phi_measure: ClassVar[bool] = False
    _resolved: _Algorithms | None = field(default=None, repr=False, compare=False)

    def _for_request(self) -> AC2019Formalism:
        """Return a copy that keeps the current settings for a series of transitions."""
        return replace(self, _resolved=self._algorithms())

    def _algorithms(self) -> _Algorithms:
        # The registered instance stays unbound so the next request sees
        # configuration changes, even if the previous sweep was interrupted.
        return (
            self._resolved if self._resolved is not None else _resolve_ac_measures(self)
        )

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
            algorithms=self._algorithms(),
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
        return compute._sia(
            transition,
            direction,
            algorithms=self._algorithms(),
            parallel=parallel,
            progress=progress,
        )

    def evaluate_mechanism(
        self,
        transition: Transition,
        direction: Direction,
        mechanism: tuple[int, ...],
        purview: tuple[int, ...],
        *,
        allow_neg: bool = False,
    ) -> AcRepertoireIrreducibilityAnalysis | None:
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
        return compute._find_mip(
            transition,
            direction,
            mechanism,
            purview,
            allow_neg,
            **self._algorithms(),
        )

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
            transition,
            direction,
            mechanism,
            purviews,
            allow_neg,
            **self._algorithms(),
        )
