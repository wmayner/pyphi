"""The AC_2019 actual-causation formalism object."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from typing import Any
from typing import ClassVar
from typing import TypedDict

from pyphi._units import Seen
from pyphi._units import unit_groups
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism.base import check_measure_compatible
from pyphi.measures.protocols import DistributionMeasure
from pyphi.protocols import MechanismPartitionScheme
from pyphi.protocols import RepertoireProvider

from . import compute


class _Algorithms(TypedDict):
    """Resolved callables shared by a request and its workers."""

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
    """Resolve AC measure/scheme config into callables, checking compatibility.

    Mirrors IIT's ``_resolve_system_measures``: an explicitly-passed name
    overrides config; otherwise the live ``config.formalism.actual_causation``
    is read so runtime overrides take effect. The chosen ``alpha_measure``
    name is checked against ``formalism.compatible_measures`` before
    resolution. Resolve both partition schemes here so every worker in a
    search uses the same callables, including user-registered schemes.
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
    """Actual Causation formalism (Albantakis et al. 2019, "What Caused What?").

    The registered AC analog of the IIT formalism objects. Selected when
    ``config.formalism.actual_causation.version == "AC_2019"``. Each method
    resolves the configured ``alpha_measure`` (checked against
    :attr:`compatible_measures`) and both partition schemes via
    :func:`_resolve_ac_measures`, then delegates to the algorithms in
    :mod:`.compute`.
    """

    name: ClassVar[str] = "AC_2019"
    compatible_measures: ClassVar[frozenset[str]] = frozenset({"PMI", "WPMI"})
    uses_system_phi_measure: ClassVar[bool] = False
    _resolved: _Algorithms | None = field(default=None, repr=False, compare=False)

    def _for_request(self) -> AC2019Formalism:
        """Bind one algorithm selection to a sweep over multiple transitions."""
        return replace(self, _resolved=self._algorithms())

    def _algorithms(self) -> _Algorithms:
        # The registered instance stays unbound so the next request sees
        # configuration changes, even if the previous sweep was interrupted.
        return (
            self._resolved if self._resolved is not None else _resolve_ac_measures(self)
        )

    def evaluate_account(
        self, transition: Any, direction: Any = Direction.BIDIRECTIONAL, **kwargs: Any
    ) -> Any:
        """Compute the account (bidirectional) or directed account of a transition.

        A bidirectional call returns an :class:`~pyphi.models.Account`;
        a directional call returns a :class:`~pyphi.models.DirectedAccount`.
        Mechanism and purview restrictions apply in each requested direction.
        """

        seen: Seen = {}
        mechanisms = unit_groups(
            transition._coerce_units, kwargs.get("mechanisms"), seen
        )
        purviews = unit_groups(transition._coerce_units, kwargs.get("purviews"), seen)
        allow_neg = kwargs.get("allow_neg", False)
        options = {k: kwargs[k] for k in ("parallel", "progress") if k in kwargs}
        return compute._account(
            transition,
            direction,
            mechanisms=mechanisms,
            purviews=purviews,
            allow_neg=allow_neg,
            algorithms=self._algorithms(),
            **options,
        )

    def evaluate_system(
        self, transition: Any, direction: Any = Direction.BIDIRECTIONAL, **kwargs: Any
    ) -> Any:
        """Compute the system irreducibility analysis (big-alpha) of a transition."""
        return compute._sia(
            transition,
            direction,
            algorithms=self._algorithms(),
            **kwargs,
        )

    def evaluate_mechanism(
        self,
        transition: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        **kwargs: Any,
    ) -> Any:
        """Compute the mechanism MIP over a purview."""
        return compute._find_mip(
            transition,
            direction,
            mechanism,
            purview,
            kwargs.get("allow_neg", False),
            **self._algorithms(),
        )

    def evaluate_causal_link(
        self, transition: Any, direction: Any, mechanism: Any, **kwargs: Any
    ) -> Any:
        """Compute the maximally-irreducible causal link for a mechanism."""
        return compute._find_causal_link(
            transition,
            direction,
            mechanism,
            kwargs.get("purviews"),
            kwargs.get("allow_neg", False),
            **self._algorithms(),
        )
