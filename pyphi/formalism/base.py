# pyright: strict
"""The interface of a version of IIT, and the registries of the available versions.

A *formalism* is an object that computes φ, φₛ and cause-effect structures as one
version of IIT defines them. :data:`FORMALISM_REGISTRY` holds those that
``config.formalism.iit.version`` can select, and
:data:`ACTUAL_CAUSATION_FORMALISM_REGISTRY` those that
``config.formalism.actual_causation.version`` can select.

You need this module only to add a version; see :class:`FormalismRegistry`. To
choose one of the published versions, see :doc:`/howto/earlier-versions`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import Protocol
from typing import runtime_checkable

from pyphi.registry import InstanceRegistry

if TYPE_CHECKING:
    pass

__all__ = [
    "ACTUAL_CAUSATION_FORMALISM_REGISTRY",
    "FORMALISM_REGISTRY",
    "ActualCausationFormalism",
    "ActualCausationFormalismRegistry",
    "ApproximateFormalism",
    "ErrorInfo",
    "ExactFormalism",
    "FormalismRegistry",
    "MeasureNotCompatibleError",
    "PhiFormalism",
    "check_background_conditioning_compatible",
    "check_measure_compatible",
    "check_mechanism_partition_scheme_compatible",
    "check_sia_tie_strategy_compatible",
    "check_specification_measure_compatible",
]


@runtime_checkable
class PhiFormalism(Protocol):
    """What an object must provide to serve as a version of IIT.

    To write your own, subclass one of the built-in versions, which also provide
    what PyPhi uses internally. :class:`FormalismRegistry` has an example.

    Attributes
    ----------
    name : str
        The name that selects the version in ``config.formalism.iit.version``.
    compatible_measures : frozenset[str]
        The names of the measures that the version can use.
    uses_system_phi_measure : bool
        Whether the version reads ``config.formalism.iit.system_phi_measure``. IIT
        3.0 does not: its Φ is a distance between cause-effect structures.
    compatible_system_partition_schemes : frozenset[str] or None
        The names that ``config.formalism.iit.system_partition_scheme`` can have.
        None allows any.
    compatible_mechanism_partition_schemes : frozenset[str] or None
        The names that ``config.formalism.iit.mechanism_partition_scheme`` can
        have. None allows any.

    Notes
    -----
    A version can declare more attributes that limit the configuration. If one is
    missing or None, the option can have any value:

    - ``compatible_mechanism_measures`` and ``compatible_system_measures`` limit
      ``mechanism_phi_measure`` and ``system_phi_measure`` further than
      ``compatible_measures`` does;
    - ``compatible_specification_measures`` limits ``specification_measure``;
    - ``compatible_ces_measures`` limits ``ces_measure``;
    - ``compatible_sia_tie_strategies`` limits ``sia_tie_resolution``;
    - ``compatible_background_conditioning`` limits ``background_conditioning``.

    ``applies_intrinsic_information_requirement`` says whether φₛ is subject to the
    intrinsic-information requirement (Mayner et al. 2026, Eq. 23). It is False if
    missing. The system measure must have an attribute of the same name with the
    same value.
    """

    name: ClassVar[str]
    compatible_measures: ClassVar[frozenset[str]]
    uses_system_phi_measure: ClassVar[bool]
    compatible_system_partition_schemes: ClassVar[frozenset[str] | None]
    compatible_mechanism_partition_schemes: ClassVar[frozenset[str] | None]

    def evaluate_mechanism(
        self, system: Any, direction: Any, mechanism: Any, purview: Any, **kwargs: Any
    ) -> Any:
        """Return the irreducibility analysis of a mechanism over a purview.

        Parameters
        ----------
        system : System
            The system.
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The unit indices of the mechanism.
        purview : tuple[int, ...]
            The unit indices of the purview.
        **kwargs
            Further options, such as ``partitions``.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The analysis for the minimum partition.
        """
        ...

    def evaluate_mechanism_partition(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        partition: Any,
        **kwargs: Any,
    ) -> Any:
        """Return the irreducibility analysis of a mechanism for one partition.

        Parameters
        ----------
        system : System
            The system.
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The unit indices of the mechanism.
        purview : tuple[int, ...]
            The unit indices of the purview.
        partition : JointPartition
            The partition of the mechanism and the purview.
        **kwargs
            Further options, such as ``repertoire``.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The analysis for this partition.
        """
        ...

    def evaluate_system(self, system: Any, **kwargs: Any) -> Any:
        """Return the irreducibility analysis of a system.

        Parameters
        ----------
        system : System
            The system.
        **kwargs
            Further options, such as ``partitions``.

        Returns
        -------
        SystemIrreducibilityAnalysis
            The analysis for the minimum partition.
        """
        ...

    def build_ces(self, system: Any, **kwargs: Any) -> Any:
        """Return the cause-effect structure of a system.

        Parameters
        ----------
        system : System
            The system.
        **kwargs
            Further options, such as ``sia``.

        Returns
        -------
        CauseEffectStructure
            The cause-effect structure. The class for IIT 3.0 returns only the
            distinctions.
        """
        ...


class MeasureNotCompatibleError(Exception):
    """Raised when a measure is not one that the version of IIT in use can have.

    With another measure, the result would not be the φ that this version defines.
    Each version lists the names of its measures in ``compatible_measures``.
    """


def check_measure_compatible(
    formalism: PhiFormalism, measure: str, *, fix: str | None = None
) -> None:
    """Raise an error if a version of IIT cannot use a measure.

    Parameters
    ----------
    formalism : PhiFormalism
        The version of IIT.
    measure : str
        The name of the measure.
    fix : str, optional
        Advice for the error message, in place of how to select another version.

    Raises
    ------
    MeasureNotCompatibleError
        If ``measure`` is not in ``formalism.compatible_measures``.
    """
    if measure not in formalism.compatible_measures:
        if fix is None:
            fix = (
                "Fix: use one of those, or select a version of IIT that defines "
                f"{measure!r} with its preset (for example "
                "pyphi.config.override(**pyphi.iit3)) or the formalism= argument "
                "of pyphi.analyze, which set the version and its measures together."
            )
        raise MeasureNotCompatibleError(
            f"Measure {measure!r} is not compatible with "
            f"formalism {formalism.name!r}. Compatible measures for "
            f"this formalism: {sorted(formalism.compatible_measures)}. {fix}"
        )


def check_sia_tie_strategy_compatible(formalism: PhiFormalism, strategy: Any) -> None:
    """Raise an error if a version of IIT cannot choose a minimum partition this way.

    This matters for IIT 3.0, whose system analyses lack some of the values that
    the tie-resolution options compare.

    Parameters
    ----------
    formalism : PhiFormalism
        The version of IIT.
    strategy : str or list[str]
        A value for ``config.formalism.iit.sia_tie_resolution``.

    Raises
    ------
    ConfigurationError
        If one of the names is not in ``formalism.compatible_sia_tie_strategies``.
    """
    compatible = getattr(formalism, "compatible_sia_tie_strategies", None)
    if compatible is None:
        return
    components = (strategy,) if isinstance(strategy, str) else tuple(strategy)
    for component in components:
        if component not in compatible:
            from pyphi.conf import ConfigurationError

            raise ConfigurationError(
                f"formalism.iit.sia_tie_resolution component {component!r} is "
                f"not compatible with formalism {formalism.name!r}. Compatible "
                f"SIA tie strategies for this formalism: {sorted(compatible)}. "
                f"Fix: set formalism.iit.sia_tie_resolution to use only those "
                f"(the shipped preset uses ['PHI', 'PARTITION_LEX']), or "
                f"change formalism.iit.version."
            )


def _validate_config_enabled() -> bool:
    """Whether ``config.infrastructure.validate_config`` is on."""
    from pyphi.conf import config

    return bool(config.infrastructure.validate_config)


def check_specification_measure_compatible(
    formalism: PhiFormalism, measure: str
) -> None:
    """Raise an error if a version of IIT cannot use a measure to find specified states.

    Nothing is checked if ``config.infrastructure.validate_config`` is False.

    Parameters
    ----------
    formalism : PhiFormalism
        The version of IIT.
    measure : str
        A value for ``config.formalism.iit.specification_measure``.

    Raises
    ------
    MeasureNotCompatibleError
        If ``measure`` is not in ``formalism.compatible_specification_measures``.
    """
    compatible = getattr(formalism, "compatible_specification_measures", None)
    if compatible is None:
        return
    if not _validate_config_enabled():
        return
    if measure not in compatible:
        raise MeasureNotCompatibleError(
            f"Specification measure {measure!r} is not compatible with "
            f"formalism {formalism.name!r}. Compatible specification "
            f"measures for this formalism: {sorted(compatible)}. Fix: set "
            f"config.formalism.iit.specification_measure to one of those, "
            f"or change config.formalism.iit.version."
        )


def check_background_conditioning_compatible(
    formalism: PhiFormalism, value: str
) -> None:
    """Raise an error if a version of IIT cannot treat background units this way.

    Nothing is checked if ``config.infrastructure.validate_config`` is False.

    Parameters
    ----------
    formalism : PhiFormalism
        The version of IIT.
    value : str
        A value for ``config.formalism.iit.background_conditioning``.

    Raises
    ------
    ConfigurationError
        If ``value`` is not in ``formalism.compatible_background_conditioning``.
    """
    compatible = getattr(formalism, "compatible_background_conditioning", None)
    if compatible is None:
        return
    if not _validate_config_enabled():
        return
    if value not in compatible:
        from pyphi.conf import ConfigurationError

        raise ConfigurationError(
            f"background_conditioning {value!r} is not compatible with "
            f"formalism {formalism.name!r}. Compatible conventions for this "
            f"formalism: {sorted(compatible)}. Fix: set "
            f"formalism.iit.background_conditioning to one of those (the "
            f"shipped IIT 3.0 preset uses 'CONDITION_CURRENT_STATE'), or "
            f"change formalism.iit.version."
        )


def check_mechanism_partition_scheme_compatible(
    formalism: PhiFormalism, scheme: str
) -> None:
    """Raise an error if a version of IIT cannot use a set of mechanism partitions.

    Nothing is checked if ``config.infrastructure.validate_config`` is False.

    Parameters
    ----------
    formalism : PhiFormalism
        The version of IIT.
    scheme : str
        A value for ``config.formalism.iit.mechanism_partition_scheme``.

    Raises
    ------
    ConfigurationError
        If ``scheme`` is not in
        ``formalism.compatible_mechanism_partition_schemes``.
    """
    compatible = getattr(formalism, "compatible_mechanism_partition_schemes", None)
    if compatible is None:
        return
    if not _validate_config_enabled():
        return
    if scheme not in compatible:
        from pyphi.conf import ConfigurationError

        raise ConfigurationError(
            f"formalism.iit.mechanism_partition_scheme={scheme!r} is not "
            f"compatible with formalism {formalism.name!r}. Compatible "
            f"mechanism partition schemes for this formalism: "
            f"{sorted(compatible)}. Fix: set "
            f"formalism.iit.mechanism_partition_scheme to one of those, or "
            f"change formalism.iit.version."
        )


class ErrorInfo(Protocol):
    """How the results of an :class:`ApproximateFormalism` relate to the true values.

    Attributes
    ----------
    kind : str
        ``"upper_bound"`` if a result is never below the true value,
        ``"approximation_error"`` if it differs by a bounded error, or
        ``"different_quantity"`` if it is a related quantity, such as φ* in place
        of Φ.
    bound : float or None
        The numerical bound, if there is one.
    notes : str
        An explanation.
    """

    kind: Literal["upper_bound", "approximation_error", "different_quantity"]
    bound: float | None
    notes: str


@runtime_checkable
class ExactFormalism(PhiFormalism, Protocol):
    """A :class:`PhiFormalism` that computes exact values.

    Attributes
    ----------
    exact : bool
        Always True.
    """

    exact: Literal[True]


@runtime_checkable
class ApproximateFormalism(PhiFormalism, Protocol):
    """A :class:`PhiFormalism` that computes approximate values.

    None of the built-in versions is one.

    Attributes
    ----------
    exact : bool
        Always False.
    """

    exact: Literal[False]

    def error_characterization(self, system: Any) -> ErrorInfo:
        """Return how the results for a system relate to the true values.

        Parameters
        ----------
        system : System
            The system.
        """
        ...


class FormalismRegistry(InstanceRegistry[PhiFormalism]):
    """The available versions of IIT, by name.

    :data:`FORMALISM_REGISTRY` holds the names that
    ``config.formalism.iit.version`` accepts: ``"IIT_3_0"``, ``"IIT_4_0_2023"`` and
    ``"IIT_4_0_2026"``.

    To add a version, subclass one of the built-in ones, override the methods of
    :class:`PhiFormalism` that differ, and register an instance. Then set
    ``config.formalism.iit.version`` to its name, together with the preset of the
    version you started from, which sets the measures and partitions that it needs.
    The ``formalism=`` argument of :func:`pyphi.analyze` accepts only the built-in
    versions.

    Registration applies only to the current process, so the new name cannot be
    used with ``config.infrastructure.parallel = True``.

    Examples
    --------
    A version of IIT 4.0 (2023) that evaluates only bipartitions of the system:

    >>> from pyphi import config, examples, iit4_2023
    >>> from pyphi.formalism import IIT4_2023Formalism
    >>> class BipartitionFormalism(IIT4_2023Formalism):
    ...     name = "IIT_4_0_BIPARTITIONS"
    ...     def evaluate_system(self, system, **kwargs):
    ...         kwargs["partition_scheme"] = "DIRECTED_BIPARTITION"
    ...         return super().evaluate_system(system, **kwargs)
    >>> _ = FORMALISM_REGISTRY.register("IIT_4_0_BIPARTITIONS", BipartitionFormalism())
    >>> system = examples.basic_system()
    >>> with config.override({**iit4_2023, "iit.version": "IIT_4_0_BIPARTITIONS"}):
    ...     type(system.sia().partition).__name__
    'DirectedBipartition'

    Remove it again:

    >>> del FORMALISM_REGISTRY.store["IIT_4_0_BIPARTITIONS"]
    """

    desc = "phi formalisms"

    def register(self, name: str, instance: object) -> PhiFormalism:
        """Add a version of IIT and return it.

        Parameters
        ----------
        name : str
            The name to use in the configuration.
        instance : PhiFormalism
            The version, as an object and not as a class.

        Raises
        ------
        TypeError
            If ``instance`` lacks an attribute or method of :class:`PhiFormalism`.
        """
        if not isinstance(instance, PhiFormalism):
            raise TypeError(
                f"Cannot register {instance!r} as formalism {name!r}: "
                "object does not satisfy the PhiFormalism Protocol."
            )
        return super().register(name, instance)


FORMALISM_REGISTRY: FormalismRegistry = FormalismRegistry()
"""The versions of IIT that ``config.formalism.iit.version`` can select, by name."""


@runtime_checkable
class ActualCausationFormalism(Protocol):
    """What an object must provide to serve as a version of actual causation.

    It is the counterpart of :class:`PhiFormalism` for transitions between two
    states (see :mod:`pyphi.actual`). To write your own, subclass
    :class:`~pyphi.formalism.actual_causation.AC2019Formalism`.

    Attributes
    ----------
    name : str
        The name that selects the version in
        ``config.formalism.actual_causation.version``.
    compatible_measures : frozenset[str]
        The names that ``config.formalism.actual_causation.alpha_measure`` can
        have.
    """

    name: ClassVar[str]
    compatible_measures: ClassVar[frozenset[str]]

    def evaluate_account(self, transition: Any, direction: Any, **kwargs: Any) -> Any:
        """Return the causal account of a transition.

        Parameters
        ----------
        transition : Transition
            The transition.
        direction : Direction
            ``Direction.CAUSE``, ``Direction.EFFECT`` or ``Direction.BIDIRECTIONAL``.
        **kwargs
            Further options, such as ``mechanisms``.

        Returns
        -------
        Account or DirectedAccount
            The irreducible causal links, in both directions or in one.
        """
        ...

    def evaluate_system(self, transition: Any, direction: Any, **kwargs: Any) -> Any:
        """Return the irreducibility analysis of a transition.

        Parameters
        ----------
        transition : Transition
            The transition.
        direction : Direction
            ``Direction.CAUSE``, ``Direction.EFFECT`` or ``Direction.BIDIRECTIONAL``.
        **kwargs
            Further options.

        Returns
        -------
        AcSystemIrreducibilityAnalysis
            The analysis for the minimum information partition.
        """
        ...

    def evaluate_mechanism(
        self,
        transition: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        **kwargs: Any,
    ) -> Any:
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
        **kwargs
            Further options, such as ``allow_neg``.

        Returns
        -------
        AcRepertoireIrreducibilityAnalysis
            The analysis for the minimum information partition.
        """
        ...

    def evaluate_causal_link(
        self, transition: Any, direction: Any, mechanism: Any, **kwargs: Any
    ) -> Any:
        """Return the actual cause or effect of an occurrence.

        Parameters
        ----------
        transition : Transition
            The transition.
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The unit indices of the occurrence.
        **kwargs
            Further options, such as ``purviews``.

        Returns
        -------
        CausalLink
            The link between the occurrence and its cause or effect.
        """
        ...


class ActualCausationFormalismRegistry(InstanceRegistry[ActualCausationFormalism]):
    """The available versions of actual causation, by name.

    :data:`ACTUAL_CAUSATION_FORMALISM_REGISTRY` holds the names that
    ``config.formalism.actual_causation.version`` accepts. The built-in one is
    ``"AC_2019"``. Add versions as with :class:`FormalismRegistry`.
    """

    desc = "actual-causation formalisms"

    def register(self, name: str, instance: object) -> ActualCausationFormalism:
        """Add a version of actual causation and return it.

        Parameters
        ----------
        name : str
            The name to use in the configuration.
        instance : ActualCausationFormalism
            The version, as an object and not as a class.

        Raises
        ------
        TypeError
            If ``instance`` lacks an attribute or method of
            :class:`ActualCausationFormalism`.
        """
        if not isinstance(instance, ActualCausationFormalism):
            raise TypeError(
                f"Cannot register {instance!r} as AC formalism {name!r}: "
                "object does not satisfy the ActualCausationFormalism Protocol."
            )
        return super().register(name, instance)


ACTUAL_CAUSATION_FORMALISM_REGISTRY: ActualCausationFormalismRegistry = (
    ActualCausationFormalismRegistry()
)
"""The versions of actual causation that can be selected, by name.

The option is ``config.formalism.actual_causation.version``."""
