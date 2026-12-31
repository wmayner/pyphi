# pyright: strict
# exceptions.py
"""The errors that PyPhi raises.

:doc:`/reference/errors` says what to do about each one.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyphi.formalism.iit4.bounds import UpperBound
    from pyphi.models.distinctions import ResolvedDistinctions


def _restore_exception[E: BaseException](
    cls: type[E],
    args: tuple[object, ...],
) -> E:
    """Return an exception with the given ``args``, without calling its ``__init__``.

    By default, unpickling calls ``cls(*args)``, which does not work for an
    exception that makes its message from other arguments. The attributes are
    restored separately.
    """
    restored = cls.__new__(cls)
    BaseException.__init__(restored, *args)
    return restored


def _reduce_exception(exc: BaseException) -> tuple[object, ...]:
    """Return what pickle needs to rebuild ``exc`` with its ``args`` and attributes."""
    return (
        _restore_exception,
        (type(exc), exc.args),
        dict(exc.__dict__),
    )


class MissingOptionalDependenciesError(ModuleNotFoundError):
    """A feature needs an optional package that is not installed.

    The message gives the extra to install, such as ``pyphi[visualize]`` for
    plots or ``pyphi[parquet]`` for parquet files.
    """

    MSG: str = (
        "Please re-install PyPhi with `pyphi[{dependencies}]` to use this feature."
    )


class ConfigurationError(ValueError):
    """An option of ``pyphi.config`` does not exist, or its value cannot be used.

    It is raised when an option is set, whether by assignment, in
    ``pyphi.config.override`` or from a file, and the configuration stays as it
    was. The message names the option and says what to change. One common cause
    is to set ``version`` alone: a version of IIT needs its own measures and
    partitions, so apply its preset, such as ``pyphi.iit3``.

    It is a ``ValueError``. A value of the wrong type, or a number out of range,
    usually raises ``ValueError`` itself.
    """


class UnregisteredValueError(ConfigurationError):
    """An option was set to a measure, scheme or rule that does not exist.

    The message lists the names that can be used, and suggests one if the name
    is misspelt.
    """


class MeasureNotCompatibleError(ValueError):
    """A measure given to a call is not one that the version of IIT can have.

    With another measure, the result would not be the φ that this version defines.
    Each version lists its measures in ``compatible_measures`` (see
    :class:`~pyphi.formalism.base.PhiFormalism`). A measure in the configuration raises
    :class:`ConfigurationError` when it is set.
    """


class StateUnreachableError(ValueError):
    """A state or a transition is impossible for the substrate.

    This is the base class of :class:`StateUnreachableForwardsError`,
    :class:`StateUnreachableBackwardsError` and
    :class:`TransitionUnreachableError`. Catch it to handle all three.

    Attributes
    ----------
    state : tuple of int
        The state that cannot occur.
    """

    def __init__(self, state: tuple[int, ...], message: str | None = None) -> None:
        """Create the error for ``state``, with ``message`` or a default message."""
        self.state = state
        if message is None:
            message = f"The state {state} cannot be reached."
        super().__init__(message)

    def __reduce__(self) -> tuple[object, ...]:
        """Return what pickle needs to rebuild the error with its message and attributes.

        By default, unpickling would pass the message as the state. The result
        would have the wrong message, or a ``TypeError`` that can break a
        :class:`concurrent.futures.ProcessPoolExecutor`.
        """
        return _reduce_exception(self)


class StateUnreachableForwardsError(StateUnreachableError):
    """No previous state of the substrate leads to the current state.

    It is raised when a :class:`~pyphi.system.System` is created, which also
    happens in :func:`pyphi.analyze` and similar functions. IIT asks what the
    causes of a system in its current state are, and a state that cannot occur
    has none. In a substrate without noise, many states are impossible. With
    three XOR gates, for example, it is half of them.

    Choose another state. ``pyphi.sweep(substrate, states="all").skipped`` lists
    the states that are impossible. If the state should be possible, check the
    order of the rows of the TPM: the state of the first unit changes fastest
    from row to row.

    Attributes
    ----------
    state : tuple of int
        The current state of the substrate.

    Notes
    -----
    IIT 3.0 computes causes with the units outside the system fixed in their
    current states. The error is then also raised if the system's state is
    impossible while they are fixed.
    """

    def __init__(self, state: tuple[int, ...], message: str | None = None) -> None:
        """Create the error for ``state``, with ``message`` or a default message."""
        if message is None:
            message = (
                f"The state {state} cannot be reached from any previous state "
                "(forward TPM check). IIT evaluates a system that arrived at its "
                "state through its own cause-effect power, so a state with no "
                "possible predecessor has no defined analysis."
            )
        super().__init__(state, message)


class StateUnreachableBackwardsError(StateUnreachableError):
    """No previous state leads to the current state, so its causes cannot be computed.

    The problem is the same as in :class:`StateUnreachableForwardsError`, which
    says what to do. Here it was found later, when the probabilities of the
    causes were computed. That happens if the check at the creation of a system
    is turned off (``pyphi.config.validate_system_states``), or if there is no
    system because the probabilities are computed directly from a TPM.

    Attributes
    ----------
    state : tuple of int
        The current state.
    """

    def __init__(self, state: tuple[int, ...], message: str | None = None) -> None:
        """Create the error for ``state``, with ``message`` or a default message."""
        if message is None:
            message = (
                f"The state {state} has zero probability when computing the "
                "backward TPM."
            )
        super().__init__(state, message)


class TransitionUnreachableError(StateUnreachableError):
    """The second state of a transition cannot follow the first.

    It is raised when a :class:`~pyphi.actual.Transition` is created. Actual
    causation is defined only for transitions with a probability above zero
    (Albantakis et al. 2019, Section 2.2). Check the order of the two states,
    and the order of the rows of the TPM.

    Attributes
    ----------
    before_state : tuple of int
        The first state.
    after_state : tuple of int
        The second state. It is also available as ``state``.
    """

    def __init__(
        self,
        before_state: tuple[int, ...],
        after_state: tuple[int, ...],
        message: str | None = None,
    ) -> None:
        """Create the error for two states, with ``message`` or a default message."""
        self.before_state = before_state
        self.after_state = after_state
        if message is None:
            message = (
                f"The transition {before_state} -> {after_state} has zero "
                "probability under the substrate dynamics."
            )
        super().__init__(after_state, message)


class IntractableMacroTransitionError(ValueError):
    """The transition probabilities of a macro unit would need too large a table.

    The table has an entry for each joint state of the micro units that affect the macro
    unit. Use macro units with fewer micro constituents, or with a smaller micro grain.
    """


class IntractableCauseInversionError(ValueError):
    """The causes cannot be computed, because an intermediate table would be too large.

    The substrate is too densely connected for its size. Use fewer units or
    fewer connections. See :ref:`many-inputs`.

    It is also raised if a probability is close to the smallest number that a
    float can hold and the exact calculation that PyPhi then attempts would be
    too large.
    """


class ConditionallyDependentError(ValueError):
    """The next states of some units depend on each other, given the current state.

    It is raised for a state-by-state TPM with this property, because IIT
    requires units that are conditionally independent. Usually the model lacks a
    common cause of those units. Add it as a unit, or build the TPM from the
    input-output function of each unit. The TPM of several time steps can have
    this property even if the TPM of one step does not.

    See :doc:`/theory/conditional-independence`.
    """


class WrongDirectionError(ValueError):
    """A cause was created from the analysis of an effect, or the reverse.

    This can only happen if a
    :class:`~pyphi.models.mice.MaximallyIrreducibleCause` or
    :class:`~pyphi.models.mice.MaximallyIrreducibleEffect` is created directly.
    """


class InvalidTPM(ValueError):
    """The values or the shape of a TPM are not valid.

    An entry is not a probability, the probabilities of the next states do not
    add up to 1, or the shape does not match the units and their numbers of
    states. The message says where. See :doc:`/conventions` for the forms that a
    TPM can have.
    """


class NonConvergenceError(ValueError):
    """The states of a substrate did not reach a fixed point.

    :func:`pyphi.dynamics.settle` raises it if the states enter a cycle, which
    the message shows, or if they have not reached a fixed point within
    ``max_steps``.
    """


class UnresolvedCompositionError(RuntimeError):
    """PyPhi could not prove which of the tied causes and effects give the largest Φ.

    When several causes or effects of a distinction tie, PyPhi chooses those
    that give the largest Φ for the whole structure. It raises this error if the
    ties can be combined in so many ways that the search reaches its limit
    first.

    ``distinctions`` has the best choice that the search found. To accept such
    choices, set ``pyphi.config.allow_greedy_composition`` to ``True``. A
    comparison between systems, or between tied states of a system with a positive
    φₛ, needs the exact value and raises the error in either case.

    See :doc:`/howto/tie-breaking`.

    Attributes
    ----------
    distinctions : ResolvedDistinctions
        The distinctions with the best choice of causes and effects found.
    selection : bool
        True when the error is raised during a comparison of systems or tied
        states, where ``allow_greedy_composition=True`` does not apply.
    """

    def __init__(
        self,
        distinctions: "ResolvedDistinctions",
        *,
        selection: bool = False,
    ) -> None:
        self.distinctions = distinctions
        self.selection = selection
        guidance = (
            "A comparison between systems or tied states needs the exact value, "
            "so allow_greedy_composition=True does not apply."
            if selection
            else "To accept it, set allow_greedy_composition=True"
        )
        super().__init__(
            "The causes and effects of the distinctions tie in so many ways that the "
            "search for the combination with the largest Φ reached its limit. The "
            "attribute 'distinctions' of this error has the best combination found. "
            f"{guidance}"
        )

    def __reduce__(self):
        return _reduce_exception(self)


class BoundViolationError(AssertionError):
    """A computed φ exceeded an upper bound that is proved for it.

    This means that PyPhi computed φ incorrectly. It is raised only when
    ``config.validate_phi_bounds`` is set and the bound's
    assumptions hold: an IIT 4.0 formalism with its own measures, binary units
    and, for the size-based bound on φₛ, a partition that severs no
    self-connection.

    Attributes
    ----------
    label : str
        What was being checked.
    value : float
        The computed value.
    bound : UpperBound
        The bound it exceeded.
    """

    def __init__(self, label: str, value: float, bound: "UpperBound") -> None:
        super().__init__(
            f"{label}: phi={value!r} exceeds the certified upper bound "
            f"{bound.value!r} ({bound.citation}); this is a proof of a "
            f"formalism bug under assumptions {bound.assumptions}."
        )
        self.label = label
        self.value = value
        self.bound = bound

    def __reduce__(self) -> tuple[object, ...]:
        return _reduce_exception(self)


class WorkLimitExceeded(ValueError):
    """A calculation needs more work than is allowed.

    It is raised before that work starts, and the message says what to do. PyPhi's MCP
    server limits the work of each request. When PyPhi is used from Python, there is a
    limit on:

    - the number of combinations in a :func:`pyphi.sweep` or a
      :class:`~pyphi.campaign.Campaign`;
    - the size of the tables that :func:`pyphi.estimate_substrate` makes;
    - the number of systems in a search across grains (``max_systems`` of
      :class:`~pyphi.macro.SearchBounds`);
    - the relations that several structures have in common, in
      :attr:`.Differentiation.perceptual_differentiation` and in matching;
    - the number of relations that are listed one by one, as by
      :meth:`.Relations.materialize`.

    Attributes
    ----------
    axis : str
        What was counted, such as ``"candidate systems"`` or ``"concrete relations"``.
    required : int
        How much the calculation needs, at least.
    limit : int
        How much is allowed.
    advice : str
        What to do, as part of the message.
    """

    def __init__(
        self,
        axis: str,
        required: int,
        limit: int,
        advice: str = (
            "Pass confirm_large=true to allow this work or prepare a campaign."
        ),
    ) -> None:
        self.axis, self.required, self.limit = axis, required, limit
        self.advice = advice
        super().__init__(axis, required, limit, advice)

    def __str__(self) -> str:
        # `pyphi.display` needs the configuration, which imports this module.
        from pyphi.display.numbers import format_count

        return (
            f"This calculation requires at least {format_count(self.required)} "
            f"{self.axis} (limit {self.limit:,}). It stopped before that work "
            f"started. {self.advice}"
        )
