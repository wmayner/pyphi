# pyright: strict
# exceptions.py
"""PyPhi exceptions."""


def _restore_exception[E: BaseException](
    cls: type[E],
    args: tuple[object, ...],
) -> E:
    """Build ``cls`` with ``args`` without running its ``__init__``.

    Exceptions whose constructors format a message from structured arguments
    cannot be rebuilt by :class:`BaseException`'s default
    ``type(self)(*self.args)`` reducer. Reconstruction installs ``args``
    through :class:`BaseException` and restores instance attributes separately.
    """
    restored = cls.__new__(cls)
    BaseException.__init__(restored, *args)
    return restored


def _reduce_exception(exc: BaseException) -> tuple[object, ...]:
    """Return a pickle reducer that keeps ``args`` and ``__dict__`` intact."""
    return (
        _restore_exception,
        (type(exc), exc.args),
        dict(exc.__dict__),
    )


class MissingOptionalDependenciesError(ModuleNotFoundError):
    """The user needs to install extra dependencies."""

    MSG: str = (
        "Please re-install PyPhi with `pyphi[{dependencies}]` to use this feature."
    )


class StateUnreachableError(ValueError):
    """Base class for state unreachability errors."""

    def __init__(self, state: tuple[int, ...], message: str | None = None) -> None:
        """Record a state the dynamics cannot reach.

        Parameters
        ----------
        state : tuple[int, ...]
            The unreachable state.
        message : str or None
            Text stored on the exception. The default names ``state``.
        """
        self.state = state
        if message is None:
            message = f"The state {state} cannot be reached."
        super().__init__(message)

    def __reduce__(self) -> tuple[object, ...]:
        """Return a reducer that keeps the stored message and attributes.

        :class:`BaseException` rebuilds an exception with
        ``type(self)(*self.args)``. These constructors read their first
        positional argument as a state, so that call rewrites the message
        or, for :class:`TransitionUnreachableError`, raises ``TypeError``
        and can break a :class:`concurrent.futures.ProcessPoolExecutor`.
        Subclasses inherit this reducer. Attributes assigned in ``__init__``
        are restored from the instance dictionary after ``args`` is set.
        """
        return _reduce_exception(self)


class StateUnreachableForwardsError(StateUnreachableError):
    """The current state cannot be reached from any previous state.

    This error is raised when the forward/effect TPM validation fails,
    meaning no previous state can transition to the current state.
    """

    def __init__(self, state: tuple[int, ...], message: str | None = None) -> None:
        """Record a state with no possible predecessor.

        Parameters
        ----------
        state : tuple[int, ...]
            The state that no previous state can produce.
        message : str or None
            Text stored on the exception. The default describes the forward
            TPM check.
        """
        if message is None:
            message = (
                f"The state {state} cannot be reached from any previous state "
                "(forward TPM check). IIT evaluates a system that arrived at its "
                "state through its own cause-effect power, so a state with no "
                "possible predecessor has no defined analysis."
            )
        super().__init__(state, message)


class StateUnreachableBackwardsError(StateUnreachableError):
    """The current state has zero probability when computing the backward TPM.

    This error is raised when the normalization factor for the backward TPM
    computation is zero, indicating the state is unreachable in the reverse direction.
    """

    def __init__(self, state: tuple[int, ...], message: str | None = None) -> None:
        """Record a state with zero backward probability.

        Parameters
        ----------
        state : tuple[int, ...]
            The state whose backward normalization is zero.
        message : str or None
            Text stored on the exception. The default describes the backward
            TPM check.
        """
        if message is None:
            message = (
                f"The state {state} has zero probability when computing the "
                "backward TPM."
            )
        super().__init__(state, message)


class TransitionUnreachableError(StateUnreachableError):
    """The transition has zero probability under the substrate dynamics.

    Raised when a state pair violates the Realization principle of
    Albantakis et al. (2019): a transition is defined only when
    p(after state | before state) > 0.
    """

    def __init__(
        self,
        before_state: tuple[int, ...],
        after_state: tuple[int, ...],
        message: str | None = None,
    ) -> None:
        """Record a transition the substrate assigns probability zero.

        Parameters
        ----------
        before_state : tuple[int, ...]
            The state before the transition.
        after_state : tuple[int, ...]
            The state after the transition. Also stored as ``state``.
        message : str or None
            Text stored on the exception. The default names both states.
        """
        self.before_state = before_state
        self.after_state = after_state
        if message is None:
            message = (
                f"The transition {before_state} -> {after_state} has zero "
                "probability under the substrate dynamics."
            )
        super().__init__(after_state, message)


class IntractableMacroTransitionError(ValueError):
    """A temporal macro probability exceeds the integer replay budget."""


class IntractableCauseInversionError(ValueError):
    """The cause inversion cannot proceed within the intermediate-size cap.

    Raised when every remaining step of the sum-product contraction would
    materialize an intermediate array larger than the cap — the substrate's
    coupling is too dense for the reduced inversion at this size.
    Also raised if a binary cause marginal or macro probability near
    the subnormal range needs an integer posterior contraction that
    exceeds the replay budget.
    """


class ConditionallyDependentError(ValueError):
    """The TPM is conditionally dependent."""


class WrongDirectionError(ValueError):
    """The wrong direction was provided."""


class InvalidTPM(ValueError):
    """A TPM violates a structural or probability axiom."""


class NonConvergenceError(ValueError):
    """A deterministic trajectory entered a limit cycle instead of a fixed point."""
