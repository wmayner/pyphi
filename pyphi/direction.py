# pyright: strict
# direction.py
"""Cause and effect directions."""

from enum import IntEnum
from enum import unique


@unique
class Direction(IntEnum):
    """The direction of a causal analysis: cause or effect.

    A mechanism in its present state constrains both its past, through its
    *cause*, and its future, through its *effect*. Functions that evaluate one of
    the two take a direction, and results that hold both can be indexed by one, as
    in ``sia.system_state[Direction.CAUSE]``.

    Attributes
    ----------
    CAUSE
        The cause side: the purview is one step before the mechanism.
    EFFECT
        The effect side: the purview is one step after the mechanism.
    BIDIRECTIONAL
        Both sides together. Only some functions accept it, such as
        :func:`pyphi.actual.account`.

    Notes
    -----
    The members are integers, and ``CAUSE`` is 0, so it counts as false in a
    boolean test. To check whether a direction was given, compare with ``None``.

    Examples
    --------
    >>> Direction.CAUSE.flip()
    EFFECT
    >>> Direction.both()
    (CAUSE, EFFECT)
    """

    CAUSE = 0
    EFFECT = 1
    BIDIRECTIONAL = 2

    def __repr__(self) -> str:
        return self.name

    def __str__(self) -> str:
        return repr(self)

    __format__ = object.__format__

    def order(
        self, mechanism: tuple[int, ...], purview: tuple[int, ...]
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the mechanism and purview in the order of time.

        Connections run from the first to the second. A cause purview is one
        step before the mechanism, and an effect purview is one step after it.

        Parameters
        ----------
        mechanism : tuple[int, ...]
            The indices of the units in the mechanism.
        purview : tuple[int, ...]
            The indices of the units in the purview.

        Returns
        -------
        tuple[tuple[int, ...], tuple[int, ...]]
            ``(purview, mechanism)`` for ``CAUSE`` and ``(mechanism, purview)``
            for ``EFFECT``.

        Raises
        ------
        ValueError
            If the direction is ``BIDIRECTIONAL``.
        """
        if self is Direction.CAUSE:
            return purview, mechanism
        if self is Direction.EFFECT:
            return mechanism, purview

        from . import validate

        validate.direction(self)
        # This should never be reached; validate.direction raises for invalid directions
        raise AssertionError(f"Unexpected direction: {self}")

    @classmethod
    def both(cls) -> tuple["Direction", "Direction"]:
        """Return ``(CAUSE, EFFECT)``, for example to loop over the two."""
        return (cls.CAUSE, cls.EFFECT)

    @classmethod
    def all(cls) -> tuple["Direction", "Direction", "Direction"]:
        """Return ``(CAUSE, EFFECT, BIDIRECTIONAL)``."""
        return (cls.CAUSE, cls.EFFECT, cls.BIDIRECTIONAL)

    def flip(self) -> "Direction":
        """Return the opposite direction: ``EFFECT`` for ``CAUSE``, and the reverse.

        Raises
        ------
        ValueError
            If the direction is ``BIDIRECTIONAL``.
        """
        if self is Direction.CAUSE:
            return Direction.EFFECT
        if self is Direction.EFFECT:
            return Direction.CAUSE

        from . import validate

        validate.direction(self)
        raise AssertionError(f"Unexpected direction: {self}")
